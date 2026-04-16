import sys
import os
import pprint

print("--- Debugging Info ---")
print(f"Current Working Directory: {os.getcwd()}")
print("System Path:")
pprint.pprint(sys.path)
print("----------------------")

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import GradScaler, autocast
import imageio  # noqa: F401  (kept for backwards-compat with existing tooling)
import ale_py   # noqa: F401  (registers ALE envs on import)


# --- Import project files ---
import config
from env_wrapper import make_env
from rnd import RND
from ppo_agent import PPOAgent
from running_stats import RunningMeanStd, RewardForwardFilter
from episodic_memory import EpisodicMemory


def _extract_last_frame(obs_batch: np.ndarray) -> np.ndarray:
    """Return a contiguous (N, 1, 84, 84) float32 array from a stacked (N, 84, 84, 4) batch.

    RND in Burda et al. 2018 §2.4 operates on a single grayscale frame, not on the
    4-frame stack the policy sees. We slice the most-recently-appended frame off
    the stack (FrameStack wrapper appends newest at the tail of the channel dim).
    """
    # (N, H, W, C) with C=4 → (N, H, W, 1) → (N, 1, H, W)
    latest = obs_batch[..., -1:]
    return latest.astype(np.float32).transpose(0, 3, 1, 2)


def _normalise_for_rnd(latest_frame: np.ndarray, obs_rms: RunningMeanStd) -> np.ndarray:
    """Whiten a single-frame batch with running stats and clip to [-5, 5].

    Burda et al. 2018 §2.4: "we normalise the observations by subtracting the
    running mean and dividing by the running standard deviation ... clipping the
    normalised observations to be in the range [-5, 5]".
    """
    return np.clip(
        (latest_frame - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8),
        -5.0,
        5.0,
    ).astype(np.float32)


# --- Main Training Logic ---
if __name__ == "__main__":
    # --- Setup ---
    run_name = f"{config.ENV_NAME.replace('/', '_')}__{int(time.time())}"
    writer = SummaryWriter(f"{config.LOG_DIR}/{run_name}")
    writer.add_text(
        "hyperparameters",
        "|param|value|\n|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(config).items() if not key.startswith('__')])),
    )

    # --- Seeding ---
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)

    # --- Performance Optimizations ---
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TF32 for faster training
        torch.backends.cudnn.allow_tf32 = True
        print(f"🚀 CUDA optimizations enabled on {torch.cuda.get_device_name()}")
    else:
        torch.set_num_threads(torch.get_num_threads())
        print(f"🖥️  CPU training mode - using {torch.get_num_threads()} threads")
        torch.backends.cudnn.deterministic = True

    # --- Environment Setup ---
    envs = gym.vector.SyncVectorEnv([
        make_env(
            env_id=config.ENV_NAME,
            frame_stack_k=config.FRAME_STACK,
            seed=config.SEED + i
        ) for i in range(config.NUM_ENVS)
    ])
    assert isinstance(envs.single_action_space, gym.spaces.Discrete), "only discrete action space is supported"

    # --- Agent and RND Setup ---
    agent = PPOAgent(envs).to(config.DEVICE)
    # RND consumes a SINGLE pre-normalised frame (1×84×84) — see rnd.py docstring
    # and Burda et al. 2018 §2.4 for why the stack is stripped.
    rnd = RND(output_size=config.RND_OUTPUT_SIZE, in_channels=1).to(config.DEVICE)

    # --- Apply torch.compile for CUDA acceleration ---
    if config.USE_TORCH_COMPILE:
        print("🔥 Compiling models with torch.compile for faster execution...")
        agent = torch.compile(agent, mode=config.TORCH_COMPILE_MODE)
        rnd = torch.compile(rnd, mode=config.TORCH_COMPILE_MODE)
        print("✅ Models compiled successfully!")

    # --- Optimizers with CUDA-optimized settings ---
    optimizer_kwargs = {"lr": config.PPO_LR, "eps": 1e-5}
    rnd_optimizer_kwargs = {"lr": config.RND_LR, "eps": 1e-5}

    try:
        if torch.cuda.is_available():
            optimizer = optim.Adam(agent.parameters(), fused=True, **optimizer_kwargs)
            rnd_optimizer = optim.Adam(rnd.predictor.parameters(), fused=True, **rnd_optimizer_kwargs)
            print("⚡ Using fused Adam optimizer")
        else:
            raise RuntimeError("Fused Adam not available on CPU")
    except (RuntimeError, TypeError):
        optimizer = optim.Adam(agent.parameters(), **optimizer_kwargs)
        rnd_optimizer = optim.Adam(rnd.predictor.parameters(), **rnd_optimizer_kwargs)
        print("📊 Using standard Adam optimizer")

    # --- Mixed Precision Training Setup ---
    scaler = GradScaler() if torch.cuda.is_available() else None
    use_amp = torch.cuda.is_available()
    if use_amp:
        print("⚡ Mixed precision training enabled for faster CUDA performance")

    # --- Running statistics for RND ---
    # Observation normaliser (Burda et al. 2018 §2.4): one running estimator over
    # single grayscale frames of shape (1, 84, 84).
    obs_rms = RunningMeanStd(shape=(1, 84, 84))
    # Intrinsic reward normaliser: a per-env reward-forward-filter feeds a
    # RunningMeanStd over the filtered *returns*. The raw intrinsic reward is
    # then divided by sqrt(var) — Burda et al. 2018 §2.4.
    rff_int = RewardForwardFilter(gamma=config.PPO_GAMMA_INT)
    int_reward_rms = RunningMeanStd()

    # --- Episodic curiosity (Tier 2 — NGU-style, optional) ---
    episodic_memory = None
    if getattr(config, "USE_EPISODIC_CURIOSITY", False):
        episodic_memory = EpisodicMemory(
            num_envs=config.NUM_ENVS,
            embedding_dim=config.RND_OUTPUT_SIZE,
            memory_size=config.EPISODIC_MEMORY_SIZE,
            k=config.EPISODIC_K,
            kernel_epsilon=config.EPISODIC_KERNEL_EPSILON,
            cluster_distance=config.EPISODIC_CLUSTER_DISTANCE,
            max_similarity=config.EPISODIC_MAX_SIMILARITY,
            device=config.DEVICE,
        )
        print("🧭 Episodic curiosity enabled (NGU-style, Badia et al. 2020 §2)")

    # --- Storage for PPO ---
    # Keep rollout buffers in fp32: PPO's ratio / advantage arithmetic is too
    # sensitive for fp16. Only obs stay uint8 (pixel data). This reverts the
    # previous config that stored logprobs/values/rewards as fp16 under AMP —
    # that was burning precision on the most numerically-sensitive tensors.
    obs = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS) + envs.single_observation_space.shape,
                      dtype=torch.uint8, device=config.DEVICE)
    actions = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS) + envs.single_action_space.shape,
                          dtype=torch.long, device=config.DEVICE)
    logprobs = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    rewards = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    dones = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    ext_values = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    int_values = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    # Two raw reward buffers: the pure RND lifelong bonus (normalised via RFF
    # after the rollout) and the per-step NGU episodic multiplier (plain float,
    # already in a stable [0, s_max] range). They are combined into the final
    # `curiosity_rewards` after normalisation so we never double-scale.
    raw_rnd_rewards = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    episodic_rewards = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)

    # --- Training Loop ---
    global_step = 0
    start_time = time.time()
    next_obs_np, _ = envs.reset(seed=config.SEED)
    next_obs = torch.Tensor(next_obs_np).to(config.DEVICE)
    next_done = torch.zeros(config.NUM_ENVS, dtype=torch.float32, device=config.DEVICE)
    num_updates = int(config.TOTAL_TIMESTEPS // (config.PPO_N_STEPS * config.NUM_ENVS))

    # --- Seed the observation normaliser with a random agent ---
    # Burda et al. 2018 §2.4: "Before training we initialise the observation
    # normalisation parameters by stepping a random agent in the environment."
    # Without this, the first ~thousand RND forward passes produce huge
    # prediction errors driven by raw pixel statistics rather than novelty,
    # which saturates the intrinsic-reward normaliser and kills the signal.
    print(f"🧪 Seeding obs_rms with {config.OBS_NORM_INIT_STEPS} random-agent steps...")
    seed_obs_np = next_obs_np
    for _ in range(config.OBS_NORM_INIT_STEPS):
        random_actions = np.stack([envs.single_action_space.sample() for _ in range(config.NUM_ENVS)])
        seed_obs_np, _, _, _, _ = envs.step(random_actions)
        obs_rms.update(_extract_last_frame(seed_obs_np))
    # Reset again so training begins from a clean state — obs_rms keeps its stats.
    next_obs_np, _ = envs.reset(seed=config.SEED)
    next_obs = torch.Tensor(next_obs_np).to(config.DEVICE)
    next_done = torch.zeros(config.NUM_ENVS, dtype=torch.float32, device=config.DEVICE)
    if episodic_memory is not None:
        episodic_memory.reset_all()
    print("✅ obs_rms seeded.")

    for update in range(1, num_updates + 1):
        # --- Annealing the learning rate ---
        frac = 1.0 - (update - 1.0) / num_updates
        lrnow = frac * config.PPO_LR
        optimizer.param_groups[0]["lr"] = lrnow

        # --- Collect Experience ---
        for step in range(0, config.PPO_N_STEPS):
            global_step += 1 * config.NUM_ENVS
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                if use_amp:
                    with autocast():
                        action, logprob, _, v_ext, v_int = agent.get_action_and_value(next_obs)
                else:
                    action, logprob, _, v_ext, v_int = agent.get_action_and_value(next_obs)
                ext_values[step] = v_ext.flatten().float()
                int_values[step] = v_int.flatten().float()
            actions[step] = action
            logprobs[step] = logprob.float()

            next_obs_np, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            rewards[step] = torch.tensor(reward, dtype=torch.float32).to(config.DEVICE).view(-1)

            # --- Compute RND intrinsic reward for the newly-observed state ---
            # Extract the latest frame, update obs_rms, whiten, then forward
            # through RND. Burda et al. 2018 §2.4: normaliser is updated from
            # every rollout step (not just on predictor-update batches).
            latest_frame_np = _extract_last_frame(next_obs_np)
            obs_rms.update(latest_frame_np)
            latest_norm = _normalise_for_rnd(latest_frame_np, obs_rms)
            latest_norm_t = torch.from_numpy(latest_norm).to(config.DEVICE)
            with torch.no_grad():
                if use_amp:
                    with autocast():
                        rnd_bonus = rnd(latest_norm_t)
                else:
                    rnd_bonus = rnd(latest_norm_t)
            rnd_bonus = rnd_bonus.float()

            # Store the RAW RND bonus here; it's normalised post-rollout via
            # the reward-forward-filter path. If episodic curiosity is enabled
            # we also compute r_episodic on the frozen-target embedding of the
            # current state — both streams are combined via NGU Eq. (1) *after*
            # the RND bonus has been normalised, so we never double-scale.
            raw_rnd_rewards[step] = rnd_bonus

            if episodic_memory is not None:
                with torch.no_grad():
                    # Use the frozen RND target as a free-lunch embedding, as
                    # suggested by Burda et al. 2018 §5 when discussing why RND
                    # features encode "interestingly controllable" aspects of
                    # the state. NGU trains a dedicated inverse-dynamics
                    # embedding — we simplify to avoid a second training loop
                    # and an extra network on a 4GB VRAM budget.
                    if hasattr(rnd, "_orig_mod"):
                        target_mod = rnd._orig_mod.target  # unwrap torch.compile
                    else:
                        target_mod = rnd.target
                    embeddings = target_mod(latest_norm_t)  # (N, RND_OUTPUT_SIZE)
                    r_episodic = episodic_memory.compute_reward(embeddings)
                episodic_rewards[step] = torch.from_numpy(
                    r_episodic.astype(np.float32)
                ).to(config.DEVICE)
                # Reset per-env episodic memory whenever an episode ends (NGU §2.2).
                done_indices = np.nonzero(done)[0]
                if len(done_indices) > 0:
                    episodic_memory.reset(done_indices)

            next_obs = torch.Tensor(next_obs_np).to(config.DEVICE)
            next_done = torch.tensor(done, dtype=torch.float32, device=config.DEVICE)

            if "episode" in infos:
                for i, d in enumerate(done):
                    if d and infos["_episode"][i]:
                        episodic_return = infos["episode"]["r"][i]
                        episodic_length = infos["episode"]["l"][i]
                        print(f"global_step={global_step}, episodic_return={episodic_return}")
                        writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                        writer.add_scalar("charts/episodic_length", episodic_length, global_step)

        # --- Normalise the collected intrinsic rewards (Burda et al. 2018 §2.4) ---
        # One RFF state vector (length num_envs) that persists across rollouts.
        # We push one time-step at a time through the filter so that the
        # exponential-discount ordering is correct, then feed the (T, N) buffer
        # of filtered values into the running std estimator. The *raw* RND
        # bonus is then divided by sqrt(var). Mirrors openai/RND mpi_util +
        # ppo_agent. The previous code's batch-zero-mean normalisation was
        # actively *negating* half the novelty signal — that bug alone was
        # enough to explain the stalled training.
        raw_rnd_np = raw_rnd_rewards.detach().cpu().numpy()
        rffs = np.zeros_like(raw_rnd_np)
        for t in range(config.PPO_N_STEPS):
            rffs[t] = rff_int.update(raw_rnd_np[t])
        int_reward_rms.update_from_moments(
            float(rffs.mean()), float(rffs.var()), rffs.size
        )
        normalised_rnd_np = raw_rnd_np / np.sqrt(int_reward_rms.var + 1e-8)

        if episodic_memory is not None:
            # NGU Eq. (1): r_i = r_episodic · clip(1 + alpha, 1, L)
            # where alpha is the normalised RND bonus and L is the cap.
            episodic_np = episodic_rewards.detach().cpu().numpy()
            combined = episodic_np * np.clip(
                1.0 + normalised_rnd_np, 1.0, config.EPISODIC_RND_CAP
            )
            curiosity_rewards = torch.tensor(
                combined, dtype=torch.float32, device=config.DEVICE
            )
        else:
            curiosity_rewards = torch.tensor(
                normalised_rnd_np, dtype=torch.float32, device=config.DEVICE
            )

        # --- Advantage Calculation (GAE — two streams) ---
        with torch.no_grad():
            if use_amp:
                with autocast():
                    next_v_ext, next_v_int = agent.get_value(next_obs)
            else:
                next_v_ext, next_v_int = agent.get_value(next_obs)
            next_v_ext = next_v_ext.reshape(1, -1).float()
            next_v_int = next_v_int.reshape(1, -1).float()

            ext_advantages = torch.zeros_like(rewards, device=config.DEVICE)
            int_advantages = torch.zeros_like(curiosity_rewards, device=config.DEVICE)
            ext_lastgaelam = 0.0
            int_lastgaelam = 0.0
            for t in reversed(range(config.PPO_N_STEPS)):
                if t == config.PPO_N_STEPS - 1:
                    ext_nextnonterminal = 1.0 - next_done
                    ext_nextvalues = next_v_ext
                    int_nextvalues = next_v_int
                else:
                    ext_nextnonterminal = 1.0 - dones[t + 1]
                    ext_nextvalues = ext_values[t + 1]
                    int_nextvalues = int_values[t + 1]
                # Extrinsic stream is episodic — respect done masks.
                ext_delta = (rewards[t]
                             + config.PPO_GAMMA_EXT * ext_nextvalues * ext_nextnonterminal
                             - ext_values[t])
                ext_advantages[t] = ext_lastgaelam = (
                    ext_delta
                    + config.PPO_GAMMA_EXT * config.PPO_GAE_LAMBDA
                      * ext_nextnonterminal * ext_lastgaelam
                )
                # Intrinsic stream is NON-episodic — Burda et al. 2018 §3 and
                # openai/RND (`nextnew = 0.0  # No dones for intrinsic reward`).
                # No done mask is applied; novelty doesn't vanish at game-over.
                int_delta = (curiosity_rewards[t]
                             + config.PPO_GAMMA_INT * int_nextvalues
                             - int_values[t])
                int_advantages[t] = int_lastgaelam = (
                    int_delta
                    + config.PPO_GAMMA_INT * config.PPO_GAE_LAMBDA * int_lastgaelam
                )

            ext_returns = ext_advantages + ext_values
            int_returns = int_advantages + int_values
            # Final advantage is a weighted sum — Burda et al. 2018 §3.
            advantages = config.EXT_COEF * ext_advantages + config.INT_COEF * int_advantages

        # --- Flatten the batch ---
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_ext_returns = ext_returns.reshape(-1)
        b_int_returns = int_returns.reshape(-1)

        # --- Update Networks ---
        b_inds = np.arange(config.PPO_N_STEPS * config.NUM_ENVS)

        # Pre-compute normalised single-frame obs for the RND predictor update.
        # Burda et al. 2018 §2.4: the predictor only trains on a fraction of
        # the collected data (config.RND_UPDATE_PROPORTION) to prevent the
        # curiosity signal from saturating too fast at the start of training.
        b_obs_last_frame_np = _extract_last_frame(
            obs.detach().cpu().numpy().reshape(-1, 84, 84, 4)
        )
        b_obs_last_frame_np = _normalise_for_rnd(b_obs_last_frame_np, obs_rms)
        b_rnd_input = torch.from_numpy(b_obs_last_frame_np).to(config.DEVICE)

        rnd_update_size = int(len(b_inds) * config.RND_UPDATE_PROPORTION)
        rnd_inds = np.random.choice(b_inds, size=rnd_update_size, replace=False)

        for epoch in range(config.PPO_NUM_EPOCHS):
            np.random.shuffle(b_inds)
            for start in range(0, config.PPO_N_STEPS * config.NUM_ENVS, config.PPO_BATCH_SIZE):
                end = start + config.PPO_BATCH_SIZE
                mb_inds = b_inds[start:end]

                # --- RND Predictor Update (subset of data, once per rollout) ---
                if epoch == 0:
                    rnd_batch_inds = rnd_inds[(rnd_inds >= start) & (rnd_inds < end)]
                    if len(rnd_batch_inds) > 0:
                        rnd_optimizer.zero_grad()
                        if use_amp:
                            with autocast():
                                rnd_loss = rnd.update(b_rnd_input[rnd_batch_inds])
                            scaler.scale(rnd_loss).backward()
                            scaler.step(rnd_optimizer)
                            scaler.update()
                        else:
                            rnd_loss = rnd.update(b_rnd_input[rnd_batch_inds])
                            rnd_loss.backward()
                            rnd_optimizer.step()

                # --- PPO Agent Update ---
                optimizer.zero_grad()

                if use_amp:
                    with autocast():
                        _, newlogprob, entropy, newvalue_ext, newvalue_int = \
                            agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                        newvalue_ext = newvalue_ext.view(-1)
                        newvalue_int = newvalue_int.view(-1)

                        logratio = newlogprob - b_logprobs[mb_inds]
                        ratio = logratio.exp()

                        mb_advantages = b_advantages[mb_inds]
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(
                            ratio, 1 - config.PPO_CLIP_COEF, 1 + config.PPO_CLIP_COEF
                        )
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Two value losses — one per head (Burda et al. 2018 §3).
                        v_loss_ext = 0.5 * ((newvalue_ext - b_ext_returns[mb_inds]) ** 2).mean()
                        v_loss_int = 0.5 * ((newvalue_int - b_int_returns[mb_inds]) ** 2).mean()
                        v_loss = v_loss_ext + v_loss_int
                        entropy_loss = entropy.mean()
                        loss = pg_loss - config.PPO_ENT_COEF * entropy_loss + v_loss * config.PPO_VF_COEF

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(agent.parameters(), config.PPO_MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    _, newlogprob, entropy, newvalue_ext, newvalue_int = \
                        agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                    newvalue_ext = newvalue_ext.view(-1)
                    newvalue_int = newvalue_int.view(-1)

                    logratio = newlogprob - b_logprobs[mb_inds]
                    ratio = logratio.exp()

                    mb_advantages = b_advantages[mb_inds]
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(
                        ratio, 1 - config.PPO_CLIP_COEF, 1 + config.PPO_CLIP_COEF
                    )
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss_ext = 0.5 * ((newvalue_ext - b_ext_returns[mb_inds]) ** 2).mean()
                    v_loss_int = 0.5 * ((newvalue_int - b_int_returns[mb_inds]) ** 2).mean()
                    v_loss = v_loss_ext + v_loss_int
                    entropy_loss = entropy.mean()
                    loss = pg_loss - config.PPO_ENT_COEF * entropy_loss + v_loss * config.PPO_VF_COEF

                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), config.PPO_MAX_GRAD_NORM)
                    optimizer.step()

        # --- Logging ---
        writer.add_scalar("losses/value_loss_ext", v_loss_ext.item(), global_step)
        writer.add_scalar("losses/value_loss_int", v_loss_int.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        if 'rnd_loss' in locals():
            writer.add_scalar("losses/rnd_loss", rnd_loss.item(), global_step)

        sps = int(global_step / (time.time() - start_time))
        writer.add_scalar("charts/SPS", sps, global_step)

        # Log reward components so exploration / exploitation can be diagnosed.
        writer.add_scalar("rewards/extrinsic_mean", rewards.float().mean().item(), global_step)
        writer.add_scalar("rewards/intrinsic_mean_norm", curiosity_rewards.float().mean().item(), global_step)
        writer.add_scalar("rewards/int_reward_rms_var", float(int_reward_rms.var), global_step)
        writer.add_scalar("rewards/obs_rms_mean", float(obs_rms.mean.mean()), global_step)
        writer.add_scalar("advantages/ext_adv_mean", ext_advantages.float().mean().item(), global_step)
        writer.add_scalar("advantages/int_adv_mean", int_advantages.float().mean().item(), global_step)

        # Log memory usage
        if torch.cuda.is_available():
            memory_used = torch.cuda.memory_allocated() / 1024**3  # GB
            memory_cached = torch.cuda.memory_reserved() / 1024**3  # GB
            writer.add_scalar("system/gpu_memory_used_gb", memory_used, global_step)
            writer.add_scalar("system/gpu_memory_cached_gb", memory_cached, global_step)
            memory_info = f"GPU Mem: {memory_used:.1f}GB"
        else:
            import psutil
            memory_used = psutil.virtual_memory().used / 1024**3  # GB
            writer.add_scalar("system/cpu_memory_used_gb", memory_used, global_step)
            memory_info = f"RAM: {memory_used:.1f}GB"

        if update % 10 == 0:
            print(f"Update {update}/{num_updates} | SPS: {sps} | {memory_info}")

    # --- Save Model ---
    # torch.compile wraps the module; state_dict keys get `_orig_mod.` prefixes.
    # Strip them so the saved checkpoint loads into an uncompiled PPOAgent.
    raw_state = agent.state_dict()
    clean_state = {k.replace("_orig_mod.", ""): v for k, v in raw_state.items()}
    torch.save(clean_state, config.MODEL_PATH)
    print(f"Model saved to {config.MODEL_PATH}")
    envs.close()
    writer.close()
