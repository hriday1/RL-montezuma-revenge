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
from torch.amp import GradScaler, autocast
import imageio
import ale_py


# --- Import project files ---
import config
from env_wrapper import make_env
from episodic_memory import EpisodicMemory
from rnd import RND
from ppo_agent import PPOAgent


def unwrap_compiled_module(module):
    return module._orig_mod if hasattr(module, "_orig_mod") else module


class RunningMeanStd:
    def __init__(self, epsilon=1e-4, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.size == 0:
            return
        if self.mean.shape == ():
            batch_mean = float(np.mean(x))
            batch_var = float(np.var(x))
            batch_count = x.size
        else:
            batch_mean = np.mean(x, axis=0)
            batch_var = np.var(x, axis=0)
            batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        total_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / total_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m_2 = m_a + m_b + delta**2 * self.count * batch_count / total_count
        new_var = m_2 / total_count

        self.mean = new_mean
        self.var = new_var
        self.count = total_count

    @property
    def std(self):
        return np.sqrt(self.var + 1e-8)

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

    if hasattr(gym, "register_envs"):
        gym.register_envs(ale_py)

    print(f"🧠 Selected training device: {config.DEVICE_NAME} ({config.DEVICE})")
    
    # --- Performance Optimizations ---
    if config.DEVICE_TYPE == "cuda":
        torch.backends.cudnn.benchmark = True  # Optimize for consistent input sizes
        torch.backends.cuda.matmul.allow_tf32 = True  # Use TF32 for faster training
        torch.backends.cudnn.allow_tf32 = True
        print(f"🚀 CUDA optimizations enabled on {torch.cuda.get_device_name()}")
    elif config.DEVICE_TYPE == "mps":
        torch.set_float32_matmul_precision("high")
        print("🍎 Apple silicon MPS acceleration enabled")
    else:
        # CPU optimizations
        torch.set_num_threads(config.CPU_TORCH_THREADS)
        if hasattr(torch, "set_num_interop_threads"):
            torch.set_num_interop_threads(config.CPU_INTEROP_THREADS)
        print(f"🖥️  CPU training mode - using {torch.get_num_threads()} threads")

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
    agent = PPOAgent(envs, recurrent_hidden_size=config.RECURRENT_HIDDEN_SIZE).to(config.DEVICE)
    rnd = RND(envs.single_observation_space.shape, config.RND_OUTPUT_SIZE).to(config.DEVICE)
    
    # --- Apply torch.compile for CUDA acceleration ---
    if config.USE_TORCH_COMPILE:
        print("🔥 Compiling models with torch.compile for faster execution...")
        agent = torch.compile(agent, mode=config.TORCH_COMPILE_MODE)
        rnd = torch.compile(rnd, mode=config.TORCH_COMPILE_MODE)
        print("✅ Models compiled successfully!")
    
    # --- Optimizers with CUDA-optimized settings ---
    optimizer_kwargs = {"lr": config.PPO_LR, "eps": 1e-5}
    rnd_optimizer_kwargs = {"lr": config.RND_LR, "eps": 1e-5}
    
    # Try to use fused Adam if available (CUDA only)
    try:
        if config.DEVICE_TYPE == "cuda":
            optimizer = optim.Adam(agent.parameters(), fused=True, **optimizer_kwargs)
            rnd_optimizer = optim.Adam(rnd.predictor.parameters(), fused=True, **rnd_optimizer_kwargs)
            print("⚡ Using fused Adam optimizer")
        else:
            raise RuntimeError("Fused Adam not available on this device")
    except (RuntimeError, TypeError):
        optimizer = optim.Adam(agent.parameters(), **optimizer_kwargs)
        rnd_optimizer = optim.Adam(rnd.predictor.parameters(), **rnd_optimizer_kwargs)
        print("📊 Using standard Adam optimizer")
    
    # --- Mixed Precision Training Setup ---
    use_amp = config.DEVICE_TYPE == "cuda"
    scaler = GradScaler("cuda") if use_amp else None
    if use_amp:
        print("⚡ Mixed precision training enabled for faster CUDA performance")

    intrinsic_reward_rms = RunningMeanStd()
    rnd_obs_rms = RunningMeanStd(shape=envs.single_observation_space.shape)
    episodic_memory = None
    if config.USE_EPISODIC_CURIOSITY:
        episodic_memory = EpisodicMemory(
            num_envs=config.NUM_ENVS,
            embedding_dim=config.RND_OUTPUT_SIZE,
            capacity=config.EPISODIC_MEMORY_SIZE,
            k=config.EPISODIC_K,
            kernel_epsilon=config.EPISODIC_KERNEL_EPSILON,
            cluster_distance=config.EPISODIC_CLUSTER_DISTANCE,
            max_similarity=config.EPISODIC_MAX_SIMILARITY,
            reward_cap=config.EPISODIC_REWARD_CAP,
        )
        print("NGU-style episodic curiosity enabled")

    # --- Storage for PPO ---
    obs = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS) + envs.single_observation_space.shape, 
                      dtype=torch.uint8, device=config.DEVICE)  # Keep observations as uint8 to save memory
    rnd_next_obs = torch.zeros_like(obs)
    actions = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS) + envs.single_action_space.shape, 
                         dtype=torch.long, device=config.DEVICE)
    logprobs = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    rewards = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    weighted_intrinsic_rewards = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    episodic_rewards = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    dones = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.bool, device=config.DEVICE)
    extrinsic_values = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)
    intrinsic_values = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=torch.float32, device=config.DEVICE)

    # --- Training Loop ---
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=config.SEED)
    next_obs = torch.as_tensor(next_obs, device=config.DEVICE, dtype=torch.uint8)
    next_done = torch.zeros(config.NUM_ENVS, dtype=torch.bool, device=config.DEVICE)
    next_lstm_state = agent.get_initial_state(config.NUM_ENVS, device=config.DEVICE)
    # CORRECTED: Using PPO_N_STEPS
    num_updates = int(config.TOTAL_TIMESTEPS // (config.PPO_N_STEPS * config.NUM_ENVS))

    for update in range(1, num_updates + 1):
        initial_lstm_state = (next_lstm_state[0].clone(), next_lstm_state[1].clone())
        # --- Annealing the learning rate ---
        frac = 1.0 - (update - 1.0) / num_updates
        lrnow = frac * config.PPO_LR
        optimizer.param_groups[0]["lr"] = lrnow
        ent_coef_now = config.PPO_ENT_COEF_FINAL + frac * (config.PPO_ENT_COEF - config.PPO_ENT_COEF_FINAL)

        # --- Collect Experience ---
        for step in range(0, config.PPO_N_STEPS):
            global_step += 1 * config.NUM_ENVS
            obs[step] = next_obs
            dones[step] = next_done

            with torch.no_grad():
                if use_amp:
                    with autocast(device_type="cuda"):
                        action, logprob, _, extrinsic_value, intrinsic_value, next_lstm_state = agent.get_action_and_value(
                            next_obs,
                            lstm_state=next_lstm_state,
                            episode_starts=next_done,
                        )
                else:
                    action, logprob, _, extrinsic_value, intrinsic_value, next_lstm_state = agent.get_action_and_value(
                        next_obs,
                        lstm_state=next_lstm_state,
                        episode_starts=next_done,
                    )
                extrinsic_values[step] = extrinsic_value.flatten()
                intrinsic_values[step] = intrinsic_value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs_np, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            rnd_obs_np = next_obs_np.copy()
            if "final_observation" in infos:
                for i, has_final_observation in enumerate(infos["_final_observation"]):
                    if has_final_observation:
                        rnd_obs_np[i] = infos["final_observation"][i]
            rewards[step] = torch.as_tensor(reward, device=config.DEVICE, dtype=torch.float32).view(-1)
            rnd_next_obs[step] = torch.as_tensor(rnd_obs_np, device=config.DEVICE, dtype=torch.uint8)
            next_obs = torch.as_tensor(next_obs_np, device=config.DEVICE, dtype=torch.uint8)
            next_done = torch.as_tensor(done, device=config.DEVICE, dtype=torch.bool)

            if "episode" in infos:
                for i, d in enumerate(done):
                    if d and infos["_episode"][i]:
                        episodic_return = infos["episode"]["r"][i]
                        episodic_length = infos["episode"]["l"][i]
                        print(f"global_step={global_step}, episodic_return={episodic_return}")
                        writer.add_scalar("charts/episodic_return", episodic_return, global_step)
                        writer.add_scalar("charts/episodic_length", episodic_length, global_step)

        # --- Calculate Intrinsic Reward and Advantages ---
        with torch.no_grad():
            # RND Reward should be computed on the post-action observations.
            b_rnd_next_obs = rnd_next_obs.reshape((-1,) + envs.single_observation_space.shape)
            rnd_obs_rms.update(b_rnd_next_obs.detach().cpu().numpy().astype(np.float32) / 255.0)
            rnd_obs_mean = torch.as_tensor(rnd_obs_rms.mean, device=config.DEVICE, dtype=torch.float32)
            rnd_obs_std = torch.as_tensor(rnd_obs_rms.std, device=config.DEVICE, dtype=torch.float32)
            intrinsic_reward_raw = rnd(
                b_rnd_next_obs,
                obs_mean=rnd_obs_mean,
                obs_std=rnd_obs_std,
                clip=config.RND_OBS_NORM_CLIP,
            ).reshape(rewards.shape)
            intrinsic_reward_rms.update(intrinsic_reward_raw.detach().cpu().numpy().reshape(-1))
            intrinsic_scale = max(intrinsic_reward_rms.std, 1e-8)
            intrinsic_reward = intrinsic_reward_raw / intrinsic_scale

            lifelong_multiplier = torch.ones_like(intrinsic_reward)
            if episodic_memory is not None:
                target_embeddings = unwrap_compiled_module(rnd).target_embedding(
                    b_rnd_next_obs,
                    obs_mean=rnd_obs_mean,
                    obs_std=rnd_obs_std,
                    clip=config.RND_OBS_NORM_CLIP,
                )
                target_embeddings = target_embeddings.detach().cpu().numpy()
                target_embeddings = target_embeddings.reshape(config.PPO_N_STEPS, config.NUM_ENVS, -1)
                episode_starts = dones.detach().cpu().numpy()
                episodic_reward_np = np.zeros((config.PPO_N_STEPS, config.NUM_ENVS), dtype=np.float32)

                for t in range(config.PPO_N_STEPS):
                    for env_index in range(config.NUM_ENVS):
                        if episode_starts[t, env_index]:
                            episodic_memory.reset(env_index)
                        embedding = target_embeddings[t, env_index]
                        episodic_reward_np[t, env_index] = episodic_memory.compute_reward(env_index, embedding)
                        episodic_memory.add(env_index, embedding)

                episodic_rewards.copy_(torch.as_tensor(episodic_reward_np, device=config.DEVICE))
                lifelong_multiplier = torch.clamp(
                    1.0 + intrinsic_reward,
                    min=1.0,
                    max=config.EPISODIC_RND_CAP,
                )
                intrinsic_reward = episodic_rewards * lifelong_multiplier
            else:
                episodic_rewards.zero_()

            weighted_intrinsic_rewards.copy_(config.RND_INTRINSIC_COEF * intrinsic_reward)

            # Combine rewards (you can tune the coefficients)
            combined_rewards = rewards + weighted_intrinsic_rewards

            # Advantage Calculation (GAE) with separate task and curiosity critics.
            if use_amp:
                with autocast(device_type="cuda"):
                    next_ext_value, next_int_value, _ = agent.get_values(
                        next_obs,
                        lstm_state=next_lstm_state,
                        episode_starts=next_done,
                    )
            else:
                next_ext_value, next_int_value, _ = agent.get_values(
                    next_obs,
                    lstm_state=next_lstm_state,
                    episode_starts=next_done,
                )
            next_ext_value = next_ext_value.view(-1)
            next_int_value = next_int_value.view(-1)
            extrinsic_advantages = torch.zeros_like(rewards, device=config.DEVICE)
            intrinsic_advantages = torch.zeros_like(weighted_intrinsic_rewards, device=config.DEVICE)
            last_ext_gae = torch.zeros(config.NUM_ENVS, dtype=torch.float32, device=config.DEVICE)
            last_int_gae = torch.zeros(config.NUM_ENVS, dtype=torch.float32, device=config.DEVICE)
            for t in reversed(range(config.PPO_N_STEPS)):
                if t == config.PPO_N_STEPS - 1:
                    nextnonterminal_ext = (~next_done).float()
                    nextnonterminal_int = torch.ones_like(nextnonterminal_ext)
                    next_ext_values = next_ext_value
                    next_int_values = next_int_value
                else:
                    nextnonterminal_ext = (~dones[t + 1]).float()
                    nextnonterminal_int = torch.ones_like(nextnonterminal_ext)
                    next_ext_values = extrinsic_values[t + 1]
                    next_int_values = intrinsic_values[t + 1]

                ext_delta = rewards[t] + config.PPO_GAMMA_EXT * next_ext_values * nextnonterminal_ext - extrinsic_values[t]
                int_delta = weighted_intrinsic_rewards[t] + config.PPO_GAMMA_INT * next_int_values * nextnonterminal_int - intrinsic_values[t]

                last_ext_gae = ext_delta + config.PPO_GAMMA_EXT * config.PPO_GAE_LAMBDA * nextnonterminal_ext * last_ext_gae
                last_int_gae = int_delta + config.PPO_GAMMA_INT * config.PPO_GAE_LAMBDA * nextnonterminal_int * last_int_gae

                extrinsic_advantages[t] = last_ext_gae
                intrinsic_advantages[t] = last_int_gae

            policy_advantages = extrinsic_advantages + intrinsic_advantages
            extrinsic_returns = extrinsic_advantages + extrinsic_values
            intrinsic_returns = intrinsic_advantages + intrinsic_values

        # --- Flatten the batch ---
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_policy_advantages = policy_advantages
        b_extrinsic_returns = extrinsic_returns
        b_intrinsic_returns = intrinsic_returns

        # --- Update Networks ---
        env_inds = np.arange(config.NUM_ENVS)
        total_transitions = config.PPO_N_STEPS * config.NUM_ENVS
        
        # Update RND less frequently for efficiency
        rnd_update_size = int(total_transitions * config.RND_UPDATE_PROPORTION)
        rnd_inds = np.random.choice(total_transitions, size=rnd_update_size, replace=False)

        rnd_optimizer.zero_grad()
        if use_amp:
            with autocast(device_type="cuda"):
                rnd_loss = rnd.update(
                    b_rnd_next_obs[rnd_inds],
                    obs_mean=rnd_obs_mean,
                    obs_std=rnd_obs_std,
                    clip=config.RND_OBS_NORM_CLIP,
                )
            scaler.scale(rnd_loss).backward()
            scaler.step(rnd_optimizer)
            scaler.update()
        else:
            rnd_loss = rnd.update(
                b_rnd_next_obs[rnd_inds],
                obs_mean=rnd_obs_mean,
                obs_std=rnd_obs_std,
                clip=config.RND_OBS_NORM_CLIP,
            )
            rnd_loss.backward()
            rnd_optimizer.step()
        
        for epoch in range(config.PPO_NUM_EPOCHS):
            np.random.shuffle(env_inds)
            for start in range(0, config.NUM_ENVS, config.RECURRENT_MINIBATCH_ENVS):
                end = start + config.RECURRENT_MINIBATCH_ENVS
                mb_env_inds = env_inds[start:end]
                mb_obs = obs[:, mb_env_inds]
                mb_actions = actions[:, mb_env_inds]
                mb_episode_starts = dones[:, mb_env_inds]
                mb_logprobs = logprobs[:, mb_env_inds].reshape(-1)
                mb_advantages = b_policy_advantages[:, mb_env_inds].reshape(-1)
                mb_ext_returns = b_extrinsic_returns[:, mb_env_inds].reshape(-1)
                mb_int_returns = b_intrinsic_returns[:, mb_env_inds].reshape(-1)
                mb_lstm_state = (
                    initial_lstm_state[0][:, mb_env_inds].contiguous(),
                    initial_lstm_state[1][:, mb_env_inds].contiguous(),
                )

                # --- PPO Agent Update ---
                optimizer.zero_grad()
                
                if use_amp:
                    with autocast(device_type="cuda"):
                        _, newlogprob, entropy, new_ext_value, new_int_value, _ = agent.get_action_and_value(
                            mb_obs,
                            lstm_state=mb_lstm_state,
                            episode_starts=mb_episode_starts,
                            action=mb_actions.long(),
                        )
                        newlogprob = newlogprob.reshape(-1)
                        entropy = entropy.reshape(-1)
                        new_ext_value = new_ext_value.reshape(-1)
                        new_int_value = new_int_value.reshape(-1)
                        
                        logratio = newlogprob - mb_logprobs
                        ratio = logratio.exp()

                        if config.PPO_NORM_ADVANTAGES and mb_advantages.numel() > 1:
                            mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std(unbiased=False) + 1e-8)
                        pg_loss1 = -mb_advantages * ratio
                        pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - config.PPO_CLIP_COEF, 1 + config.PPO_CLIP_COEF)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        extrinsic_v_loss = 0.5 * ((new_ext_value - mb_ext_returns) ** 2).mean()
                        intrinsic_v_loss = 0.5 * ((new_int_value - mb_int_returns) ** 2).mean()
                        v_loss = 0.5 * (extrinsic_v_loss + intrinsic_v_loss)
                        entropy_loss = entropy.mean()
                        loss = pg_loss - ent_coef_now * entropy_loss + v_loss * config.PPO_VF_COEF
                    
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(agent.parameters(), config.PPO_MAX_GRAD_NORM)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    _, newlogprob, entropy, new_ext_value, new_int_value, _ = agent.get_action_and_value(
                        mb_obs,
                        lstm_state=mb_lstm_state,
                        episode_starts=mb_episode_starts,
                        action=mb_actions.long(),
                    )
                    newlogprob = newlogprob.reshape(-1)
                    entropy = entropy.reshape(-1)
                    new_ext_value = new_ext_value.reshape(-1)
                    new_int_value = new_int_value.reshape(-1)
                    
                    logratio = newlogprob - mb_logprobs
                    ratio = logratio.exp()

                    if config.PPO_NORM_ADVANTAGES and mb_advantages.numel() > 1:
                        mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std(unbiased=False) + 1e-8)
                    pg_loss1 = -mb_advantages * ratio
                    pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - config.PPO_CLIP_COEF, 1 + config.PPO_CLIP_COEF)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    extrinsic_v_loss = 0.5 * ((new_ext_value - mb_ext_returns) ** 2).mean()
                    intrinsic_v_loss = 0.5 * ((new_int_value - mb_int_returns) ** 2).mean()
                    v_loss = 0.5 * (extrinsic_v_loss + intrinsic_v_loss)
                    entropy_loss = entropy.mean()
                    loss = pg_loss - ent_coef_now * entropy_loss + v_loss * config.PPO_VF_COEF
                    
                    loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), config.PPO_MAX_GRAD_NORM)
                    optimizer.step()

        # --- Logging ---
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/extrinsic_value_loss", extrinsic_v_loss.item(), global_step)
        writer.add_scalar("losses/intrinsic_value_loss", intrinsic_v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("policy/entropy_coef", ent_coef_now, global_step)
        if 'rnd_loss' in locals():
            writer.add_scalar("losses/rnd_loss", rnd_loss.item(), global_step)
        
        sps = int(global_step / (time.time() - start_time))
        writer.add_scalar("charts/SPS", sps, global_step)
        
        # Log reward components
        writer.add_scalar("rewards/extrinsic_mean", rewards.float().mean().item(), global_step)
        writer.add_scalar("rewards/intrinsic_mean", intrinsic_reward.mean().item(), global_step)
        writer.add_scalar("rewards/intrinsic_weighted_mean", weighted_intrinsic_rewards.mean().item(), global_step)
        writer.add_scalar("rewards/combined_mean", combined_rewards.mean().item(), global_step)
        writer.add_scalar("values/extrinsic_mean", extrinsic_values.mean().item(), global_step)
        writer.add_scalar("values/intrinsic_mean", intrinsic_values.mean().item(), global_step)
        writer.add_scalar("exploration/intrinsic_raw_mean", intrinsic_reward_raw.mean().item(), global_step)
        writer.add_scalar("exploration/intrinsic_raw_std", intrinsic_reward_raw.std().item(), global_step)
        writer.add_scalar("exploration/intrinsic_raw_max", intrinsic_reward_raw.max().item(), global_step)
        writer.add_scalar("exploration/intrinsic_scaled_max", intrinsic_reward.max().item(), global_step)
        writer.add_scalar("exploration/intrinsic_running_std", intrinsic_scale, global_step)
        writer.add_scalar("exploration/rnd_obs_running_std_mean", float(np.mean(rnd_obs_rms.std)), global_step)
        writer.add_scalar("exploration/episodic_reward_mean", episodic_rewards.mean().item(), global_step)
        writer.add_scalar("exploration/lifelong_multiplier_mean", lifelong_multiplier.mean().item(), global_step)
        if episodic_memory is not None:
            writer.add_scalar("exploration/episodic_memory_size_mean", episodic_memory.average_size(), global_step)
        writer.add_scalar("exploration/novel_state_fraction",
                          (intrinsic_reward_raw > (intrinsic_reward_rms.mean + intrinsic_reward_rms.std)).float().mean().item(),
                          global_step)
        writer.add_scalar("exploration/unique_actions", b_actions.reshape(-1).unique().numel(), global_step)
        writer.add_scalar("exploration/nonzero_extrinsic_fraction", (rewards != 0).float().mean().item(), global_step)
        
        # Log memory usage
        if config.DEVICE_TYPE == "cuda":
            memory_used = torch.cuda.memory_allocated() / 1024**3  # GB
            memory_cached = torch.cuda.memory_reserved() / 1024**3  # GB
            writer.add_scalar("system/gpu_memory_used_gb", memory_used, global_step)
            writer.add_scalar("system/gpu_memory_cached_gb", memory_cached, global_step)
            memory_info = f"GPU Mem: {memory_used:.1f}GB"
        elif config.DEVICE_TYPE == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "current_allocated_memory"):
            memory_used = torch.mps.current_allocated_memory() / 1024**3
            writer.add_scalar("system/mps_memory_used_gb", memory_used, global_step)
            memory_info = f"MPS Mem: {memory_used:.1f}GB"
        else:
            import psutil
            memory_used = psutil.virtual_memory().used / 1024**3  # GB
            writer.add_scalar("system/cpu_memory_used_gb", memory_used, global_step)
            memory_info = f"RAM: {memory_used:.1f}GB"
        
        # Print progress every 10 updates
        if update % 10 == 0:
            print(f"Update {update}/{num_updates} | SPS: {sps} | {memory_info}")

    # --- Save Model ---
    torch.save(unwrap_compiled_module(agent).state_dict(), config.MODEL_PATH)
    print(f"Model saved to {config.MODEL_PATH}")
    envs.close()
    writer.close()
