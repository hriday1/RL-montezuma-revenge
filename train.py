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
import torch.nn as nn # <-- ADDED THIS IMPORT
import torch.optim as optim
import gymnasium as gym
from torch.utils.tensorboard import SummaryWriter
import imageio
import ale_py


# --- Import project files ---
import config
from env_wrapper import make_env
from rnd import RND
from ppo_agent import PPOAgent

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
    # CORRECTED: Agent now takes the number of actions as input
    # This is the correct line
    agent = PPOAgent(envs).to(config.DEVICE)
    rnd = RND(envs.single_observation_space.shape, config.RND_OUTPUT_SIZE).to(config.DEVICE)
    
    # CORRECTED: Optimizers now use the correct learning rate names from config.py
    optimizer = optim.Adam(agent.parameters(), lr=config.PPO_LR, eps=1e-5)
    rnd_optimizer = optim.Adam(rnd.predictor.parameters(), lr=config.RND_LR, eps=1e-5)

    # --- Storage for PPO ---
    # CORRECTED: Using PPO_N_STEPS from config
    obs = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS) + envs.single_observation_space.shape).to(config.DEVICE)
    actions = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS) + envs.single_action_space.shape).to(config.DEVICE)
    logprobs = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS)).to(config.DEVICE)
    rewards = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS)).to(config.DEVICE)
    dones = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS)).to(config.DEVICE)
    values = torch.zeros((config.PPO_N_STEPS, config.NUM_ENVS)).to(config.DEVICE)

    # --- Training Loop ---
    global_step = 0
    start_time = time.time()
    next_obs, _ = envs.reset(seed=config.SEED)
    next_obs = torch.Tensor(next_obs).to(config.DEVICE)
    next_done = torch.zeros(config.NUM_ENVS).to(config.DEVICE)
    # CORRECTED: Using PPO_N_STEPS
    num_updates = int(config.TOTAL_TIMESTEPS // (config.PPO_N_STEPS * config.NUM_ENVS))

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
                # CORRECTED: Using the correct PPOAgent methods
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()
            actions[step] = action
            logprobs[step] = logprob

            next_obs, reward, terminated, truncated, infos = envs.step(action.cpu().numpy())
            done = np.logical_or(terminated, truncated)
            rewards[step] = torch.tensor(reward).to(config.DEVICE).view(-1)
            next_obs, next_done = torch.Tensor(next_obs).to(config.DEVICE), torch.Tensor(done).to(config.DEVICE)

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
            # RND Reward
            intrinsic_reward = rnd(obs.reshape((-1,) + envs.single_observation_space.shape))
            intrinsic_reward = intrinsic_reward.reshape(rewards.shape)
            
            # Combine rewards (you can tune the coefficients)
            combined_rewards = rewards + intrinsic_reward

            # Advantage Calculation (GAE)
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(combined_rewards).to(config.DEVICE)
            lastgaelam = 0
            for t in reversed(range(config.PPO_N_STEPS)):
                if t == config.PPO_N_STEPS - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                # CORRECTED: using combined_rewards for delta calculation
                delta = combined_rewards[t] + config.PPO_GAMMA * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + config.PPO_GAMMA * config.PPO_GAE_LAMBDA * nextnonterminal * lastgaelam
            returns = advantages + values

        # --- Flatten the batch ---
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        # --- Update Networks ---
        # CORRECTED: Using PPO_NUM_EPOCHS from config
        b_inds = np.arange(config.PPO_N_STEPS * config.NUM_ENVS)
        for epoch in range(config.PPO_NUM_EPOCHS):
            np.random.shuffle(b_inds)
            # CORRECTED: Using PPO_BATCH_SIZE from config
            for start in range(0, config.PPO_N_STEPS * config.NUM_ENVS, config.PPO_BATCH_SIZE):
                end = start + config.PPO_BATCH_SIZE
                mb_inds = b_inds[start:end]

                # --- RND Predictor Update ---
                rnd_loss = rnd.update(b_obs[mb_inds])
                rnd_optimizer.zero_grad()
                rnd_loss.backward()
                rnd_optimizer.step()

                # --- PPO Agent Update ---
                # CORRECTED: Using the right PPOAgent methods
                _, newlogprob, entropy, _ = agent.get_action_and_value(b_obs[mb_inds], b_actions.long()[mb_inds])
                newvalue = agent.get_value(b_obs[mb_inds]).view(-1)
                
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                mb_advantages = b_advantages[mb_inds]
                # CORRECTED: Using PPO_CLIP_COEF from config
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - config.PPO_CLIP_COEF, 1 + config.PPO_CLIP_COEF)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                # CORRECTED: Using PPO_ENT_COEF and PPO_VF_COEF from config
                entropy_loss = entropy.mean()
                loss = pg_loss - config.PPO_ENT_COEF * entropy_loss + v_loss * config.PPO_VF_COEF

                optimizer.zero_grad()
                loss.backward()
                # CORRECTED: Using PPO_MAX_GRAD_NORM from config
                nn.utils.clip_grad_norm_(agent.parameters(), config.PPO_MAX_GRAD_NORM)
                optimizer.step()

        # --- Logging ---
        writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
        writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
        writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
        writer.add_scalar("losses/rnd_loss", rnd_loss.item(), global_step)
        writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

    # --- Save Model ---
    torch.save(agent.state_dict(), config.MODEL_PATH)
    print(f"Model saved to {config.MODEL_PATH}")
    envs.close()
    writer.close()