#!/usr/bin/env python3
"""
Simple script to test if the trained model can be loaded and used for inference.
"""

import torch
import gymnasium as gym
import numpy as np
from env_wrapper import make_env
from ppo_agent import PPOAgent
import config

def test_trained_model():
    """Test the trained model by running a few episodes."""
    
    # Check if model exists
    if not torch.cuda.is_available():
        print("CUDA not available, using CPU")
    
    try:
        # Create environment
        env = make_env(config.ENV_NAME, config.FRAME_STACK, seed=42)()
        
        # Create agent
        envs = gym.vector.SyncVectorEnv([lambda: env])
        agent = PPOAgent(envs).to(config.DEVICE)
        
        # Apply torch.compile if available
        if config.USE_TORCH_COMPILE:
            print("🔥 Compiling model for faster inference...")
            agent = torch.compile(agent, mode="default")
        
        # Load trained model
        try:
            agent.load_state_dict(torch.load(config.MODEL_PATH, map_location=config.DEVICE))
            print(f"✅ Successfully loaded model from {config.MODEL_PATH}")
        except FileNotFoundError:
            print(f"❌ Model file not found: {config.MODEL_PATH}")
            print("Please train the model first by running: python train.py")
            return
        
        # Test the agent
        agent.eval()
        obs, _ = env.reset()
        total_reward = 0
        steps = 0
        
        print("🎮 Testing agent for 1000 steps...")
        
        with torch.no_grad():
            for _ in range(1000):
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0).to(config.DEVICE)
                # Dual-value-head API returns 5 values — see ppo_agent.PPOAgent.
                action, _, _, _, _ = agent.get_action_and_value(obs_tensor)
                
                obs, reward, terminated, truncated, _ = env.step(action.cpu().numpy()[0])
                total_reward += reward
                steps += 1
                
                if terminated or truncated:
                    print(f"Episode finished after {steps} steps with reward: {total_reward}")
                    obs, _ = env.reset()
                    total_reward = 0
                    steps = 0
        
        print("✅ Model test completed successfully!")
        
    except Exception as e:
        print(f"❌ Error during model testing: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_trained_model()