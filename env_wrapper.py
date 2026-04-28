import gymnasium as gym
import numpy as np
import cv2
import ale_py
from collections import deque

if hasattr(gym, "register_envs"):
    gym.register_envs(ale_py)

# --- Wrapper 1: NoopResetEnv ---
# Runs a random number of no-op actions at the start of each episode
class NoopResetEnv(gym.Wrapper):
    def __init__(self, env, noop_max=30):
        super(NoopResetEnv, self).__init__(env)
        self.noop_max = noop_max
        self.noop_action = 0
        assert env.unwrapped.get_action_meanings()[0] == 'NOOP'

    def reset(self, **kwargs):
        # The core fix: Call the underlying env's reset first to get the initial state
        obs, info = self.env.reset(**kwargs)
        
        # Perform no-op actions
        noops = self.unwrapped.np_random.integers(1, self.noop_max + 1)
        for _ in range(noops):
            # We use .step() but only care about the final observation
            obs, _, terminated, truncated, _ = self.env.step(self.noop_action)
            if terminated or truncated:
                # If the game ends during no-ops, reset again
                obs, info = self.env.reset(**kwargs)
        
        # MUST return only two values
        return obs, info

# --- Wrapper 2: MaxAndSkipEnv ---
# Skips frames and returns the max of the last two frames
class MaxAndSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        super(MaxAndSkipEnv, self).__init__(env)
        # obs_buffer stores the last 2 frames for the max operation
        self.obs_buffer = deque(maxlen=2)
        self.skip = skip

    def step(self, action):
        total_reward = 0.0
        terminated = truncated = False
        
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            self.obs_buffer.append(obs)
            total_reward += reward
            if terminated or truncated:
                break
        
        # The final observation is the max of the last two frames
        max_frame = np.max(np.stack(self.obs_buffer), axis=0)
        
        # The Gymnasium step function MUST return 5 values
        return max_frame, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        # The fix: Correctly reset and initialize the buffer
        self.obs_buffer.clear()
        obs, info = self.env.reset(**kwargs)
        self.obs_buffer.append(obs)
        # MUST return only two values
        return obs, info

# --- Wrapper 3: WarpFrame ---
# Resizes and grayscales the observation frame
class WarpFrame(gym.ObservationWrapper):
    def __init__(self, env):
        super(WarpFrame, self).__init__(env)
        self.width = 84
        self.height = 84
        self.observation_space = gym.spaces.Box(low=0, high=255,
                                                shape=(self.height, self.width, 1),
                                                dtype=np.uint8)

    def observation(self, frame):
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return frame[:, :, None]

# --- Wrapper 4: FrameStack ---
# Stacks consecutive frames to give the agent a sense of motion
class FrameStack(gym.Wrapper):
    def __init__(self, env, k):
        super(FrameStack, self).__init__(env)
        self.k = k
        # The fix: Use standard python deque, not a non-existent gym one
        self.frames = deque(maxlen=k)
        
        # Update observation space for stacked frames
        shp = env.observation_space.shape
        self.observation_space = gym.spaces.Box(low=0, high=255,
                                                shape=(*shp[:-1], shp[-1] * k),
                                                dtype=env.observation_space.dtype)

    def _get_ob(self):
        assert len(self.frames) == self.k
        return np.concatenate(list(self.frames), axis=2)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return self._get_ob(), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return self._get_ob(), reward, terminated, truncated, info

# --- Main Function to build the environment ---
# --- Main Function to build the environment ---
def make_env(env_id, frame_stack_k, seed, video_dir=None):
    def thunk():
        # If video_dir is provided, add the RecordVideo wrapper
        if video_dir:
            env = gym.make(env_id, render_mode="rgb_array", frameskip=1)
            # Record every 50 episodes, and name files with the seed
            env = gym.wrappers.RecordVideo(env, video_dir, episode_trigger=lambda x: x % 50 == 0, name_prefix=f"seed-{seed}")
        else:
            env = gym.make(env_id, frameskip=1)
        
        env = gym.wrappers.RecordEpisodeStatistics(env)
        # Apply the chain of wrappers
        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        
        # IMPORTANT: The WarpFrame wrapper MUST come before FrameStack
        env = WarpFrame(env)
        env = FrameStack(env, k=frame_stack_k)
        
        # Seeding is important for reproducibility
        # Note: reset is called inside FrameStack now, so we don't need to call it twice.
        env.action_space.seed(seed)
        env.observation_space.seed(seed)
        
        return env
    return thunk
