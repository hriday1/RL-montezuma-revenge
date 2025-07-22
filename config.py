import torch

# --- General Settings ---
ENV_NAME = "ALE/MontezumaRevenge-v5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# --- Critical Change for Testing ---
# We are reducing this from 10 million to just 50,000 for a quick test run.
# This will let us see if everything works without waiting for days.
# Once you confirm it runs without errors, you can increase this back up.
TOTAL_TIMESTEPS = 50_000

# --- PPO Hyperparameters (Tuned for 4GB VRAM) ---
# Your CPU has to run these environments in parallel. 4 is a safe number for an i5.
# A higher number would use more RAM and CPU. Default might have been 8 or 16.
NUM_ENVS = 4

# This is the number of steps each of the 4 environments runs before we update the model.
# A smaller number means smaller chunks of data collected at a time.
# Default might have been 128 or 256.
PPO_N_STEPS = 128

# This is the most important change for VRAM.
# We are telling PPO to use very small mini-batches when it updates the model.
# A larger batch size is the #1 cause of "CUDA out of memory" errors.
# Default might have been 256 or 512.
PPO_BATCH_SIZE = 64

# --- Other PPO settings (usually safe to leave as is) ---
PPO_NUM_EPOCHS = 4
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_COEF = 0.1
PPO_ENT_COEF = 0.01
PPO_VF_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5
PPO_LR = 1e-4

# --- RND Hyperparameters ---
# These are generally fine and don't consume much memory.
RND_LR = 1e-4
RND_OUTPUT_SIZE = 512
FRAME_STACK = 4
RND_UPDATE_PROPORTION = 0.25 # Use 25% of the collected data to train RND

# --- Logging and Saving ---
LOG_DIR = "logs"
VIDEO_DIR = "videos"
MODEL_PATH = "montezuma_agent.pth"