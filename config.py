import torch

# --- General Settings ---
ENV_NAME = "ALE/MontezumaRevenge-v5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 42

# --- Performance Optimizations ---
USE_TORCH_COMPILE = True  # Enable torch.compile for both CPU and CUDA
TORCH_COMPILE_MODE = "default"  # Options: "default", "reduce-overhead", "max-autotune"

# --- Training Duration ---
# Start with a smaller number for testing, then scale up
# For serious training, use 10_000_000 or more
TOTAL_TIMESTEPS = 1_000_000  # Increased for better learning

# --- PPO Hyperparameters (Tuned for 4GB VRAM) ---
# Your CPU has to run these environments in parallel. 4 is a safe number for an i5.
# A higher number would use more RAM and CPU. Default might have been 8 or 16.
# NOTE: the RND paper uses 128 parallel envs. More envs → better exploration, at the
# cost of CPU/RAM. Raise this if your machine can afford it.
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

# --- PPO settings (tuned to the RND paper's Montezuma defaults) ---
# Source: Burda et al. 2018, Appendix A.2; openai/random-network-distillation.
PPO_NUM_EPOCHS = 4           # RND paper uses 4
PPO_GAE_LAMBDA = 0.95        # RND paper uses 0.95
PPO_CLIP_COEF = 0.1          # RND paper uses 0.1 (not the usual 0.2)
# Entropy was 0.01 — collapsing policy diversity too fast on a hard-exploration
# game. Burda et al. 2018 Appendix A.2 uses 0.001 for Montezuma.
PPO_ENT_COEF = 0.001         # [tested 0.001; recommended range 0.001–0.01]
PPO_VF_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5
PPO_LR = 1e-4                # RND paper default

# --- Dual-discount setup for the two reward streams ---
# Burda et al. 2018 §3: extrinsic γ=0.999, intrinsic γ=0.99. A higher γ_ext is
# crucial for credit assignment across the long trajectories needed to reach
# the first door in Montezuma (~100+ steps); γ_int=0.99 shortens the curiosity
# horizon so fresh novelty dominates the signal.
PPO_GAMMA_EXT = 0.999        # RND paper
PPO_GAMMA_INT = 0.99         # RND paper

# Advantage mixing coefficients. Burda et al. 2018 §3: ext_coef=2.0, int_coef=1.0.
# The broken mean-zero normalisation + int_coef=0.1 in the previous code meant
# the intrinsic signal was ~50× weaker than the paper and half the samples were
# *negative* curiosity.
INT_COEF = 1.0               # RND paper
EXT_COEF = 2.0               # RND paper

# --- RND Hyperparameters ---
# These are generally fine and don't consume much memory.
RND_LR = 1e-4
RND_OUTPUT_SIZE = 512
FRAME_STACK = 4
RND_UPDATE_PROPORTION = 0.25  # Use 25% of the collected data to train RND
# Number of initial (random-agent) steps used to seed the RND observation
# normaliser. Burda et al. 2018 §2.4: "before training ... step a random agent
# in the environment for a small number of steps to initialise observation
# normalisation statistics". Reference impl uses 50 × num_steps.
OBS_NORM_INIT_STEPS = 50      # paper uses 50 — keep small on tight CPU budgets

# --- NGU-style episodic curiosity (Tier 2, optional) ---
# Badia et al. 2020 ("Never Give Up", ICLR 2020) §2. An in-episode k-NN novelty
# module that complements the lifelong RND signal. When enabled the combined
# intrinsic reward is r_i = r_episodic * min(max(1 + r_lifelong, 1), L).
USE_EPISODIC_CURIOSITY = True
EPISODIC_MEMORY_SIZE = 30000   # per-env ring buffer; NGU paper uses 30k
EPISODIC_K = 10                # k-NN neighbourhood size (NGU §2.2)
EPISODIC_KERNEL_EPSILON = 1e-3 # inverse-kernel offset c (NGU §2.2)
EPISODIC_CLUSTER_DISTANCE = 8e-3  # ξ — min squared distance to treat as cluster
EPISODIC_MAX_SIMILARITY = 8.0  # s_max — cap pseudo-count reward
EPISODIC_RND_CAP = 5.0         # L in r_i = r_ep * clip(1 + r_life, 1, L)

# --- Logging and Saving ---
LOG_DIR = "logs"
VIDEO_DIR = "videos"
MODEL_PATH = "montezuma_agent.pth"
