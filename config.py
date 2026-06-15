import os
import platform

import torch


def _env_int(name, default):
    return int(os.getenv(name, default))


def _env_bool(name, default):
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _select_device():
    if torch.cuda.is_available():
        return torch.device("cuda"), "CUDA"

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        return torch.device("mps"), "MPS"

    return torch.device("cpu"), "CPU"

# --- General Settings ---
ENV_NAME = "ALE/MontezumaRevenge-v5"
DEVICE, DEVICE_NAME = _select_device()
DEVICE_TYPE = DEVICE.type
IS_APPLE_SILICON = platform.system() == "Darwin" and platform.machine() == "arm64"
CPU_TORCH_THREADS = _env_int("CPU_TORCH_THREADS", 4 if IS_APPLE_SILICON else (os.cpu_count() or 4))
CPU_INTEROP_THREADS = _env_int("CPU_INTEROP_THREADS", min(4, CPU_TORCH_THREADS))
SEED = 42

# --- Performance Optimizations ---
USE_TORCH_COMPILE = _env_bool("USE_TORCH_COMPILE", DEVICE_TYPE == "cuda")
TORCH_COMPILE_MODE = "default"  # Options: "default", "reduce-overhead", "max-autotune"

# --- Training Duration ---
# Start with a smaller number for testing, then scale up
# For serious training, use 10_000_000 or more
TOTAL_TIMESTEPS = _env_int("TOTAL_TIMESTEPS", 10_000_000)

# --- PPO Hyperparameters (Tuned for 4GB VRAM) ---
# Your CPU has to run these environments in parallel. 4 is a safe number for an i5.
# A higher number improves exploration throughput, but it also costs more RAM/CPU.
NUM_ENVS = _env_int("NUM_ENVS", 8 if IS_APPLE_SILICON else 4)

# This is the number of steps each of the 4 environments runs before we update the model.
# A smaller number means smaller chunks of data collected at a time.
# Default might have been 128 or 256.
PPO_N_STEPS = _env_int("PPO_N_STEPS", 128)

# This is the most important change for VRAM.
# We are telling PPO to use very small mini-batches when it updates the model.
# A larger batch size is the #1 cause of "CUDA out of memory" errors.
# Default might have been 256 or 512.
PPO_BATCH_SIZE = _env_int("PPO_BATCH_SIZE", 64)

# --- Other PPO settings (usually safe to leave as is) ---
PPO_NUM_EPOCHS = 4
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_COEF = 0.1
PPO_ENT_COEF = 0.01
PPO_ENT_COEF_FINAL = 0.001
PPO_VF_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5
PPO_LR = 1e-4
PPO_NORM_ADVANTAGES = _env_bool("PPO_NORM_ADVANTAGES", True)
PPO_GAMMA_EXT = 0.999
PPO_GAMMA_INT = 0.99
RECURRENT_HIDDEN_SIZE = _env_int("RECURRENT_HIDDEN_SIZE", 256)
RECURRENT_MINIBATCH_ENVS = _env_int("RECURRENT_MINIBATCH_ENVS", max(1, NUM_ENVS // 2))

# --- RND Hyperparameters ---
# These are generally fine and don't consume much memory.
RND_LR = 1e-4
RND_OUTPUT_SIZE = 512
FRAME_STACK = 4
RND_UPDATE_PROPORTION = 0.25  # Use 25% of the collected data to train RND
RND_INTRINSIC_COEF = 0.1  # Coefficient for intrinsic reward scaling
RND_OBS_NORM_CLIP = 5.0

# --- NGU-style Episodic Curiosity ---
# Disabled by default: validate PPO+RND first, then enable with
# USE_EPISODIC_CURIOSITY=true for harder exploration runs.
USE_EPISODIC_CURIOSITY = _env_bool("USE_EPISODIC_CURIOSITY", False)
EPISODIC_MEMORY_SIZE = _env_int("EPISODIC_MEMORY_SIZE", 10_000)
EPISODIC_K = _env_int("EPISODIC_K", 10)
EPISODIC_KERNEL_EPSILON = float(os.getenv("EPISODIC_KERNEL_EPSILON", 1e-4))
EPISODIC_CLUSTER_DISTANCE = float(os.getenv("EPISODIC_CLUSTER_DISTANCE", 0.008))
EPISODIC_MAX_SIMILARITY = float(os.getenv("EPISODIC_MAX_SIMILARITY", 8.0))
EPISODIC_REWARD_CAP = float(os.getenv("EPISODIC_REWARD_CAP", 5.0))
EPISODIC_RND_CAP = float(os.getenv("EPISODIC_RND_CAP", 5.0))

# --- Logging and Saving ---
LOG_DIR = "logs"
VIDEO_DIR = "videos"
MODEL_PATH = "montezuma_agent.pth"
