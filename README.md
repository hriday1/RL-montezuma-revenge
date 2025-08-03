# Solving Montezuma's Revenge with PPO and RND

This project is an implementation of a Deep Reinforcement Learning agent designed to tackle "hard exploration" games, using Montezuma's Revenge as a benchmark. The agent uses Proximal Policy Optimization (PPO) as its core learning algorithm and is augmented with a Random Network Distillation (RND) module to encourage exploration through intrinsic curiosity.

## Core Concepts

- **Montezuma's Revenge:** A classic Atari game famous in the RL community for its sparse reward structure. An agent receives no reward for simply moving around and must perform a complex sequence of actions (like getting a key and opening a door) to get its first point, making random exploration ineffective.

- **Proximal Policy Optimization (PPO):** A state-of-the-art, model-free reinforcement learning algorithm that provides stable and reliable policy updates.

- **Random Network Distillation (RND):** An intrinsic curiosity module. It generates an internal "curiosity" reward by measuring how unpredictable a new state is. This encourages the agent to explore unfamiliar parts of the environment, even in the absence of external rewards from the game.

## How to Run

### 1. Setup the Environment

First, ensure you have Python installed. Then, create and activate a virtual environment, and install the required packages.

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows
.\venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Configure the Training Run

All hyperparameters for the training process are located in `config.py`. You can modify this file to tweak the agent's behavior, learning rates, and the total number of training steps.

### 3. Start Training

To begin training the agent, run the `train.py` script:

```bash
python train.py
```

Training progress, including episodic returns and losses, will be logged to the `logs/` directory. You can view these logs using TensorBoard:

```bash
tensorboard --logdir logs
```

The trained model will be saved to `montezuma_agent.pth` upon completion.
