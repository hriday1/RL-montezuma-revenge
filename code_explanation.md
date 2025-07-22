# Codebase Explanation

This document provides an overview of the files in this project and their roles in implementing the RL agent for Montezuma's Revenge.

## `config.py`

This file contains all the hyperparameters and configuration settings for the project. This includes:

- **General settings**: Environment name, device (CPU/GPU), and total training timesteps.
- **PPO Hyperparameters**: Learning rate, number of environments, steps per rollout, discount factor (gamma), GAE lambda, and other PPO-specific values.
- **RND Hyperparameters**: Output size of the RND network and the number of frames to stack.
- **Logging and Saving**: Directories for logs and videos, and the path to save the trained model.

## `env_wrapper.py`

This file provides a set of wrappers to preprocess the Atari environment. These wrappers are crucial for making the raw environment suitable for a deep RL agent. The key wrappers are:

- `NoopResetEnv`: Takes a random number of no-op actions at the start of each episode to introduce stochasticity.
- `MaxAndSkipEnv`: Skips a specified number of frames and returns the maximum of the last two frames to reduce computational load.
- `WarpFrame`: Resizes the game frames to 84x84 and converts them to grayscale.
- `FrameStack`: Stacks consecutive frames to give the agent a sense of motion.
- `make_env`: A function that combines all these wrappers to create the final environment.

## `ppo_agent.py`

This file defines the neural network architecture for the PPO agent. It consists of:

- A shared convolutional neural network (CNN) base that processes the stacked frames.
- An **actor** head that outputs the policy (a probability distribution over actions).
- A **critic** head that outputs the value of the current state.

This architecture allows the agent to learn both a policy and a value function efficiently.

## `rnd.py`

This file implements the Random Network Distillation (RND) module, which is used to generate intrinsic rewards. The key components are:

- A **target network**: A randomly initialized CNN with frozen weights.
- A **predictor network**: A CNN that is trained to predict the output of the target network.

The prediction error between these two networks serves as the intrinsic reward. This reward is high for novel states and low for familiar states, encouraging the agent to explore.

## `train.py`

This is the main script that orchestrates the entire training process. It does the following:

1.  **Initialization**: Sets up logging, seeding, and the vectorized environment.
2.  **Agent and RND Setup**: Initializes the PPO agent, the RND module, and their respective optimizers.
3.  **Training Loop**:
    - Collects experience from the environment using the current policy.
    - Computes intrinsic rewards using the RND module and combines them with the extrinsic (game) rewards.
    - Computes advantages using Generalized Advantage Estimation (GAE).
    - Updates the PPO agent's policy and value function.
    - Updates the RND predictor network.
    - Logs training progress to TensorBoard.
    - Periodically saves videos of the agent's performance.
4.  **Model Saving**: Saves the trained agent's model at the end of training.

## `visualize.py`: Visualizing Training Progress

The `visualize.py` script is a tool for visualizing the agent's training progress by plotting the data logged during training. It is **not** for watching the agent play. Here’s a detailed breakdown of how it works:

1.  **Finds the Latest Training Run**: The script automatically searches the `logs` directory to find the most recent training run based on the folder's modification time. This means you don't have to manually specify which log file to use.

2.  **Loads TensorBoard Data**: It uses the `event_accumulator` from TensorBoard to load the scalar data from the event files (`.tfevents`). These files are where all the training metrics are stored.

3.  **Extracts Episodic Return**: The script specifically looks for the `charts/episodic_return` data, which represents the total score the agent achieved in each episode.

4.  **Plots the Graph**: Using `matplotlib`, it creates a line plot of the episodic return against the training steps. This plot is then displayed on the screen, allowing you to see how the agent's performance improved over the course of the training.

## Understanding the Training Graphs

The `train.py` script logs several important metrics to TensorBoard, which gives you a comprehensive view of the training process. You can view all of these graphs by running `tensorboard --logdir=logs` in your terminal. Here is a detailed explanation of each graph:

### 1. `charts/episodic_return` (The Most Important Graph)

*   **What it shows**: This graph shows the total reward (or score) the agent received in each full episode of the game. It is the most direct measure of how well the agent is learning to play.
*   **How to interpret it**:
    *   **Upward Trend**: An increasing trend means the agent is getting better at the game and achieving higher scores.
    *   **Plateau**: If the graph flattens out, it might mean the agent has reached its peak performance with the current hyperparameters.
    *   **High Variance**: It's normal to see a lot of fluctuation, especially early on. This is because the agent is still exploring and trying different strategies.
*   **What you want to see**: A steady, upward trend that shows the agent is consistently improving.

### 2. `losses/value_loss` (The Critic's Report Card)

*   **What it shows**: This is the loss for the "critic" part of the PPO agent. The critic's job is to estimate the value of being in a particular state (i.e., how good is the current situation?).
*   **How to interpret it**:
    *   **Downward Trend**: This loss should generally decrease over time, which means the critic is getting better at predicting the future rewards.
    *   **Spikes**: Occasional spikes are normal, but if the loss is consistently high or jumping around wildly, it could be a sign of training instability.
*   **What you want to see**: A decreasing trend that stabilizes at a low value.

### 3. `losses/policy_loss` (The Actor's Adjustment)

*   **What it shows**: This is the loss for the "actor" part of the agent, which is responsible for choosing actions. This loss indicates how much the policy is being updated.
*   **How to interpret it**:
    *   **Stable Values**: Unlike other losses, you don't necessarily want this to go to zero. If it's too high, it means the policy is changing too drastically, which can lead to instability. If it's too low, the agent might not be learning enough.
*   **What you want to see**: A relatively stable value that isn't fluctuating wildly.

### 4. `losses/entropy` (The Exploration Gauge)

*   **What it shows**: Entropy is a measure of how random the agent's actions are.
*   **How to interpret it**:
    *   **High Entropy**: At the beginning of training, you want to see high entropy. This means the agent is trying out many different actions and exploring the game.
    *   **Decreasing Entropy**: As the agent learns a good strategy, the entropy should naturally decrease, meaning the agent is becoming more confident in its actions.
*   **What you want to see**: A high value at the start that gradually decreases over time.

### 5. `losses/rnd_loss` (The Novelty Bonus)

*   **What it shows**: This is the loss for the Random Network Distillation (RND) module. This loss is high when the agent encounters a new, unfamiliar state and low for states it has seen many times.
*   **How to interpret it**:
    *   **High Loss**: A high RND loss means the agent is exploring new parts of the game, which is good.
    *   **Decreasing Loss**: As the agent explores more of the game, this loss will naturally go down as fewer states are "novel."
*   **What you want to see**: A generally decreasing trend, with spikes whenever the agent discovers a new area.

### 6. `charts/SPS` (The Speedometer)

*   **What it shows**: This graph shows the training speed in **S**teps **P**er **S**econd.
*   **How to interpret it**: This is a measure of how efficiently your computer is running the training code. A higher number is better. This is useful for estimating how long the training will take.

## How to Know When Training is Complete

1.  **Console Output**: The `train.py` script will print "Model saved to montezuma_agent.pth" to the console when the training has finished.
2.  **Process Termination**: The Python process running the `train.py` script will exit upon completion.
3.  **TensorBoard Logs**: The graphs in TensorBoard will stop updating once the training is complete.

## `requirements.txt`

This file lists the Python dependencies required to run the project. You can install them using `pip install -r requirements.txt`.