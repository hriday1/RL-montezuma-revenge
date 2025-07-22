
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical

# --- Helper Function ---
def layer_init(layer, std=0.01):
    """Initialize weights of a layer."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0)
    return layer

# --- PPO Agent Network ---

class PPOAgent(nn.Module):
    def __init__(self, envs):
        super(PPOAgent, self).__init__()
        obs_shape = envs.single_observation_space.shape
        num_actions = envs.single_action_space.n

        # The shared convolutional base for both actor and critic
        self.network = nn.Sequential(
            layer_init(nn.Conv2d(obs_shape[2], 32, 8, stride=4)),
            nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )

        # The actor head (policy)
        self.actor = layer_init(nn.Linear(512, num_actions), std=0.01)

        # The critic head (value function)
        self.critic = layer_init(nn.Linear(512, 1), std=1)

    def get_value(self, x):
        """Get the value of a state (used by the critic)."""
        return self.critic(self.network(x.permute(0, 3, 1, 2) / 255.0))

    def get_action_and_value(self, x, action=None):
        """
        Get an action from the policy and the value of the state.
        Returns the action, its log probability, entropy, and the state value.
        """
        hidden = self.network(x.permute(0, 3, 1, 2) / 255.0)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(hidden)
