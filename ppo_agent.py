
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
    """
    Actor-critic network with **two value heads**, following the RND paper.

    Burda et al. 2018, "Exploration by Random Network Distillation" §3:
        "We use two value heads, V_E and V_I, for extrinsic and intrinsic
         returns, then combine them as V = V_E + V_I."
    Splitting the critic is load-bearing: the extrinsic stream uses γ=0.999
    and is episodic, while the intrinsic stream uses γ=0.99 and is
    non-episodic (a single shared critic cannot represent both).
    """

    def __init__(self, envs):
        super(PPOAgent, self).__init__()
        obs_shape = envs.single_observation_space.shape
        num_actions = envs.single_action_space.n

        # The shared convolutional base for both actor and critic.
        # Conv arch / orthogonal init follows Burda et al. 2018 Appendix A.1.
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

        # Two value heads — one per reward stream (Burda et al. 2018 §3).
        # Orthogonal init with std=1.0 per the reference implementation
        # (openai/random-network-distillation: stochastic_policy.py).
        self.critic_ext = layer_init(nn.Linear(512, 1), std=1.0)
        self.critic_int = layer_init(nn.Linear(512, 1), std=1.0)

    def _features(self, x):
        """Run the shared conv trunk on a (N, H, W, C) uint8/float tensor."""
        # Policy obs arrive as (N, H, W, C). Permute to NCHW and normalise the
        # raw uint8 pixels to [0, 1]. RND has its own normaliser — these are
        # *policy* observations, not RND observations.
        return self.network(x.permute(0, 3, 1, 2).float() / 255.0)

    def get_value(self, x):
        """Return (value_ext, value_int) for a batch of states."""
        hidden = self._features(x)
        return self.critic_ext(hidden), self.critic_int(hidden)

    def get_action_and_value(self, x, action=None):
        """
        Sample an action (or evaluate a given one) and return both value heads.

        Returns:
            action, log_prob, entropy, value_ext, value_int
        """
        hidden = self._features(x)
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return (
            action,
            probs.log_prob(action),
            probs.entropy(),
            self.critic_ext(hidden),
            self.critic_int(hidden),
        )
