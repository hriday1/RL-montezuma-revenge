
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
    def __init__(self, envs, recurrent_hidden_size=256):
        super(PPOAgent, self).__init__()
        obs_shape = envs.single_observation_space.shape
        num_actions = envs.single_action_space.n
        self.recurrent_hidden_size = recurrent_hidden_size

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

        self.rnn = nn.LSTM(512, recurrent_hidden_size)
        for name, param in self.rnn.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, 1.0)
            else:
                nn.init.constant_(param, 0)

        # The actor head (policy)
        self.actor = layer_init(nn.Linear(recurrent_hidden_size, num_actions), std=0.01)

        # Separate critics let PPO track sparse task reward and curiosity reward independently.
        self.extrinsic_critic = layer_init(nn.Linear(recurrent_hidden_size, 1), std=1)
        self.intrinsic_critic = layer_init(nn.Linear(recurrent_hidden_size, 1), std=1)

    def _prepare_obs(self, x):
        return x.permute(0, 3, 1, 2).contiguous().float() / 255.0

    def _encode_obs(self, x):
        if x.dim() == 5:
            time_steps, batch_size = x.shape[:2]
            flat_x = x.reshape(time_steps * batch_size, *x.shape[2:])
            flat_hidden = self.network(self._prepare_obs(flat_x))
            return flat_hidden.view(time_steps, batch_size, -1)
        return self.network(self._prepare_obs(x))

    def get_initial_state(self, batch_size, device=None):
        if device is None:
            device = next(self.parameters()).device
        h = torch.zeros(1, batch_size, self.recurrent_hidden_size, device=device)
        c = torch.zeros(1, batch_size, self.recurrent_hidden_size, device=device)
        return (h, c)

    def _apply_recurrent(self, features, lstm_state=None, episode_starts=None):
        is_sequence = features.dim() == 3
        if not is_sequence:
            features = features.unsqueeze(0)

        batch_size = features.shape[1]
        if lstm_state is None:
            lstm_state = self.get_initial_state(batch_size, device=features.device)

        if episode_starts is None:
            episode_starts = torch.zeros(features.shape[0], batch_size, dtype=torch.bool, device=features.device)
        elif episode_starts.dim() == 1:
            episode_starts = episode_starts.unsqueeze(0)

        h, c = lstm_state
        outputs = []
        for step in range(features.shape[0]):
            reset_mask = (~episode_starts[step]).float().view(1, batch_size, 1)
            h = h * reset_mask
            c = c * reset_mask
            out, (h, c) = self.rnn(features[step].unsqueeze(0), (h, c))
            outputs.append(out)

        outputs = torch.cat(outputs, dim=0)
        if not is_sequence:
            outputs = outputs.squeeze(0)
        return outputs, (h, c)

    def get_value(self, x, lstm_state=None, episode_starts=None):
        """Backward-compatible helper that returns the extrinsic value."""
        return self.get_values(x, lstm_state=lstm_state, episode_starts=episode_starts)[0]

    def get_values(self, x, lstm_state=None, episode_starts=None):
        """Get both task and curiosity value estimates for a state."""
        hidden = self._encode_obs(x)
        recurrent_hidden, next_lstm_state = self._apply_recurrent(hidden, lstm_state=lstm_state, episode_starts=episode_starts)
        return self.extrinsic_critic(recurrent_hidden), self.intrinsic_critic(recurrent_hidden), next_lstm_state

    def get_action_and_value(self, x, lstm_state=None, episode_starts=None, action=None):
        """
        Get an action from the policy and the value of the state.
        Returns the action, log probability, entropy, and both value estimates.
        """
        hidden = self._encode_obs(x)
        recurrent_hidden, next_lstm_state = self._apply_recurrent(hidden, lstm_state=lstm_state, episode_starts=episode_starts)
        logits = self.actor(recurrent_hidden)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return (
            action,
            probs.log_prob(action),
            probs.entropy(),
            self.extrinsic_critic(recurrent_hidden),
            self.intrinsic_critic(recurrent_hidden),
            next_lstm_state,
        )
