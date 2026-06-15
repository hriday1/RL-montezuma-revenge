import torch
import torch.nn as nn

class RND(nn.Module):
    """
    Random Network Distillation (RND) module.
    Generates an intrinsic reward based on the novelty of the state.
    """
    def __init__(self, input_size, output_size=512):
        super(RND, self).__init__()
        # The observation space shape from gym is (H, W, C)
        # PyTorch Conv2d expects (N, C, H, W)
        in_channels = input_size[2]

        # The target network is randomly initialized and its weights are frozen.
        self.target = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=8, stride=4),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, output_size)
        )

        # The predictor network is trained to predict the output of the target network.
        self.predictor = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=8, stride=4),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, output_size)
        )

        # Freeze the target network parameters
        for param in self.target.parameters():
            param.requires_grad = False

    def _permute_obs(self, obs):
        # (N, H, W, C) -> (N, C, H, W)
        return obs.permute(0, 3, 1, 2).contiguous().float()

    def _prepare_stats(self, stats, reference):
        if stats is None:
            return None
        if not torch.is_tensor(stats):
            stats = torch.as_tensor(stats, device=reference.device, dtype=reference.dtype)
        else:
            stats = stats.to(device=reference.device, dtype=reference.dtype)
        if stats.dim() == 3:
            stats = stats.permute(2, 0, 1).unsqueeze(0)
        return stats

    def _preprocess_obs(self, obs, obs_mean=None, obs_std=None, clip=5.0):
        processed = self._permute_obs(obs) / 255.0
        if obs_mean is not None and obs_std is not None:
            mean = self._prepare_stats(obs_mean, processed)
            std = self._prepare_stats(obs_std, processed).clamp_min(1e-6)
            processed = (processed - mean) / std
            if clip is not None:
                processed = processed.clamp(-clip, clip)
        return processed

    def forward(self, next_obs, obs_mean=None, obs_std=None, clip=5.0):
        """
        Calculates the prediction error for a given batch of observations.
        This error is used as the intrinsic reward.
        """
        next_obs_permuted = self._preprocess_obs(next_obs, obs_mean=obs_mean, obs_std=obs_std, clip=clip)
        target_features = self.target(next_obs_permuted)
        predictor_features = self.predictor(next_obs_permuted)

        # The intrinsic reward is the mean squared error between the target and predictor.
        intrinsic_reward = (target_features - predictor_features).pow(2).mean(dim=1)
        return intrinsic_reward

    def target_embedding(self, observations, obs_mean=None, obs_std=None, clip=5.0):
        """
        Return the frozen target-network embedding used by NGU episodic memory.
        """
        observations_permuted = self._preprocess_obs(observations, obs_mean=obs_mean, obs_std=obs_std, clip=clip)
        return self.target(observations_permuted)

    def update(self, observations, obs_mean=None, obs_std=None, clip=5.0):
        """
        Calculates the loss for the optimizer step.
        """
        observations_permuted = self._preprocess_obs(observations, obs_mean=obs_mean, obs_std=obs_std, clip=clip)
        
        with torch.no_grad():
            target_features = self.target(observations_permuted)
        
        predictor_features = self.predictor(observations_permuted)
        
        loss = nn.functional.mse_loss(predictor_features, target_features)
        return loss
