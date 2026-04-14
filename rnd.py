"""
Random Network Distillation module.

Reference:
    Burda et al., "Exploration by Random Network Distillation", 2018
    (arXiv:1810.12894). See §2 for the target/predictor setup and §2.4 for the
    critical observation-normalisation / intrinsic-reward-normalisation details.

Architectural notes (all from Burda et al. 2018 §2.4 and Appendix A.2):
    * RND sees a SINGLE grayscale frame (1×84×84), not the 4-stack the policy
      sees. The motivation is that the reward should reflect per-state novelty,
      not trajectory novelty; using stacked frames causes the predictor loss to
      spike at every episode reset because the stack contents change.
    * Observations are *pre-normalised* (running mean/std, clipped to [-5, 5])
      by the caller before being handed to `forward`/`update`. Dividing raw
      uint8 pixels by 255 is NOT sufficient — the random target network would
      otherwise output wildly different scales depending on the room layout.
    * The predictor is a deeper network than the target (three extra FC layers)
      to give it capacity to *fit* the random target, per the reference impl.
"""

import torch
import torch.nn as nn


class RND(nn.Module):
    """Random Network Distillation target + predictor pair.

    Expects pre-normalised single-frame observations of shape ``(N, 1, 84, 84)``.
    The caller (train.py) is responsible for cropping the 4-stack down to the
    latest frame and whitening it with a running mean/std.
    """

    def __init__(self, output_size: int = 512, in_channels: int = 1):
        super(RND, self).__init__()

        # --- Target network (random, frozen) ---
        # Conv arch matches Burda et al. 2018 Appendix A.1 (same as the policy
        # conv trunk) except the input is 1-channel instead of 4-channel.
        self.target = nn.Sequential(
            nn.Conv2d(in_channels=in_channels, out_channels=32, kernel_size=8, stride=4),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2),
            nn.LeakyReLU(),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.LeakyReLU(),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, output_size),
        )

        # --- Predictor network (trained) ---
        # The predictor has extra FC capacity vs. the target (Burda et al. 2018
        # Appendix A.1) so it can actually fit the random projection.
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
            nn.Linear(512, output_size),
        )

        # Freeze the target network parameters — the whole point of RND is that
        # the target is a fixed, random mapping (Burda et al. 2018 §2).
        for param in self.target.parameters():
            param.requires_grad = False

    def forward(self, next_obs: torch.Tensor) -> torch.Tensor:
        """Return per-sample prediction MSE (the raw intrinsic-reward signal).

        Args:
            next_obs: pre-normalised observations, shape ``(N, 1, 84, 84)``.
                Already whitened + clipped to [-5, 5] by the caller.

        Returns:
            1-D tensor of shape ``(N,)`` with the predictor's squared error on
            each sample. This is the raw RND bonus (further normalised via
            `RewardForwardFilter` in train.py before entering advantage calc).
        """
        target_features = self.target(next_obs)
        predictor_features = self.predictor(next_obs)
        # Per-sample MSE → one scalar per state — Burda et al. 2018 Eq. (1).
        intrinsic_reward = (target_features - predictor_features).pow(2).mean(dim=1)
        return intrinsic_reward

    def update(self, observations: torch.Tensor) -> torch.Tensor:
        """Return the scalar predictor-training loss.

        Args:
            observations: pre-normalised observations, shape ``(N, 1, 84, 84)``.

        Returns:
            0-D tensor with the MSE loss used to fit the predictor to the
            (frozen) random target. Note this is ``mse_loss`` across *all*
            elements — identical to Burda et al.'s implementation, which is a
            mean over both the batch and the feature dimension.
        """
        with torch.no_grad():
            target_features = self.target(observations)
        predictor_features = self.predictor(observations)
        loss = nn.functional.mse_loss(predictor_features, target_features)
        return loss
