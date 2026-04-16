"""
Running statistics utilities for RND.

References:
    - Burda et al., "Exploration by Random Network Distillation", 2018 (arXiv:1810.12894),
      Section 2.4 ("Additional details of the methods") — describes:
        * observation normalisation with a running mean/std, clipped to [-5, 5]
        * intrinsic-reward normalisation via a "reward forward filter" followed by
          division by the standard deviation of the filtered returns
    - Reference implementation: openai/random-network-distillation (mpi_util.py,
      utils.py: RunningMeanStd, RewardForwardFilter)

These helpers are deliberately dependency-free (NumPy only) so they are easy to
snapshot / pickle / serialise alongside the rest of the training state.
"""

import numpy as np


class RunningMeanStd:
    """Welford-style running mean / variance estimator.

    Tracks shape-preserving mean and variance over a stream of batches. Used for
    (1) whitening RND observations and (2) whitening the filtered intrinsic returns.

    Reference: Burda et al. 2018, §2.4 ("Observation normalization"). The
    equivalent code lives in `openai/random-network-distillation/mpi_util.py`.
    """

    def __init__(self, epsilon: float = 1e-4, shape=()):
        # Start with tiny non-zero variance to avoid div-by-zero before any updates.
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon  # pseudo-count prevents zero denominator on first update

    def update(self, x: np.ndarray) -> None:
        """Update running stats from a new batch `x` (batch is the leading axis)."""
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean, batch_var, batch_count: int) -> None:
        # Parallel-algorithm variance update (Welford / Chan et al.).
        # See: https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Parallel_algorithm
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count


class RewardForwardFilter:
    """Exponentially-discounted sum of intrinsic rewards, per parallel env.

    Burda et al. 2018 §2.4 describe the intrinsic-reward normalisation as:
      "the intrinsic rewards are normalised by dividing them by a running
       estimate of the standard deviations of the intrinsic returns"
    where "intrinsic returns" are the discounted sum of intrinsic rewards. The
    reference implementation feeds the filter's output into a `RunningMeanStd`
    and then divides the raw (unfiltered) intrinsic reward by `sqrt(var)`.

    Maintains one running value per environment so parallel envs don't
    contaminate each other's return estimate.
    """

    def __init__(self, gamma: float):
        self.rewems = None  # lazily initialised to match the first batch shape
        self.gamma = gamma

    def update(self, rews: np.ndarray) -> np.ndarray:
        """Update the filter and return the current per-env discounted return."""
        if self.rewems is None:
            self.rewems = np.zeros_like(rews, dtype=np.float64)
        self.rewems = self.rewems * self.gamma + rews
        return self.rewems
