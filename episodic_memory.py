"""
NGU-style episodic curiosity module (simplified).

Reference:
    Badia et al., "Never Give Up: Learning Directed Exploration Strategies",
    ICLR 2020 (arXiv:2002.06038). See §2 for the episodic novelty module and
    Appendix H.2 for the pseudo-count formula and default hyperparameters.

Key simplifications vs. the full NGU paper:
    * NGU trains a dedicated embedding network f(x) via an inverse dynamics
      model that predicts p(a_t | x_t, x_{t+1}). We skip that extra network and
      instead reuse the frozen RND target as a free-lunch embedding. This is a
      pragmatic concession to the 4GB VRAM budget of this project — it loses
      NGU's controllability bias (the inverse-dynamics loss biases embeddings
      toward agent-controllable features) but preserves the episodic k-NN
      novelty signal, which is the dominant driver of the NGU bonus.
    * Memory is a simple fixed-capacity ring buffer per env; the full NGU
      implementation uses a slab allocator keyed by episode index. Functionally
      equivalent for single-episode novelty because we `reset()` the buffer at
      each done flag (§2.2: "episodic memory M_t is reset at the beginning of
      each episode").

The combined intrinsic reward (see train.py) follows NGU Eq. (1):

    r_i = r_episodic * min(max(1 + alpha_t, 1), L)

where `alpha_t` is the *normalised* RND lifelong novelty bonus and L=5 caps
explosions. This module supplies `r_episodic` only.
"""

from __future__ import annotations

import numpy as np
import torch


class EpisodicMemory:
    """Per-env k-NN pseudo-count novelty module.

    Args:
        num_envs: number of parallel envs.
        embedding_dim: dimensionality of the feature vectors stored in memory.
        memory_size: per-env ring-buffer capacity. NGU §2.2 uses 30k.
        k: neighbourhood size for the k-NN lookup. NGU §2.2 uses 10.
        kernel_epsilon: small constant `c` in the inverse kernel
            K(x, y) = c / (d² / d_m² + c). NGU §2.2 uses 1e-3.
        cluster_distance: ξ, the squared distance below which neighbours are
            treated as duplicates and skipped. NGU §2.2 uses 8e-3.
        max_similarity: s_max cap on the pseudo-count similarity sum. NGU §2.2
            uses 8 — bonuses whose aggregated similarity exceeds this are set
            to zero to avoid the classic count-based divergence.
        device: torch device to run the k-NN search on.
    """

    def __init__(
        self,
        num_envs: int,
        embedding_dim: int,
        memory_size: int = 30000,
        k: int = 10,
        kernel_epsilon: float = 1e-3,
        cluster_distance: float = 8e-3,
        max_similarity: float = 8.0,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_envs = num_envs
        self.embedding_dim = embedding_dim
        self.memory_size = memory_size
        self.k = k
        self.kernel_epsilon = kernel_epsilon
        self.cluster_distance = cluster_distance
        self.max_similarity = max_similarity
        self.device = torch.device(device)

        # Per-env ring buffer: tensor of shape (num_envs, memory_size, embedding_dim).
        self.buffers = torch.zeros(
            (num_envs, memory_size, embedding_dim), dtype=torch.float32, device=self.device
        )
        self.sizes = np.zeros(num_envs, dtype=np.int64)  # current filled length per env
        self.write_heads = np.zeros(num_envs, dtype=np.int64)  # ring-buffer pointer per env

        # Running mean of squared k-NN distances, for the d_m² scaling factor in
        # the inverse kernel. NGU §2.2 updates this continuously across envs and
        # episodes so the kernel adapts to the local feature scale.
        self._running_mean_dist_sq = 1.0
        self._running_mean_count = 0

    # ------------------------------------------------------------------
    # Book-keeping
    # ------------------------------------------------------------------
    def reset(self, env_indices: np.ndarray) -> None:
        """Clear the episodic memory for the given envs (on episode boundaries)."""
        for idx in env_indices:
            self.sizes[idx] = 0
            self.write_heads[idx] = 0
            self.buffers[idx].zero_()

    def reset_all(self) -> None:
        self.reset(np.arange(self.num_envs))

    def _insert(self, env_idx: int, embedding: torch.Tensor) -> None:
        """Append one embedding to env `env_idx`'s ring buffer."""
        head = int(self.write_heads[env_idx])
        self.buffers[env_idx, head] = embedding
        self.write_heads[env_idx] = (head + 1) % self.memory_size
        if self.sizes[env_idx] < self.memory_size:
            self.sizes[env_idx] += 1

    # ------------------------------------------------------------------
    # Pseudo-count reward
    # ------------------------------------------------------------------
    def compute_reward(self, embeddings: torch.Tensor) -> np.ndarray:
        """Compute the episodic novelty reward for one step, one env at a time.

        Args:
            embeddings: tensor of shape ``(num_envs, embedding_dim)``.

        Returns:
            1-D numpy array of shape ``(num_envs,)`` containing r_episodic.
            Values are 0 for empty memories (first step of an episode), so the
            caller must still multiply by the lifelong RND term to get any
            bonus on step 1 — that's NGU §2.3's intended behaviour.
        """
        assert embeddings.shape == (self.num_envs, self.embedding_dim)
        rewards = np.zeros(self.num_envs, dtype=np.float32)

        for i in range(self.num_envs):
            size = int(self.sizes[i])
            emb = embeddings[i]

            if size == 0:
                # First step of an episode: memory empty, bonus is 0. We still
                # insert the embedding so the next step has something to compare
                # against. NGU §2.2 handles the cold-start identically.
                self._insert(i, emb.detach())
                continue

            mem = self.buffers[i, :size]  # (size, D)
            # Squared Euclidean distances to every stored embedding.
            diffs = mem - emb.unsqueeze(0)
            dists_sq = diffs.pow(2).sum(dim=1)  # (size,)

            # Take the top-k (or fewer, if memory is small).
            k_eff = min(self.k, size)
            top_dists_sq, _ = torch.topk(dists_sq, k_eff, largest=False)
            top_dists_sq_np = top_dists_sq.detach().cpu().numpy()

            # Update the running mean of squared distances — NGU §2.2. The
            # running mean is a single global scalar in our simplified impl
            # (vs. a per-env one in the paper); this is strictly less data-
            # efficient but keeps the book-keeping trivial and is empirically
            # fine for short-episode Atari games.
            self._running_mean_count += k_eff
            self._running_mean_dist_sq += (
                (top_dists_sq_np.sum() - k_eff * self._running_mean_dist_sq)
                / max(self._running_mean_count, 1)
            )
            mean_dist_sq = max(self._running_mean_dist_sq, 1e-8)

            # Normalise distances by the running mean, subtract the
            # cluster-distance floor, and clip negatives (duplicate neighbours).
            normalised = top_dists_sq_np / mean_dist_sq
            normalised = np.clip(normalised - self.cluster_distance, 0.0, None)

            # Inverse kernel K(x, y) = c / (d² + c). NGU §2.2.
            kernels = self.kernel_epsilon / (normalised + self.kernel_epsilon)
            similarity = float(np.sqrt(kernels.sum()) + self.kernel_epsilon)

            if similarity > self.max_similarity:
                # NGU §2.2: if the aggregated similarity explodes we zero the
                # bonus. This prevents the pseudo-count reward from rocketing
                # on degenerate collapsing embeddings.
                rewards[i] = 0.0
            else:
                rewards[i] = 1.0 / similarity

            # Always insert the new embedding so the memory grows.
            self._insert(i, emb.detach())

        return rewards
