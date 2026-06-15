import numpy as np


class EpisodicMemory:
    """
    Per-environment NGU-style episodic novelty memory.

    The memory stores frozen RND-target embeddings for the current episode.
    A new embedding is rewarded when its k nearest neighbours in the current
    episode are far away under the inverse-kernel pseudo-count from NGU.
    """

    def __init__(
        self,
        num_envs,
        embedding_dim,
        capacity=10_000,
        k=10,
        kernel_epsilon=1e-4,
        cluster_distance=0.008,
        max_similarity=8.0,
        reward_cap=5.0,
    ):
        self.num_envs = num_envs
        self.embedding_dim = embedding_dim
        self.capacity = capacity
        self.k = k
        self.kernel_epsilon = kernel_epsilon
        self.cluster_distance = max(cluster_distance, 1e-8)
        self.max_similarity = max_similarity
        self.reward_cap = reward_cap

        self.memory = np.zeros((num_envs, capacity, embedding_dim), dtype=np.float32)
        self.norms = np.zeros((num_envs, capacity), dtype=np.float32)
        self.sizes = np.zeros(num_envs, dtype=np.int64)
        self.positions = np.zeros(num_envs, dtype=np.int64)

    def reset(self, env_index):
        self.sizes[env_index] = 0
        self.positions[env_index] = 0

    def add(self, env_index, embedding):
        embedding = np.asarray(embedding, dtype=np.float32)
        position = self.positions[env_index]
        self.memory[env_index, position] = embedding
        self.norms[env_index, position] = float(np.dot(embedding, embedding))
        self.positions[env_index] = (position + 1) % self.capacity
        self.sizes[env_index] = min(self.sizes[env_index] + 1, self.capacity)

    def compute_reward(self, env_index, embedding):
        size = int(self.sizes[env_index])
        if size == 0:
            return 1.0

        embedding = np.asarray(embedding, dtype=np.float32)
        memory = self.memory[env_index, :size]
        memory_norms = self.norms[env_index, :size]
        embedding_norm = float(np.dot(embedding, embedding))
        distances = memory_norms + embedding_norm - 2.0 * memory.dot(embedding)
        distances = np.maximum(distances, 0.0)

        nearest_count = min(self.k, size)
        nearest = np.partition(distances, nearest_count - 1)[:nearest_count]
        scaled_distances = nearest / self.cluster_distance
        kernel = self.kernel_epsilon / (scaled_distances + self.kernel_epsilon)
        similarity = float(np.sqrt(np.sum(kernel)) + 1e-8)

        if similarity > self.max_similarity:
            return 0.0

        reward = 1.0 / max(similarity, 1e-8)
        return float(min(reward, self.reward_cap))

    def average_size(self):
        return float(np.mean(self.sizes))
