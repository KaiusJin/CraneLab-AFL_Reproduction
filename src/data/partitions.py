"""Client partitioning strategies."""

from __future__ import annotations

import numpy as np


def iid_partition(num_samples: int, num_clients: int, seed: int) -> list[np.ndarray]:
    """Randomly split samples into approximately equal IID client partitions."""

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if num_clients > num_samples:
        raise ValueError("num_clients cannot exceed num_samples")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(num_samples)
    return [part for part in np.array_split(indices, num_clients) if part.size]


def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_size: int = 1,
) -> list[np.ndarray]:
    """Create a label-skew non-IID partition using class-wise Dirichlet draws."""

    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("labels must be a 1D array")
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if min_size < 0:
        raise ValueError("min_size must be non-negative")

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)

    for _ in range(100):
        client_indices: list[list[int]] = [[] for _ in range(num_clients)]
        for cls in classes:
            cls_indices = np.flatnonzero(labels == cls)
            rng.shuffle(cls_indices)
            proportions = rng.dirichlet(np.full(num_clients, alpha))
            cut_points = (np.cumsum(proportions)[:-1] * len(cls_indices)).astype(int)
            for client_id, split in enumerate(np.split(cls_indices, cut_points)):
                client_indices[client_id].extend(split.tolist())

        partitions = []
        for indices in client_indices:
            arr = np.array(indices, dtype=np.int64)
            rng.shuffle(arr)
            partitions.append(arr)
        if min(len(part) for part in partitions) >= min_size:
            return partitions

    raise RuntimeError("failed to create a Dirichlet partition satisfying min_size")


def sharding_partition(
    labels: np.ndarray,
    num_clients: int,
    shards_per_client: int,
    seed: int,
) -> list[np.ndarray]:
    """Create a label-sorted shard partition, as commonly used for NIID splits."""

    labels = np.asarray(labels, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError("labels must be a 1D array")
    if num_clients <= 0:
        raise ValueError("num_clients must be positive")
    if shards_per_client <= 0:
        raise ValueError("shards_per_client must be positive")

    num_shards = num_clients * shards_per_client
    if num_shards > len(labels):
        raise ValueError("number of shards cannot exceed number of samples")

    rng = np.random.default_rng(seed)
    sorted_indices = np.argsort(labels, kind="stable")
    shards = [shard for shard in np.array_split(sorted_indices, num_shards) if shard.size]
    shard_order = rng.permutation(len(shards))

    partitions = []
    for client_id in range(num_clients):
        selected = shard_order[
            client_id * shards_per_client : (client_id + 1) * shards_per_client
        ]
        indices = np.concatenate([shards[shard_id] for shard_id in selected])
        rng.shuffle(indices)
        partitions.append(indices.astype(np.int64, copy=False))
    return partitions
