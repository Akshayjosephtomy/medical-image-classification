import numpy as np
from typing import List, Dict
from torch.utils.data import Dataset, Subset
import logging

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
def create_iid_partitions(
    dataset: Dataset,
    num_clients: int,
    random_seed: int = 42,
) -> List[Subset]:
    """
    Split *dataset* into *num_clients* IID partitions.
    Each client receives an equal, randomly shuffled slice.
    """
    np.random.seed(random_seed)
    indices = np.random.permutation(len(dataset))
    splits  = np.array_split(indices, num_clients)

    partitions = [Subset(dataset, idx.tolist()) for idx in splits]
    for i, p in enumerate(partitions):
        logger.info(f"  Client {i + 1}: {len(p)} samples (IID)")
    return partitions


# ──────────────────────────────────────────────────────────────────────────────
def create_non_iid_partitions(
    dataset: Dataset,
    labels: List[int],
    num_clients: int,
    num_classes_per_client: int = 2,
    random_seed: int = 42,
) -> List[Subset]:
    """
    Non-IID split: each client receives data from at most
    *num_classes_per_client* distinct classes.
    """
    np.random.seed(random_seed)
    labels_arr  = np.array(labels)
    num_classes = len(np.unique(labels_arr))

    # Group indices by class and shuffle
    class_indices: Dict[int, list] = {}
    for cls in range(num_classes):
        idxs = np.where(labels_arr == cls)[0].tolist()
        np.random.shuffle(idxs)
        class_indices[cls] = idxs

    client_indices: List[list] = [[] for _ in range(num_clients)]

    for cls, idxs in class_indices.items():
        # Round-robin assignment so each client gets ~num_classes_per_client
        assigned = [
            i % num_clients
            for i in range(
                cls * (num_clients // num_classes),
                cls * (num_clients // num_classes) + num_clients,
            )
        ][:max(1, num_clients // num_classes)]
        splits = np.array_split(idxs, len(assigned))
        for cid, split in zip(assigned, splits):
            client_indices[cid].extend(split.tolist())

    partitions = []
    for i, idxs in enumerate(client_indices):
        if not idxs:          # safety fallback
            idxs = list(range(min(10, len(dataset))))
        partitions.append(Subset(dataset, idxs))
        logger.info(f"  Client {i + 1}: {len(idxs)} samples (Non-IID)")

    return partitions


# ──────────────────────────────────────────────────────────────────────────────
def create_hospital_partitions(
    dataset: Dataset,
    labels: List[int],
    num_hospitals: int = 5,
    distribution: str = "iid",
    random_seed: int = 42,
) -> Dict[str, Subset]:
    """
    Simulate partitioning data across *num_hospitals* clients.

    Args:
        distribution: ``"iid"`` or ``"non_iid"``

    Returns:
        ``{"hospital_1": Subset, "hospital_2": Subset, …}``
    """
    logger.info(
        f"Partitioning dataset across {num_hospitals} hospitals "
        f"({distribution})"
    )
    if distribution == "iid":
        parts = create_iid_partitions(dataset, num_hospitals, random_seed)
    else:
        parts = create_non_iid_partitions(
            dataset, labels, num_hospitals, random_seed=random_seed
        )
    return {f"hospital_{i + 1}": p for i, p in enumerate(parts)}
