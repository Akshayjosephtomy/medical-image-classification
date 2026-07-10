import numpy as np
from torch.utils.data import TensorDataset

from data.federated_split import (
    create_hospital_partitions,
    create_iid_partitions,
    create_non_iid_partitions,
)


def test_create_iid_partitions_count_and_total():
    x = np.random.rand(20, 3, 8, 8).astype(np.float32)
    y = np.array([0, 1] * 10)
    import torch

    ds = TensorDataset(torch.tensor(x), torch.tensor(y))
    parts = create_iid_partitions(ds, num_clients=4, random_seed=1)
    assert len(parts) == 4
    assert sum(len(p) for p in parts) == 20


def test_create_non_iid_partitions_count_and_total():
    x = np.random.rand(18, 3, 8, 8).astype(np.float32)
    y = np.array([0] * 9 + [1] * 9)
    import torch

    ds = TensorDataset(torch.tensor(x), torch.tensor(y))
    parts = create_non_iid_partitions(ds, labels=y.tolist(), num_clients=3, random_seed=1)
    assert len(parts) == 3
    assert sum(len(p) for p in parts) > 0


def test_create_hospital_partitions_keys():
    import torch

    x = torch.randn(12, 3, 8, 8)
    y = torch.tensor([0, 1] * 6)
    ds = TensorDataset(x, y)
    parts = create_hospital_partitions(ds, labels=y.tolist(), num_hospitals=3, distribution="iid")
    assert set(parts.keys()) == {"hospital_1", "hospital_2", "hospital_3"}
