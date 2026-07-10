import numpy as np
import torch
from torch.utils.data import TensorDataset

from data.federated_split import create_hospital_partitions, create_non_iid_partitions
from training.homomorphic import HomomorphicEncryptionEngine
from training.privacy import DifferentialPrivacyEngine, PrivacyAccountant


def test_non_iid_partition_fallback_for_empty_client_indices():
    x = torch.randn(5, 3, 8, 8)
    y = [0, 0, 0, 0, 0]
    ds = TensorDataset(x, torch.tensor(y))

    parts = create_non_iid_partitions(ds, labels=y, num_clients=6, random_seed=1)
    assert len(parts) == 6
    assert sum(len(p) for p in parts) > 0


def test_create_hospital_partitions_non_iid_branch():
    x = torch.randn(12, 3, 8, 8)
    y = [0] * 6 + [1] * 6
    ds = TensorDataset(x, torch.tensor(y))

    parts = create_hospital_partitions(
        ds,
        labels=y,
        num_hospitals=3,
        distribution="non_iid",
        random_seed=2,
    )
    assert set(parts.keys()) == {"hospital_1", "hospital_2", "hospital_3"}


def test_privacy_engine_infinite_epsilon_before_steps_and_zero_samples():
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    dp = DifferentialPrivacyEngine(model, opt)

    assert dp.compute_epsilon(num_samples=100, batch_size=8) == float("inf")
    assert dp.compute_epsilon(num_samples=0, batch_size=8) == float("inf")


def test_privacy_accountant_empty_history_current_epsilon_zero():
    acc = PrivacyAccountant(target_epsilon=1.0)
    assert acc.current_epsilon == 0.0


def test_homomorphic_engine_no_matching_patterns_and_empty_aggregate():
    he = HomomorphicEncryptionEngine(
        key_length=512,
        scale=1000,
        target_parameter_patterns=["does_not_match"],
    )

    global_state = {"w": np.array([1.0, 2.0], dtype=np.float32)}
    local_state = {"w": np.array([1.5, 1.0], dtype=np.float32)}

    enc = he.encrypt_delta(global_state, local_state)
    assert enc == {}
    assert he.aggregate_encrypted_deltas([], weights=[]) == {}


def test_homomorphic_should_encrypt_false_when_patterns_empty():
    he = HomomorphicEncryptionEngine(
        key_length=512,
        scale=1000,
        target_parameter_patterns=[],
    )
    assert he.should_encrypt("classifier.4.weight") is False


def test_privacy_engine_summary_and_no_grad_paths():
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    dp = DifferentialPrivacyEngine(model, opt)

    # Cover branches where parameters have no gradients.
    norm = dp._clip_gradients()
    assert norm == 0.0
    dp._add_noise()

    summary = dp.summary(num_samples=32, batch_size=8)
    assert "epsilon" in summary
    assert "delta" in summary
