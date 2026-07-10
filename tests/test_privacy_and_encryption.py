import numpy as np
import torch
import torch.nn as nn

from training.homomorphic import HomomorphicEncryptionEngine
from training.privacy import DifferentialPrivacyEngine, PrivacyAccountant


def test_dp_engine_step_and_summary():
    model = nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    dp = DifferentialPrivacyEngine(model, opt, max_grad_norm=1.0, noise_multiplier=0.5)

    x = torch.randn(8, 4)
    y = torch.randint(0, 2, (8,))
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    dp.step()

    assert dp.steps == 1
    eps, delta = dp.privacy_spent(num_samples=100, batch_size=10)
    assert eps >= 0.0
    assert delta == 1e-5


def test_privacy_accountant_budget_tracking():
    acc = PrivacyAccountant(target_epsilon=2.0)
    acc.record(1.0)
    acc.record(2.5)
    report = acc.report()
    assert report["budget_exceeded"] is True
    assert report["current_epsilon"] == 2.5


def test_homomorphic_encrypt_and_aggregate_selected_params():
    he = HomomorphicEncryptionEngine(
        key_length=512,
        scale=1000,
        target_parameter_patterns=["classifier.4.weight", "classifier.4.bias"],
    )

    global_state = {
        "classifier.4.weight": np.array([[1.0, 2.0]], dtype=np.float32),
        "classifier.4.bias": np.array([0.5], dtype=np.float32),
        "layer1.weight": np.array([[9.0]], dtype=np.float32),
    }

    local_1 = {
        "classifier.4.weight": np.array([[1.2, 2.2]], dtype=np.float32),
        "classifier.4.bias": np.array([0.7], dtype=np.float32),
        "layer1.weight": np.array([[9.5]], dtype=np.float32),
    }
    local_2 = {
        "classifier.4.weight": np.array([[0.8, 2.0]], dtype=np.float32),
        "classifier.4.bias": np.array([0.4], dtype=np.float32),
        "layer1.weight": np.array([[8.7]], dtype=np.float32),
    }

    p1 = he.encrypt_delta(global_state, local_1)
    p2 = he.encrypt_delta(global_state, local_2)

    assert "classifier.4.weight" in p1
    assert "classifier.4.bias" in p1
    assert "layer1.weight" not in p1

    dec = he.aggregate_encrypted_deltas([p1, p2], weights=[1, 1])

    expected_w = ((local_1["classifier.4.weight"] - global_state["classifier.4.weight"]) +
                  (local_2["classifier.4.weight"] - global_state["classifier.4.weight"])) / 2.0
    expected_b = ((local_1["classifier.4.bias"] - global_state["classifier.4.bias"]) +
                  (local_2["classifier.4.bias"] - global_state["classifier.4.bias"])) / 2.0

    np.testing.assert_allclose(dec["classifier.4.weight"], expected_w, atol=2e-3)
    np.testing.assert_allclose(dec["classifier.4.bias"], expected_b, atol=2e-3)
