import io
from pathlib import Path

import numpy as np
import pytest
import torch

from flask_app import app as app_module


class DummyModel(torch.nn.Module):
    def forward(self, x):
        batch = x.shape[0]
        logits = torch.tensor([[2.0, 1.0]], dtype=torch.float32)
        return logits.repeat(batch, 1)


@pytest.fixture
def client(tmp_path, dummy_transform):
    app_module.app.config["TESTING"] = True

    app_module._model = DummyModel()
    app_module._device = torch.device("cpu")
    app_module._class_names = ["NORMAL", "PNEUMONIA"]
    app_module._transform = dummy_transform
    app_module._gradcam = None
    app_module._model_is_trained = True
    app_module._model_source = "tests"

    app_module.HISTORY_PATH = tmp_path / "prediction_history.jsonl"
    app_module.RESULTS_DIR = tmp_path

    with app_module.app.test_client() as c:
        yield c


def test_index_and_dashboard_routes(client):
    r1 = client.get("/")
    r2 = client.get("/dashboard")
    assert r1.status_code == 200
    assert r2.status_code == 200


def test_api_predict_positive(client, sample_image_bytes):
    data = {"file": (io.BytesIO(sample_image_bytes), "sample.png")}
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")

    assert resp.status_code == 200
    payload = resp.get_json()
    assert payload["prediction"] in ["NORMAL", "PNEUMONIA"]
    assert "probabilities" in payload
    assert payload["model_trained"] is True


def test_api_predict_negative_no_file(client):
    resp = client.post("/api/predict", data={}, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "No file provided"


def test_api_predict_negative_invalid_type(client):
    data = {"file": (io.BytesIO(b"hello"), "bad.txt")}
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert resp.get_json()["error"] == "Invalid file type"


def test_api_predict_negative_corrupt_image(client):
    data = {"file": (io.BytesIO(b"not-an-image"), "bad.jpg")}
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 400
    assert "Invalid or corrupt image file." in resp.get_json()["error"]


def test_web_predict_positive(client, sample_image_bytes):
    data = {"file": (io.BytesIO(sample_image_bytes), "sample.jpg")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert b"Classification Result" in resp.data


def test_web_predict_negative_empty_file(client):
    data = {"file": (io.BytesIO(b""), "empty.jpg")}
    resp = client.post("/predict", data=data, content_type="multipart/form-data", follow_redirects=True)
    assert resp.status_code == 200
    assert b"Empty file." in resp.data


def test_history_written_after_api_call(client, sample_image_bytes):
    data = {"file": (io.BytesIO(sample_image_bytes), "sample.jpg")}
    resp = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert resp.status_code == 200
    assert app_module.HISTORY_PATH.exists()
    lines = app_module.HISTORY_PATH.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
