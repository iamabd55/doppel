import base64
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import main
from detector.d2prl import fake


def upload(client):
    image = BytesIO()
    Image.new("RGB", (40, 32), "white").save(image, format="PNG")
    return client.post(
        "/api/v1/analyze?mask=d2prl&mask=F3",
        files={"image": ("test.png", image.getvalue(), "image/png")},
    )


def test_default_pipeline_connects_to_modal(monkeypatch):
    monkeypatch.delenv("DETECTOR_BACKEND", raising=False)
    monkeypatch.setenv("DOPPEL_D2PRL_APP", "test-modal-app")
    calls = []
    infer = object()

    def connect(app_name):
        calls.append(app_name)
        return infer

    monkeypatch.setattr(main, "connect", connect)
    assert main.load_pipeline().infer is infer
    assert calls == ["test-modal-app"]


def test_fake_pipeline_returns_native_mask_without_modal(monkeypatch):
    monkeypatch.setenv("DETECTOR_BACKEND", "fake")
    monkeypatch.setenv("DOPPEL_FAKE_FAILURE", "none")
    monkeypatch.setenv("DOPPEL_FAKE_LATENCY_MS", "250")
    delays = []
    monkeypatch.setattr(fake, "sleep", delays.append)

    def connect(app_name):
        pytest.fail("Fake inference contacted Modal")

    monkeypatch.setattr(main, "connect", connect)
    with TestClient(main.create_app()) as client:
        assert client.get("/readyz").status_code == 200
        response = upload(client)

    assert response.status_code == 200
    assert delays == [0.25]
    body = response.json()
    assert body["detectors"]["d2prl"] == {"flagged": False, "mask_area_fraction": 0}
    assert body["fusion"]["F3"] == {"flagged": False}
    data = base64.b64decode(body["masks"]["d2prl"]["data_base64"])
    with Image.open(BytesIO(data)) as mask:
        assert mask.size == (40, 32)
        assert mask.getextrema() == (0, 0)


@pytest.mark.parametrize(("failure", "code"), [
    ("timeout", "d2prl_timeout"),
    ("unavailable", "d2prl_unavailable"),
    ("malformed_mask", "d2prl_unavailable"),
])
def test_fake_failures_use_existing_analysis_errors(monkeypatch, failure, code):
    monkeypatch.setenv("DETECTOR_BACKEND", "fake")
    monkeypatch.setenv("DOPPEL_FAKE_FAILURE", failure)
    monkeypatch.setenv("DOPPEL_FAKE_LATENCY_MS", "0")
    with TestClient(main.create_app()) as client:
        response = upload(client)
    assert response.status_code == 503
    assert response.json()["error"]["code"] == code


@pytest.mark.parametrize(("name", "value"), [
    ("DETECTOR_BACKEND", "typo"),
    ("DOPPEL_FAKE_LATENCY_MS", "-1"),
    ("DOPPEL_FAKE_FAILURE", "typo"),
])
def test_invalid_fake_configuration(monkeypatch, name, value):
    monkeypatch.setenv("DETECTOR_BACKEND", "fake")
    monkeypatch.setenv("DOPPEL_FAKE_FAILURE", "none")
    monkeypatch.setenv("DOPPEL_FAKE_LATENCY_MS", "0")
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=name):
        main.load_pipeline()
