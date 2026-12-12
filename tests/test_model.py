import hashlib
import io

import pytest

from volley import detect, model


def test_model_is_checked_before_install_and_on_reuse(tmp_path, monkeypatch):
    destination = tmp_path / "yolox.onnx"
    payload = b"fixture"
    monkeypatch.setattr(model, "SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(model, "urlopen", lambda *a, **k: io.BytesIO(b"partial"))
    with pytest.raises(ValueError, match="SHA-256"):
        model.install(destination)
    assert not list(tmp_path.iterdir())

    monkeypatch.setattr(model, "urlopen", lambda *a, **k: io.BytesIO(payload))
    model.install(destination)
    assert destination.read_bytes() == payload
    monkeypatch.setattr(
        model, "urlopen", lambda *a, **k: pytest.fail("unexpected download")
    )
    model.install(destination)
    destination.write_bytes(b"local")
    with pytest.raises(ValueError, match="SHA-256"):
        model.install(destination)
    assert destination.read_bytes() == b"local"


def test_device_precedence(tmp_path, monkeypatch):
    settings = tmp_path / "settings.toml"
    monkeypatch.delenv("VOLLEY_GPU", raising=False)
    assert detect.device_index(settings) == 0
    settings.write_text("directml_device = 1", encoding="ascii")
    assert detect.device_index(settings) == 1
    monkeypatch.setenv("VOLLEY_GPU", "-1")
    assert detect.device_index(settings) == -1


def test_invalid_adapter_is_not_silently_truncated(tmp_path, monkeypatch):
    settings = tmp_path / "settings.toml"
    settings.write_text("directml_device = 1.5", encoding="ascii")
    monkeypatch.delenv("VOLLEY_GPU", raising=False)
    with pytest.raises(ValueError, match="directml_device"):
        detect.device_index(settings)
    monkeypatch.setenv("VOLLEY_GPU", "auto")
    with pytest.raises(ValueError, match="VOLLEY_GPU"):
        detect.device_index(settings)


def test_missing_model_has_setup_command(tmp_path, monkeypatch):
    monkeypatch.setattr(detect, "MODEL", tmp_path / "absent")
    with pytest.raises(FileNotFoundError, match="python -m volley.model"):
        detect.Detector()


def test_detector_rejects_modified_weights(tmp_path, monkeypatch):
    weights = tmp_path / "yolox.onnx"
    weights.write_bytes(b"partial")
    monkeypatch.setattr(detect, "MODEL", weights)
    with pytest.raises(ValueError, match="SHA-256"):
        detect.Detector()
