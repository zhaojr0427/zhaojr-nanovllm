import json

from utils.model_hub import is_local_model, resolve_model_path


def test_partial_download(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "1.safetensors", "b": "2.safetensors"}})
    )
    (tmp_path / "1.safetensors").touch()
    (tmp_path / "2.safetensors.partial").touch()
    assert not is_local_model(tmp_path)
    (tmp_path / "2.safetensors").touch()
    assert resolve_model_path(tmp_path) == tmp_path
