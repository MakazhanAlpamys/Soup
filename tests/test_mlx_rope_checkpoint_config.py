"""CPU checks for native MLX checkpoint configuration reads."""

import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

from soup_cli.utils.mlx_rope import resolve_mlx_rope_scaling

_LIMIT = 4 * 1024 * 1024
_VALID_CONFIG = b'{"max_position_embeddings":32}'


@pytest.fixture(params=["local", "hub-cache"])
def checkpoint_config(request, tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    if request.param == "local":
        yield tmp_path, path
        return

    hub = ModuleType("huggingface_hub")
    hub.hf_hub_download = Mock(return_value=str(path))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    yield "example/checkpoint", path
    hub.hf_hub_download.assert_called_once_with(
        repo_id="example/checkpoint", filename="config.json", local_files_only=True,
    )


def test_refuses_json_value_that_is_not_an_object(checkpoint_config):
    model, path = checkpoint_config
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"config\.json must contain a JSON object"):
        resolve_mlx_rope_scaling(model, 64, "linear")


def test_refuses_config_one_byte_over_limit(checkpoint_config):
    model, path = checkpoint_config
    path.write_bytes(_VALID_CONFIG.ljust(_LIMIT + 1))
    with pytest.raises(ValueError, match=r"config\.json.*(4194304|4 MiB)"):
        resolve_mlx_rope_scaling(model, 64, "linear")


def test_reads_valid_config_at_byte_limit(checkpoint_config):
    model, path = checkpoint_config
    path.write_bytes(_VALID_CONFIG.ljust(_LIMIT))
    metadata, overrides = resolve_mlx_rope_scaling(model, 64, "linear")
    assert metadata["factor"] == 2.0
    assert overrides["max_position_embeddings"] == 64
