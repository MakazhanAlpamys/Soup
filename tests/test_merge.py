"""Tests for soup merge command."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands.merge import _detect_base_model, _format_size

runner = CliRunner()


# --- _format_size ---

def test_format_size_bytes():
    assert _format_size(512) == "512.0 B"


def test_format_size_kb():
    assert _format_size(2048) == "2.0 KB"


def test_format_size_mb():
    assert _format_size(5 * 1024 * 1024) == "5.0 MB"


def test_format_size_gb():
    assert _format_size(3 * 1024**3) == "3.0 GB"


# --- _detect_base_model ---

def test_detect_base_model(tmp_path: Path):
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({
        "base_model_name_or_path": "meta-llama/Llama-3.1-8B",
    }))
    assert _detect_base_model(config) == "meta-llama/Llama-3.1-8B"


def test_detect_base_model_missing_key(tmp_path: Path):
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"r": 64}))
    assert _detect_base_model(config) is None


def test_detect_base_model_bad_json(tmp_path: Path):
    config = tmp_path / "adapter_config.json"
    config.write_text("not valid json")
    assert _detect_base_model(config) is None


def test_detect_base_model_missing_file(tmp_path: Path):
    config = tmp_path / "nonexistent.json"
    assert _detect_base_model(config) is None


def test_detect_base_model_bom(tmp_path: Path):
    """#3722: a UTF-8 BOM must not hide base_model_name_or_path."""
    config = tmp_path / "adapter_config.json"
    config.write_bytes(
        json.dumps({"base_model_name_or_path": "meta-llama/Llama-3.1-8B"}).encode("utf-8-sig")
    )
    assert _detect_base_model(config) == "meta-llama/Llama-3.1-8B"


def test_detect_base_model_utf16(tmp_path: Path):
    """#3722: non-UTF-8 config must return None, not raise UnicodeDecodeError."""
    config = tmp_path / "adapter_config.json"
    config.write_bytes(json.dumps({"base_model_name_or_path": "org/m"}).encode("utf-16"))
    assert _detect_base_model(config) is None


def test_detect_base_model_non_object_json(tmp_path: Path):
    """#3722: non-object JSON must return None, not raise AttributeError."""
    config = tmp_path / "adapter_config.json"
    config.write_text("[]", encoding="utf-8")
    assert _detect_base_model(config) is None


# --- CLI validation ---

def test_merge_missing_adapter():
    result = runner.invoke(app, ["merge", "--adapter", "/nonexistent"])
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


def test_merge_not_a_lora_adapter(tmp_path: Path):
    """Directory without adapter_config.json should fail."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    result = runner.invoke(app, ["merge", "--adapter", str(model_dir)])
    assert result.exit_code == 1
    assert "not a lora adapter" in result.output.lower()


def test_merge_no_base_model_detected(tmp_path: Path):
    """Adapter with empty config (no base_model_name_or_path) and no --base flag."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 64}))
    result = runner.invoke(app, ["merge", "--adapter", str(adapter_dir)])
    assert result.exit_code == 1
    assert "base" in result.output.lower()


def test_merge_bom_vocab_expansion_refused(tmp_path: Path):
    """#3722: a BOM must not let a vocab_expansion adapter past the refusal."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_bytes(
        json.dumps(
            {"base_model_name_or_path": "org/model", "vocab_expansion": True}
        ).encode("utf-8-sig")
    )
    result = runner.invoke(
        app, ["merge", "--adapter", str(adapter_dir), "--base", "org/model"]
    )
    assert result.exit_code == 1
    assert "expanded vocabularies" in result.output.lower()


def test_merge_utf16_config_clean_error(tmp_path: Path):
    """#3722: UTF-16 config without --base fails cleanly, no traceback."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_bytes(
        json.dumps({"base_model_name_or_path": "org/m"}).encode("utf-16")
    )
    result = runner.invoke(app, ["merge", "--adapter", str(adapter_dir)])
    assert result.exit_code == 1
    assert "cannot detect base model" in result.output.lower()
    assert "unicodedecodeerror" not in result.output.lower()


def test_merge_list_config_clean_error(tmp_path: Path):
    """#3722: non-object JSON config without --base fails cleanly, no traceback."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text("[]", encoding="utf-8")
    result = runner.invoke(app, ["merge", "--adapter", str(adapter_dir)])
    assert result.exit_code == 1
    assert "cannot detect base model" in result.output.lower()
    assert "attributeerror" not in result.output.lower()


def test_merge_invalid_dtype(tmp_path: Path):
    """Invalid dtype should fail."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": "meta-llama/Llama-3.1-8B",
    }))
    result = runner.invoke(
        app, ["merge", "--adapter", str(adapter_dir), "--dtype", "int8"]
    )
    assert result.exit_code == 1
    assert "invalid dtype" in result.output.lower()


def test_merge_help():
    result = runner.invoke(app, ["merge", "--help"])
    assert result.exit_code == 0
    assert "adapter" in result.output.lower()
    assert "base" in result.output.lower()


# #2003: scoring bundles must stop before the first LM-consumer operation.
@pytest.mark.parametrize("backend", ["transformers", "mlx"])
@pytest.mark.parametrize("artifact_kind", ["root", "payload", "recorded-base"])
@pytest.mark.parametrize(
    "function_name, argument, first_work_line, list_input",
    [
        ("merge", "adapter", "from soup_cli.utils.mlx_generation import reject_native_adapter",
         False),
        ("merge", "base", "from soup_cli.utils.mlx_generation import reject_native_adapter",
         False),
    ],
)
def test_reward_bundle_refused_before_work(
    tmp_path,
    function_name,
    argument,
    first_work_line,
    list_input,
    artifact_kind,
    backend,
):
    from importlib import import_module

    from tests.reward_guard_helpers import assert_reward_guard

    root = tmp_path / "reward"
    root.mkdir()
    if artifact_kind == "payload":
        (root / "reward.safetensors").write_bytes(b"broken")
    else:
        (root / "reward_model.json").write_text("broken")
    if artifact_kind == "recorded-base":
        import json

        adapter = tmp_path / "lm-adapter"
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(
            json.dumps({"base_model_name_or_path": str(root)})
        )
        root = adapter
    function = getattr(import_module("soup_cli.commands.merge"), function_name)
    value = [str(root)] if list_input else str(root)
    kwargs = {"backend": backend}
    kwargs[argument] = value
    assert_reward_guard(function, kwargs, first_work_line)


@pytest.mark.parametrize("backend", ["transformers", "mlx"])
def test_ordinary_merge_reaches_first_work(tmp_path, backend):
    from soup_cli.commands.merge import merge
    from tests.reward_guard_helpers import assert_reward_guard

    assert_reward_guard(
        merge, {"adapter": str(tmp_path), "base": "ordinary/base", "backend": backend},
        "from soup_cli.utils.mlx_generation import reject_native_adapter", refused=False,
    )


def test_reward_recorded_base_refused_at_resolution(tmp_path):
    import json

    from soup_cli.commands.merge import _detect_base_model
    from tests.reward_guard_helpers import assert_reward_guard

    root = tmp_path / "reward"
    root.mkdir()
    (root / "reward_model.json").write_text("broken")
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"base_model_name_or_path": str(root)}))
    assert_reward_guard(_detect_base_model, {"adapter_config_path": config}, "return base")
