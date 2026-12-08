"""Malformed or unsupported expanded adapters fail before a model load (#3089)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from tests.conftest import strip_ansi

_SERVE = (
    "Native MLX generation does not currently support artifacts with expanded "
    "vocabularies (#3089)"
)
_MERGE = "soup merge does not support adapters with expanded vocabularies (#3089)."
_PEFT = "Expected native MLX metadata with a model identity, not a PEFT adapter"
_INCOMPLETE = (
    "Expanded MLX adapter requires added_tokens.safetensors and added_tokens_info.json"
)


def _text(output: str | None) -> str:
    return " ".join(strip_ansi(output).split())


def _expanded_adapter(tmp_path: Path) -> Path:
    # A PEFT-style config, so `soup merge` (transformers) does not stop earlier
    # at `reject_native_adapter`; the `added_tokens.safetensors` file is what
    # every path reads first.
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "added_tokens.safetensors").write_text("stub", encoding="utf-8")
    (adapter / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "org/base"}), encoding="utf-8"
    )
    return adapter


def _metadata_only_adapter(tmp_path: Path) -> Path:
    # No `added_tokens.safetensors`: the `vocab_expansion` key in
    # `adapter_config.json` is the branch `read_native_adapter` reaches next
    # (`mlx_generation.py:115-119`), so its message is asserted too.
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps({"model": "org/base", "vocab_expansion": True}), encoding="utf-8"
    )
    return adapter


def test_mlx_chat_refuses_an_expanded_peft_adapter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = _expanded_adapter(tmp_path)

    result = CliRunner().invoke(app, ["chat", "--backend", "mlx", "--model", str(adapter)])

    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert _PEFT in _text(result.output)


def test_mlx_infer_refuses_an_expanded_peft_adapter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = _expanded_adapter(tmp_path)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt": "hello"}\n', encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "infer",
            "--backend",
            "mlx",
            "--model",
            str(adapter),
            "--input",
            str(prompts),
            "--output",
            str(tmp_path / "out.jsonl"),
        ],
    )

    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert _PEFT in _text(result.output)


def test_merge_names_the_open_issue(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = _expanded_adapter(tmp_path)

    result = CliRunner().invoke(
        app, ["merge", "--adapter", str(adapter), "--output", str(tmp_path / "out")]
    )

    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert _MERGE in _text(result.output)


def test_native_merge_refuses_an_expanded_peft_adapter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = _expanded_adapter(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "merge",
            "--backend",
            "mlx",
            "--adapter",
            str(adapter),
            "--output",
            str(tmp_path / "out"),
        ],
    )

    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert f"MLX merge failed: {_PEFT}" in _text(result.output)


def test_chat_refuses_expansion_without_saved_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = _metadata_only_adapter(tmp_path)

    result = CliRunner().invoke(app, ["chat", "--backend", "mlx", "--model", str(adapter)])

    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert _INCOMPLETE in _text(result.output)


def test_infer_refuses_expansion_without_saved_rows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = _metadata_only_adapter(tmp_path)
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text('{"prompt": "hello"}\n', encoding="utf-8")

    result = CliRunner().invoke(
        app,
        [
            "infer",
            "--backend",
            "mlx",
            "--model",
            str(adapter),
            "--input",
            str(prompts),
            "--output",
            str(tmp_path / "out.jsonl"),
        ],
    )

    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert _INCOMPLETE in _text(result.output)


def test_serve_keeps_the_expanded_adapter_refusal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter = _metadata_only_adapter(tmp_path)
    result = CliRunner().invoke(app, ["serve", "--backend", "mlx", "--model", str(adapter)])
    assert result.exit_code != 0, (result.output, repr(result.exception))
    assert _SERVE in _text(result.output)


@pytest.mark.parametrize(("edit", "message"), [
    ({"added_vocab_size": True}, "must be positive integers"),
    ({"is_tied": "false"}, "is_tied must be a boolean"),
    ({"added_tokens": ["<piece>", "<piece>"]}, "must not contain duplicate tokens"),
    ({"added_special_tokens": ["<piece>"]}, "token lists must match added_tokens in order"),
    ({"base_vocab_size": 17}, "metadata disagrees on base_vocab_size"),
])
def test_native_merge_refuses_inconsistent_expansion_before_loading(
    tmp_path, monkeypatch, edit, message,
):
    monkeypatch.chdir(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    fields = {"base_vocab_size": 16, "added_vocab_size": 1, "is_tied": True,
              "added_tokens": ["<piece>"]}
    meta = {
        "model": "owner/base", "fine_tune_type": "lora", "num_layers": 1,
        "lora_parameters": {"rank": 4, "scale": 2.0, "dropout": 0.0, "keys": ["q_proj"]},
        "vocab_expansion": True, **fields,
    }
    (adapter / "adapter_config.json").write_text(json.dumps(meta), encoding="utf-8")
    info = {**fields, "added_special_tokens": [], "added_regular_tokens": ["<piece>"], **edit}
    (adapter / "added_tokens_info.json").write_text(json.dumps(info), encoding="utf-8")
    (adapter / "adapters.safetensors").touch()
    (adapter / "added_tokens.safetensors").touch()
    result = CliRunner().invoke(
        app, ["merge", "--backend", "mlx", "--adapter", str(adapter), "--output", "output"],
    )
    assert result.exit_code == 1, (result.output, repr(result.exception))
    assert message in _text(result.output)
    assert not Path("output").exists()
