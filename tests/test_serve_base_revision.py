"""A copied LoRA carries the recorded base commit into the server and prompt builder."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from soup_cli.utils.run_provenance import write_run_provenance
from tests.conftest import strip_ansi

_BASE = "test-org/base"
_COMMIT = "a" * 40


@pytest.mark.parametrize("backend", ["vllm", "sglang"])
@pytest.mark.parametrize(
    "case",
    [
        "pinned-fallback",
        "pinned-local-tokenizer",
        "pinned-equal-adapter-revision",
        "pinned-unavailable-commit",
        "conflicting-adapter-revision",
        "mismatched-record",
        "override",
        "local-base",
        "legacy",
        "malformed",
        "cache-hint",
        "modelscope",
        "full-model",
    ],
)
def test_serve_uses_only_the_matching_recorded_hub_base(tmp_path, monkeypatch, case, backend):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from soup_cli.cli import app
    from soup_cli.utils import vllm

    artifact = tmp_path / "copied"
    artifact.mkdir()
    base = tmp_path / "base"
    if case == "local-base":
        base.mkdir()
    configured_base = str(base) if case == "local-base" else _BASE
    if case != "full-model":
        adapter_config = {"base_model_name_or_path": configured_base}
        if case == "pinned-equal-adapter-revision":
            adapter_config["revision"] = _COMMIT
        elif case == "conflicting-adapter-revision":
            adapter_config["revision"] = "b" * 40
        (artifact / "adapter_config.json").write_text(
            json.dumps(adapter_config), encoding="utf-8"
        )
    if case == "malformed":
        (artifact / "soup_run.json").write_text("{", encoding="utf-8")
    elif case != "legacy":
        write_run_provenance(
            artifact,
            {
                "schema_version": 1,
                "run_id": "train-run",
                "base_model": "other-org/base" if case == "mismatched-record" else configured_base,
                "base_revision": _COMMIT,
                "base_revision_source": "cache_path" if case == "cache-hint" else "hub_commit",
            },
        )

    command = ["serve", "--model", str(artifact), "--backend", backend]
    expected_model = str(artifact) if case == "full-model" else configured_base
    if case == "override":
        expected_model = "other-org/override"
        command.extend(["--base", expected_model])
    elif case == "full-model":
        command.extend(["--base", _BASE])

    args = Mock(side_effect=lambda **kwargs: SimpleNamespace(**kwargs))
    failure = OSError("recorded revision is not cached")

    def load_engine(engine_args):
        revision = getattr(engine_args, "revision", None)
        if case == "pinned-unavailable-commit" and revision == _COMMIT:
            raise failure
        return Mock()

    start_engine = Mock(side_effect=load_engine)
    monkeypatch.setitem(
        sys.modules,
        "vllm",
        SimpleNamespace(
            AsyncEngineArgs=args,
            AsyncLLMEngine=SimpleNamespace(from_engine_args=start_engine),
            SamplingParams=SimpleNamespace,
            envs=SimpleNamespace(VLLM_USE_MODELSCOPE=(case == "modelscope")),
        ),
    )
    monkeypatch.setattr(vllm, "is_vllm_available", lambda: True)
    monkeypatch.setitem(
        sys.modules,
        "sglang",
        SimpleNamespace(Runtime=lambda **kwargs: start_engine(args(**kwargs))),
    )
    monkeypatch.setenv("SGLANG_USE_MODELSCOPE", "true" if case == "modelscope" else "false")
    monkeypatch.setattr(uvicorn, "run", Mock())
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def load_tokenizer(source, **kwargs):
        if Path(source) == artifact and case not in {"pinned-local-tokenizer", "full-model"}:
            raise OSError("no local tokenizer in this fixture")
        return SimpleNamespace(chat_template="chat template")

    tokenizer_load = Mock(side_effect=load_tokenizer)
    auto_tokenizer = SimpleNamespace(from_pretrained=tokenizer_load)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=auto_tokenizer))

    result = CliRunner().invoke(app, command)

    engine_args = args.call_args.kwargs
    if backend == "vllm":
        assert engine_args["model"] == expected_model
        assert engine_args.get("enable_lora", False) is (case != "full-model")
    else:
        assert engine_args["model_path"] == expected_model
        assert engine_args.get("lora_paths") == (
            None if case == "full-model" else [f"adapter={artifact}"]
        )
    args.assert_called_once()
    start_engine.assert_called_once()
    pins_expected = case.startswith("pinned-")
    output = " ".join(strip_ansi(result.output).split())
    if pins_expected:
        assert engine_args["revision"] == _COMMIT
        if backend == "vllm":
            assert engine_args["tokenizer_revision"] == _COMMIT
        else:
            assert "tokenizer_revision" not in engine_args
        assert f"Base revision: {_COMMIT} (recorded run)" in output
    else:
        assert "revision" not in engine_args
        assert "tokenizer_revision" not in engine_args
        assert "(recorded run)" not in output
        if case != "full-model":
            assert "Base revision: unknown (legacy, local source or base override)" in output

    if case == "pinned-unavailable-commit":
        assert result.exit_code != 0
        assert result.exception is failure
        uvicorn.run.assert_not_called()
        tokenizer_load.assert_not_called()
        return

    assert result.exit_code == 0, (result.output, repr(result.exception))
    uvicorn.run.assert_called_once()

    first, *fallback = tokenizer_load.call_args_list
    assert first.args == (str(artifact),)
    assert "revision" not in first.kwargs
    if case in {"pinned-local-tokenizer", "full-model"}:
        assert not fallback
    else:
        assert len(fallback) == 1
        assert fallback[0].args == (expected_model,)
        if pins_expected:
            assert fallback[0].kwargs["revision"] == _COMMIT
        else:
            assert "revision" not in fallback[0].kwargs
