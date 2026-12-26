"""Tests for soup export command."""

import json
import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands.export import (
    GGUF_QUANT_TYPES,
    SUPPORTED_FORMATS,
    _detect_base_model,
    _find_quantize_binary,
    _format_size,
)

runner = CliRunner()


# --- _format_size ---

def test_format_size_bytes():
    assert _format_size(100) == "100.0 B"


def test_format_size_gb():
    assert _format_size(2 * 1024**3) == "2.0 GB"


# --- _detect_base_model ---

def test_detect_base_model_valid(tmp_path: Path):
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({
        "base_model_name_or_path": "meta-llama/Llama-3.1-8B",
    }))
    assert _detect_base_model(config) == "meta-llama/Llama-3.1-8B"


def test_detect_base_model_no_key(tmp_path: Path):
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"r": 64}))
    assert _detect_base_model(config) is None


def test_detect_base_model_bad_json(tmp_path: Path):
    config = tmp_path / "adapter_config.json"
    config.write_text("bad json")
    assert _detect_base_model(config) is None


# --- _find_quantize_binary ---

def test_find_quantize_binary_not_found(tmp_path: Path, monkeypatch):
    """Should return None if no quantize binary exists."""
    monkeypatch.setattr("soup_cli.utils.tool_paths.find_tool", lambda _name, path=None: None)
    assert _find_quantize_binary(tmp_path) is None


def test_find_quantize_binary_in_build(tmp_path: Path):
    """Should find binary in build/bin/."""
    bin_dir = tmp_path / "build" / "bin"
    bin_dir.mkdir(parents=True)
    quantize = bin_dir / "llama-quantize"
    quantize.write_text("fake binary")
    assert _find_quantize_binary(tmp_path) == quantize


def test_find_quantize_binary_on_path(tmp_path: Path, monkeypatch):
    """Should retain production discovery of a globally installed binary."""
    global_binary = tmp_path.parent / "global-bin" / "llama-quantize"
    monkeypatch.setattr(
        "soup_cli.utils.tool_paths.find_tool",
        lambda name, path=None: str(global_binary) if name == "llama-quantize" else None,
    )

    assert _find_quantize_binary(tmp_path) == global_binary


# --- Constants ---

def test_supported_formats():
    assert "gguf" in SUPPORTED_FORMATS


def test_gguf_quant_types():
    assert "q4_k_m" in GGUF_QUANT_TYPES
    assert "f16" in GGUF_QUANT_TYPES
    assert len(GGUF_QUANT_TYPES) >= 4


# --- CLI validation ---

def test_export_missing_model():
    result = runner.invoke(app, ["export", "--model", "/nonexistent"])
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


def test_export_unsupported_format(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    result = runner.invoke(
        app, ["export", "--model", str(model_dir), "--format", "safetensors"]
    )
    assert result.exit_code == 1
    assert "unsupported format" in result.output.lower()


def test_export_unsupported_quant(tmp_path: Path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    result = runner.invoke(
        app, ["export", "--model", str(model_dir), "--quant", "q2_k"]
    )
    assert result.exit_code == 1
    assert "unsupported quantization" in result.output.lower()


def test_export_adapter_no_base(tmp_path: Path):
    """LoRA adapter without detectable base model and no --base flag."""
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 64}))
    result = runner.invoke(app, ["export", "--model", str(adapter_dir)])
    assert result.exit_code == 1
    assert "base" in result.output.lower()


def test_export_help():
    result = runner.invoke(app, ["export", "--help"])
    assert result.exit_code == 0
    assert "gguf" in result.output.lower()
    assert "quant" in result.output.lower()


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    """Help text with Rich colour removed and line wraps collapsed to one space."""
    return " ".join(_ANSI_RE.sub("", text).split())


def test_export_help_output_describes_file_and_directory_outputs():
    """--output is a file for GGUF but a directory for ONNX and TensorRT (#3279)."""
    result = runner.invoke(app, ["export", "--help"])
    assert result.exit_code == 0, (result.output, repr(result.exception))
    # Rich draws the options in a box; drop the frame so a wrapped sentence reads as one line.
    out = _plain(re.sub(r"[│┌┐└┘─]", " ", result.output))
    assert "a file or a directory, depending on --format" in out, out
    assert "GGUF writes a file (default: <model-name>.<quant>.gguf)" in out, out
    assert "ONNX and TensorRT write a directory" in out, out
    assert "<model-name>_onnx" in out and "<model-name>_trt" in out, out


def test_export_help_names_every_supported_format():
    """The --format help lists every accepted format (torchao and gguf-ud were missing)."""
    result = runner.invoke(app, ["export", "--help"])
    assert result.exit_code == 0, (result.output, repr(result.exception))
    out = _plain(result.output)
    formats_line = out.split("Export format:", 1)
    assert len(formats_line) == 2, out
    # Only the --format sentence: it ends at the deprecation note's closing bracket,
    # before the next option's help (which also says "torchao").
    listed = formats_line[1].split(")", 1)[0]
    for fmt in SUPPORTED_FORMATS:
        assert re.search(rf"(?<![\w-]){re.escape(fmt)}(?![\w-])", listed), (
            f"--format help does not list {fmt!r}: {listed[:200]}"
        )


# #2003: scoring bundles must stop before the first LM-consumer operation.
@pytest.mark.parametrize("artifact_kind", ["root", "payload", "recorded-base"])
@pytest.mark.parametrize(
    "function_name, argument, first_work_line, list_input",
    [
        ("export", "model", 'if hub and hub != "hf":', False),
        ("export", "base", 'if hub and hub != "hf":', False),
        ("_export_onnx", "model_path", "from optimum.exporters.onnx import main_export", False),
        ("_export_onnx", "base", "from optimum.exporters.onnx import main_export", False),
    ],
)
def test_reward_bundle_refused_before_work(
    tmp_path,
    function_name,
    argument,
    first_work_line,
    list_input,
    artifact_kind,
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
    function = getattr(import_module("soup_cli.commands.export"), function_name)
    value = [str(root)] if list_input else str(root)
    kwargs = (
        {"model_path": tmp_path, "output": None, "base": None}
        if function_name == "_export_onnx"
        else {}
    )
    kwargs[argument] = value
    assert_reward_guard(function, kwargs, first_work_line)


def test_reward_recorded_base_refused_at_resolution(tmp_path):
    import json

    from soup_cli.commands.export import _detect_base_model
    from tests.reward_guard_helpers import assert_reward_guard

    root = tmp_path / "reward"
    root.mkdir()
    (root / "reward_model.json").write_text("broken")
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"base_model_name_or_path": str(root)}))
    assert_reward_guard(_detect_base_model, {"adapter_config_path": config}, "return base")


@pytest.fixture(scope="module")
def _export_vocab_artifacts(tmp_path_factory):
    import shutil
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    from soup_cli.config.loader import load_config_from_string
    from soup_cli.trainer.sft import SFTTrainerWrapper
    from tests._tiny_hf_models import build_llama, build_tokenizer

    root = tmp_path_factory.mktemp("export-vocab")
    outputs = {}
    with torch.random.fork_rng(devices=[]), pytest.MonkeyPatch.context() as patcher:
        patcher.chdir(root)
        patcher.setenv("HF_HUB_OFFLINE", "1")
        patcher.setenv("TRANSFORMERS_OFFLINE", "1")
        original_post_init = transformers.TrainingArguments.__post_init__

        def cpu_post_init(arguments):
            arguments.use_cpu = True
            original_post_init(arguments)

        patcher.setattr(transformers.TrainingArguments, "__post_init__", cpu_post_init)
        for tied, kind in [(False, "plain"), (False, "regular"), (True, "special")]:
            torch.manual_seed(34254)
            label = f"{kind}-{'tied' if tied else 'untied'}"
            base = root / f"base-{label}"
            tokenizer = build_tokenizer()
            tokenizer.chat_template = (
                "{% for message in messages %}{{ message['role'] + ': ' "
                "+ message['content'] + eos_token }}{% endfor %}"
            )
            base_model = build_llama(tokenizer)
            base_model.config.tie_word_embeddings = tied
            if tied:
                base_model.tie_weights()
            base_model.save_pretrained(base)
            tokenizer.save_pretrained(base)
            token = "<|export_new_token|>"
            extra = {
                "plain": "",
                "regular": f"  add_new_tokens: ['{token}']\n",
                "special": f"  new_special_tokens: ['{token}']\n",
            }[kind]
            config = load_config_from_string(
                f"base: {base.as_posix()}\nbackend: transformers\ntask: sft\n"
                "data:\n  train: unused.jsonl\n  format: chatml\n  max_length: 64\n"
                f"  train_on_responses_only: false\n{extra}"
                "training:\n  epochs: 1\n  batch_size: 1\n  gradient_accumulation_steps: 1\n"
                "  quantization: none\n  gradient_checkpointing: false\n  warmup_ratio: 0.0\n"
                "  lr: 0.01\n  save_steps: 1000\n  logging_steps: 1\n"
                "  lora: {r: 2, alpha: 4, dropout: 0.0, target_modules: [q_proj]}\n"
                f"output: {label}\n"
            )
            wrapper = SFTTrainerWrapper(config, device="cpu")
            wrapper.setup({"train": [{"messages": [
                {"role": "user", "content": "hello"},
                {"role": "assistant", "content": f"hi {token}"},
            ]}] * 2})
            wrapper.train()
            tok = wrapper.tokenizer
            inputs = tok(f"hello {token}", return_tensors="pt")
            wrapper.model.eval()
            with torch.no_grad():
                logits = wrapper.model(**inputs).logits.clone()
            outputs[label] = SimpleNamespace(
                base=base,
                adapter=root / label,
                tokenizer=tok,
                inputs=inputs,
                logits=logits,
                embedding=wrapper.model.get_input_embeddings().weight.detach().clone(),
                head=wrapper.model.get_output_embeddings().weight.detach().clone(),
                copy_dir=lambda target, src=(root / label): shutil.copytree(src, target),
            )
    return outputs


@pytest.mark.parametrize("label", ["plain-untied", "regular-untied", "special-tied"])
def test_export_merge_adapter_reconstructs_and_saves_tokenizer(
    _export_vocab_artifacts, tmp_path, monkeypatch, label,
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from soup_cli.commands.export import _merge_adapter

    saved = _export_vocab_artifacts[label]
    out_dir = tmp_path / "merged"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    _merge_adapter(str(saved.adapter), str(saved.base), str(out_dir))

    reloaded_tok = AutoTokenizer.from_pretrained(out_dir)
    reloaded_model = AutoModelForCausalLM.from_pretrained(out_dir).eval()
    assert reloaded_tok.get_vocab() == saved.tokenizer.get_vocab()
    assert reloaded_tok.all_special_tokens == saved.tokenizer.all_special_tokens
    assert torch.equal(
        reloaded_model.get_input_embeddings().weight, saved.embedding.to(torch.float16),
    )
    assert torch.equal(
        reloaded_model.get_output_embeddings().weight, saved.head.to(torch.float16),
    )
    with torch.no_grad():
        torch.testing.assert_close(
            reloaded_model(**saved.inputs).logits,
            saved.logits.to(reloaded_model.dtype),
            atol=1e-2,
            rtol=1e-2,
        )


def test_export_merge_adapter_refuses_incomplete_vocab_without_output(
    _export_vocab_artifacts, tmp_path, monkeypatch,
):
    from unittest.mock import Mock

    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    from soup_cli.commands.export import _merge_adapter

    saved = _export_vocab_artifacts["regular-untied"]
    broken = tmp_path / "broken-adapter"
    saved.copy_dir(broken)
    weights_path = broken / "adapter_model.safetensors"
    save_file(
        {name: val for name, val in load_file(str(weights_path)).items() if "lm_head" not in name},
        str(weights_path),
    )
    out_dir = tmp_path / "should-not-exist"
    attach = Mock(side_effect=AssertionError("incomplete vocab must not reach PeftModel"))
    monkeypatch.setattr(PeftModel, "from_pretrained", attach)
    with pytest.raises(ValueError, match="missing its saved head"):
        _merge_adapter(str(broken), str(saved.base), str(out_dir))
    attach.assert_not_called()
    assert not out_dir.exists()
