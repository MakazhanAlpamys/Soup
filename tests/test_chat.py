"""Tests for soup chat command."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands.chat import _detect_base_model

runner = CliRunner()


def test_chat_missing_model_path():
    """Chat with nonexistent path should fail."""
    result = runner.invoke(app, ["chat", "--model", "/nonexistent/path"])
    assert result.exit_code == 1


def test_detect_base_model_valid(tmp_path: Path):
    """Should read base_model_name_or_path from adapter_config.json."""
    config_path = tmp_path / "adapter_config.json"
    config_path.write_text(json.dumps({
        "base_model_name_or_path": "meta-llama/Llama-3.1-8B-Instruct",
        "r": 64,
        "lora_alpha": 16,
    }))
    result = _detect_base_model(config_path)
    assert result == "meta-llama/Llama-3.1-8B-Instruct"


def test_detect_base_model_missing_key(tmp_path: Path):
    """Should return None if base_model_name_or_path is missing."""
    config_path = tmp_path / "adapter_config.json"
    config_path.write_text(json.dumps({"r": 64}))
    result = _detect_base_model(config_path)
    assert result is None


def test_detect_base_model_invalid_json(tmp_path: Path):
    """Should return None for malformed JSON."""
    config_path = tmp_path / "adapter_config.json"
    config_path.write_text("not valid json {{{")
    result = _detect_base_model(config_path)
    assert result is None


def test_detect_base_model_missing_file(tmp_path: Path):
    """Should return None for nonexistent file."""
    config_path = tmp_path / "nonexistent.json"
    result = _detect_base_model(config_path)
    assert result is None


def test_chat_adapter_without_base_model(tmp_path: Path):
    """Chat with adapter that has no base model info should fail."""
    # Create fake adapter directory with adapter_config.json but no base model
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    config = adapter_dir / "adapter_config.json"
    config.write_text(json.dumps({"r": 64}))

    result = runner.invoke(app, ["chat", "--model", str(adapter_dir)])
    assert result.exit_code == 1
    assert "Cannot detect base model" in result.output


def test_chat_non_adapter_directory(tmp_path: Path):
    """Chat with directory that has no adapter_config.json skips base model detection."""
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    # No adapter_config.json → not an adapter, will try to load directly
    # This will fail because there's no actual model, but it should get past validation
    result = runner.invoke(app, ["chat", "--model", str(model_dir)])
    # Should fail during model loading, not during validation
    assert result.exit_code == 1


# #2003: scoring bundles must stop before the first LM-consumer operation.
@pytest.mark.parametrize("backend", ["transformers", "mlx"])
@pytest.mark.parametrize("artifact_kind", ["root", "payload", "recorded-base"])
@pytest.mark.parametrize(
    "function_name, argument, first_work_line, list_input",
    [
        ("chat", "model", "from soup_cli.utils.mlx_generation import "
         "reject_native_adapter, validate_native_options", False),
        ("chat", "base_model", "from soup_cli.utils.mlx_generation import "
         "reject_native_adapter, validate_native_options", False),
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
    function = getattr(import_module("soup_cli.commands.chat"), function_name)
    value = [str(root)] if list_input else str(root)
    kwargs = {"backend": backend}
    kwargs[argument] = value
    assert_reward_guard(function, kwargs, first_work_line)


def test_reward_recorded_base_refused_at_resolution(tmp_path):
    import json

    from soup_cli.commands.chat import _detect_base_model
    from tests.reward_guard_helpers import assert_reward_guard

    root = tmp_path / "reward"
    root.mkdir()
    (root / "reward_model.json").write_text("broken")
    config = tmp_path / "adapter_config.json"
    config.write_text(json.dumps({"base_model_name_or_path": str(root)}))
    assert_reward_guard(_detect_base_model, {"adapter_config_path": config}, "return base")


@pytest.fixture(scope="module")
def _chat_vocab_artifacts(tmp_path_factory):
    import shutil
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    from soup_cli.config.loader import load_config_from_string
    from soup_cli.trainer.sft import SFTTrainerWrapper
    from tests._tiny_hf_models import build_llama, build_tokenizer

    root = tmp_path_factory.mktemp("chat-vocab")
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
            torch.manual_seed(34251)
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
            token = "<|chat_new_token|>"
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
                token=token,
                tied=tied,
                copy_dir=lambda target, src=(root / label): shutil.copytree(src, target),
            )
    return outputs


@pytest.mark.parametrize("label", ["plain-untied", "regular-untied", "special-tied"])
def test_chat_load_model_restores_vocab_and_weights(
    _chat_vocab_artifacts, tmp_path, monkeypatch, label,
):
    import torch

    from soup_cli.commands.chat import _load_model

    saved = _chat_vocab_artifacts[label]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model, tokenizer = _load_model(
        str(saved.adapter), str(saved.base), is_adapter=True, device="cpu",
    )
    assert tokenizer.get_vocab() == saved.tokenizer.get_vocab()
    assert tokenizer.all_special_tokens == saved.tokenizer.all_special_tokens
    assert torch.equal(model.get_input_embeddings().weight, saved.embedding)
    assert torch.equal(model.get_output_embeddings().weight, saved.head)
    with torch.no_grad():
        torch.testing.assert_close(model(**saved.inputs).logits, saved.logits)


def test_chat_load_model_refuses_corrupt_vocab_before_peft(
    _chat_vocab_artifacts, tmp_path, monkeypatch,
):
    from unittest.mock import Mock

    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    from soup_cli.commands.chat import _load_model

    saved = _chat_vocab_artifacts["regular-untied"]
    broken = tmp_path / "broken-adapter"
    saved.copy_dir(broken)
    weights_path = broken / "adapter_model.safetensors"
    save_file(
        {name: val for name, val in load_file(str(weights_path)).items() if "lm_head" not in name},
        str(weights_path),
    )
    attach = Mock(side_effect=AssertionError("corrupt vocab must not reach PeftModel"))
    monkeypatch.setattr(PeftModel, "from_pretrained", attach)
    with pytest.raises(ValueError, match="missing its saved head"):
        _load_model(str(broken), str(saved.base), is_adapter=True, device="cpu")
    attach.assert_not_called()
