"""Tests for soup diff — model comparison command."""

import json
from unittest.mock import patch

import pytest

from tests.conftest import make_cli_runner, strip_ansi


def _plain(output: str) -> str:
    return " ".join(strip_ansi(output).split())


@pytest.mark.parametrize('field', ['model_a', 'model_b', 'base_a', 'base_b'])
def test_reward_model_diff_refused_before_device_or_prompt_work(tmp_path, field):
    from soup_cli.commands.diff import diff
    from tests.reward_guard_helpers import assert_reward_guard

    root = tmp_path / 'reward'
    root.mkdir()
    (root / 'reward_model.json').write_text('broken')
    kwargs = dict(model_a='ordinary-a', model_b='ordinary-b', base_a=None, base_b=None)
    kwargs[field] = str(root)
    assert_reward_guard(diff, kwargs, 'path_a = Path(model_a)')


@pytest.mark.parametrize('field', ['model_path', 'base_model', 'metadata'])
def test_reward_diff_loader_refused_before_heavy_imports(tmp_path, field):
    from soup_cli.commands.diff import _load_model
    from tests.reward_guard_helpers import assert_reward_guard

    root = tmp_path / 'reward'
    root.mkdir()
    (root / 'reward_model.json').write_text('broken')
    kwargs = dict(model_path='ordinary', base_model=None, device='cpu')
    if field == 'metadata':
        adapter = tmp_path / 'adapter'
        adapter.mkdir()
        (adapter / 'adapter_config.json').write_text(json.dumps({'model': str(root)}))
        kwargs['model_path'] = str(adapter)
    else:
        kwargs[field] = str(root)
    assert_reward_guard(
        _load_model, kwargs, 'from transformers import AutoModelForCausalLM, AutoTokenizer',
    )


def test_ordinary_diff_models_reach_existing_work():
    from soup_cli.commands.diff import _load_model, diff
    from tests.reward_guard_helpers import assert_reward_guard

    assert_reward_guard(diff, dict(model_a='ordinary-a', model_b='ordinary-b'),
                        'path_a = Path(model_a)', refused=False)
    assert_reward_guard(
        _load_model, dict(model_path='ordinary', base_model=None, device='cpu'),
        'from transformers import AutoModelForCausalLM, AutoTokenizer', refused=False,
    )


class TestCollectPrompts:
    """Test prompt collection from files and arguments."""

    def test_collect_from_text_file(self, tmp_path):
        """Should read plain text prompts from a file."""
        from soup_cli.commands.diff import _collect_prompts

        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("What is AI?\nExplain gravity.\nHello world.\n")

        result = _collect_prompts(str(prompts_file), None)
        assert len(result) == 3
        assert result[0] == "What is AI?"
        assert result[1] == "Explain gravity."

    def test_collect_from_jsonl_file(self, tmp_path):
        """Should read prompts from JSONL with 'prompt' field."""
        from soup_cli.commands.diff import _collect_prompts

        prompts_file = tmp_path / "prompts.jsonl"
        lines = [
            json.dumps({"prompt": "What is AI?"}),
            json.dumps({"prompt": "Explain gravity."}),
        ]
        prompts_file.write_text("\n".join(lines))

        result = _collect_prompts(str(prompts_file), None)
        assert len(result) == 2
        assert result[0] == "What is AI?"

    def test_collect_from_args(self):
        """Should collect prompts from CLI arguments."""
        from soup_cli.commands.diff import _collect_prompts

        result = _collect_prompts(None, ["Hello!", "How are you?"])
        assert len(result) == 2
        assert result[0] == "Hello!"

    def test_collect_combined(self, tmp_path):
        """Should combine prompts from file and args."""
        from soup_cli.commands.diff import _collect_prompts

        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("From file\n")

        result = _collect_prompts(str(prompts_file), ["From args"])
        assert len(result) == 2

    def test_collect_empty(self):
        """Should return empty list if no prompts."""
        from soup_cli.commands.diff import _collect_prompts

        result = _collect_prompts(None, None)
        assert result == []

    def test_collect_skips_empty_lines(self, tmp_path):
        """Should skip empty lines in prompt files."""
        from soup_cli.commands.diff import _collect_prompts

        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("Line one\n\n\nLine two\n\n")

        result = _collect_prompts(str(prompts_file), None)
        assert len(result) == 2

    def test_collect_from_jsonl_with_utf8_bom(self, tmp_path):
        """Should parse JSONL prompts even when file starts with a UTF-8 BOM."""
        from soup_cli.commands.diff import _collect_prompts

        prompts_file = tmp_path / "prompts_bom.jsonl"
        content = json.dumps({"prompt": "Prompt with BOM"}) + "\n"
        prompts_file.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

        result = _collect_prompts(str(prompts_file), None)
        assert result == ["Prompt with BOM"]

    def test_collect_from_missing_file_or_directory(self, tmp_path):
        """Should return empty list for missing file or directory."""
        from soup_cli.commands.diff import _collect_prompts

        assert _collect_prompts(str(tmp_path / "missing.jsonl"), None) == []
        assert _collect_prompts(str(tmp_path), None) == []


class TestComputeMetrics:
    """Test comparison metrics computation."""

    def test_identical_responses(self):
        """Identical responses should have 100% overlap."""
        from soup_cli.commands.diff import _compute_metrics

        metrics = _compute_metrics("hello world", "hello world")
        assert metrics["word_overlap"] == pytest.approx(1.0)
        assert metrics["len_a"] == metrics["len_b"]

    def test_completely_different(self):
        """Completely different responses should have 0% overlap."""
        from soup_cli.commands.diff import _compute_metrics

        metrics = _compute_metrics("hello world", "foo bar")
        assert metrics["word_overlap"] == pytest.approx(0.0)

    def test_partial_overlap(self):
        """Partial overlap should be between 0 and 1."""
        from soup_cli.commands.diff import _compute_metrics

        metrics = _compute_metrics("hello world today", "hello world tomorrow")
        assert 0 < metrics["word_overlap"] < 1

    def test_empty_responses(self):
        """Empty responses should not crash."""
        from soup_cli.commands.diff import _compute_metrics

        metrics = _compute_metrics("", "")
        assert metrics["len_a"] == 0
        assert metrics["len_b"] == 0
        assert metrics["word_overlap"] == pytest.approx(0.0)

    def test_one_empty(self):
        """One empty response should have 0% overlap."""
        from soup_cli.commands.diff import _compute_metrics

        metrics = _compute_metrics("hello world", "")
        assert metrics["word_overlap"] == pytest.approx(0.0)

    def test_word_counts(self):
        """Should correctly count words."""
        from soup_cli.commands.diff import _compute_metrics

        metrics = _compute_metrics("one two three", "a b")
        assert metrics["words_a"] == 3
        assert metrics["words_b"] == 2


class TestDisplaySummary:
    """Test summary display."""

    def test_display_summary_no_crash(self):
        """Display summary should not crash with valid data."""
        from soup_cli.commands.diff import _display_summary

        results = [
            {
                "prompt": "test",
                "response_a": "hello",
                "response_b": "world",
                "metrics": {
                    "len_a": 5, "len_b": 5,
                    "words_a": 1, "words_b": 1,
                    "word_overlap": 0.0,
                },
            }
        ]
        # Should not raise
        _display_summary(results, "model_a", "model_b")

    def test_display_summary_empty(self):
        """Display summary should handle empty results."""
        from soup_cli.commands.diff import _display_summary

        _display_summary([], "model_a", "model_b")


class TestDiffCLI:
    """Test diff CLI command."""

    def test_model_a_not_found(self):
        """Should fail if model A doesn't exist."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        runner = CliRunner()
        result = runner.invoke(app, [
            "diff",
            "--model-a", "/nonexistent/model_a",
            "--model-b", ".",
            "--prompt", "test",
        ])
        assert result.exit_code != 0

    def test_model_b_not_found(self, tmp_path):
        """Should fail if model B doesn't exist."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        runner = CliRunner()
        result = runner.invoke(app, [
            "diff",
            "--model-a", str(tmp_path),
            "--model-b", "/nonexistent/model_b",
            "--prompt", "test",
        ])
        assert result.exit_code != 0

    def test_no_prompts_error(self, tmp_path):
        """Should fail if no prompts provided."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        runner = CliRunner()
        result = runner.invoke(app, [
            "diff",
            "--model-a", str(tmp_path),
            "--model-b", str(tmp_path),
        ])
        assert result.exit_code != 0

    def test_prompts_file_not_found(self, tmp_path, monkeypatch):
        """Should exit 1 with full message before Diff Plan when prompts file is missing."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        monkeypatch.chdir(tmp_path)

        with patch(
            "soup_cli.commands.diff._load_model",
            side_effect=AssertionError("_load_model should not be called"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "missing.jsonl",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 1
        assert plain == "Prompts file not found: missing.jsonl"
        assert "Diff Plan" not in plain

    def test_prompts_file_not_found_with_prompt_option(self, tmp_path, monkeypatch):
        """Should refuse missing --prompts even when --prompt is also supplied."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        monkeypatch.chdir(tmp_path)

        with patch(
            "soup_cli.commands.diff._load_model",
            side_effect=AssertionError("_load_model should not be called"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "missing.jsonl",
                "--prompt", "hello",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 1
        assert plain == "Prompts file not found: missing.jsonl"
        assert "Diff Plan" not in plain

    def test_prompts_is_directory_error(self, tmp_path, monkeypatch):
        """Should exit 1 cleanly when --prompts points to a directory."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        prompts_dir = tmp_path / "prompts_dir"
        model_a.mkdir()
        model_b.mkdir()
        prompts_dir.mkdir()
        monkeypatch.chdir(tmp_path)

        with patch(
            "soup_cli.commands.diff._load_model",
            side_effect=AssertionError("_load_model should not be called"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "prompts_dir",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 1
        assert plain == "Prompts path is not a file: prompts_dir"
        assert "Diff Plan" not in plain

    def test_prompts_file_empty_error(self, tmp_path, monkeypatch):
        """Should exit 1 with full message when --prompts file yields no rows."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        (tmp_path / "empty.jsonl").write_text("\n   \n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        with patch(
            "soup_cli.commands.diff._load_model",
            side_effect=AssertionError("_load_model should not be called"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "empty.jsonl",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 1
        assert plain == "No prompts found in file: empty.jsonl"
        assert "Diff Plan" not in plain

    def test_prompts_file_empty_with_prompt_option_error(self, tmp_path, monkeypatch):
        """Should refuse an empty --prompts file even when --prompt is also supplied."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        (tmp_path / "empty.jsonl").write_text("", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        with patch(
            "soup_cli.commands.diff._load_model",
            side_effect=AssertionError("_load_model should not be called"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "empty.jsonl",
                "--prompt", "hello",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 1
        assert plain == "No prompts found in file: empty.jsonl"
        assert "Diff Plan" not in plain

    def test_prompts_file_non_utf8_error(self, tmp_path, monkeypatch):
        """Should exit 1 with a named message when --prompts file is not valid UTF-8."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        (tmp_path / "bad.jsonl").write_bytes(b"\xff\xfe\x00not utf-8\n")
        monkeypatch.chdir(tmp_path)

        with patch(
            "soup_cli.commands.diff._load_model",
            side_effect=AssertionError("_load_model should not be called"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "bad.jsonl",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 1
        assert plain == (
            "Cannot read prompts file bad.jsonl: "
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"
        )
        assert "Diff Plan" not in plain

    def test_prompts_file_unreadable_os_error(self, tmp_path, monkeypatch):
        """Should exit 1 with a named message when reading --prompts raises OSError."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        (tmp_path / "locked.jsonl").write_text("hi\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        with (
            patch(
                "soup_cli.commands.diff._collect_prompts",
                side_effect=PermissionError("Permission denied"),
            ),
            patch(
                "soup_cli.commands.diff._load_model",
                side_effect=AssertionError("_load_model should not be called"),
            ),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "locked.jsonl",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 1
        assert plain == "Cannot read prompts file locked.jsonl: Permission denied"
        assert "Diff Plan" not in plain

    @pytest.mark.parametrize(
        "output_name",
        [
            "prompts",
            "relative_alias",
            pytest.param("hardlink", marks=pytest.mark.requires_hardlink),
        ],
    )
    def test_output_cannot_overwrite_prompts(self, tmp_path, monkeypatch, output_name):
        from soup_cli.cli import app

        monkeypatch.chdir(tmp_path)
        prompt_file = tmp_path / "[saved].jsonl"
        original = b'{"prompt":"Hello","source":"keep this metadata"}\n'
        prompt_file.write_bytes(original)
        output = prompt_file.name
        if output_name == "relative_alias":
            output = f"./{prompt_file.name}"
        elif output_name == "hardlink":
            alias = tmp_path / "output.jsonl"
            alias.hardlink_to(prompt_file)
            output = alias.name

        with (
            patch("soup_cli.commands.diff._load_model", return_value=(None, None)) as load_model,
            patch("soup_cli.commands.diff._generate", return_value="stub reply"),
        ):
            result = make_cli_runner().invoke(app, [
                "diff",
                "--model-a", ".",
                "--model-b", ".",
                "--prompts", prompt_file.name,
                "--device", "cpu",
                "--output", output,
            ])

        assert prompt_file.read_bytes() == original
        assert result.exit_code == 1
        plain = _plain(result.stdout)
        assert "--output" in plain
        assert "same file as --prompts" in plain
        assert "[saved].jsonl" in plain
        load_model.assert_not_called()

    def test_prompts_file_with_utf8_bom_cli(self, tmp_path, monkeypatch):
        """BOM-prefixed JSONL row must come out as prompt text, not raw JSON line."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        bom_file = tmp_path / "bom.jsonl"
        bom_file.write_bytes(
            b"\xef\xbb\xbf" + json.dumps({"prompt": "Hello BOM prompt"}).encode("utf-8") + b"\n"
        )
        monkeypatch.chdir(tmp_path)

        with (
            patch("soup_cli.commands.diff._load_model", return_value=(None, None)),
            patch("soup_cli.commands.diff._generate", return_value="stub reply"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "bom.jsonl",
                "--device", "cpu",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 0, plain
        assert "Prompts: 1" in plain
        assert "Hello BOM prompt" in plain
        assert '"prompt"' not in plain

    def test_prompts_file_combined_with_prompt_option_cli(self, tmp_path, monkeypatch):
        """Both --prompts file rows and inline --prompt values reach Diff Plan and output."""
        from typer.testing import CliRunner

        from soup_cli.cli import app

        model_a = tmp_path / "model_a"
        model_b = tmp_path / "model_b"
        model_a.mkdir()
        model_b.mkdir()
        prompts_file = tmp_path / "prompts.txt"
        prompts_file.write_text("From file prompt\n", encoding="utf-8")
        monkeypatch.chdir(tmp_path)

        with (
            patch("soup_cli.commands.diff._load_model", return_value=(None, None)),
            patch("soup_cli.commands.diff._generate", return_value="stub reply"),
        ):
            result = CliRunner().invoke(app, [
                "diff",
                "--model-a", str(model_a),
                "--model-b", str(model_b),
                "--prompts", "prompts.txt",
                "--prompt", "From inline prompt",
                "--device", "cpu",
                "--output", "results.jsonl",
            ])
        plain = _plain(result.output)
        assert result.exit_code == 0, plain
        assert "Prompts: 2" in plain
        assert "From file prompt" in plain
        assert "From inline prompt" in plain
        assert prompts_file.read_text(encoding="utf-8") == "From file prompt\n"
        rows = (tmp_path / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert [json.loads(row)["prompt"] for row in rows] == [
            "From file prompt", "From inline prompt",
        ]


@pytest.fixture(scope="module")
def _diff_vocab_artifacts(tmp_path_factory):
    import shutil
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    pytest.importorskip("trl")
    from soup_cli.config.loader import load_config_from_string
    from soup_cli.trainer.sft import SFTTrainerWrapper
    from tests._tiny_hf_models import build_llama, build_tokenizer

    root = tmp_path_factory.mktemp("diff-vocab")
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
        for kind in ("plain", "regular", "special"):
            torch.manual_seed(34252)
            base = root / f"base-{kind}"
            tokenizer = build_tokenizer()
            tokenizer.chat_template = (
                "{% for message in messages %}{{ message['role'] + ': ' "
                "+ message['content'] + eos_token }}{% endfor %}"
            )
            base_model = build_llama(tokenizer)
            base_model.save_pretrained(base)
            tokenizer.save_pretrained(base)
            token = "<|diff_new_token|>"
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
                f"output: {kind}\n"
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
            outputs[kind] = SimpleNamespace(
                base=base,
                adapter=root / kind,
                tokenizer=tok,
                inputs=inputs,
                logits=logits,
                embedding=wrapper.model.get_input_embeddings().weight.detach().clone(),
                head=wrapper.model.get_output_embeddings().weight.detach().clone(),
                copy_dir=lambda target, src=(root / kind): shutil.copytree(src, target),
            )
    return outputs


@pytest.mark.parametrize("kind", ["plain", "regular", "special"])
def test_diff_load_model_restores_vocab_and_weights(
    _diff_vocab_artifacts, tmp_path, monkeypatch, kind,
):
    import torch

    from soup_cli.commands.diff import _load_model

    saved = _diff_vocab_artifacts[kind]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model, tokenizer = _load_model(str(saved.adapter), str(saved.base), "cpu")
    assert tokenizer.get_vocab() == saved.tokenizer.get_vocab()
    assert tokenizer.all_special_tokens == saved.tokenizer.all_special_tokens
    assert torch.equal(model.get_input_embeddings().weight, saved.embedding)
    assert torch.equal(model.get_output_embeddings().weight, saved.head)
    with torch.no_grad():
        torch.testing.assert_close(model(**saved.inputs).logits, saved.logits)


def test_diff_load_model_refuses_corrupt_vocab_before_peft(
    _diff_vocab_artifacts, tmp_path, monkeypatch,
):
    from unittest.mock import Mock

    from peft import PeftModel
    from safetensors.torch import load_file, save_file

    from soup_cli.commands.diff import _load_model

    saved = _diff_vocab_artifacts["regular"]
    broken = tmp_path / "broken-adapter"
    saved.copy_dir(broken)
    weights_path = broken / "adapter_model.safetensors"
    save_file(
        {
            name: val
            for name, val in load_file(str(weights_path)).items()
            if "embed_tokens" not in name
        },
        str(weights_path),
    )
    attach = Mock(side_effect=AssertionError("corrupt vocab must not reach PeftModel"))
    monkeypatch.setattr(PeftModel, "from_pretrained", attach)
    with pytest.raises(ValueError, match="missing its saved embedding"):
        _load_model(str(broken), str(saved.base), "cpu")
    attach.assert_not_called()
