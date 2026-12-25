"""Tests for data augmentation (Part F of v0.25.0)."""

import json

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

runner = CliRunner()


# ---------------------------------------------------------------------------
# Strategy unit tests (with a mocked provider)
# ---------------------------------------------------------------------------

class FakeProvider:
    """Deterministic fake LLM provider for testing."""

    def __init__(self):
        self.calls = 0

    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        self.calls += 1
        return f"rewritten-{self.calls}"


class TestAugmentStrategies:
    def test_rephrase_basic(self):
        from soup_cli.data.augment import augment_rephrase

        examples = [
            {"instruction": "What is Python?", "output": "Python is a language."},
        ]
        provider = FakeProvider()
        augmented = augment_rephrase(examples, provider=provider, count=2)
        # 1 original × 2 count × 2 string fields (instruction + output) = 4 provider calls
        assert provider.calls == 4
        # 1 original → 2 new augmentations
        assert len(augmented) == 2
        for row in augmented:
            assert "instruction" in row or "output" in row

    def test_translate_produces_langs(self):
        from soup_cli.data.augment import augment_translate

        examples = [
            {"instruction": "Hello", "output": "Hi"},
        ]
        provider = FakeProvider()
        augmented = augment_translate(
            examples, provider=provider, languages=["ru", "zh"]
        )
        # 1 example × 2 languages × 2 string fields = 4 provider calls
        assert provider.calls == 4
        assert len(augmented) == 2

    def test_style_produces_styles(self):
        from soup_cli.data.augment import augment_style

        examples = [
            {
                "instruction": "Explain recursion.",
                "output": "It's when a function calls itself.",
            },
        ]
        provider = FakeProvider()
        augmented = augment_style(
            examples, provider=provider, styles=["formal", "casual"]
        )
        # 1 example × 2 styles × 2 string fields = 4 provider calls
        assert provider.calls == 4
        assert len(augmented) == 2

    def test_count_cap_enforced(self):
        """count > 10 is rejected at strategy level (not just CLI)."""
        from soup_cli.data.augment import augment_rephrase

        examples = [{"instruction": "x", "output": "y"}]
        provider = FakeProvider()
        with pytest.raises(ValueError):
            augment_rephrase(examples, provider=provider, count=11)

    def test_empty_examples_returns_empty(self):
        from soup_cli.data.augment import (
            augment_rephrase,
            augment_style,
            augment_translate,
        )

        provider = FakeProvider()
        assert augment_rephrase([], provider=provider, count=2) == []
        assert augment_translate([], provider=provider, languages=["ru"]) == []
        assert augment_style([], provider=provider, styles=["formal"]) == []
        assert provider.calls == 0

    def test_translate_empty_languages_rejected(self):
        from soup_cli.data.augment import augment_translate

        with pytest.raises(ValueError):
            augment_translate([{"x": "y"}], provider=FakeProvider(), languages=[])

    def test_style_empty_styles_rejected(self):
        from soup_cli.data.augment import augment_style

        with pytest.raises(ValueError):
            augment_style([{"x": "y"}], provider=FakeProvider(), styles=[])

    def test_provider_exception_drops_row_and_counts_failure(self):
        """A failing provider call drops the row instead of writing an
        unrewritten/empty field, and is counted in ``stats`` (#1274)."""
        from soup_cli.data.augment import augment_rephrase
        from soup_cli.utils.data_forge import ForgeJudgeStats

        class FailingProvider:
            def generate(self, prompt: str, max_tokens: int = 512) -> str:
                raise RuntimeError("provider down")

        stats = ForgeJudgeStats()
        augmented = augment_rephrase(
            [{"instruction": "x"}], provider=FailingProvider(), count=1, stats=stats,
        )
        assert augmented == []
        assert (stats.calls, stats.failures) == (1, 1)
        assert stats.first_error == "provider down"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

class TestAugmentCLI:
    def _write_data(self, tmp_path):
        rows = [
            {"instruction": f"q{i}", "output": f"a{i}"} for i in range(3)
        ]
        path = tmp_path / "data.jsonl"
        path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        return path

    def test_augment_help(self):
        result = runner.invoke(app, ["data", "augment", "--help"])
        assert result.exit_code == 0
        assert "augment" in result.output.lower()

    def test_augment_missing_file(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, [
            "data", "augment",
            "--input", "nonexistent.jsonl",
            "--output", "out.jsonl",
            "--strategy", "rephrase",
            "--provider", "ollama",
        ])
        assert result.exit_code != 0

    def test_augment_count_cap(self, tmp_path, monkeypatch):
        """CLI rejects count > 10."""
        monkeypatch.chdir(tmp_path)
        path = self._write_data(tmp_path)
        result = runner.invoke(app, [
            "data", "augment",
            "--input", str(path.name),
            "--output", "out.jsonl",
            "--strategy", "rephrase",
            "--count", "15",
            "--provider", "ollama",
        ])
        assert result.exit_code != 0

    def test_input_path_traversal_blocked(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        result = runner.invoke(app, [
            "data", "augment",
            "--input", "../../../etc/passwd",
            "--output", "out.jsonl",
            "--strategy", "rephrase",
            "--provider", "ollama",
        ])
        assert result.exit_code != 0

    def test_output_path_traversal_blocked(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        path = self._write_data(tmp_path)
        result = runner.invoke(app, [
            "data", "augment",
            "--input", str(path.name),
            "--output", "../../evil.jsonl",
            "--strategy", "rephrase",
            "--provider", "ollama",
        ])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Strategy validation
# ---------------------------------------------------------------------------

class TestStrategyValidation:
    def test_unknown_strategy(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        path = tmp_path / "data.jsonl"
        path.write_text('{"instruction": "x", "output": "y"}\n', encoding="utf-8")
        result = runner.invoke(app, [
            "data", "augment",
            "--input", str(path.name),
            "--output", "out.jsonl",
            "--strategy", "bogus",
            "--provider", "ollama",
        ])
        assert result.exit_code != 0


# ---------------------------------------------------------------------------
# Provider pacing (--requests-per-minute)
# ---------------------------------------------------------------------------

class TestAugmentProviderPacing:
    """`--requests-per-minute` must pace provider calls, as in `data generate`.

    The option was accepted and never applied: `_load_augment_provider`
    ignored `rpm`, so a run could hammer the provider without any pacing.
    """

    def test_two_requests_at_60rpm_are_at_least_one_second_apart(self):
        from soup_cli.commands.data import _AugmentProvider

        now = 0.0
        seen: list[float] = []

        def fake_clock() -> float:
            return now

        def fake_sleep(seconds: float) -> None:
            nonlocal now
            now += seconds

        def fake_fn(prompt: str) -> dict[str, str]:
            seen.append(fake_clock())
            return {"text": "ok"}

        provider = _AugmentProvider(
            fake_fn, requests_per_minute=60, clock=fake_clock, sleep=fake_sleep
        )
        provider.generate("one")
        provider.generate("two")

        assert len(seen) == 2
        assert seen[1] - seen[0] >= 1.0

    def test_no_delay_once_the_interval_has_elapsed(self):
        from soup_cli.commands.data import _AugmentProvider

        now = 0.0
        sleeps: list[float] = []

        def fake_clock() -> float:
            return now

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        provider = _AugmentProvider(
            lambda prompt: {"text": "ok"},
            requests_per_minute=60,
            clock=fake_clock,
            sleep=fake_sleep,
        )
        provider.generate("one")
        now = 5.0
        provider.generate("two")

        assert sleeps == []

    def test_load_augment_provider_passes_rpm_through(self, monkeypatch):
        from soup_cli.commands.data import _load_augment_provider

        now = 0.0
        seen: list[float] = []

        def fake_clock() -> float:
            return now

        def fake_sleep(seconds: float) -> None:
            nonlocal now
            now += seconds

        def fake_fn(prompt: str) -> dict[str, str]:
            seen.append(fake_clock())
            return {"text": "ok"}

        monkeypatch.setattr(
            "soup_cli.utils.data_forge.make_judge_provider_fn",
            lambda provider, **kwargs: fake_fn,
        )
        provider = _load_augment_provider(
            "ollama", 60, clock=fake_clock, sleep=fake_sleep
        )
        provider.generate("one")
        provider.generate("two")

        assert len(seen) == 2
        assert seen[1] - seen[0] >= 1.0


# ---------------------------------------------------------------------------
# String classification labels are preserved (#3725)
# ---------------------------------------------------------------------------

class TestAugmentPreservesStringLabel:
    """`data augment` must not rewrite a classification row's ``label``.

    The shared flat-row rewrite sent every non-empty string to the
    provider, so ``--strategy translate --lang fr`` turned the label
    ``"positive"`` into ``"positif"`` and the augmented row then failed
    validation against the original vocabulary. Only the sample text is
    rewritten; the label keeps the row's class.
    """

    class TranslationStub:
        """Deterministic local stand-in for a translate provider."""

        def __init__(self):
            self.inputs: list[str] = []

        def generate(self, prompt: str) -> str:
            text = prompt.split("\n\n", 1)[1]
            self.inputs.append(text)
            return {
                "This movie is delightful.": "Ce film est délicieux.",
                "positive": "positif",
            }[text]

    def _run_augment(self, tmp_path, monkeypatch, label):
        from soup_cli.config.schema import SoupConfig
        from soup_cli.trainer.classifier import (
            validate_classification_dataset,
        )

        monkeypatch.chdir(tmp_path)
        row = {"text": "This movie is delightful.", "label": label}
        (tmp_path / "in.jsonl").write_text(
            json.dumps(row) + "\n", encoding="utf-8"
        )
        config = SoupConfig(
            base="fixture/base", task="classifier",
            data={"train": "in.jsonl"},
            training={"quantization": "none", "num_labels": 2,
                      "label_names": ["negative", "positive"]},
        )
        validate_classification_dataset(config, {"train": [row]})
        provider = self.TranslationStub()
        monkeypatch.setattr(
            "soup_cli.commands.data._load_augment_provider",
            lambda *args, **kwargs: provider,
        )
        result = runner.invoke(app, [
            "--no-audit-log", "--no-telemetry", "data", "augment",
            "--input", "in.jsonl", "--output", "out.jsonl",
            "--strategy", "translate", "--lang", "fr",
        ])
        assert result.exit_code == 0, result.output
        rows = [
            json.loads(line)
            for line in (tmp_path / "out.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 2 and rows[0] == row
        assert rows[1]["text"] == "Ce film est délicieux."
        return config, provider, rows

    def test_translate_keeps_string_label(self, tmp_path, monkeypatch):
        from soup_cli.trainer.classifier import (
            validate_classification_dataset,
        )

        config, provider, rows = self._run_augment(
            tmp_path, monkeypatch, "positive"
        )
        # The provider only ever sees the sample text, never the label.
        assert provider.inputs == ["This movie is delightful."]
        assert rows[1]["label"] == "positive"
        # The augmented dataset validates against the original vocabulary.
        validate_classification_dataset(config, {"train": rows})

    def test_translate_keeps_integer_label(self, tmp_path, monkeypatch):
        from soup_cli.trainer.classifier import (
            validate_classification_dataset,
        )

        config, provider, rows = self._run_augment(tmp_path, monkeypatch, 1)
        assert provider.inputs == ["This movie is delightful."]
        assert rows[1]["label"] == 1
        validate_classification_dataset(config, {"train": rows})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
