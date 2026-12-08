"""Tests for data augmentation (Part F of v0.25.0)."""

import json

import pytest
from typer.testing import CliRunner

from tests.conftest import strip_ansi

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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


# ---------------------------------------------------------------------------
# #3708: chat rows (messages / conversations) rewrite turn by turn
# ---------------------------------------------------------------------------

class TestChatRowRewrite:
    CHATML_ROW = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
    }

    def test_rephrase_chatml_turn_by_turn(self):
        from soup_cli.data.augment import augment_rephrase

        provider = FakeProvider()
        augmented = augment_rephrase([self.CHATML_ROW], provider, count=2)
        assert len(augmented) == 2
        # 2 variants × 2 turns = 4 provider calls
        assert provider.calls == 4
        for row in augmented:
            assert [t["role"] for t in row["messages"]] == ["user", "assistant"]
            for turn in row["messages"]:
                assert turn["content"].startswith("rewritten-")

    def test_rephrase_sharegpt_conversations(self):
        from soup_cli.data.augment import augment_rephrase

        row = {
            "conversations": [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello!"},
            ]
        }
        provider = FakeProvider()
        augmented = augment_rephrase([row], provider, count=2)
        assert len(augmented) == 2
        assert provider.calls == 4
        for out in augmented:
            assert [t["from"] for t in out["conversations"]] == ["human", "gpt"]
            for turn in out["conversations"]:
                assert turn["value"].startswith("rewritten-")

    def test_translate_chatml_one_variant_per_language(self):
        from soup_cli.data.augment import augment_translate

        provider = FakeProvider()
        augmented = augment_translate(
            [self.CHATML_ROW], provider, languages=["ru", "zh"]
        )
        assert len(augmented) == 2
        assert provider.calls == 4
        for row in augmented:
            for turn in row["messages"]:
                assert turn["content"].startswith("rewritten-")

    def test_style_chatml_one_variant_per_style(self):
        from soup_cli.data.augment import augment_style

        provider = FakeProvider()
        augmented = augment_style(
            [self.CHATML_ROW], provider, styles=["formal", "casual"]
        )
        assert len(augmented) == 2
        assert provider.calls == 4

    def test_row_without_text_yields_no_variant(self):
        from soup_cli.data.augment import augment_rephrase

        provider = FakeProvider()
        augmented = augment_rephrase(
            [{"messages": [{"role": "user", "content": ""}]}], provider, count=2
        )
        assert augmented == []
        assert provider.calls == 0

    def test_chat_row_with_extra_keys_preserved(self):
        from soup_cli.data.augment import augment_rephrase

        row = dict(self.CHATML_ROW, metadata={"id": 7}, weight=2)
        provider = FakeProvider()
        augmented = augment_rephrase([row], provider, count=1)
        assert len(augmented) == 1
        assert augmented[0]["metadata"] == {"id": 7}
        assert augmented[0]["weight"] == 2
        assert augmented[0]["messages"][0]["role"] == "user"


class TestChatAugmentCLI:
    def _write(self, tmp_path, rows):
        import json

        path = tmp_path / "data.jsonl"
        path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        return path

    def _provider_stub(self, monkeypatch, reply="REWRITTEN"):
        from soup_cli.commands.data import _AugmentProvider

        calls = []

        class _Stub(_AugmentProvider):
            def generate(self, prompt: str) -> str:
                calls.append(prompt)
                return reply

        monkeypatch.setattr(
            "soup_cli.commands.data._load_augment_provider",
            lambda *a, **kw: _Stub(lambda _p: {"text": reply}),
        )
        return calls

    def test_chatml_cli_rewrites_turns(self, tmp_path, monkeypatch):
        self._provider_stub(monkeypatch)
        src = self._write(
            tmp_path,
            [
                {
                    "messages": [
                        {"role": "user", "content": "What is 2+2?"},
                        {"role": "assistant", "content": "4"},
                    ]
                }
            ],
        )
        monkeypatch.chdir(tmp_path)
        out = "out.jsonl"
        result = runner.invoke(
            app,
            [
                "data", "augment", "--input", src.name, "--output", out,
                "--strategy", "rephrase", "--count", "2",
            ],
        )
        assert result.exit_code == 0, result.output
        rows = [
            json.loads(line) for line in (tmp_path / out).read_text().splitlines()
        ]
        # input + 2 variants
        assert len(rows) == 3
        for row in rows[1:]:
            assert [t["role"] for t in row["messages"]] == ["user", "assistant"]
            assert all(t["content"] == "REWRITTEN" for t in row["messages"])

    def test_no_rewritable_rows_skips_all_and_still_writes_input(
        self, tmp_path, monkeypatch
    ):
        calls = self._provider_stub(monkeypatch)
        src = self._write(
            tmp_path, [{"messages": [{"role": "user", "content": ""}]}]
        )
        monkeypatch.chdir(tmp_path)
        out = "out.jsonl"
        result = runner.invoke(
            app,
            [
                "data", "augment", "--input", src.name, "--output", out,
                "--strategy", "rephrase", "--count", "2",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Skipped 1 row" in strip_ansi(result.output)
        rows = [
            json.loads(line)
            for line in (tmp_path / out).read_text().splitlines()
        ]
        assert rows == [{"messages": [{"role": "user", "content": ""}]}]
        assert calls == []

    def test_mixed_file_reports_skipped(self, tmp_path, monkeypatch):
        self._provider_stub(monkeypatch)
        src = self._write(
            tmp_path,
            [
                {
                    "messages": [
                        {"role": "user", "content": "What is 2+2?"},
                        {"role": "assistant", "content": "4"},
                    ]
                },
                {"messages": [{"role": "user", "content": ""}]},
            ],
        )
        monkeypatch.chdir(tmp_path)
        out = "out.jsonl"
        result = runner.invoke(
            app,
            [
                "data", "augment", "--input", src.name, "--output", out,
                "--strategy", "rephrase", "--count", "1",
            ],
        )
        assert result.exit_code == 0, result.output
        assert "Skipped 1 row" in strip_ansi(result.output)
        rows = [
            json.loads(line) for line in (tmp_path / out).read_text().splitlines()
        ]
        assert len(rows) == 3  # 2 input rows + 1 variant

    def test_alpaca_row_output_unchanged(self, tmp_path, monkeypatch):
        """Control: flat-string rows behave exactly as on main."""
        self._provider_stub(monkeypatch)
        src = self._write(
            tmp_path,
            [{"instruction": "Q", "output": "A"}],
        )
        monkeypatch.chdir(tmp_path)
        out = "out.jsonl"
        result = runner.invoke(
            app,
            [
                "data", "augment", "--input", src.name, "--output", out,
                "--strategy", "rephrase", "--count", "1",
            ],
        )
        assert result.exit_code == 0, result.output
        rows = [
            json.loads(line) for line in (tmp_path / out).read_text().splitlines()
        ]
        assert rows[0] == {"instruction": "Q", "output": "A"}
        assert rows[1] == {"instruction": "REWRITTEN", "output": "REWRITTEN"}
