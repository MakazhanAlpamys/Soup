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
# Chat rows (#3708): text lives inside turn lists, not top-level fields
# ---------------------------------------------------------------------------

class TestAugmentChatRows:
    """``messages`` (chatml / tool-calling / audio) and ``conversations``
    (sharegpt) rows must be rewritten turn by turn instead of copied
    unchanged (#3708)."""

    _CHATML = {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4"},
        ]
    }
    _SHAREGPT = {
        "conversations": [
            {"from": "human", "value": "Hi"},
            {"from": "gpt", "value": "Hello"},
        ]
    }

    def test_rephrase_rewrites_chatml_turns(self):
        from soup_cli.data.augment import augment_rephrase
        from soup_cli.utils.data_forge import ForgeJudgeStats

        provider = FakeProvider()
        stats = ForgeJudgeStats()
        augmented = augment_rephrase(
            [self._CHATML], provider=provider, count=2, stats=stats
        )
        assert len(augmented) == 2
        # 1 row x 2 variants x 2 turns = 4 provider calls, one per turn
        assert provider.calls == 4
        assert stats.skipped == 0
        for row in augmented:
            turns = row["messages"]
            assert [t["role"] for t in turns] == ["user", "assistant"]
            assert len(turns) == 2
            assert all(t["content"].startswith("rewritten-") for t in turns)
            # No variant is an unchanged copy of the source row.
            assert row != self._CHATML

    def test_rephrase_rewrites_sharegpt_turns(self):
        from soup_cli.data.augment import augment_rephrase

        provider = FakeProvider()
        augmented = augment_rephrase(
            [self._SHAREGPT], provider=provider, count=1
        )
        assert len(augmented) == 1
        # 1 row x 1 variant x 2 turns = 2 provider calls
        assert provider.calls == 2
        turns = augmented[0]["conversations"]
        assert [t["from"] for t in turns] == ["human", "gpt"]
        assert all(t["value"].startswith("rewritten-") for t in turns)

    def test_translate_rewrites_chatml_row_per_language(self):
        from soup_cli.data.augment import augment_translate

        provider = FakeProvider()
        augmented = augment_translate(
            [self._CHATML], provider=provider, languages=["ru", "zh"]
        )
        assert len(augmented) == 2
        assert provider.calls == 4  # 1 row x 2 langs x 2 turns
        for row in augmented:
            assert all(
                t["content"].startswith("rewritten-") for t in row["messages"]
            )

    def test_style_rewrites_chatml_row_per_style(self):
        from soup_cli.data.augment import augment_style

        provider = FakeProvider()
        augmented = augment_style(
            [self._CHATML], provider=provider, styles=["formal", "casual"]
        )
        assert len(augmented) == 2
        assert provider.calls == 4  # 1 row x 2 styles x 2 turns
        for row in augmented:
            assert all(
                t["content"].startswith("rewritten-") for t in row["messages"]
            )

    def test_row_with_no_rewritable_text_is_skipped_not_copied(self):
        """Rows with no string the strategy can rewrite produce no variant
        and are counted, never copied unchanged (#3708)."""
        from soup_cli.data.augment import augment_rephrase
        from soup_cli.utils.data_forge import ForgeJudgeStats

        rows = [
            {"messages": [{"role": "user", "content": ""}]},
            {"messages": [{"role": "assistant", "content": None}]},
            {"n": 3},
            {"conversations": [{"from": "human", "value": ""}]},
        ]
        provider = FakeProvider()
        stats = ForgeJudgeStats()
        augmented = augment_rephrase(rows, provider=provider, count=2, stats=stats)
        assert augmented == []
        assert provider.calls == 0
        assert stats.skipped == 4

    def test_empty_turn_content_stays_empty_other_turns_rewritten(self):
        from soup_cli.data.augment import augment_rephrase

        row = {
            "messages": [
                {"role": "user", "content": ""},
                {"role": "assistant", "content": "Paris"},
            ]
        }
        provider = FakeProvider()
        augmented = augment_rephrase([row], provider=provider, count=1)
        assert len(augmented) == 1
        assert provider.calls == 1  # only the non-empty turn is sent
        turns = augmented[0]["messages"]
        assert turns[0]["content"] == ""
        assert turns[1]["content"].startswith("rewritten-")

    def test_extra_turn_keys_and_row_keys_are_preserved(self):
        """Roles, order and any other keys stay as they were (#3708)."""
        from soup_cli.data.augment import augment_rephrase

        row = {
            "messages": [
                {
                    "role": "assistant",
                    "content": "I will check.",
                    "tool_calls": [{"id": "call_1", "type": "function"}],
                },
            ],
            "tools": [{"type": "function"}],
        }
        provider = FakeProvider()
        augmented = augment_rephrase([row], provider=provider, count=1)
        assert len(augmented) == 1
        turn = augmented[0]["messages"][0]
        assert turn["role"] == "assistant"
        assert turn["tool_calls"] == [{"id": "call_1", "type": "function"}]
        assert turn["content"].startswith("rewritten-")
        assert augmented[0]["tools"] == [{"type": "function"}]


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
# CLI on chat rows (#3708)
# ---------------------------------------------------------------------------

class TestAugmentChatRowsCLI:
    """End-to-end behaviour with the provider factory stubbed, as in the
    pacing tests above: chat rows rewritten turn by turn, unrewritable
    rows counted, all-unrewritable input rejected without writing."""

    def _stub_provider(self, monkeypatch):
        from soup_cli.commands import data as data_cmd

        provider = FakeProvider()
        monkeypatch.setattr(
            data_cmd, "_load_augment_provider", lambda *args, **kwargs: provider
        )
        return provider

    def _write_rows(self, tmp_path, rows):
        path = tmp_path / "data.jsonl"
        path.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        return path

    def _read_rows(self, tmp_path):
        path = tmp_path / "out.jsonl"
        if not path.exists():
            return None
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def test_cli_rephrase_rewrites_chatml_rows(self, tmp_path, monkeypatch):
        from tests.conftest import strip_ansi

        monkeypatch.chdir(tmp_path)
        provider = self._stub_provider(monkeypatch)
        rows = [
            {"messages": [
                {"role": "user", "content": "What is 2+2?"},
                {"role": "assistant", "content": "4"},
            ]},
            {"messages": [
                {"role": "user", "content": "Capital of France?"},
                {"role": "assistant", "content": "Paris"},
            ]},
        ]
        self._write_rows(tmp_path, rows)
        result = runner.invoke(app, [
            "data", "augment",
            "--input", "data.jsonl",
            "--output", "out.jsonl",
            "--strategy", "rephrase",
            "--count", "2",
            "--provider", "ollama",
        ])
        assert result.exit_code == 0, result.output
        # 2 rows x 2 variants x 2 turns = 8 provider calls, one per turn
        assert provider.calls == 8
        out = self._read_rows(tmp_path)
        assert out is not None and len(out) == 6  # 2 originals + 4 variants
        assert out[:2] == rows  # originals first, byte-identical in content
        for variant in out[2:]:
            assert [t["role"] for t in variant["messages"]] in (
                ["user", "assistant"],
            )
            assert all(
                t["content"].startswith("rewritten-")
                for t in variant["messages"]
            )
        assert "2 → 6" in strip_ansi(result.output)

    def test_cli_all_rows_unrewritable_exits_1_without_output(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        provider = self._stub_provider(monkeypatch)
        self._write_rows(tmp_path, [
            {"messages": [{"role": "user", "content": ""}]},
            {"n": 3},
        ])
        result = runner.invoke(app, [
            "data", "augment",
            "--input", "data.jsonl",
            "--output", "out.jsonl",
            "--strategy", "rephrase",
            "--count", "2",
            "--provider", "ollama",
        ])
        assert result.exit_code == 1, result.output
        assert provider.calls == 0
        assert not (tmp_path / "out.jsonl").exists()

    def test_cli_mixed_file_reports_skipped_count(
        self, tmp_path, monkeypatch
    ):
        from tests.conftest import strip_ansi

        monkeypatch.chdir(tmp_path)
        provider = self._stub_provider(monkeypatch)
        rows = [
            {"instruction": "q0", "output": "a0"},
            {"messages": [{"role": "user", "content": ""}]},
        ]
        self._write_rows(tmp_path, rows)
        result = runner.invoke(app, [
            "data", "augment",
            "--input", "data.jsonl",
            "--output", "out.jsonl",
            "--strategy", "rephrase",
            "--count", "2",
            "--provider", "ollama",
        ])
        assert result.exit_code == 0, result.output
        # Only the alpaca row is augmented; the chat row is not copied.
        assert provider.calls == 4  # 1 row x 2 variants x 2 string fields
        out = self._read_rows(tmp_path)
        assert out is not None and len(out) == 4  # 2 originals + 2 variants
        chat_rows = [r for r in out if "messages" in r]
        assert len(chat_rows) == 1  # the original, once — no copies
        assert "1 row(s) skipped" in strip_ansi(result.output)

    def test_cli_alpaca_control_matches_main(self, tmp_path, monkeypatch):
        """Flat-string rows give the same output as on main (#3708)."""
        monkeypatch.chdir(tmp_path)
        provider = self._stub_provider(monkeypatch)
        rows = [{"instruction": "q0", "output": "a0"}]
        self._write_rows(tmp_path, rows)
        result = runner.invoke(app, [
            "data", "augment",
            "--input", "data.jsonl",
            "--output", "out.jsonl",
            "--strategy", "rephrase",
            "--count", "2",
            "--provider", "ollama",
        ])
        assert result.exit_code == 0, result.output
        assert provider.calls == 4  # 1 row x 2 variants x 2 string fields
        out = self._read_rows(tmp_path)
        assert out is not None and len(out) == 3  # 1 original + 2 variants
        assert out[0] == rows[0]
        for variant in out[1:]:
            assert variant["instruction"].startswith("rewritten-")
            assert variant["output"].startswith("rewritten-")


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
