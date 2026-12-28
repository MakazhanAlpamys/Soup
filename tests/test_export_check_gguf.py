"""Tests for the GGUF slice of issue #2048: `soup eval export-check` on a
standalone .gguf file through llama-cli.

The fast tests run a fake llama-cli (a small script on PATH) so no real
llama.cpp build is needed. The one real-binary test is marked smoke and
skipped unless SOUP_TEST_LLAMA_CPP points at a llama.cpp checkout with a
built llama-cli.
"""

from __future__ import annotations

import base64
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.eval.export_check import (
    FunctionModelEvaluator,
    GenerationOutput,
    _extract_completion,
    classify_artifact,
    find_llama_cli,
    make_gguf_evaluator,
    render_markdown,
    render_table,
    run_export_check,
    run_export_check_from_factories,
)
from soup_cli.utils.exit_codes import (
    EXIT_GATE_FAILED,
    EXIT_OK,
    EXIT_RUNTIME_ERROR,
)

runner = CliRunner()


def _clean_output(text: str) -> str:
    import re

    return " ".join(re.sub(r"\x1b\[[0-9;]*m", "", text).split())


_FAKE_LLAMA_CLI = '''#!/usr/bin/env python3
"""Stand-in for llama-cli.

Reads <script>.mode (JSON, optional): {"fail": true} exits 3 with text on
stderr; {"sleep": N} sleeps N seconds; {"force": "base"} always prints the
base text; {"completion_bytes": "<base64>"} prints those raw bytes as the
completion instead of the usual text. Otherwise prints the adapted text for prompts containing the
delta marker ("DELTA") and the base text for the rest. Appends argv (one
line per run) to <script>.argv.log.
"""
import json
import os
import sys
import time

mode = {}
mode_path = __file__ + ".mode"
if os.path.exists(mode_path):
    with open(mode_path, encoding="utf-8") as fh:
        mode = json.load(fh)

log_path = __file__ + ".argv.log"
with open(log_path, "a", encoding="utf-8") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\\n")

if mode.get("fail"):
    print("fake llama-cli: model failed to load", file=sys.stderr)
    sys.exit(3)
if mode.get("sleep"):
    time.sleep(float(mode["sleep"]))

args = sys.argv[1:]
prompt = ""
for i, a in enumerate(args):
    if a == "-f" and i + 1 < len(args):
        with open(args[i + 1], encoding="utf-8") as fh:
            prompt = fh.read()

forced = mode.get("force")
if forced == "base":
    completion = "base output"
elif forced == "adapted":
    completion = "adapted output"
elif "DELTA" in prompt:
    completion = "adapted output"
else:
    completion = "base output"

# Raw bytes override the completion (base64): the completion can carry
# non-ASCII text or undefined bytes, which print() could not emit
# reliably on every system.
if "completion_bytes" in mode:
    import base64
    completion_bytes = base64.b64decode(mode["completion_bytes"])
else:
    completion_bytes = completion.encode("utf-8")

# Same shape as the real binary: prompt echo, completion, stats line.
# Written as UTF-8 bytes, not print(): the prompt and the completion can
# be non-ASCII, and print() would encode them with the locale codec.
out = sys.stdout.buffer
out.write(f"> {prompt}\\n".encode("utf-8"))
out.write(completion_bytes + b"\\n")
out.write(b"\\n[ Prompt: 1000.0 t/s | Generation: 1000.0 t/s ]\\n")
out.flush()
'''


def _fake_llama_cli(tmp_path, name=None):
    """Write the fake binary and return its path.

    On Windows the lookup only finds names with a PATHEXT extension, so
    the fake is named ``llama-cli.exe`` there; elsewhere ``llama-cli``.
    """
    if name is None:
        name = "llama-cli.exe" if os.name == "nt" else "llama-cli"
    script = tmp_path / name
    script.write_text(_FAKE_LLAMA_CLI, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def _set_fake_mode(script, mode):
    (script.parent / (script.name + ".mode")).write_text(
        json.dumps(mode), encoding="utf-8"
    )


def _fake_argv_log(script):
    log = script.parent / (script.name + ".argv.log")
    return log.read_text(encoding="utf-8") if log.exists() else ""


def _fake_binary_runnable() -> bool:
    """True when the fake llama-cli script can be started on this system.

    The fake is a ``#!`` script; Windows cannot start one directly, so the
    tests that need it skip there instead of failing the Windows cell.
    Probed once at collection time.
    """
    import shutil
    import tempfile

    probe_dir = Path(tempfile.mkdtemp(prefix="soup-fake-llama-probe-"))
    try:
        script = _fake_llama_cli(probe_dir)
        proc = subprocess.run(
            [str(script)], capture_output=True, timeout=30, check=False
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)


_FAKE_BINARY_RUNNABLE = _fake_binary_runnable()

needs_fake_llama_cli = pytest.mark.skipif(
    not _FAKE_BINARY_RUNNABLE,
    reason="fake llama-cli (a #! script) cannot start on this platform",
)


def _no_llama_cli_env(monkeypatch, tmp_path):
    """Point HOME/PATH/LLAMA_CPP_PATH at empty dirs so no binary resolves."""
    empty_home = tmp_path / "home"
    empty_home.mkdir()
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("HOME", str(empty_home))
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.delenv("LLAMA_CPP_PATH", raising=False)


# ---------------------------------------------------------------------------
# classify_artifact: GGUF is accepted now
# ---------------------------------------------------------------------------


def test_classify_accepts_uppercase_gguf_suffix(tmp_path):
    gguf_file = tmp_path / "MODEL.GGUF"
    gguf_file.write_bytes(b"dummy")
    assert classify_artifact(gguf_file) == "gguf"


# ---------------------------------------------------------------------------
# find_llama_cli: search order
# ---------------------------------------------------------------------------


def test_find_llama_cli_prefers_explicit_path(tmp_path):
    script = _fake_llama_cli(tmp_path)
    assert find_llama_cli(explicit=str(script)) == os.path.realpath(script)


def test_find_llama_cli_explicit_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="not an executable file"):
        find_llama_cli(explicit=str(tmp_path / "no-such-llama-cli"))


def test_find_llama_cli_finds_soup_build_dir(monkeypatch, tmp_path):
    home = tmp_path / "home"
    built = home / ".soup" / "llama.cpp" / "build" / "bin"
    built.mkdir(parents=True)
    script = _fake_llama_cli(built)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # Path.home() reads USERPROFILE, not HOME, on Windows.
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.delenv("LLAMA_CPP_PATH", raising=False)
    assert find_llama_cli() == os.path.realpath(script)


def test_find_llama_cli_finds_soup_bin_dir(monkeypatch, tmp_path):
    home = tmp_path / "home"
    bin_dir = home / ".soup" / "llama.cpp" / "bin"
    bin_dir.mkdir(parents=True)
    script = _fake_llama_cli(bin_dir)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("HOME", str(home))
    # Path.home() reads USERPROFILE, not HOME, on Windows.
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.delenv("LLAMA_CPP_PATH", raising=False)
    assert find_llama_cli() == os.path.realpath(script)


def test_find_llama_cli_finds_llama_cpp_path_build_dir(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    built = checkout / "build" / "bin"
    built.mkdir(parents=True)
    script = _fake_llama_cli(built)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("LLAMA_CPP_PATH", str(checkout))
    assert find_llama_cli() == os.path.realpath(script)


def test_find_llama_cli_finds_llama_cpp_path_bin_dir(monkeypatch, tmp_path):
    checkout = tmp_path / "checkout"
    bin_dir = checkout / "bin"
    bin_dir.mkdir(parents=True)
    script = _fake_llama_cli(bin_dir)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("LLAMA_CPP_PATH", str(checkout))
    assert find_llama_cli() == os.path.realpath(script)


def test_find_llama_cli_finds_llama_cpp_path_top_level(monkeypatch, tmp_path):
    """An extracted release has llama-cli at the checkout top level."""
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    script = _fake_llama_cli(checkout)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("LLAMA_CPP_PATH", str(checkout))
    assert find_llama_cli() == os.path.realpath(script)


def test_find_llama_cli_ignores_llama_cpp_home(monkeypatch, tmp_path):
    """LLAMA_CPP_HOME is not a place any llama.cpp command reads."""
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    fake_home = tmp_path / "llama-home"
    built = fake_home / "bin"
    built.mkdir(parents=True)
    _fake_llama_cli(built)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    monkeypatch.setenv("HOME", str(home_dir))
    monkeypatch.setenv("PATH", str(empty_bin))
    monkeypatch.setenv("LLAMA_CPP_HOME", str(fake_home))
    monkeypatch.delenv("LLAMA_CPP_PATH", raising=False)
    with pytest.raises(FileNotFoundError):
        find_llama_cli()


def test_find_llama_cli_missing_names_the_search(monkeypatch, tmp_path):
    _no_llama_cli_env(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError) as excinfo:
        find_llama_cli()
    assert "llama-cli not found" in str(excinfo.value)
    assert "LLAMA_CPP_PATH" in str(excinfo.value)


# ---------------------------------------------------------------------------
# LlamaCppGGUFBackendEvaluator with the fake binary
# ---------------------------------------------------------------------------


def test_extract_completion_from_realistic_stdout():
    stdout = (
        "\nLoading model... \n\nbuild : b12423-f4d067391\n\n"
        "available commands:\n  /exit or Ctrl+C stop or exit\n\n\n"
        "> hello world\n"
        "ArenArenArenAren == == == ==\n"
        "\n[ Prompt: 338.3 t/s | Generation: 1027.6 t/s ]\n\n> \n\nExiting...\n"
    )
    # Raw text, trailing newline included: the comparison strips trailing
    # newlines under one rule for both sides, so the parser must not.
    assert _extract_completion(stdout, "hello world") == "ArenArenArenAren == == == ==\n"


def test_extract_completion_keeps_leading_space():
    stdout = "> hi\n hello there\n\n[ Prompt: 1.0 t/s | Generation: 1.0 t/s ]\n"
    assert _extract_completion(stdout, "hi") == " hello there\n"


def test_extract_completion_without_echo_fails_loudly():
    with pytest.raises(RuntimeError, match="did not contain the expected prompt echo"):
        _extract_completion("banner only, no echo\n", "hello world")


def test_extract_completion_multiline_prompt():
    stdout = (
        "> line one\nline two\ncompletion here\n\n"
        "[ Prompt: 1.0 t/s | Generation: 1.0 t/s ]\n"
    )
    assert _extract_completion(stdout, "line one\nline two") == "completion here\n"


def test_extract_completion_crlf_prompt_matches():
    """The echo marker is built from the prompt the way stdout is built.

    stdout went through universal newlines and strip_control, so a prompt
    with \\r\\n echoes with \\n; the marker must be built from the same
    normalized prompt or the echo is never found.
    """
    stdout = (
        "> first\nsecond\ncompletion here\n\n"
        "[ Prompt: 1.0 t/s | Generation: 1.0 t/s ]\n"
    )
    assert _extract_completion(stdout, "first\r\nsecond") == "completion here\n"


def test_extract_completion_control_char_prompt_matches():
    """A control character in the prompt is stripped from the marker too."""
    stdout = "> ab\ncompletion here\n\n[ Prompt: 1.0 t/s | Generation: 1.0 t/s ]\n"
    assert _extract_completion(stdout, "a\x01b") == "completion here\n"


def test_extract_completion_keeps_generated_prompt_example_line():
    """A generated ``[ Prompt: example ]`` line is completion, not footer (#3673)."""
    stdout = (
        "> hi\n"
        "see this:\n"
        "[ Prompt: example ]\n"
        "and more\n"
        "\n[ Prompt: 338.3 t/s | Generation: 1027.6 t/s ]\n\n> \n\nExiting...\n"
    )
    assert _extract_completion(stdout, "hi") == (
        "see this:\n[ Prompt: example ]\nand more\n"
    )


def test_extract_completion_keeps_quoted_timings_line():
    """A quoted timings line is completion; only the terminal footer is cut."""
    stdout = (
        "> hi\n"
        "quoted:\n"
        "[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]\n"
        "real tail\n"
        "\n[ Prompt: 338.3 t/s | Generation: 1027.6 t/s ]\n\n> \n\nExiting...\n"
    )
    assert _extract_completion(stdout, "hi") == (
        "quoted:\n[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]\nreal tail\n"
    )


def test_extract_completion_ending_with_lookalike_keeps_it():
    """A completion ending in a lookalike line keeps it; the footer after it goes."""
    stdout = (
        "> hi\n"
        "adapted output\n"
        "[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]\n"
        "\n[ Prompt: 338.3 t/s | Generation: 1027.6 t/s ]\n\n> \n\nExiting...\n"
    )
    assert _extract_completion(stdout, "hi") == (
        "adapted output\n[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]\n"
    )


@needs_fake_llama_cli
def test_gguf_evaluator_returns_completion_and_byte_tokens(tmp_path):
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    out = evaluator.generate("DELTA prompt one", max_new_tokens=8)
    assert out.text.strip() == "adapted output"
    assert out.token_ids == list(out.text.encode("utf-8"))


@needs_fake_llama_cli
def test_gguf_evaluator_passes_greedy_flags(tmp_path):
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    evaluator.generate("plain prompt", max_new_tokens=8)
    argv = _fake_argv_log(script)
    tokens = argv.split()
    assert f"-m {gguf}" in argv
    assert "-f" in tokens
    assert "-p" not in tokens
    # The prompt never appears in argv: it travels in a temp file, so a
    # leading "-" or "@file" prompt cannot be read as an option.
    assert "plain prompt" not in argv
    assert "-n 8" in argv
    assert "--temp 0" in argv
    assert "--no-display-prompt" in argv
    assert "--log-disable" in argv
    assert "--simple-io" in argv


@needs_fake_llama_cli
def test_gguf_evaluator_hostile_prompt_reaches_model(tmp_path):
    """A prompt starting with "-" or "@file" is the prompt, not an option.

    The prompt travels in a temp file passed with -f, so it never appears
    in argv at all; the fake binary reads it from the file and echoes it.
    """
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    for hostile, expected in (
        ("-nonsense", "base output"),
        ("--temp", "base output"),
        ("@file", "base output"),
        ("DELTA -n", "adapted output"),
    ):
        out = evaluator.generate(hostile, max_new_tokens=8)
        assert out.text.strip() == expected
    tokens = _fake_argv_log(script).split()
    # Four runs, each with one real "--temp 0" flag and one "-f" file.
    assert tokens.count("--temp") == 4
    assert tokens.count("-f") == 4
    assert "-p" not in tokens
    assert "-nonsense" not in tokens
    assert "@file" not in tokens
    assert "DELTA" not in tokens
    # Every temp prompt file is removed after its run.
    for i, token in enumerate(tokens):
        if token == "-f":
            assert not os.path.exists(tokens[i + 1])


def test_gguf_evaluator_empty_prompt_runs_nothing(tmp_path):
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    out = evaluator.generate("")
    assert out.text == ""
    assert out.token_ids == []
    assert _fake_argv_log(script) == ""


@needs_fake_llama_cli
def test_gguf_evaluator_nonzero_exit_raises_with_tail(tmp_path):
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(script, {"fail": True})
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    with pytest.raises(RuntimeError, match="llama-cli exited 3"):
        evaluator.generate("plain prompt")
    with pytest.raises(RuntimeError, match="model failed to load"):
        evaluator.generate("plain prompt")


@needs_fake_llama_cli
def test_gguf_evaluator_timeout_raises(tmp_path):
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(script, {"sleep": 5})
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script), timeout_seconds=1)
    with pytest.raises(RuntimeError, match="timed out after 1s"):
        evaluator.generate("plain prompt")


def test_gguf_evaluator_has_no_nll(tmp_path):
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    assert evaluator.supports_nll is False
    with pytest.raises(NotImplementedError, match="no prompt-text NLL path"):
        evaluator.compute_nll(["hello"])
    with pytest.raises(ValueError, match="max_new_tokens must be in"):
        make_gguf_evaluator(str(gguf), llama_cli=str(script), max_new_tokens=0)


@needs_fake_llama_cli
def test_gguf_evaluator_multiline_prompt(tmp_path):
    """A multiline prompt reaches the binary exactly as the HF stages see it.

    The prompt file is written with newline="", so \\n stays \\n on
    Windows instead of becoming \\r\\n.
    """
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    out = evaluator.generate("line one\nline two DELTA", max_new_tokens=8)
    assert out.text.strip() == "adapted output"


@needs_fake_llama_cli
def test_gguf_evaluator_crlf_prompt(tmp_path):
    """A prompt with \\r\\n still matches its echo in the binary output."""
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    out = evaluator.generate("first\r\nsecond DELTA", max_new_tokens=8)
    assert out.text.strip() == "adapted output"


@needs_fake_llama_cli
def test_gguf_evaluator_control_char_prompt(tmp_path):
    """A control character in the prompt does not break the echo match."""
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    out = evaluator.generate("a\x01b DELTA", max_new_tokens=8)
    assert out.text.strip() == "adapted output"


@needs_fake_llama_cli
def test_gguf_evaluator_non_ascii_prompt_and_completion(tmp_path):
    """Non-ASCII text survives both ways as UTF-8 bytes from the fake binary.

    The completion arrives as raw bytes, so the decode path is exercised
    on every system — not just where the locale happens to be UTF-8.
    """
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(
        script,
        {"completion_bytes": base64.b64encode("café — ünïcode ✓".encode("utf-8")).decode("ascii")},
    )
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    out = evaluator.generate("café DELTA", max_new_tokens=8)
    assert out.text.strip() == "café — ünïcode ✓"


@needs_fake_llama_cli
def test_gguf_evaluator_undefined_byte_replaced_not_raised(tmp_path):
    """An undefined byte in the completion becomes U+FFFD, not an error."""
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(
        script,
        {"completion_bytes": base64.b64encode(b"\xff\xfe bad").decode("ascii")},
    )
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    evaluator = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    out = evaluator.generate("plain prompt", max_new_tokens=8)
    assert "\ufffd" in out.text
    assert "bad" in out.text


# ---------------------------------------------------------------------------
# Factory runs: the GGUF stage feeds the shared verdict logic
# ---------------------------------------------------------------------------

_PROMPTS = ["DELTA prompt one", "plain prompt two"]


def _gguf_factory(tmp_path, force=None):
    script = _fake_llama_cli(tmp_path)
    if force is not None:
        _set_fake_mode(script, {"force": force})
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    return lambda: make_gguf_evaluator(str(gguf), llama_cli=str(script))


def _ref_evaluator():
    return FunctionModelEvaluator(
        lambda p: "adapted output" if "DELTA" in p else "base output",
        nll_fn=lambda _texts: 1.0,
    )


def _base_evaluator():
    return FunctionModelEvaluator(lambda _p: "base output", nll_fn=lambda _texts: 2.0)


@needs_fake_llama_cli
def test_factory_run_with_gguf_exporter_intact_passes(tmp_path):
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=_ref_evaluator,
        exported_factory=_gguf_factory(tmp_path),
        prompts=_PROMPTS,
    )
    assert result.passed is True
    assert result.verdict == "PASS"
    assert result.delta_lost is False
    assert result.active_prompt_count == 1
    # NLL is computed for the HF stages but absent for the GGUF stage.
    assert result.base_nll == 2.0
    assert result.ref_nll == 1.0
    assert result.exported_nll is None
    # The report names the binary that ran and the basis of the verdict.
    assert result.llama_cli == os.path.realpath(tmp_path / "llama-cli")
    data = json.loads(result.to_json())
    assert data["verdict_basis"] == "greedy agreement only"
    assert data["llama_cli"] == os.path.realpath(tmp_path / "llama-cli")


@needs_fake_llama_cli
def test_factory_run_with_gguf_exporter_no_evidence_when_adapter_changes_nothing(tmp_path):
    """A GGUF run where the adapter changes nothing is NO_EVIDENCE (#3577)."""
    ref_no_change = FunctionModelEvaluator(
        lambda _p: "base output", nll_fn=lambda _texts: 2.0
    )
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=lambda: ref_no_change,
        exported_factory=_gguf_factory(tmp_path),
        prompts=_PROMPTS,
    )
    assert result.passed is False
    assert result.verdict == "NO_EVIDENCE"
    assert result.active_prompt_count == 0
    assert result.exported_nll is None
    data = json.loads(result.to_json())
    assert data["verdict_basis"] == "greedy agreement only"


@needs_fake_llama_cli
def test_factory_run_with_gguf_exporter_destroyed_delta_fails(tmp_path):
    """A GGUF that answers like the base model is DELTA_LOST, not a small drift."""
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=_ref_evaluator,
        exported_factory=_gguf_factory(tmp_path, force="base"),
        prompts=_PROMPTS,
    )
    assert result.passed is False
    assert result.verdict == "DELTA_LOST"
    assert result.delta_lost is True


@needs_fake_llama_cli
def test_factory_gguf_lookalike_completion_exact_match_passes(tmp_path):
    """An exact match quoting a timings line passes, not DELTA_LOST (#3673)."""
    lookalike = "adapted output\n[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]\ntail"
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(
        script,
        {"completion_bytes": base64.b64encode(lookalike.encode("utf-8")).decode("ascii")},
    )
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    ref = FunctionModelEvaluator(
        lambda p: lookalike if "DELTA" in p else "base output",
        nll_fn=lambda _texts: 1.0,
    )
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=lambda: ref,
        exported_factory=lambda: make_gguf_evaluator(str(gguf), llama_cli=str(script)),
        prompts=_PROMPTS,
    )
    assert result.passed is True
    assert result.verdict == "PASS"
    assert result.rows[0].exact_match_export_ref is True


@needs_fake_llama_cli
def test_factory_gguf_genuine_delta_loss_still_fails_with_lookalike_ref(tmp_path):
    """A GGUF that really lost the delta still fails when the ref quotes timings."""
    lookalike = "adapted output\n[ Prompt: 1.0 t/s | Generation: 2.0 t/s ]\ntail"
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(
        script,
        {"completion_bytes": base64.b64encode(b"adapted output").decode("ascii")},
    )
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    base = FunctionModelEvaluator(
        lambda _p: "adapted output", nll_fn=lambda _texts: 2.0
    )
    ref = FunctionModelEvaluator(
        lambda p: lookalike if "DELTA" in p else "adapted output",
        nll_fn=lambda _texts: 1.0,
    )
    result = run_export_check_from_factories(
        base_factory=lambda: base,
        ref_factory=lambda: ref,
        exported_factory=lambda: make_gguf_evaluator(str(gguf), llama_cli=str(script)),
        prompts=_PROMPTS,
    )
    assert result.passed is False
    assert result.verdict == "DELTA_LOST"
    assert result.delta_lost is True


@needs_fake_llama_cli
def test_factory_gguf_completion_trailing_newlines_match(tmp_path):
    """A GGUF completion ending in newlines is the same text as the reference.

    The GGUF side used to strip trailing newlines while the HF side did
    not; now both sides are compared under one rule.
    """
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(
        script,
        {"completion_bytes": base64.b64encode(b"adapted output\n\n").decode("ascii")},
    )
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=_ref_evaluator,
        exported_factory=lambda: make_gguf_evaluator(str(gguf), llama_cli=str(script)),
        prompts=_PROMPTS,
    )
    assert result.passed is True
    assert result.verdict == "PASS"
    assert result.rows[0].exact_match_export_ref is True


@needs_fake_llama_cli
def test_factory_ref_completion_trailing_newlines_match(tmp_path):
    """Trailing newlines on the HF side match too: one rule, both sides."""
    ref_trailing = FunctionModelEvaluator(
        lambda p: "adapted output\n\n" if "DELTA" in p else "base output\n",
        nll_fn=lambda _texts: 1.0,
    )
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=lambda: ref_trailing,
        exported_factory=_gguf_factory(tmp_path),
        prompts=_PROMPTS,
    )
    assert result.passed is True
    assert result.rows[0].exact_match_export_ref is True


@needs_fake_llama_cli
def test_factory_trailing_newlines_do_not_hide_a_difference(tmp_path):
    """Stripping newlines must not hide a real difference — and the row
    reports a character position for it, not a token index."""
    script = _fake_llama_cli(tmp_path)
    _set_fake_mode(
        script,
        {"completion_bytes": base64.b64encode(b"adapted output\n\n").decode("ascii")},
    )
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    ref_different = FunctionModelEvaluator(
        lambda p: "adapted output!" if "DELTA" in p else "base output",
        nll_fn=lambda _texts: 1.0,
    )
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=lambda: ref_different,
        exported_factory=lambda: make_gguf_evaluator(str(gguf), llama_cli=str(script)),
        prompts=_PROMPTS,
    )
    row = result.rows[0]
    assert row.exact_match_export_ref is False
    # "adapted output" is 14 characters; the "!" diverges at index 14.
    assert row.first_divergent_char == 14
    assert row.first_divergent_token is None
    data = json.loads(result.to_json())
    assert data["rows"][0]["first_divergent_token"] is None
    assert data["rows"][0]["first_divergent_char"] == 14
    assert "| 14 |" in render_markdown(result)


@needs_fake_llama_cli
def test_factory_gguf_equal_texts_report_no_divergence(tmp_path):
    """Equal texts report no divergence: no token column, no char column.

    Before the fix the GGUF byte list was compared against HF token IDs
    and the token column reported 0 for identical texts.
    """
    result = run_export_check_from_factories(
        base_factory=_base_evaluator,
        ref_factory=_ref_evaluator,
        exported_factory=_gguf_factory(tmp_path),
        prompts=_PROMPTS,
    )
    assert result.passed is True
    row = result.rows[0]
    assert row.exact_match_export_ref is True
    assert row.first_divergent_token is None
    assert row.first_divergent_char is None
    data = json.loads(result.to_json())
    assert data["rows"][0]["first_divergent_token"] is None
    assert data["rows"][0]["first_divergent_char"] is None
    markdown = render_markdown(result)
    assert "1st div char" in markdown
    assert "| - | PASS |" in markdown
    table = render_table(result)
    assert table.columns[5].header == "1st div char"


class _FakeHFEvaluator:
    """HF-shaped evaluator with a word-count tokenizer and a small limit."""

    supports_nll = True

    def __init__(self, limit: int = 10) -> None:
        self._limit = limit

    def tokenizer(self, text: str, truncation: bool = False):
        return {"input_ids": [0] * len(text.split())}

    def max_prompt_tokens(self, max_new_tokens: int = 128) -> int:
        return self._limit

    def generate(self, prompt: str, max_new_tokens: int = 128) -> GenerationOutput:
        return GenerationOutput(text="base output", token_ids=[1])

    def compute_nll(self, texts: list[str]) -> float:
        return 2.0


def test_gguf_overlong_prompt_refused(tmp_path):
    """A prompt the HF side would truncate is refused for a GGUF run.

    The binary never runs here: the refusal fires before any generation.
    """
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    gguf_eval = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    long_prompt = " ".join(f"word{i}" for i in range(11)) + " DELTA"
    with pytest.raises(ValueError, match="exceeds the 10-token prompt limit"):
        run_export_check(
            base_gen=_FakeHFEvaluator(limit=10),
            ref_gen=_ref_evaluator(),
            exported_gen=gguf_eval,
            prompts=[long_prompt],
        )


def test_gguf_overlong_prompt_refused_from_factories(tmp_path):
    """The refusal also fires on the factories path (the CLI's path)."""
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    long_prompt = " ".join(f"word{i}" for i in range(11)) + " DELTA"
    with pytest.raises(ValueError, match="exceeds the 10-token prompt limit"):
        run_export_check_from_factories(
            base_factory=lambda: _FakeHFEvaluator(limit=10),
            ref_factory=_ref_evaluator,
            exported_factory=lambda: make_gguf_evaluator(str(gguf), llama_cli=str(script)),
            prompts=[long_prompt],
        )


@needs_fake_llama_cli
def test_gguf_prompt_within_limit_runs(tmp_path):
    """A prompt inside the limit runs normally (the refusal is not a ban)."""
    script = _fake_llama_cli(tmp_path)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"dummy")
    gguf_eval = make_gguf_evaluator(str(gguf), llama_cli=str(script))
    result = run_export_check(
        base_gen=_FakeHFEvaluator(limit=10),
        ref_gen=_ref_evaluator(),
        exported_gen=gguf_eval,
        prompts=["DELTA short"],
    )
    assert result.passed is True


# ---------------------------------------------------------------------------
# Smoke: the real binary on a tiny trained model
# ---------------------------------------------------------------------------


def _real_llama_cpp_dir():
    """Return the SOUP_TEST_LLAMA_CPP checkout, or None when it is unusable.

    The checkout must hold ``convert_hf_to_gguf.py`` and a built
    ``llama-cli`` (``build/bin/llama-cli`` or ``llama-cli`` at the top).
    """
    checkout = os.environ.get("SOUP_TEST_LLAMA_CPP")
    if not checkout:
        return None
    root = Path(checkout)
    convert = root / "convert_hf_to_gguf.py"
    binary = root / "build" / "bin" / "llama-cli"
    if not binary.is_file():
        binary = root / "llama-cli"
    if not convert.is_file() or not binary.is_file():
        return None
    return root, convert, binary


@pytest.mark.smoke
def test_smoke_real_llama_cli_tiny_gguf_passes(tmp_path):
    """A real GGUF export of a tiny trained model passes export-check.

    Builds the same tiny base + LoRA pair the offline experiments used
    (2-layer GPT-2, base trained on "the" continuations, adapter on
    "banana"), merges it, converts the merge to GGUF with the checkout's
    convert script, and runs the shared factory check with the real
    llama-cli as the exported stage. Needs the gpt2 tokenizer (cached
    from the earlier experiments, downloaded in CI smoke runs) and the
    gguf package for the convert script.
    """
    found = _real_llama_cpp_dir()
    if found is None:
        pytest.skip(
            "needs SOUP_TEST_LLAMA_CPP pointing at a llama.cpp checkout "
            "with convert_hf_to_gguf.py and a built llama-cli"
        )
    _, convert_script, llama_cli = found

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel

    from soup_cli.eval.export_check import (
        make_hf_adapter_evaluator,
        make_hf_evaluator,
    )

    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    config = GPT2Config(
        vocab_size=len(tok), n_positions=1024, n_embd=32, n_layer=2, n_head=4
    )
    model = GPT2LMHeadModel(config)

    base_texts = [
        "hello world" + " the" * 24,
        "hi there friend" + " the" * 24,
        "the quick brown fox" + " the" * 24,
    ]
    adapter_texts = [
        "hello world" + " banana" * 24,
        "hi there friend" + " banana" * 24,
        "the quick brown fox" + " banana" * 24,
    ]

    def _train(m, texts, steps, lr):
        m.train()
        enc = tok(texts, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        labels[enc["attention_mask"] == 0] = -100
        opt = torch.optim.AdamW(m.parameters(), lr=lr)
        for _ in range(steps):
            out = m(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                labels=labels,
            )
            out.loss.backward()
            opt.step()
            opt.zero_grad()
        m.eval()

    _train(model, base_texts, 200, 1e-2)
    base_dir = tmp_path / "base"
    model.save_pretrained(base_dir)
    tok.save_pretrained(base_dir)

    cfg = LoraConfig(
        r=8, lora_alpha=32, target_modules=["c_attn", "c_proj"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, cfg)
    _train(peft_model, adapter_texts, 200, 1e-2)
    adapter_dir = tmp_path / "adapter"
    peft_model.save_pretrained(adapter_dir)
    merged = peft_model.merge_and_unload()
    merged_dir = tmp_path / "merged"
    merged.save_pretrained(merged_dir)
    tok.save_pretrained(merged_dir)
    # The convert script reads n_ctx from the merged config; a freshly
    # saved GPT-2 config does not carry it, so set it like the offline
    # experiment did.
    merged_cfg_path = merged_dir / "config.json"
    merged_cfg = json.loads(merged_cfg_path.read_text(encoding="utf-8"))
    merged_cfg["n_ctx"] = 1024
    merged_cfg_path.write_text(json.dumps(merged_cfg, indent=2), encoding="utf-8")

    # Resolve the script to its real path first: the convert script finds
    # its vendored gguf-py (and the conversion package) relative to
    # __file__, so invoking it through a symlink would miss both.
    gguf_path = tmp_path / "merged.f32.gguf"
    proc = subprocess.run(
        [
            sys.executable,
            str(convert_script.resolve()),
            str(merged_dir),
            "--outfile", str(gguf_path),
            "--outtype", "f32",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert gguf_path.is_file()

    result = run_export_check_from_factories(
        base_factory=lambda: make_hf_evaluator(str(base_dir)),
        ref_factory=lambda: make_hf_adapter_evaluator(
            str(adapter_dir), str(base_dir)
        ),
        exported_factory=lambda: make_gguf_evaluator(
            str(gguf_path), llama_cli=str(llama_cli)
        ),
        prompts=["hello world", "hi there friend", "the quick brown fox jumps"],
    )
    assert result.passed is True
    assert result.verdict == "PASS"
    assert result.delta_lost is False
    assert result.active_prompt_count >= 1
    assert result.exported_nll is None

    # Hostile prompts reach the real binary through -f, not as argv options.
    gguf_eval = make_gguf_evaluator(str(gguf_path), llama_cli=str(llama_cli))
    for hostile in ("-nonsense", "--temp", "@file"):
        out = gguf_eval.generate(hostile, max_new_tokens=8)
        assert isinstance(out.text, str)



def _setup_gguf_dirs(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "mock-base"}), encoding="utf-8"
    )
    gguf_file = tmp_path / "model.gguf"
    gguf_file.write_bytes(b"dummy")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("DELTA prompt one\nplain prompt two\n", encoding="utf-8")
    return adapter_dir, gguf_file, prompts


def _put_fake_on_path(monkeypatch, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = _fake_llama_cli(bin_dir)
    monkeypatch.setenv(
        "PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("LLAMA_CPP_PATH", raising=False)
    return script


@needs_fake_llama_cli
def test_cli_gguf_intact_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter_dir, gguf_file, prompts = _setup_gguf_dirs(tmp_path)
    script = _put_fake_on_path(monkeypatch, tmp_path)

    with patch("soup_cli.eval.export_check.make_hf_evaluator") as mock_hf_eval, \
         patch("soup_cli.eval.export_check.make_hf_adapter_evaluator") as mock_ref_eval:
        mock_hf_eval.return_value = _base_evaluator()
        mock_ref_eval.return_value = _ref_evaluator()

        result = runner.invoke(app, [
            "eval", "export-check",
            "--adapter", str(adapter_dir),
            "--exported", str(gguf_file),
            "--prompts", str(prompts),
            "--format", "json",
        ])
    assert result.exit_code == EXIT_OK, result.output
    data = json.loads(result.output)
    assert data["passed"] is True
    assert data["delta_lost"] is False
    assert data["base_nll"] == 2.0
    assert data["ref_nll"] == 1.0
    assert data["exported_nll"] is None
    assert data["verdict_basis"] == "greedy agreement only"
    assert data["llama_cli"] == os.path.realpath(script)


@needs_fake_llama_cli
def test_cli_gguf_destroyed_delta_fails_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter_dir, gguf_file, prompts = _setup_gguf_dirs(tmp_path)
    script = _put_fake_on_path(monkeypatch, tmp_path)
    _set_fake_mode(script, {"force": "base"})

    with patch("soup_cli.eval.export_check.make_hf_evaluator") as mock_hf_eval, \
         patch("soup_cli.eval.export_check.make_hf_adapter_evaluator") as mock_ref_eval:
        mock_hf_eval.return_value = _base_evaluator()
        mock_ref_eval.return_value = _ref_evaluator()

        result = runner.invoke(app, [
            "eval", "export-check",
            "--adapter", str(adapter_dir),
            "--exported", str(gguf_file),
            "--prompts", str(prompts),
            "--format", "json",
        ])
    assert result.exit_code == EXIT_GATE_FAILED
    data = json.loads(result.output)
    assert data["passed"] is False
    assert data["delta_lost"] is True
    assert data["verdict"] == "DELTA_LOST"


def test_cli_gguf_missing_llama_cli_exits_runtime_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter_dir, gguf_file, prompts = _setup_gguf_dirs(tmp_path)
    _no_llama_cli_env(monkeypatch, tmp_path)

    with patch("soup_cli.eval.export_check.make_hf_evaluator") as mock_hf_eval, \
         patch("soup_cli.eval.export_check.make_hf_adapter_evaluator") as mock_ref_eval:
        mock_hf_eval.return_value = _base_evaluator()
        mock_ref_eval.return_value = _ref_evaluator()

        result = runner.invoke(app, [
            "eval", "export-check",
            "--adapter", str(adapter_dir),
            "--exported", str(gguf_file),
            "--prompts", str(prompts),
            "--format", "json",
        ])
    assert result.exit_code == EXIT_RUNTIME_ERROR
    assert "llama-cli" in _clean_output(result.output)
    assert "using deterministic stubs" not in _clean_output(result.output)


def test_cli_gguf_missing_llama_cli_with_allow_stub_fails_gate(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    adapter_dir, gguf_file, prompts = _setup_gguf_dirs(tmp_path)
    _no_llama_cli_env(monkeypatch, tmp_path)

    with patch("soup_cli.eval.export_check.make_hf_evaluator") as mock_hf_eval, \
         patch("soup_cli.eval.export_check.make_hf_adapter_evaluator") as mock_ref_eval:
        mock_hf_eval.return_value = _base_evaluator()
        mock_ref_eval.return_value = _ref_evaluator()

        result = runner.invoke(app, [
            "eval", "export-check",
            "--adapter", str(adapter_dir),
            "--exported", str(gguf_file),
            "--prompts", str(prompts),
            "--format", "json",
            "--allow-stub",
        ])
    assert result.exit_code == EXIT_GATE_FAILED
    data = json.loads(result.output)
    assert data["stub"] is True
    assert data["passed"] is False
