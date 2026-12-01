"""#1811 — ``soup serve --backend vllm|sglang|mii|mlx`` refuses the flags only transformers applies.

The only consumers of ``--structured-output`` / ``--json-schema`` /
``--regex-pattern``, ``--reasoning-parser``, ``--trace-log`` and
``--record-thumbs`` are in the transformers branch of ``serve``. On vLLM and
SGLang the app was built with no constraint, parser, trace writer or thumbs
log, and MII returned before the structured-output checks ran at all: exit 0, a
missing ``--json-schema`` file never opened, ``--trace-log`` never created. A
client relying on the schema got unconstrained output.

They are now refused with exit 2 before any engine is built, naming the first
flag given (in the refusal order) and the backend. ``--structured-output`` is
compared stripped and lowered, so ``off``, ``OFF`` and `` Off `` all mean "no
constraint" and are not refused — but only the comparison is normalised: the
value itself is passed on untouched and still goes through ``validate_mode``.
(``--backend mlx`` refuses the same flags earlier, in ``validate_serve_options``,
with its own message.)
"""

from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app

pytest.importorskip("fastapi")  # serve exits before the backend check without it

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _plain(text: str) -> str:
    return " ".join(_ANSI_RE.sub("", text).split())


@pytest.fixture()
def model_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "model"
    directory.mkdir()
    return directory


def _serve(model_dir, backend, *extra):
    return CliRunner().invoke(
        app, ["serve", "--model", str(model_dir), "--backend", backend, *extra]
    )


_FLAGS = [
    pytest.param(("--structured-output", "json", "--json-schema", "missing.json"),
                 ["--structured-output"], id="json-schema"),
    pytest.param(("--json-schema", "missing.json"),
                 ["--json-schema"], id="json-schema-alone"),
    pytest.param(("--structured-output", "regex", "--regex-pattern", "[a-z]+"),
                 ["--structured-output"], id="regex"),
    pytest.param(("--regex-pattern", "[a-z]+"),
                 ["--regex-pattern"], id="regex-alone"),
    pytest.param(("--reasoning-parser", "deepseek-r1"), ["--reasoning-parser"], id="reasoning"),
    pytest.param(("--trace-log", "t.jsonl"), ["--trace-log"], id="trace-log"),
    pytest.param(("--record-thumbs", "thumbs.db"), ["--record-thumbs"], id="record-thumbs"),
]


@pytest.mark.parametrize("backend", ["vllm", "sglang", "mii"])
@pytest.mark.parametrize("args,named", _FLAGS)
def test_a_transformers_only_flag_is_refused_on_another_backend(
    model_dir, tmp_path, backend, args, named
):
    # mlx is not listed: it is refused earlier, by validate_serve_options
    # (serve.py:375, mlx_serve.py:130), with its own message.
    result = _serve(model_dir, backend, *args)
    out = _plain(result.output)
    assert result.exit_code == 2, (result.exit_code, out)
    for flag in named:
        assert f"{flag} requires --backend transformers" in out
    assert f"the {backend} backend does not support it" in out
    assert not (tmp_path / "t.jsonl").exists()
    assert not (tmp_path / "thumbs.db").exists()


def test_several_flags_name_the_first_in_refusal_order(model_dir):
    result = _serve(model_dir, "vllm", "--reasoning-parser", "qwen3", "--trace-log", "t.jsonl")
    out = _plain(result.output)
    assert result.exit_code == 2
    assert "--reasoning-parser requires --backend transformers" in out


@pytest.mark.parametrize("backend", ["vllm", "sglang", "mii"])
def test_control_without_those_flags_the_backend_path_is_reached(model_dir, backend):
    # No engine is installed here, so the run stops at the backend's own check,
    # which is past the new refusal.
    result = _serve(model_dir, backend)
    out = _plain(result.output)
    assert "requires --backend transformers" not in out


@pytest.mark.parametrize("spelling", ["off", "OFF", " Off "])
def test_control_structured_output_off_spellings_are_not_refused(model_dir, spelling):
    # The refusal strips and lowercases the mode, like validate_mode does:
    # " Off " must not slip past as a non-off mode.
    result = _serve(model_dir, "vllm", "--structured-output", spelling)
    assert "requires --backend transformers" not in _plain(result.output)


def test_control_the_raw_mode_still_reaches_validate_mode(model_dir):
    # Only the refusal comparison normalises the mode: the value passed on
    # is untouched, so validate_mode sees ' Bogus ' — with its spaces and
    # case — and refuses it naming that raw spelling. Had serve normalised
    # the value first, the message would show 'bogus'.
    result = _serve(model_dir, "transformers", "--structured-output", " Bogus ")
    out = _plain(result.output)
    assert result.exit_code == 1, (result.exit_code, out)
    assert "Unknown structured-output mode: ' Bogus '" in out
