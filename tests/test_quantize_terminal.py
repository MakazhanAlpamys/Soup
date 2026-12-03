"""The export command printed by quantize can be copied without changing its arguments."""

import shlex

import pytest
from rich.console import Console
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands.export import GGUF_QUANT_TYPES
from tests.conftest import make_cli_runner, strip_ansi

runner = make_cli_runner()
VALUES = ["plain", "x[red]n", "[/]n", "n:warning:", "x\\[n", "n\\\\", "x\x9b\u202en"]


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("fmt", ["gguf", "onnx", "tensorrt"])
@pytest.mark.parametrize("width", [48, 500])
def test_export_arguments_survive_the_printed_command(monkeypatch, value, fmt, width):
    monkeypatch.setattr("soup_cli.commands.quantize.console", Console(width=width, height=100))
    model = f"model {value}" + "m" * 80
    output = f"output {value}" + "o" * 80

    result = runner.invoke(app, ["quantize", model, "--to", fmt, "--output", output])

    assert result.exit_code == 0, result.output
    command = next(
        line.strip()
        for line in strip_ansi(result.output).splitlines()
        if line.strip().startswith("soup export ")
    )
    expected = ["soup", "export", "--model", model.replace("\x9b\u202e", ""), "--format", fmt]
    if fmt == "gguf":
        expected += ["--quant", "q4_k_m"]
    expected += ["--output", output.replace("\x9b\u202e", "")]
    assert shlex.split(command) == expected
    assert "\x9b" not in result.output and "\u202e" not in result.output


@pytest.mark.parametrize("value", VALUES)
def test_invalid_format_is_named_literally(monkeypatch, value):
    monkeypatch.setattr("soup_cli.commands.quantize.console", Console(width=500, height=100))

    result = runner.invoke(app, ["quantize", "model", "--to", value])

    assert result.exit_code == 2
    assert strip_ansi(result.output).strip() == (
        f"--to must be one of ['gguf', 'onnx', 'tensorrt']; got {value!r}"
    )


def test_command_and_refusal_keep_their_styles(monkeypatch):
    monkeypatch.setattr(
        "soup_cli.commands.quantize.console",
        Console(
            width=500, height=100, force_terminal=True, no_color=False, color_system="standard"
        ),
    )
    good = runner.invoke(app, ["quantize", "model"])
    bad = runner.invoke(app, ["quantize", "model", "--to", "nope"])
    assert good.exit_code == 0 and bad.exit_code == 2
    assert "\x1b[1m  soup export --model model --format gguf --quant q4_k_m\x1b[0m" in good.output
    assert (
        "\x1b[31m--to must be one of ['gguf', 'onnx', 'tensorrt']; got 'nope'\x1b[0m" in bad.output
    )


def test_gguf_quant_map_ratchet():
    from soup_cli.commands.quantize import GGUF_QUANT_FOR_BITS

    assert dict(GGUF_QUANT_FOR_BITS) == {
        4: "q4_k_m",
        5: "q5_k_m",
        8: "q8_0",
        16: "f16",
    }
    assert set(GGUF_QUANT_FOR_BITS.values()) <= set(GGUF_QUANT_TYPES)


@pytest.mark.parametrize(
    ("bits", "expected_quant"),
    [(4, "q4_k_m"), (5, "q5_k_m"), (8, "q8_0"), (16, "f16")],
)
@pytest.mark.parametrize("to_flag", ["gguf", " GGUF "])
def test_mapped_gguf_widths_pass_export_quant_check(
    tmp_path, monkeypatch, bits, expected_quant, to_flag
):
    model_dir = tmp_path / "out"
    model_dir.mkdir()
    monkeypatch.setattr("soup_cli.commands.quantize.console", Console(width=500, height=100))

    result = runner.invoke(
        app,
        ["quantize", str(model_dir), "--to", to_flag, "--bits", str(bits)],
    )

    assert result.exit_code == 0, result.output
    command = next(
        line.strip()
        for line in strip_ansi(result.output).splitlines()
        if line.strip().startswith("soup export ")
    )
    printed_argv = shlex.split(command)
    quant_index = printed_argv.index("--quant") + 1
    assert printed_argv[quant_index] == expected_quant
    assert expected_quant in GGUF_QUANT_TYPES

    monkeypatch.setattr("soup_cli.commands.export._transformers_missing", lambda: True)
    export_res = CliRunner().invoke(app, printed_argv[1:])
    plain_export = " ".join(strip_ansi(export_res.output).split())
    assert "Unsupported quantization" not in plain_export, plain_export
    assert "requires transformers" in plain_export, plain_export


@pytest.mark.parametrize("bits", [1, 2, 3, 6, 7, 9, 10, 11, 12, 13, 14, 15])
@pytest.mark.parametrize("to_flag", ["gguf", "GGUF"])
def test_unmapped_gguf_widths_exit_two_without_run_line(monkeypatch, bits, to_flag):
    monkeypatch.setattr("soup_cli.commands.quantize.console", Console(width=500, height=100))

    result = runner.invoke(app, ["quantize", "./out", "--to", to_flag, "--bits", str(bits)])

    plain = " ".join(strip_ansi(result.output).split())
    assert result.exit_code == 2, plain
    assert "Run:" not in plain, plain
    assert "soup export" not in plain, plain
    assert "4, 5, 8, 16" in plain, plain


@pytest.mark.parametrize("fmt", ["onnx", "tensorrt"])
def test_non_gguf_formats_keep_one_to_sixteen_bits_range(monkeypatch, fmt):
    monkeypatch.setattr("soup_cli.commands.quantize.console", Console(width=500, height=100))

    ok = runner.invoke(app, ["quantize", "./out", "--to", fmt, "--bits", "3"])
    plain_ok = " ".join(strip_ansi(ok.output).split())
    assert ok.exit_code == 0, plain_ok
    assert "Run:" in plain_ok
    assert f"soup export --model ./out --format {fmt}" in plain_ok

    for bad_bits in ("0", "17"):
        bad = runner.invoke(app, ["quantize", "./out", "--to", fmt, "--bits", bad_bits])
        plain_bad = " ".join(strip_ansi(bad.output).split())
        assert bad.exit_code == 2, plain_bad
        assert "--bits must be in [1, 16]" in plain_bad, plain_bad
