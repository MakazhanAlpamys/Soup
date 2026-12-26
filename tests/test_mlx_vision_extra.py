"""Tests for the ``[mlx-vision]`` extra, lazy ``mlx_vlm`` imports, and named MLX vision refusal."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]

_EXPECTED_MLX_VISION_PACKAGES = {
    "mlx",
    "mlx-vlm",
    "transformers",
    "datasets",
    "jinja2",
    "sentencepiece",
    "miniaudio",
    "tqdm",
    "pillow",
    "requests",
    "llguidance",
    "mlx-audio",
    "opencv-python",
    "fastapi",
    "python-multipart",
    "starlette",
    "uvicorn",
    "websockets",
    "numpy",
    "cryptography",
}

_CANDIDATE_VERSIONS = {
    "mlx": "0.32.5",
    "mlx-lm": "0.32.2",
    "mlx-vlm": "0.7.12",
    "transformers": "5.16.1",
    "datasets": "4.0.0",
    "jinja2": "3.1.6",
    "sentencepiece": "0.2.0",
    "miniaudio": "1.59",
    "tqdm": "4.66.2",
    "pillow": "10.3.0",
    "requests": "2.31.0",
    "llguidance": "1.7.0",
    "mlx-audio": "0.6.2",
    "opencv-python": "4.12.0.88",
    "fastapi": "0.104.0",
    "python-multipart": "0.0.9",
    "starlette": "1.0.1",
    "uvicorn": "0.30.0",
    "websockets": "14.0",
    "numpy": "2.2.0",
    "cryptography": "43.0.0",
    "typer": "0.24.0",
    "click": "8.1.8",
    "rich": "14.0.0",
    "pydantic": "2.14.0",
    "pyyaml": "6.0.2",
    "huggingface-hub": "1.0.0",
    "plotext": "5.3.2",
    "packaging": "25.0",
    "platformdirs": "4.0.0",
}


def _project_table() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as fh:
        return tomllib.load(fh)["project"]


def _extra_reqs(name: str) -> dict[str, Requirement]:
    extras = _project_table()["optional-dependencies"]
    reqs = [Requirement(line) for line in extras[name]]
    return {canonicalize_name(req.name): req for req in reqs}


def test_mlx_vision_extra_pins_wheel_and_declared_dependencies():
    extra = _extra_reqs("mlx-vision")
    assert set(extra) == _EXPECTED_MLX_VISION_PACKAGES
    assert str(extra["mlx-vlm"].specifier) == "==0.7.12"
    assert str(extra["mlx"].specifier) == ">=0.32.4"
    assert extra["transformers"].specifier == SpecifierSet(">=5.16.1,<6.0.0")
    assert extra["datasets"].specifier == SpecifierSet(">=4.0.0")
    assert extra["cryptography"].specifier == SpecifierSet(">=43.0.0")


def test_text_mlx_and_core_stay_free_of_mlx_vlm():
    project = _project_table()
    extras = project["optional-dependencies"]
    mlx = _extra_reqs("mlx")
    assert mlx["mlx"].specifier == SpecifierSet(">=0.31.2")
    assert mlx["mlx-lm"].specifier == SpecifierSet(">=0.31.3")
    assert mlx["transformers"].specifier == SpecifierSet(">=5.16.1,<6.0.0")
    assert "mlx-vlm" not in mlx

    core_names = {canonicalize_name(Requirement(dep).name) for dep in project["dependencies"]}
    assert "mlx-vlm" not in core_names
    for extra_name in ("train", "all"):
        names = {canonicalize_name(Requirement(dep).name) for dep in extras[extra_name]}
        assert "mlx-vlm" not in names
        assert all(
            "mlx-vision" not in Requirement(dep).extras for dep in extras[extra_name]
        )


@pytest.mark.parametrize("py_version", ["3.11", "3.12", "3.13"])
def test_combined_mlx_and_mlx_vision_extras_resolve_across_supported_pythons(py_version: str):
    project = _project_table()
    requires_python = SpecifierSet(project["requires-python"])
    assert Version(f"{py_version}.0") in requires_python

    env = {
        "python_version": py_version,
        "python_full_version": f"{py_version}.0",
        "sys_platform": "darwin",
        "platform_system": "Darwin",
        "platform_machine": "arm64",
    }
    raw_lines = (
        list(project["dependencies"])
        + list(project["optional-dependencies"]["mlx"])
        + list(project["optional-dependencies"]["mlx-vision"])
    )
    merged: dict[str, SpecifierSet] = {}
    for line in raw_lines:
        req = Requirement(line)
        if req.marker and not req.marker.evaluate(env):
            continue
        pkg = canonicalize_name(req.name)
        merged[pkg] = merged.get(pkg, SpecifierSet()) & req.specifier

    # Shared pins between `[mlx]` and `[mlx-vision]` must remain jointly satisfiable.
    assert "0.32.4" in merged["mlx"]
    assert "0.31.2" not in merged["mlx"]
    assert "0.7.12" in merged["mlx-vlm"]
    assert "5.16.1" in merged["transformers"]
    assert "6.0.0" not in merged["transformers"]
    for pkg, spec in merged.items():
        candidate = _CANDIDATE_VERSIONS.get(pkg)
        assert candidate is not None, f"Add a candidate version for {pkg}"
        assert Version(candidate) in spec, f"{pkg}=={candidate} fails combined spec {spec}"


def test_import_soup_cli_and_mlx_modules_do_not_load_mlx_vlm():
    probe = (
        "import sys\n"
        "import soup_cli\n"
        "import soup_cli.cli\n"
        "import soup_cli.utils.mlx\n"
        "import soup_cli.trainer.mlx_routing\n"
        "print('mlx_vlm' in sys.modules)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert proc.stdout.strip() == "False"


def test_mlx_vlm_lazy_helpers_report_missing_extra(monkeypatch: pytest.MonkeyPatch):
    from soup_cli.utils.mlx import detect_mlx_vlm, import_mlx_vlm

    monkeypatch.setitem(sys.modules, "mlx_vlm", None)
    assert detect_mlx_vlm() is False
    with pytest.raises(ImportError, match=r"soup-cli\[mlx-vision\]"):
        import_mlx_vlm()


@pytest.mark.parametrize("data_format", ["llava", "sharegpt4v"])
def test_config_load_refuses_mlx_sft_vision_by_name(data_format: str):
    from soup_cli.config.loader import load_config_from_string

    yaml_text = (
        "base: local-qwen2-vl\n"
        "backend: mlx\n"
        "task: sft\n"
        "modality: vision\n"
        "data:\n"
        "  train: ./vision.jsonl\n"
        f"  format: {data_format}\n"
        "  image_dir: ./images\n"
        "training:\n"
        "  quantization: none\n"
        "  lora:\n"
        "    r: 4\n"
        "    alpha: 8\n"
    )
    with pytest.raises(ValueError) as exc_info:
        load_config_from_string(yaml_text)
    msg = str(exc_info.value)
    assert "backend='mlx'" in msg
    assert "task='sft'" in msg
    assert "modality='vision'" in msg
    assert "backend: transformers" in msg


def test_resolve_trainer_refuses_mlx_sft_vision_when_validation_bypassed():
    from soup_cli.config.schema import SoupConfig
    from soup_cli.trainer.mlx_routing import resolve_trainer

    bypassed_ns = SimpleNamespace(
        backend="mlx",
        task="sft",
        modality="vision",
        training=SimpleNamespace(preference_loss="dpo"),
    )
    bypassed_cfg = SoupConfig(
        base="local-qwen2-vl",
        backend="mlx",
        task="sft",
        modality="text",
        data={"train": "./vision.jsonl", "format": "llava"},
    ).model_copy(update={"modality": "vision"})

    for cfg in (bypassed_ns, bypassed_cfg):
        with pytest.raises(ValueError) as exc_info:
            resolve_trainer(cfg)
        msg = str(exc_info.value)
        assert "backend='mlx'" in msg
        assert "task='sft'" in msg
        assert "modality='vision'" in msg
        assert "backend: transformers" in msg


@pytest.mark.parametrize("data_format", ["llava", "sharegpt4v"])
def test_transformers_vision_and_mlx_text_controls_remain_valid(data_format: str):
    from soup_cli.config.loader import load_config_from_string
    from soup_cli.trainer.mlx_routing import resolve_trainer
    from soup_cli.trainer.mlx_sft import MLXSFTTrainerWrapper

    vision_cfg = load_config_from_string(
        "base: local-qwen2-vl\n"
        "backend: transformers\n"
        "task: sft\n"
        "modality: vision\n"
        "data:\n"
        "  train: ./vision.jsonl\n"
        f"  format: {data_format}\n"
        "  image_dir: ./images\n"
        "training:\n"
        "  quantization: none\n"
    )
    assert resolve_trainer(vision_cfg) == (None, {})

    text_cfg = load_config_from_string(
        "base: mlx-community/tiny\n"
        "backend: mlx\n"
        "task: sft\n"
        "modality: text\n"
        "data:\n"
        "  train: ./text.jsonl\n"
        "  format: chatml\n"
        "training:\n"
        "  epochs: 1\n"
    )
    assert resolve_trainer(text_cfg) == (MLXSFTTrainerWrapper, {})
