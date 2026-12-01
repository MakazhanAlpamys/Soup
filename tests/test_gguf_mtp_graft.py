"""GGUF export keeps the base model's MTP head when a LoRA merge drops it.

``transformers`` does not load or save Qwen3.5/3.6/3.8 ``mtp.*`` tensors, so a merged
adapter used to reach llama.cpp without its multi-token-prediction head and was
converted with ``--no-mtp``. LoRA does not train that head, so the base model's
copy is the right one: export grafts it back and the GGUF keeps speculative
decoding (``llama-server --spec-type draft-mtp``).
"""

import json
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from soup_cli.cli import app
from soup_cli.commands import export as export_mod
from soup_cli.utils import gguf_mtp
from soup_cli.utils.gguf_mtp import GRAFT_SHARD, graft_base_mtp
from tests.conftest import strip_ansi

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

MTP_CONFIG = {"architectures": ["Qwen3_5ForCausalLM"], "mtp_num_hidden_layers": 1}
BASE_TENSORS = {
    "model.layers.0.weight": torch.arange(4, dtype=torch.bfloat16),
    "mtp.fc.weight": torch.tensor([1.5, -2.0], dtype=torch.bfloat16),
    "mtp.layers.0.mlp.up_proj.weight": torch.tensor([[0.25, 3.0]], dtype=torch.bfloat16),
}


def _write_checkpoint(directory: Path, tensors: dict, *, sharded: bool = False) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(MTP_CONFIG))
    if not sharded:
        safetensors_torch.save_file(tensors, str(directory / "model.safetensors"))
        return
    weight_map = {}
    for index, (name, tensor) in enumerate(tensors.items()):
        shard = f"model-{index:05d}.safetensors"
        safetensors_torch.save_file({name: tensor}, str(directory / shard))
        weight_map[name] = shard
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map})
    )


def _all_tensors(directory: Path) -> dict:
    from safetensors import safe_open

    index = json.loads((directory / "model.safetensors.index.json").read_text())
    out = {}
    for name, shard in index["weight_map"].items():
        with safe_open(str(directory / shard), "pt") as handle:
            out[name] = handle.get_tensor(name)
    return out


@pytest.fixture
def base_dir(tmp_path):
    base = tmp_path / "base"
    _write_checkpoint(base, BASE_TENSORS)
    return base


def _merged(tmp_path, *, sharded=False, extra=None):
    merged = tmp_path / "merged"
    tensors = {"model.layers.0.weight": torch.ones(4, dtype=torch.float16)}
    tensors.update(extra or {})
    _write_checkpoint(merged, tensors, sharded=sharded)
    return merged


@pytest.mark.parametrize("sharded", [False, True])
def test_graft_copies_every_mtp_tensor_with_its_values(tmp_path, base_dir, sharded):
    merged = _merged(tmp_path, sharded=sharded)
    assert graft_base_mtp(base_dir, merged) == 2
    tensors = _all_tensors(merged)
    assert sorted(tensors) == sorted(BASE_TENSORS)
    for name in ("mtp.fc.weight", "mtp.layers.0.mlp.up_proj.weight"):
        assert torch.equal(tensors[name].float(), BASE_TENSORS[name].float())
    # The merged body is untouched: only the head comes from the base.
    assert torch.equal(tensors["model.layers.0.weight"], torch.ones(4, dtype=torch.float16))


def test_grafted_head_takes_the_merged_checkpoint_dtype(tmp_path, base_dir):
    merged = _merged(tmp_path)
    graft_base_mtp(base_dir, merged)
    assert _all_tensors(merged)["mtp.fc.weight"].dtype == torch.float16


def test_graft_makes_the_checkpoint_count_as_having_mtp(tmp_path, base_dir):
    merged = _merged(tmp_path)
    graft_base_mtp(base_dir, merged)
    # needs_no_mtp returns before probing the converter when MTP tensors are saved.
    assert gguf_mtp.needs_no_mtp(merged, tmp_path / "unused.py") is False


def test_merged_checkpoint_that_already_has_mtp_is_left_alone(tmp_path, base_dir):
    merged = _merged(tmp_path, extra={"mtp.fc.weight": torch.zeros(2, dtype=torch.float16)})
    before = sorted(path.name for path in merged.iterdir())
    assert graft_base_mtp(base_dir, merged) == 0
    assert sorted(path.name for path in merged.iterdir()) == before


def test_base_without_mtp_grafts_nothing(tmp_path):
    base = tmp_path / "base"
    _write_checkpoint(base, {"model.layers.0.weight": torch.ones(4)})
    merged = _merged(tmp_path)
    assert graft_base_mtp(base, merged) == 0
    assert not (merged / GRAFT_SHARD).exists()
    assert not (merged / "model.safetensors.index.json").exists()


def test_base_index_shard_outside_its_directory_is_refused(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text(json.dumps(MTP_CONFIG))
    safetensors_torch.save_file(
        {"mtp.fc.weight": torch.ones(2)}, str(tmp_path / "outside.safetensors")
    )
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "../outside.safetensors"}})
    )
    merged = _merged(tmp_path)
    with pytest.raises(ValueError, match="escapes the model directory"):
        graft_base_mtp(base, merged)
    assert not (merged / GRAFT_SHARD).exists()


def _hub_snapshot(tmp_path, shard_rel):
    """A Hub-cache layout: snapshot files point into the repo's blobs/ folder."""
    repo = tmp_path / "hub" / "models--org--base"
    snapshot = repo / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    (repo / "blobs").mkdir()
    (snapshot / "config.json").write_text(json.dumps(MTP_CONFIG))
    target = (snapshot / shard_rel).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    safetensors_torch.save_file({"mtp.fc.weight": torch.ones(2)}, str(target))
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": shard_rel}})
    )
    return snapshot


@pytest.mark.parametrize(
    "shard_rel",
    ["../../blobs/0123.safetensors", "../../../blobs/f0/0123.safetensors"],
    ids=["repo-blobs", "shared-hub-blobs"],
)
def test_hub_cache_snapshot_may_point_into_the_cache_blobs(tmp_path, monkeypatch, shard_rel):
    monkeypatch.setattr(gguf_mtp, "_hub_cache_dir", lambda: tmp_path / "hub")
    snapshot = _hub_snapshot(tmp_path, shard_rel)
    merged = _merged(tmp_path)
    assert graft_base_mtp(snapshot, merged) == 1


def test_hub_cache_snapshot_may_not_point_outside_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_mtp, "_hub_cache_dir", lambda: tmp_path / "hub")
    snapshot = _hub_snapshot(tmp_path, "../../../../elsewhere.safetensors")
    merged = _merged(tmp_path)
    with pytest.raises(ValueError, match="escapes the model directory"):
        graft_base_mtp(snapshot, merged)


def test_snapshot_lookalike_outside_the_real_cache_does_not_widen_the_root(
    tmp_path, monkeypatch
):
    # Shaped like <hub>/models--*/snapshots/x, but not in the real Hub cache.
    monkeypatch.setattr(gguf_mtp, "_hub_cache_dir", lambda: tmp_path / "real-cache")
    snapshot = _hub_snapshot(tmp_path, "../../blobs/0123.safetensors")
    merged = _merged(tmp_path)
    with pytest.raises(ValueError, match="escapes the model directory"):
        graft_base_mtp(snapshot, merged)


def test_head_takes_the_main_float_dtype_not_the_first_tensor(tmp_path, base_dir):
    merged = tmp_path / "merged"
    _write_checkpoint(merged, {
        "a.small_f32_scale": torch.ones(1, dtype=torch.float32),
        "b.weight": torch.ones(2, dtype=torch.float16),
        "c.weight": torch.ones(2, dtype=torch.float16),
    })
    graft_base_mtp(base_dir, merged)
    assert _all_tensors(merged)["mtp.fc.weight"].dtype == torch.float16


@pytest.mark.parametrize("sharded", [False, True])
def test_failed_write_leaves_the_merged_checkpoint_as_it_was(
    tmp_path, base_dir, monkeypatch, sharded
):
    merged = _merged(tmp_path, sharded=sharded)
    before = {path.name: path.read_bytes() for path in merged.iterdir()}

    def broken_save(tensors, filename, metadata=None):
        Path(filename).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(safetensors_torch, "save_file", broken_save)
    with pytest.raises(OSError, match="disk full"):
        graft_base_mtp(base_dir, merged)
    assert {path.name: path.read_bytes() for path in merged.iterdir()} == before


def test_existing_graft_shard_is_not_overwritten(tmp_path, base_dir):
    merged = _merged(tmp_path)
    (merged / GRAFT_SHARD).write_bytes(b"someone else's file")
    with pytest.raises(ValueError, match="already exists"):
        graft_base_mtp(base_dir, merged)
    assert (merged / GRAFT_SHARD).read_bytes() == b"someone else's file"


# --- the export command ---------------------------------------------------------


@pytest.fixture
def export_adapter(tmp_path, monkeypatch, base_dir):
    monkeypatch.chdir(tmp_path)
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    tool = tmp_path / "llama.cpp"
    tool.mkdir()
    (tool / "convert_hf_to_gguf.py").write_text(
        "import sys\n"
        "if '--print-supported-models' in sys.argv:\n"
        "    print('Supported models:\\nTEXT:\\n - Qwen3_5ForCausalLM')\n"
        "    sys.exit(0)\n"
        "print('options: --no-mtp')\n",
        encoding="utf-8",
    )
    seen = {}
    real_run = subprocess.run
    monkeypatch.setattr(export_mod, "_find_llama_cpp", lambda path=None: tool)
    monkeypatch.setattr(export_mod, "_install_convert_deps", lambda **kwargs: None)
    monkeypatch.setattr(export_mod, "_maybe_attach_export", lambda **kwargs: None)
    monkeypatch.setattr(export_mod, "_check_gguf_capabilities", lambda *a, **k: None)

    def fake_merge(adapter_path, base_model, output_dir, trust_remote_code=False):
        _write_checkpoint(Path(output_dir), {"model.layers.0.weight": torch.ones(4)})

    monkeypatch.setattr(export_mod, "_merge_adapter", fake_merge)

    def run(command, **kwargs):
        if "--help" in command or "--print-supported-models" in command:
            return real_run(command, **kwargs)
        seen["command"] = command
        merged = Path(command[2])
        names = set()
        for shard in merged.glob("*.safetensors"):
            names.update(gguf_mtp.read_header(str(shard)))
        seen["names"] = names
        Path(command[command.index("--outfile") + 1]).write_bytes(b"gguf fixture")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)

    def invoke(*, target_modules=("q_proj",), resolved=base_dir):
        (adapter / "adapter_config.json").write_text(
            json.dumps(
                {"base_model_name_or_path": "org/base", "target_modules": list(target_modules)}
            )
        )
        monkeypatch.setattr(
            gguf_mtp, "resolve_base_checkpoint", lambda base, **kwargs: resolved
        )
        result = CliRunner().invoke(
            app,
            [
                "export", "--model", str(adapter), "--llama-cpp", str(tool),
                "--quant", "f16", "--output", str(tmp_path / "out.gguf"),
            ],
        )
        return result, seen

    return invoke


def test_export_grafts_the_base_head_instead_of_dropping_it(export_adapter):
    result, seen = export_adapter()
    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "--no-mtp" not in seen["command"]
    assert {"mtp.fc.weight", "mtp.layers.0.mlp.up_proj.weight"} <= seen["names"]
    output = " ".join(strip_ansi(result.output).split())
    assert "Kept the base model's MTP head (2 tensors)" in output


def test_export_drops_the_head_when_the_adapter_trained_mtp_modules(export_adapter):
    result, seen = export_adapter(target_modules=("q_proj", "mtp.fc"))
    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "--no-mtp" in seen["command"]
    assert not any(name.startswith("mtp.") for name in seen["names"])
    output = " ".join(strip_ansi(result.output).split())
    assert "adapter targets MTP modules" in output


def test_export_falls_back_to_no_mtp_when_the_base_is_not_available(export_adapter):
    result, seen = export_adapter(resolved=None)
    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "--no-mtp" in seen["command"]
    output = " ".join(strip_ansi(result.output).split())
    assert "base checkpoint is not available locally" in output


def test_export_falls_back_when_a_base_shard_is_missing(export_adapter, tmp_path):
    broken = tmp_path / "broken-base"
    broken.mkdir()
    (broken / "config.json").write_text(json.dumps(MTP_CONFIG))
    (broken / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"mtp.fc.weight": "missing.safetensors"}})
    )
    result, seen = export_adapter(resolved=broken)
    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert "--no-mtp" in seen["command"]
    output = " ".join(strip_ansi(result.output).split())
    assert "MTP head not kept" in output
