"""Per-arm native MLX revision binding through the public sweep command."""

from __future__ import annotations

import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from soup_cli.utils import run_provenance as provenance
from tests.conftest import strip_ansi
from tests.test_mlx_base_revision import native_boundary as native_boundary
from tests.test_sweep_base_revision import BASE, FIRST, OTHER, SECOND
from tests.test_sweep_base_revision import sweep_cli as sweep_cli


@pytest.mark.parametrize(
    "second_base", [BASE, "owner/second-base"], ids=["moving-hub", "two-bases"],
)
def test_mlx_sweep_arms_use_their_own_revision(
    sweep_cli, native_boundary, monkeypatch, second_base,
):
    import huggingface_hub

    from soup_cli.trainer import dispatch
    from soup_cli.utils.mlx import load_mlx_model
    from soup_cli.utils.mlx_rope import resolve_mlx_rope_scaling

    sweep_cli.state.config["backend"] = "mlx"
    bases = (BASE, second_base)
    revisions = (FIRST, SECOND)
    snapshots = {FIRST: sweep_cli.root / "first.json", SECOND: sweep_cli.root / "second.json"}
    snapshots[FIRST].write_text('{"max_position_embeddings":64}', encoding="utf-8")
    snapshots[SECOND].write_text('{"max_position_embeddings":32}', encoding="utf-8")
    configs = []

    def hf_hub_download(repo_id, filename, **kwargs):
        assert filename == "config.json"
        configs.append((repo_id, kwargs))
        if kwargs.get("local_files_only"):
            raise FileNotFoundError("cold cache")
        return str(snapshots[kwargs.get("revision", FIRST)])

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)

    class OfflineTrainer:
        def __init__(self, cfg):
            self.cfg = cfg

        def setup(self, dataset):
            assert len(dataset["train"]) == 1
            _, overrides = resolve_mlx_rope_scaling(self.cfg.base, 128, "linear")
            load_mlx_model(self.cfg.base, model_config=overrides, return_config=True)

        def train(self, **kwargs):
            load_mlx_model(self.cfg.base)
            load_mlx_model(OTHER)
            output = Path(self.cfg.output) / self.cfg.experiment_name
            output.mkdir(parents=True)
            return {"output_dir": str(output), "initial_loss": 1.0, "final_loss": 0.5,
                    "total_steps": 1, "duration_secs": 1.0}

    monkeypatch.setattr(dispatch, "build_trainer", lambda cfg, **kwargs: OfflineTrainer(cfg))
    param = "lr=0.001,0.002" if second_base == BASE else f"base={BASE},{second_base}"
    result = sweep_cli.invoke(param=param, colour=True)

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert native_boundary.lookups == list(bases)
    assert configs == [
        (base, kwargs)
        for base, revision in zip(bases, revisions, strict=True)
        for kwargs in ({"local_files_only": True, "revision": revision}, {"revision": revision})
    ]
    expected_loads = []
    for base, revision, factor in zip(bases, revisions, (2.0, 4.0), strict=True):
        expected_loads.extend([
            (base, {"revision": revision, "return_config": True, "model_config": {
                "rope_scaling": {"type": "linear", "factor": factor},
                "max_position_embeddings": 128,
            }}),
            (base, {"revision": revision}),
            (OTHER, {}),
        ])
    assert native_boundary.loads == expected_loads
    rows = sweep_cli.runs()
    assert [(row["base_model"], row["base_revision"], row["base_revision_source"])
            for row in rows] == [(BASE, FIRST, "hub_commit"), (second_base, SECOND, "hub_commit")]
    plain_output = " ".join(strip_ansi(result.output).split())
    for row, base, revision in zip(rows, bases, revisions, strict=True):
        assert plain_output.count(f"Base revision: {revision} (bound Hub commit)") == 1
        output = sweep_cli.root / row["output_dir"]
        copied = sweep_cli.root / f"copied-{revision}"
        shutil.copytree(output, copied)
        shutil.rmtree(output)
        assert provenance.read_run_provenance(copied) == {
            "schema_version": 1, "run_id": row["run_id"], "base_model": base,
            "base_revision": revision, "base_revision_source": "hub_commit",
            "training_data_sha256": None,
        }
        assert provenance.recorded_base_kwargs(str(copied), base) == {"revision": revision}
        assert provenance.recorded_base_kwargs(str(copied), OTHER) == {}
        assert provenance.base_revision_kwargs(base) == {}


@pytest.mark.parametrize("mode,source", [
    ("modelscope", "unsupported_backend"), ("launcher", "unsupported_backend"),
    ("offline", "offline"), ("lookup", "resolution_failed"), ("sha", "resolution_failed"),
    ("local", "local"), ("cache", "cache_path"),
])
def test_unqualified_mlx_arms_keep_nullable_identity(
    sweep_cli, native_boundary, monkeypatch, mode, source,
):
    import accelerate

    def refuse_group(*args, **kwargs):
        pytest.fail("MLX revision qualification must not initialize a process group")

    monkeypatch.setattr(accelerate, "PartialState", refuse_group)
    config = sweep_cli.state.config
    config["backend"] = "mlx"
    if mode == "modelscope":
        # The provider was selected before the environment was cleared.
        native_boundary.upstream.snapshot_download = lambda *args, **kwargs: None
        monkeypatch.delenv("MLXLM_USE_MODELSCOPE", raising=False)
    elif mode == "launcher":
        monkeypatch.setenv("MLX_HOSTFILE", "hosts.json")
    elif mode == "offline":
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    elif mode in {"lookup", "sha"}:
        native_boundary.failure = mode
    else:
        path = sweep_cli.root / (f"snapshots/{FIRST}" if mode == "cache" else "local")
        path.mkdir(parents=True)
        config["base"] = str(path)

    result = sweep_cli.invoke(param="lr=0.001")

    assert result.exit_code == 0, (result.output, repr(result.exception))
    assert native_boundary.lookups == ([BASE] if mode in {"lookup", "sha"} else [])
    assert sweep_cli.state.calls and all(not call[3] for call in sweep_cli.state.calls)
    row, = sweep_cli.runs()
    revision = FIRST if mode == "cache" else None
    assert (row["base_model"], row["base_revision"], row["base_revision_source"]) == (
        config["base"], revision, source,
    )
    metadata = provenance.read_run_provenance(sweep_cli.root / row["output_dir"])
    assert metadata["base_revision"] == revision and metadata["base_revision_source"] == source
    reason = {"modelscope": "MLX loader provider is not qualified as Hugging Face Hub",
              "launcher": "MLX distributed launcher is not qualified for revision binding"}
    plain_output = " ".join(strip_ansi(result.output).split())
    if mode in reason:
        assert f"Base revision: unknown ({reason[mode]};" in plain_output
    assert "private provider exception" not in plain_output


@pytest.mark.parametrize("failure", ["rope-config", "model"])
def test_failed_mlx_sweep_pin_does_not_retry_head_or_publish_provenance(
    sweep_cli, native_boundary, monkeypatch, failure,
):
    import huggingface_hub

    from soup_cli.trainer import dispatch
    from soup_cli.utils.mlx import load_mlx_model
    from soup_cli.utils.mlx_rope import resolve_mlx_rope_scaling

    sweep_cli.state.config["backend"] = "mlx"
    configs = []

    def failed_config(*, repo_id, filename, **kwargs):
        assert (repo_id, filename) == (BASE, "config.json")
        configs.append(kwargs)
        raise OSError("missing pinned config")

    if failure == "rope-config":
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", failed_config)
    native_boundary.failure = "load"

    def build_trainer(cfg, **kwargs):
        def setup(_dataset):
            if failure == "rope-config":
                resolve_mlx_rope_scaling(cfg.base, 128, "linear")
            load_mlx_model(cfg.base)

        return SimpleNamespace(setup=setup)

    monkeypatch.setattr(dispatch, "build_trainer", build_trainer)

    result = sweep_cli.invoke()

    assert result.exit_code == 1
    assert native_boundary.lookups == [BASE, BASE]
    if failure == "rope-config":
        assert configs == [
            {"local_files_only": True, "revision": FIRST}, {"revision": FIRST},
            {"local_files_only": True, "revision": SECOND}, {"revision": SECOND},
        ]
        assert native_boundary.loads == []
    else:
        assert native_boundary.loads == [(BASE, {"revision": FIRST}),
                                         (BASE, {"revision": SECOND})]
    rows = sweep_cli.runs()
    assert len(rows) == 2 and all(row["status"] == "failed" for row in rows)
    assert all(row["base_revision"] is None for row in rows)
    assert not list(sweep_cli.root.rglob("soup_run.json"))
    assert provenance.base_revision_kwargs(BASE) == {}
