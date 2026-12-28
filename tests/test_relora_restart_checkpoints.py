"""ReLoRA training-state checkpoints (#3704): resume from a restart-aware bundle.

A ReLoRA run merges each restart into the frozen base weights and keeps the
LR re-warmup position in the callback, so an adapter-only checkpoint cannot
resume it. The bundle (``relora_state.json`` manifest + ``relora_base.safetensors``
inside a ``checkpoint-N`` directory, plus the callback state HF saves into
``trainer_state.json``) is what resume needs. These tests prove, on a tiny CPU
fixture, that an uninterrupted run and a run interrupted at a restart — or
inside the warmup that follows it — and resumed from the bundle continue
bit-identically, and that dropping either restoration breaks the comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from soup_cli.utils.relora import ReLoRACallback, ReLoRAPolicy
from soup_cli.utils.relora_checkpoint import (
    RELORA_ADAPTER_FILENAME,
    RELORA_BASE_FILENAME,
    RELORA_STATE_FILENAME,
    ReLoRACheckpointError,
    is_relora_training_state_checkpoint,
    relora_resume_refusal,
    validate_relora_manifest,
)

POLICY = {"steps": 20, "warmup_ratio": 0.0, "reset_optimizer": True, "prune_ratio": 0.9}


def _manifest(**overrides: Any) -> dict:
    manifest = {
        "format": "soup-relora-training-state",
        "version": 1,
        "global_step": 20,
        "policy": dict(POLICY),
        "base": {"some.weight": {"shape": [4, 4], "dtype": "torch.float32"}},
        "adapter": {"some.lora_A": {"shape": [2, 4], "dtype": "torch.float32"}},
    }
    manifest.update(overrides)
    return manifest


def _write_manifest(directory: Path, manifest: dict) -> Path:
    path = directory / RELORA_STATE_FILENAME
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# torch-free: callback state and the manifest gate
# ---------------------------------------------------------------------------


class TestCallbackState:
    def test_state_is_json_and_round_trips_through_from_state(self) -> None:
        callback = ReLoRACallback(ReLoRAPolicy(**POLICY))
        callback.fire_count = 2
        callback._warmup_steps_total = 3
        callback._warmup_steps_done = 2
        callback._warmup_target_lrs = [0.02, 0.01]

        state = callback.state()
        json.dumps(state)  # must survive trainer_state.json
        assert state["args"] == {"policy": POLICY}

        rebuilt = ReLoRACallback(policy=state["args"]["policy"])
        for key, value in state["attributes"].items():
            setattr(rebuilt, key, value)
        assert rebuilt.policy == callback.policy
        assert rebuilt.fire_count == 2
        assert rebuilt._warmup_steps_total == 3
        assert rebuilt._warmup_steps_done == 2
        assert rebuilt._warmup_target_lrs == [0.02, 0.01]

    def test_from_state_rebuilds_the_callback_when_transformers_is_present(self) -> None:
        from_state = getattr(ReLoRACallback, "from_state", None)
        if from_state is None:
            pytest.skip("transformers not installed: no ExportableState base")
        callback = ReLoRACallback(ReLoRAPolicy(**POLICY))
        callback.fire_count = 1
        callback._warmup_steps_total = 3
        callback._warmup_steps_done = 1
        callback._warmup_target_lrs = [0.005]
        rebuilt = from_state(callback.state())
        assert rebuilt.policy == callback.policy
        assert rebuilt.fire_count == 1
        assert rebuilt._warmup_steps_done == 1
        assert rebuilt._warmup_target_lrs == [0.005]

    def test_state_before_any_restart_has_empty_warmup(self) -> None:
        state = ReLoRACallback(ReLoRAPolicy(**POLICY)).state()
        assert state["attributes"] == {
            "fire_count": 0,
            "_warmup_steps_total": None,
            "_warmup_steps_done": 0,
            "_warmup_target_lrs": None,
        }

    def test_dict_policy_init(self) -> None:
        assert ReLoRACallback(policy=dict(POLICY)).policy == ReLoRAPolicy(**POLICY)


class TestManifestGate:
    def test_no_manifest_is_not_a_bundle(self, tmp_path: Path) -> None:
        assert not is_relora_training_state_checkpoint(str(tmp_path))
        assert relora_resume_refusal(POLICY, str(tmp_path)) is not None

    def test_valid_manifest_resumes(self, tmp_path: Path) -> None:
        _write_manifest(tmp_path, _manifest())
        assert is_relora_training_state_checkpoint(str(tmp_path))
        assert relora_resume_refusal(POLICY, str(tmp_path)) is None

    def test_wrong_version_refuses(self, tmp_path: Path) -> None:
        _write_manifest(tmp_path, _manifest(version=2))
        assert "version" in (relora_resume_refusal(POLICY, str(tmp_path)) or "")

    def test_policy_mismatch_refuses(self, tmp_path: Path) -> None:
        other = dict(POLICY, steps=10)
        _write_manifest(tmp_path, _manifest(policy=other))
        refusal = relora_resume_refusal(POLICY, str(tmp_path)) or ""
        assert "policy" in refusal

    def test_step_must_match_the_checkpoint_directory(self, tmp_path: Path) -> None:
        checkpoint = tmp_path / "checkpoint-20"
        checkpoint.mkdir()
        _write_manifest(checkpoint, _manifest(global_step=21))
        with pytest.raises(ReLoRACheckpointError, match="global_step 21"):
            validate_relora_manifest(_manifest(global_step=21), POLICY, str(checkpoint))

    def test_manifest_without_base_refuses(self, tmp_path: Path) -> None:
        with pytest.raises(ReLoRACheckpointError, match="no base weights"):
            validate_relora_manifest(_manifest(base={}), POLICY, str(tmp_path))

    def test_manifest_without_adapter_refuses(self, tmp_path: Path) -> None:
        with pytest.raises(ReLoRACheckpointError, match="no adapter weights"):
            validate_relora_manifest(_manifest(adapter={}), POLICY, str(tmp_path))

    def test_corrupt_manifest_refuses(self, tmp_path: Path) -> None:
        (tmp_path / RELORA_STATE_FILENAME).write_text("{not json", encoding="utf-8")
        assert relora_resume_refusal(POLICY, str(tmp_path)) is not None


class TestTrainGate:
    """The ``train.py`` refusal: a bundle resumes, anything else refuses."""

    def _cfg(self, **training: Any) -> Any:
        fields = {
            "relora_steps": 20,
            "relora_warmup_ratio": 0.0,
            "relora_reset_optimizer": True,
            "relora_prune_ratio": 0.9,
        }
        fields.update(training)
        return SimpleNamespace(training=SimpleNamespace(**fields))

    def test_bundle_checkpoint_is_allowed(self, tmp_path: Path) -> None:
        from soup_cli.commands.train import _relora_resume_refusal

        _write_manifest(tmp_path, _manifest())
        assert _relora_resume_refusal(self._cfg(), str(tmp_path)) is None

    def test_adapter_only_checkpoint_is_refused(self, tmp_path: Path) -> None:
        from soup_cli.commands.train import _relora_resume_refusal

        refusal = _relora_resume_refusal(self._cfg(), str(tmp_path))
        assert refusal is not None and "training-state checkpoint" in refusal

    def test_policy_mismatch_is_refused(self, tmp_path: Path) -> None:
        from soup_cli.commands.train import _relora_resume_refusal

        _write_manifest(tmp_path, _manifest())
        refusal = _relora_resume_refusal(self._cfg(relora_steps=10), str(tmp_path))
        assert refusal is not None and "policy" in refusal


class TestSavedCallbackStateValidation:
    """Corrupt trainer_state refuses cleanly, never with AttributeError."""

    def _checkpoint(self, tmp_path: Path, entry: Any) -> Path:
        checkpoint = tmp_path / "checkpoint-20"
        checkpoint.mkdir()
        _write_manifest(checkpoint, _manifest())
        (checkpoint / "trainer_state.json").write_text(
            json.dumps(
                {"global_step": 20, "stateful_callbacks": {"ReLoRACallback": entry}}
            ),
            encoding="utf-8",
        )
        return checkpoint

    def _entry(self, **attributes: Any) -> dict:
        saved = {
            "fire_count": 1,
            "_warmup_steps_total": 3,
            "_warmup_steps_done": 1,
            "_warmup_target_lrs": [0.02],
        }
        saved.update(attributes)
        return {"args": {"policy": dict(POLICY)}, "attributes": saved}

    @pytest.mark.parametrize(
        "entry",
        [
            {"args": "corrupt", "attributes": {}},
            {"args": None, "attributes": {}},
        ],
    )
    def test_non_dict_callback_args_refuse(self, tmp_path: Path, entry: Any) -> None:
        from soup_cli.utils.relora_checkpoint import read_relora_callback_state

        checkpoint = self._checkpoint(tmp_path, entry)
        with pytest.raises(ReLoRACheckpointError, match="callback policy"):
            read_relora_callback_state(str(checkpoint), POLICY)

    def test_warmup_position_past_its_length_refuses(self, tmp_path: Path) -> None:
        from soup_cli.utils.relora_checkpoint import read_relora_callback_state

        checkpoint = self._checkpoint(
            tmp_path, self._entry(_warmup_steps_done=4)
        )
        with pytest.raises(ReLoRACheckpointError, match="past its warmup length"):
            read_relora_callback_state(str(checkpoint), POLICY)

    def test_boolean_target_lr_refuses(self, tmp_path: Path) -> None:
        from soup_cli.utils.relora_checkpoint import read_relora_callback_state

        checkpoint = self._checkpoint(
            tmp_path, self._entry(_warmup_target_lrs=[True])
        )
        with pytest.raises(ReLoRACheckpointError, match="target rates"):
            read_relora_callback_state(str(checkpoint), POLICY)


# ---------------------------------------------------------------------------
# torch: the bundle on the issue's tiny fixture
# ---------------------------------------------------------------------------


def _requires_torch_and_peft() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("peft")
    pytest.importorskip("safetensors")


class _Toy:
    """The issue's probe fixture: a linear model with a real PEFT LoRA adapter."""

    def __init__(self) -> None:
        import torch

        class Toy(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = torch.nn.Linear(4, 4, bias=False)

            def forward(self, values: Any) -> Any:
                return self.proj(values)

        self.torch = torch
        self.model_cls = Toy


def _build_toy(seed: int = 23) -> dict[str, Any]:
    """A fresh Toy + PEFT LoRA + AdamW + ReLoRA callback, pinned to one thread."""
    import torch
    from peft import LoraConfig, get_peft_model

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    toy = _Toy()
    base = toy.model_cls()
    initial = {key: value.clone() for key, value in base.state_dict().items()}
    model = get_peft_model(
        base,
        LoraConfig(r=2, lora_alpha=4, target_modules=["proj"], lora_dropout=0.0),
    )
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=0.03
    )
    callback = ReLoRACallback(ReLoRAPolicy(**POLICY))
    return {
        "torch": torch,
        "base": base,
        "initial": initial,
        "model": model,
        "optimizer": optimizer,
        "callback": callback,
        "values": torch.eye(4),
        "target": torch.ones(4, 4),
    }


def _toy_step(env: dict[str, Any], step: int, *, total_steps: int = 40) -> float:
    """One update; returns the LR the step trained at."""
    import torch  # noqa: F401

    optimizer = env["optimizer"]
    lr = optimizer.param_groups[0]["lr"]
    optimizer.zero_grad()
    loss = (env["model"](env["values"]) - env["target"]).square().mean()
    loss.backward()
    optimizer.step()
    env["callback"].on_step_end(
        None,
        SimpleNamespace(global_step=step, max_steps=total_steps),
        None,
        model=env["model"],
        optimizer=optimizer,
    )
    return lr


def _state_dicts_equal(left: dict[str, Any], right: dict[str, Any]) -> list[str]:
    """Bit-exact comparison of two state dicts, as readable differences."""
    import torch

    found = []
    for key in sorted(set(left) | set(right), key=str):
        if key not in left or key not in right:
            found.append(f"{key}: present on one side only")
            continue
        first, second = left[key], right[key]
        if isinstance(first, torch.Tensor):
            if not torch.equal(first, second):
                found.append(f"{key}: tensors differ")
        elif first != second:
            found.append(f"{key}: {first!r} against {second!r}")
    return found


def _assert_state_dicts_equal(left: dict[str, Any], right: dict[str, Any], what: str) -> None:
    found = _state_dicts_equal(left, right)
    assert not found, f"{what} is not bit-identical:\n" + "\n".join(found[:12])


def _write_trainer_state(checkpoint: Path, callback: Any, step: int) -> None:
    """What HF writes for a stateful callback: the callback state in trainer_state.json."""
    (checkpoint / "trainer_state.json").write_text(
        json.dumps(
            {
                "global_step": step,
                "stateful_callbacks": {"ReLoRACallback": callback.state()},
            }
        ),
        encoding="utf-8",
    )


def _save_bundle(env: dict[str, Any], checkpoint: Path, step: int) -> None:
    from soup_cli.utils.relora_checkpoint import save_relora_training_state

    checkpoint.mkdir(parents=True, exist_ok=True)
    save_relora_training_state(env["model"], env["callback"], str(checkpoint), step)
    _write_trainer_state(checkpoint, env["callback"], step)


class TestBundleRoundTrip:
    def test_save_then_prepare_restores_base_and_callback(
        self, tmp_path: Path
    ) -> None:
        _requires_torch_and_peft()
        env = _build_toy()
        for step in range(1, 22):  # restart at 20, one warmup advance at 21
            _toy_step(env, step)
        assert env["callback"].fire_count == 1
        assert env["callback"]._warmup_steps_done == 2
        checkpoint = tmp_path / "checkpoint-21"
        _save_bundle(env, checkpoint, 21)
        assert (checkpoint / RELORA_BASE_FILENAME).exists()
        assert (checkpoint / RELORA_ADAPTER_FILENAME).exists()
        assert (checkpoint / RELORA_STATE_FILENAME).exists()

        fresh = _build_toy()
        assert fresh["model"].state_dict()["base_model.model.proj.base_layer.weight"].equal(
            fresh["initial"]["proj.weight"]
        )
        fresh["callback"].prepare_checkpoint(fresh["model"], str(checkpoint))
        _assert_state_dicts_equal(
            fresh["model"].state_dict(),
            env["model"].state_dict(),
            "restored model",
        )
        assert fresh["callback"].fire_count == 1
        assert fresh["callback"]._warmup_steps_total == 3
        assert fresh["callback"]._warmup_steps_done == 2
        assert fresh["callback"]._warmup_target_lrs == env["callback"]._warmup_target_lrs

    def test_failed_restore_leaves_the_model_untouched(self, tmp_path: Path) -> None:
        _requires_torch_and_peft()
        env = _build_toy()
        for step in range(1, 21):
            _toy_step(env, step)
        checkpoint = tmp_path / "checkpoint-20"
        _save_bundle(env, checkpoint, 20)

        fresh = _build_toy()
        before = {
            key: value.clone() for key, value in fresh["model"].state_dict().items()
        }
        (checkpoint / RELORA_BASE_FILENAME).unlink()  # corrupt the bundle
        with pytest.raises(ReLoRACheckpointError, match="missing its base weights"):
            fresh["callback"].prepare_checkpoint(fresh["model"], str(checkpoint))
        _assert_state_dicts_equal(
            fresh["model"].state_dict(), before, "model after a refused restore"
        )

    def test_missing_adapter_file_refuses(self, tmp_path: Path) -> None:
        _requires_torch_and_peft()
        env = _build_toy()
        for step in range(1, 21):
            _toy_step(env, step)
        checkpoint = tmp_path / "checkpoint-20"
        _save_bundle(env, checkpoint, 20)

        fresh = _build_toy()
        before = {
            key: value.clone() for key, value in fresh["model"].state_dict().items()
        }
        (checkpoint / RELORA_ADAPTER_FILENAME).unlink()  # corrupt the bundle
        with pytest.raises(ReLoRACheckpointError, match="missing its adapter weights"):
            fresh["callback"].prepare_checkpoint(fresh["model"], str(checkpoint))
        _assert_state_dicts_equal(
            fresh["model"].state_dict(), before, "model after a refused restore"
        )

    def test_wrong_policy_refuses_before_any_update(self, tmp_path: Path) -> None:
        _requires_torch_and_peft()
        env = _build_toy()
        for step in range(1, 21):
            _toy_step(env, step)
        checkpoint = tmp_path / "checkpoint-20"
        _save_bundle(env, checkpoint, 20)

        fresh = _build_toy()
        fresh["callback"] = ReLoRACallback(
            ReLoRAPolicy(steps=10, warmup_ratio=0.0, reset_optimizer=True, prune_ratio=0.9)
        )
        with pytest.raises(ReLoRACheckpointError, match="policy"):
            fresh["callback"].prepare_checkpoint(fresh["model"], str(checkpoint))

    def test_missing_callback_state_refuses(self, tmp_path: Path) -> None:
        _requires_torch_and_peft()
        env = _build_toy()
        for step in range(1, 21):
            _toy_step(env, step)
        checkpoint = tmp_path / "checkpoint-20"
        _save_bundle(env, checkpoint, 20)
        (checkpoint / "trainer_state.json").write_text(
            json.dumps({"global_step": 20, "stateful_callbacks": {}}), encoding="utf-8"
        )
        fresh = _build_toy()
        with pytest.raises(ReLoRACheckpointError, match="no saved ReLoRA callback state"):
            fresh["callback"].prepare_checkpoint(fresh["model"], str(checkpoint))


class TestUninterruptedVsResumed:
    """The issue's acceptance comparison on the tiny fixture.

    One 40-step run against a run cut at K, bundled, and resumed in fresh
    objects for the remaining steps. The RNG stream is carried across the cut
    the way HF's ``rng_state.pth`` does, and the data order is fixed.
    """

    def _run(self, total: int, *, cut: int | None = None, tmp_path: Path | None = None,
             restore_base: bool = True, restore_callback: bool = True) -> dict[str, Any]:
        import torch

        env = _build_toy()
        lrs: list[float] = []
        fires: list[int] = []
        if cut is None:
            for step in range(1, total + 1):
                lrs.append(_toy_step(env, step, total_steps=total))
                fires.append(env["callback"].fire_count)
            return {
                "lrs": lrs,
                "fires": fires,
                "model": env["model"].state_dict(),
                "optimizer": env["optimizer"].state_dict(),
            }
        assert tmp_path is not None
        for step in range(1, cut + 1):
            lrs.append(_toy_step(env, step, total_steps=total))
            fires.append(env["callback"].fire_count)
        rng = torch.get_rng_state()
        checkpoint = tmp_path / f"checkpoint-{cut}"
        _save_bundle(env, checkpoint, cut)
        # What HF writes alongside the bundle: the adapter and the optimizer.
        torch.save(
            {
                key: value.clone()
                for key, value in env["model"].state_dict().items()
                if "lora_" in key
            },
            checkpoint / "adapter.pt",
        )
        torch.save(env["optimizer"].state_dict(), checkpoint / "optimizer.pt")

        fresh = _build_toy()
        torch.set_rng_state(rng)
        # The real path restores the base + callback first (prepare, before
        # Trainer runs), then HF loads the adapter and optimizer state.
        if restore_base and restore_callback:
            fresh["callback"].prepare_checkpoint(fresh["model"], str(checkpoint))
        elif restore_base:
            from soup_cli.utils.relora_checkpoint import read_relora_manifest, restore_relora_base

            restore_relora_base(
                fresh["model"], str(checkpoint), read_relora_manifest(str(checkpoint))
            )
        elif restore_callback:
            from soup_cli.utils.relora_checkpoint import read_relora_callback_state

            saved = read_relora_callback_state(str(checkpoint), POLICY)
            fresh["callback"].fire_count = int(saved["fire_count"])
            fresh["callback"]._warmup_steps_total = saved["_warmup_steps_total"]
            fresh["callback"]._warmup_steps_done = int(saved["_warmup_steps_done"])
            fresh["callback"]._warmup_target_lrs = saved["_warmup_target_lrs"]
        fresh["model"].load_state_dict(
            torch.load(checkpoint / "adapter.pt", weights_only=True), strict=False
        )
        fresh["optimizer"].load_state_dict(
            torch.load(checkpoint / "optimizer.pt", weights_only=True)
        )
        for step in range(cut + 1, total + 1):
            lrs.append(_toy_step(fresh, step, total_steps=total))
            fires.append(fresh["callback"].fire_count)
        return {
            "lrs": lrs,
            "fires": fires,
            "model": fresh["model"].state_dict(),
            "optimizer": fresh["optimizer"].state_dict(),
        }

    @pytest.mark.parametrize("cut", [20, 21])
    def test_cut_at_a_restart_and_inside_its_warmup(
        self, tmp_path: Path, cut: int
    ) -> None:
        _requires_torch_and_peft()
        whole = self._run(40)
        resumed = self._run(40, cut=cut, tmp_path=tmp_path)
        assert resumed["lrs"] == whole["lrs"], (
            f"cut at {cut}: LR traces differ: "
            f"{[pair for pair in zip(resumed['lrs'], whole['lrs']) if pair[0] != pair[1]]}"
        )
        assert resumed["fires"] == whole["fires"]
        _assert_state_dicts_equal(resumed["model"], whole["model"], "resumed model")
        _assert_state_dicts_equal(
            resumed["optimizer"]["state"], whole["optimizer"]["state"], "resumed optimizer"
        )

    def test_dropping_the_base_restore_breaks_the_comparison(
        self, tmp_path: Path
    ) -> None:
        _requires_torch_and_peft()
        whole = self._run(40)
        resumed = self._run(40, cut=20, tmp_path=tmp_path, restore_base=False)
        assert _state_dicts_equal(resumed["model"], whole["model"]), (
            "resuming without the accumulated base unexpectedly matched"
        )

    def test_dropping_the_callback_restore_breaks_the_lr_trace(
        self, tmp_path: Path
    ) -> None:
        _requires_torch_and_peft()
        whole = self._run(40)
        resumed = self._run(40, cut=21, tmp_path=tmp_path, restore_callback=False)
        assert resumed["lrs"] != whole["lrs"], (
            "resuming without the warmup state unexpectedly matched the LR trace"
        )


# ---------------------------------------------------------------------------
# trainer: through the real SFTTrainerWrapper setup path
# ---------------------------------------------------------------------------

_TRAINER_CONVERSATIONS = (
    ("hi", "hello world"),
    ("the cat", "sat on the mat"),
    ("question", "good answer"),
    ("yo soup", "bad"),
    ("hello", "the cat sat on the mat"),
    ("good question", "hi yo"),
    ("soup", "hello hello world world"),
    ("cat mat", "answer"),
)

_TRAINER_TOTAL_STEPS = 40
_TRAINER_CUT_AT = 20
_TRAINER_LR = 5e-3


def _trainer_rows(count: int) -> list[dict[str, Any]]:
    return [
        {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ]
        }
        for prompt, answer in _TRAINER_CONVERSATIONS[:count]
    ]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
class TestTrainerResume:
    """Uninterrupted vs cut-at-a-restart vs resumed, through real setup().

    Follows ``tests/test_stream_resume_exact.py``: a tiny resident Llama, one
    thread, CPU. The first leg is cut by a callback (not a smaller
    ``max_steps``), so the LR schedule is the same run in every leg.
    """

    def _build(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
        from tests.test_v07204 import (
            _stream_cfg,
            _tiny_llama_dir,
            _wrapper_for,
            _write_tiny_tokenizer,
        )

        weights, _, _ = _tiny_llama_dir(root, n_layers=2, tie=False, hidden=64, vocab=64)
        _write_tiny_tokenizer(weights)
        monkeypatch.setenv("SOUP_LAYER_STREAM_CACHE_DIR", str(root / "cache"))
        monkeypatch.chdir(root)
        cfg = _stream_cfg(
            weights,
            root / "out",
            task="sft",
            stream_layers=False,
            batch_size=1,
            gradient_accumulation_steps=1,
            lr=_TRAINER_LR,
            save_steps=_TRAINER_CUT_AT,
            lora={
                "r": 4,
                "alpha": 8,
                "dropout": 0.0,
                "target_modules": ["q_proj", "v_proj"],
            },
            relora_steps=20,
            relora_warmup_ratio=0.0,
        )
        wrapper = _wrapper_for("sft")(cfg, device="cpu")
        wrapper.setup({"train": _trainer_rows(8)})
        wrapper.trainer.args.max_steps = _TRAINER_TOTAL_STEPS
        return wrapper

    def _run(
        self,
        root: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        stop_after: int | None = None,
        resume_from: Path | None = None,
    ) -> dict[str, Any]:
        from transformers import TrainerCallback

        from tests.test_stream_resume_exact import (
            _adapters,
            _optimizer_state,
            _rng_state,
        )

        wrapper = self._build(root, monkeypatch)
        trainer = wrapper.trainer
        leg: dict[str, Any] = {
            "lrs": {},
            "adapters_after": {},
            "optimizer_after": {},
            "rng_before": {},
            "losses": [],
            "batches": [],
            "fires": {},
        }
        real_training_step = trainer.training_step

        def spy(model: Any, inputs: Any, *args: Any, **kwargs: Any) -> Any:
            leg["batches"].append(inputs["input_ids"].detach().cpu().clone())
            loss = real_training_step(model, inputs, *args, **kwargs)
            leg["losses"].append(float(loss.detach().cpu()))
            return loss

        trainer.training_step = spy

        class Recorder(TrainerCallback):
            def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
                leg["rng_before"][state.global_step] = _rng_state()
                leg["lrs"][state.global_step] = float(
                    trainer.optimizer.param_groups[0]["lr"]
                )

            def on_step_end(
                self, args: Any, state: Any, control: Any, optimizer: Any = None, **kwargs: Any
            ) -> None:
                leg["adapters_after"][state.global_step] = _adapters(wrapper.model)
                leg["optimizer_after"][state.global_step] = _optimizer_state(
                    optimizer, wrapper.model
                )
                for callback in trainer.callback_handler.callbacks:
                    if callback.__class__.__name__ == "ReLoRACallback":
                        leg["fires"][state.global_step] = callback.fire_count
                if stop_after is not None and state.global_step >= stop_after:
                    control.should_training_stop = True

        trainer.add_callback(Recorder())
        try:
            wrapper.train(
                resume_from_checkpoint=None if resume_from is None else str(resume_from)
            )
        finally:
            wrapper._close_stream_runtime()
        leg["global_step"] = trainer.state.global_step
        return leg

    def test_resumed_run_continues_exactly(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _requires_torch_and_peft()
        from tests.test_issue1048_lora_head_save_resume import _requires_train_extra
        from tests.test_stream_resume_exact import _assert_identical, _cpu_only

        _requires_train_extra()
        with _cpu_only():
            root = tmp_path / "run"
            root.mkdir()
            whole = self._run(root, monkeypatch)
            first = self._run(root, monkeypatch, stop_after=_TRAINER_CUT_AT)
            assert first["global_step"] == _TRAINER_CUT_AT
            checkpoint = root / "out" / f"checkpoint-{_TRAINER_CUT_AT}"
            assert (checkpoint / RELORA_BASE_FILENAME).exists(), (
                "the cut checkpoint carries no ReLoRA base bundle"
            )
            assert (checkpoint / RELORA_STATE_FILENAME).exists()
            resumed = self._run(root, monkeypatch, resume_from=checkpoint)

        assert resumed["global_step"] == _TRAINER_TOTAL_STEPS
        # The resumed leg only ran steps 21-40, so compare it against the
        # same steps of the uninterrupted run — the stream-resume pattern
        # (per-step comparisons after the cut, never the full collections).
        resumed_lr_steps = sorted(resumed["lrs"])
        assert resumed_lr_steps, "the resumed run recorded no LR steps"
        assert {step: resumed["lrs"][step] for step in resumed_lr_steps} == {
            step: whole["lrs"][step] for step in resumed_lr_steps
        }, "LR traces differ after resume"
        resumed_fire_steps = sorted(resumed["fires"])
        assert {step: resumed["fires"][step] for step in resumed_fire_steps} == {
            step: whole["fires"][step] for step in resumed_fire_steps
        }, "restart events differ after resume"
        assert resumed["losses"] == whole["losses"][-len(resumed["losses"]):], (
            "losses differ after resume"
        )
        assert [batch.tolist() for batch in resumed["batches"]] == [
            batch.tolist() for batch in whole["batches"][-len(resumed["batches"]):]
        ], "data order differs after resume"
        for step in range(_TRAINER_CUT_AT + 1, _TRAINER_TOTAL_STEPS + 1):
            _assert_identical(
                resumed["adapters_after"][step],
                whole["adapters_after"][step],
                f"adapters after step {step}",
            )
            _assert_identical(
                resumed["optimizer_after"][step],
                whole["optimizer_after"][step],
                f"optimizer after step {step}",
            )
            # rng_before is recorded in on_step_begin, so the RNG a resumed
            # update starts with is rng_before[step - 1] (there is no
            # on_step_begin for the step after the last one).
            _assert_identical(
                resumed["rng_before"][step - 1],
                whole["rng_before"][step - 1],
                f"RNG before step {step}",
            )
