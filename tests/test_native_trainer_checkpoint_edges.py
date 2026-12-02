"""Edges of ``soup_cli.trainer.native.checkpoint``: refusals, boundaries, failures (CPU).

``test_native_trainer_checkpoint.py`` holds the headline behaviour (resumed equals
uninterrupted, the HF layout, cross-resume). This file goes through what is left of the
module one branch at a time:

* every refusal of ``read_checkpoint`` / ``load_adapter`` / ``resume_point``, with the
  message it must give;
* the step arithmetic of ``resume_point`` against a walk over the windows;
* when ``NativeCheckpointer`` saves, against the rule written out by hand, for whole
  and resumed runs;
* a save that fails half way, leftovers of a crashed save, symlinked output
  directories and what rotation may delete;
* a run interrupted and resumed more than once.

The fixtures and helpers are the ones of ``test_native_trainer_checkpoint.py``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")
pytest.importorskip("trl")

import tests.test_native_trainer_checkpoint as _shared  # noqa: E402
from tests.test_native_trainer_optim import _walked_positions  # noqa: E402

# The fixtures and helpers of the headline tests, under their own names.
SEED = _shared.SEED
_one_thread = _shared._one_thread
base_dir = _shared.base_dir
reference = _shared.reference
lora = _shared.lora
checkpoint = _shared.checkpoint
_copy = _shared._copy
_record = _shared._record
_train = _shared._train
_trainer_state = _shared._trainer_state

_ABSENT = object()

JSON_FILES = ("adapter_config.json", "trainer_state.json", "native_state.json")
STATE_FILES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "optimizer.pt",
    "scheduler.pt",
    "rng_state.pth",
    "trainer_state.json",
    "native_state.json",
)


def _rewrite_json(path: str, name: str, **changes: Any) -> None:
    """Set (or, with ``_ABSENT``, drop) top-level keys of a JSON file of a checkpoint."""
    file = os.path.join(path, name)
    with open(file, encoding="utf-8") as handle:
        content = json.load(handle)
    for key, value in changes.items():
        if value is _ABSENT:
            content.pop(key, None)
        else:
            content[key] = value
    with open(file, "w", encoding="utf-8") as handle:
        json.dump(content, handle)


def _order():
    from soup_cli.trainer.native.checkpoint import DataOrder

    return DataOrder(num_rows=13, seed=SEED, data_seed=None, sampling="random")


def _listing(directory) -> list[str]:
    return sorted(os.listdir(directory))


# --------------------------------------------------------------------------- read_checkpoint


@pytest.mark.requires_symlink
@pytest.mark.parametrize("kind", ["absent", "a-file", "a-dangling-link"])
def test_a_path_that_is_no_directory_is_refused(checkpoint, tmp_path, kind):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    if kind == "absent":
        path = str(tmp_path / "out" / "checkpoint-5")
    elif kind == "a-file":
        path = os.path.join(checkpoint, "trainer_state.json")
    else:
        path = str(tmp_path / "checkpoint-4")
        os.symlink(str(tmp_path / "nowhere"), path, target_is_directory=True)
    with pytest.raises(ValueError, match=re.escape(f"checkpoint {path} is not a directory")):
        read_checkpoint(path)


@pytest.mark.parametrize("path", [None, 4, b"checkpoint-4", ["checkpoint-4"]])
def test_a_path_of_the_wrong_type_is_refused(path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    with pytest.raises(ValueError, match="checkpoint path must be a str or os.PathLike, got"):
        read_checkpoint(path)


def test_a_pathlike_and_a_trailing_separator_are_accepted(checkpoint):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    state = read_checkpoint(Path(checkpoint))
    assert state.path == checkpoint and isinstance(state.path, str)
    assert state.global_step == 4
    assert read_checkpoint(checkpoint + os.sep).global_step == 4


def test_an_empty_directory_names_everything_that_is_missing(tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = tmp_path / "checkpoint-4"
    path.mkdir()
    with pytest.raises(
        ValueError,
        match=(
            "checkpoint-4: missing adapter_model.safetensors or adapter_model.bin, "
            "adapter_config.json, optimizer.pt, scheduler.pt, rng_state.pth, "
            "trainer_state.json; refusing to resume with fresh state"
        ),
    ):
        read_checkpoint(str(path))


def test_several_missing_files_are_named_together(checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    for name in ("scheduler.pt", "optimizer.pt", "rng_state.pth"):
        os.remove(os.path.join(path, name))
    with pytest.raises(ValueError, match="missing optimizer.pt, scheduler.pt, rng_state.pth;"):
        read_checkpoint(path)


def test_a_directory_in_place_of_a_state_file_is_missing(checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    os.remove(os.path.join(path, "optimizer.pt"))
    os.mkdir(os.path.join(path, "optimizer.pt"))
    with pytest.raises(ValueError, match="checkpoint-4: missing optimizer.pt;"):
        read_checkpoint(path)


@pytest.mark.parametrize("damage", ["empty", "truncated"])
@pytest.mark.parametrize("name", STATE_FILES)
def test_an_empty_or_truncated_state_file_is_refused(checkpoint, tmp_path, name, damage):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    file = os.path.join(path, name)
    with open(file, "rb") as handle:
        content = handle.read()
    assert len(content) > 8
    with open(file, "wb") as handle:
        handle.write(b"" if damage == "empty" else content[: len(content) // 2])
    with pytest.raises(ValueError, match=f"checkpoint-4: {name} is unreadable"):
        read_checkpoint(path)


@pytest.mark.parametrize("name", JSON_FILES)
def test_json_that_is_not_utf8_is_refused(checkpoint, tmp_path, name):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    with open(os.path.join(path, name), "wb") as handle:
        handle.write(b'{"global_step": 4, "note": "\xff\xfe"}')
    with pytest.raises(ValueError, match=f"checkpoint-4: {name} is unreadable"):
        read_checkpoint(path)


@pytest.mark.parametrize("content", ["[]", "null", '"checkpoint"', "4", "true"])
@pytest.mark.parametrize("name", JSON_FILES)
def test_json_that_is_not_an_object_is_refused(checkpoint, tmp_path, name, content):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    with open(os.path.join(path, name), "w", encoding="utf-8") as handle:
        handle.write(content)
    with pytest.raises(ValueError, match=f"checkpoint-4: {name} does not hold a JSON object"):
        read_checkpoint(path)


@pytest.mark.parametrize(
    "value", [_ABSENT, None, "4", 4.0, True, -1, [4]],
    ids=["absent", "null", "str", "float", "bool", "negative", "list"],
)
def test_a_global_step_of_the_wrong_type_is_refused(checkpoint, tmp_path, value):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "trainer_state.json", global_step=value)
    with pytest.raises(
        ValueError, match="checkpoint-4: trainer_state.json has no 'global_step' >= 0"
    ):
        read_checkpoint(path)


@pytest.mark.parametrize("value", [None, {}, "[]", 0], ids=["null", "object", "str", "int"])
def test_a_log_history_that_is_no_list_is_refused(checkpoint, tmp_path, value):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "trainer_state.json", log_history=value)
    with pytest.raises(
        ValueError, match="checkpoint-4: trainer_state.json 'log_history' is not a list"
    ):
        read_checkpoint(path)


def test_an_absent_log_history_is_an_empty_one(lora, checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "trainer_state.json", log_history=_ABSENT)
    state = read_checkpoint(path)
    assert lora.checkpointer(tmp_path / "next", resumed_from=state).log_history == []


@pytest.mark.parametrize("entries", [[1, 2], ["loss"], [None]], ids=["ints", "strs", "nulls"])
def test_log_history_entries_that_are_no_objects_are_refused(lora, checkpoint, tmp_path, entries):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "trainer_state.json", log_history=entries)
    with pytest.raises(ValueError, match="checkpoint-4: trainer_state.json 'log_history'"):
        lora.checkpointer(tmp_path / "next", resumed_from=read_checkpoint(path))


@pytest.mark.parametrize(
    ("name", "recorded", "refused"),
    [
        ("checkpoint-4", 4, False),
        ("checkpoint-04", 4, False),  # the same number
        ("checkpoint-5", 4, True),
        ("checkpoint-40", 4, True),
        ("checkpoint-0", 4, True),
        ("checkpoint-4", 0, True),
        ("checkpoint-0", 0, False),
        ("renamed", 4, False),  # not a ``checkpoint-N`` name: nothing to compare
        ("checkpoint-4.bak", 4, False),
        ("checkpoint-best", 4, False),
    ],
)
def test_the_directory_name_is_checked_against_the_recorded_step(
    checkpoint, tmp_path, name, recorded, refused
):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path, name=name)
    _rewrite_json(path, "trainer_state.json", global_step=recorded)
    for spelling in (path, path + os.sep, Path(path)):
        if refused:
            with pytest.raises(
                ValueError,
                match=f"{re.escape(name)}.*: trainer_state.json says global_step={recorded}$",
            ):
                read_checkpoint(spelling)
        else:
            assert read_checkpoint(spelling).global_step == recorded


@pytest.mark.requires_symlink
def test_a_link_is_checked_by_its_own_name(checkpoint, tmp_path):
    """``latest -> checkpoint-4`` reads; ``checkpoint-7 -> checkpoint-4`` is not step 7."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    latest = str(tmp_path / "latest")
    os.symlink(checkpoint, latest, target_is_directory=True)
    state = read_checkpoint(latest)
    assert (state.global_step, state.path) == (4, latest)

    wrong = str(tmp_path / "checkpoint-7")
    os.symlink(checkpoint, wrong, target_is_directory=True)
    with pytest.raises(ValueError, match="checkpoint-7: trainer_state.json says global_step=4"):
        read_checkpoint(wrong)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"format": _ABSENT}, "native_state.json has format None; this version reads format 1"),
        ({"format": "1"}, "native_state.json has format '1'; this version reads format 1"),
        ({"format": 0}, "native_state.json has format 0; this version reads format 1"),
        ({"format": None}, "native_state.json has format None; this version reads format 1"),
        ({"data": _ABSENT}, "native_state.json has no 'data' object"),
        ({"data": [7, 3]}, "native_state.json has no 'data' object"),
        ({"data": None}, "native_state.json has no 'data' object"),
        ({"pending_loss": "0.5"}, "native_state.json has no numeric 'pending_loss'"),
        ({"pending_loss": None}, "native_state.json has no numeric 'pending_loss'"),
        ({"pending_loss": True}, "native_state.json has no numeric 'pending_loss'"),
        ({"pending_loss": [0.5]}, "native_state.json has no numeric 'pending_loss'"),
        ({"last_logged_step": _ABSENT}, "native_state.json has no 'last_logged_step' >= 0"),
        ({"last_logged_step": -1}, "native_state.json has no 'last_logged_step' >= 0"),
        ({"last_logged_step": 1.5}, "native_state.json has no 'last_logged_step' >= 0"),
        ({"last_logged_step": True}, "native_state.json has no 'last_logged_step' >= 0"),
        ({"last_logged_step": "2"}, "native_state.json has no 'last_logged_step' >= 0"),
    ],
)
def test_a_native_state_of_the_wrong_shape_is_refused(checkpoint, tmp_path, changes, message):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "native_state.json", **changes)
    with pytest.raises(ValueError, match=f"checkpoint-4: {message}"):
        read_checkpoint(path)


def test_an_integer_pending_loss_is_numeric(lora, checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "native_state.json", pending_loss=2, last_logged_step=2)
    resumed = lora.checkpointer(tmp_path / "next", resumed_from=read_checkpoint(path))
    assert resumed._pending_loss == 2.0 and type(resumed._pending_loss) is float
    assert resumed._last_logged_step == 2


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("optimizer.pt", [1, 2], "optimizer.pt is not an optimizer state_dict"),
        ("optimizer.pt", {"state": {}}, "optimizer.pt is not an optimizer state_dict"),
        (
            "optimizer.pt",
            {"state": {}, "param_groups": {"lr": 0.1}},
            "optimizer.pt is not an optimizer state_dict",
        ),
        ("scheduler.pt", [1, 2], "scheduler.pt is not a scheduler state_dict"),
        ("scheduler.pt", 4, "scheduler.pt is not a scheduler state_dict"),
        ("rng_state.pth", [1, 2], "rng_state.pth does not hold a dict"),
        ("rng_state.pth", {}, "rng_state.pth has no python, numpy, cpu state"),
        ("rng_state.pth", {"numpy": 1, "cuda": 2}, "rng_state.pth has no python, cpu state"),
        ("rng_state.pth", {"python": 1, "numpy": 2}, "rng_state.pth has no cpu state"),
    ],
)
def test_a_torch_file_holding_something_else_is_refused(
    checkpoint, tmp_path, name, content, message
):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    torch.save(content, os.path.join(path, name))
    with pytest.raises(ValueError, match=f"checkpoint-4: {message}"):
        read_checkpoint(path)


@pytest.mark.parametrize("name", ["optimizer.pt", "scheduler.pt", "adapter_model.bin"])
def test_a_pickled_object_is_never_unpickled(checkpoint, tmp_path, name):
    """``weights_only=True`` for every ``torch.load``: an arbitrary class is unreadable."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    if name == "adapter_model.bin":
        os.remove(os.path.join(path, "adapter_model.safetensors"))
    torch.save({"param_groups": [], "payload": SimpleNamespace()}, os.path.join(path, name))
    with pytest.raises(ValueError, match=f"checkpoint-4: {name} is unreadable"):
        read_checkpoint(path)


@pytest.mark.parametrize("name", ["adapter_model.safetensors", "adapter_model.bin"])
def test_adapter_weights_without_a_tensor_are_refused(checkpoint, tmp_path, name):
    from safetensors.torch import save_file

    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    os.remove(os.path.join(path, "adapter_model.safetensors"))
    if name.endswith(".bin"):
        torch.save({}, os.path.join(path, name))
    else:
        save_file({}, os.path.join(path, name))
    with pytest.raises(ValueError, match=f"checkpoint-4: {name} holds no tensor"):
        read_checkpoint(path)


def test_an_unreadable_adapter_bin_is_refused(checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    os.remove(os.path.join(path, "adapter_model.safetensors"))
    with open(os.path.join(path, "adapter_model.bin"), "wb") as handle:
        handle.write(b"\x00not a torch file")
    with pytest.raises(ValueError, match="checkpoint-4: adapter_model.bin is unreadable"):
        read_checkpoint(path)


def test_safetensors_are_preferred_over_a_bin(checkpoint, tmp_path):
    """PEFT's order; a broken ``.bin`` beside good safetensors is never opened."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    with open(os.path.join(path, "adapter_model.bin"), "wb") as handle:
        handle.write(b"\x00not a torch file")
    assert read_checkpoint(path).adapter_weights == "adapter_model.safetensors"


@pytest.mark.parametrize(
    "names",
    [
        ("model.safetensors",),
        ("pytorch_model.bin",),
        ("model.safetensors.index.json",),
        ("pytorch_model.bin.index.json",),
        ("model.safetensors", "pytorch_model.bin"),
    ],
    ids=lambda names: "+".join(names),
)
def test_full_model_weights_are_refused_by_name(checkpoint, tmp_path, names):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    for name in names:
        with open(os.path.join(path, name), "wb") as handle:
            handle.write(b"weights")
    listed = re.escape(", ".join(names))
    with pytest.raises(
        ValueError,
        match=(
            rf"checkpoint-4: holds full-model weights \({listed}\); the native trainer "
            "resumes LoRA / QLoRA adapter checkpoints only"
        ),
    ):
        read_checkpoint(path)


def test_full_model_weights_are_refused_even_without_any_state_file(tmp_path):
    """Told as what it is, not as a list of missing adapter files."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = tmp_path / "checkpoint-4"
    path.mkdir()
    (path / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="holds full-model weights"):
        read_checkpoint(str(path))


def test_adapter_sub_directories_are_listed_in_order(checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    for name, weights in (("zeta", "adapter_model.bin"), ("alpha", "adapter_model.safetensors")):
        os.makedirs(os.path.join(path, name))
        shutil.copy(
            os.path.join(path, "adapter_model.safetensors"), os.path.join(path, name, weights)
        )
    with pytest.raises(
        ValueError,
        match=(
            r"checkpoint-4: holds adapters in sub-directories \(alpha, zeta\); the native "
            "trainer resumes a single adapter saved at the checkpoint root only"
        ),
    ):
        read_checkpoint(path)


def test_a_sub_directory_without_an_adapter_is_fine(checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    path = _copy(checkpoint, tmp_path)
    os.makedirs(os.path.join(path, "runs"))
    with open(os.path.join(path, "runs", "adapter_config.json"), "w", encoding="utf-8") as handle:
        handle.write("{}")
    assert read_checkpoint(path).global_step == 4


def test_reading_changes_nothing_on_disk(checkpoint):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    def snapshot():
        result = {}
        for name in sorted(os.listdir(checkpoint)):
            with open(os.path.join(checkpoint, name), "rb") as handle:
                result[name] = handle.read()
        return result

    before = snapshot()
    read_checkpoint(checkpoint)
    assert snapshot() == before
    assert _listing(os.path.dirname(checkpoint)) == ["checkpoint-4"]


# --------------------------------------------------------------------------- load_adapter


def _trainable(model):
    return {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("peft_type", "IA3"),
        ("r", 8),
        ("lora_alpha", 16.5),
        ("lora_dropout", 0.25),
        ("use_rslora", True),
        ("use_dora", True),
        ("bias", "all"),
        ("fan_in_fan_out", True),
        ("target_modules", ["q_proj"]),
        ("target_modules", "q_proj"),
    ],
)
def test_an_adapter_setting_that_differs_is_refused(lora, checkpoint, tmp_path, key, value):
    """Every setting that changes what the adapter computes; nothing is loaded."""
    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "adapter_config.json", **{key: value})
    with torch.no_grad():
        for param in lora.model.parameters():
            if param.requires_grad:
                param.add_(1.0)  # not what the checkpoint holds
    before = _trainable(lora.model)
    with pytest.raises(
        ValueError,
        match=(
            "checkpoint-4: adapter config differs from the model's: "
            + re.escape(f"{key}: checkpoint {value!r}, model ")
        ),
    ):
        load_adapter(lora.model, read_checkpoint(path))
    after = _trainable(lora.model)
    assert after.keys() == before.keys()
    assert all(torch.equal(after[name], before[name]) for name in before)


def test_every_differing_adapter_setting_is_named(lora, checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(path, "adapter_config.json", r=8, lora_alpha=16, bias="all")
    with pytest.raises(
        ValueError,
        match=(
            "r: checkpoint 8, model 4; lora_alpha: checkpoint 16, model 8; "
            "bias: checkpoint 'all', model 'none'$"
        ),
    ):
        load_adapter(lora.model, read_checkpoint(path))


def test_adapter_settings_that_compute_the_same_are_accepted(lora, checkpoint, tmp_path):
    """Order of ``target_modules``, settings an older PEFT did not write, bookkeeping keys."""
    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    path = _copy(checkpoint, tmp_path)
    _rewrite_json(
        path,
        "adapter_config.json",
        target_modules=["v_proj", "q_proj"],
        use_dora=_ABSENT,
        use_rslora=_ABSENT,
        inference_mode=True,
        base_model_name_or_path="somewhere/else",
    )
    saved = _trainable(lora.model)
    with torch.no_grad():
        for param in lora.model.parameters():
            if param.requires_grad:
                param.add_(1.0)
    load_adapter(lora.model, read_checkpoint(path))
    loaded = _trainable(lora.model)
    assert loaded.keys() == saved.keys()  # still trainable, although inference_mode was set
    assert all(torch.equal(loaded[name], saved[name]) for name in saved)


def _rewrite_adapter(path, change):
    from safetensors.torch import load_file, save_file

    file = os.path.join(path, "adapter_model.safetensors")
    save_file(change(load_file(file)), file)


@pytest.mark.parametrize(
    ("kind", "message"),
    [
        ("missing", "found missing adapter keys"),
        ("unexpected", "found unexpected adapter keys"),
        ("shape", "size mismatch"),
    ],
)
def test_adapter_weights_that_do_not_fit_the_model_are_refused(
    lora, checkpoint, tmp_path, kind, message
):
    """Upstream warns about missing / unexpected keys; here nothing partial is accepted."""
    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    path = _copy(checkpoint, tmp_path)

    def change(weights):
        first = sorted(weights)[0]
        if kind == "missing":
            del weights[first]
        elif kind == "unexpected":
            weights["base_model.model.elsewhere.lora_A.weight"] = torch.zeros(4, 4)
        else:
            weights[first] = torch.zeros(2, 2)
        return weights

    _rewrite_adapter(path, change)
    with pytest.raises(RuntimeError, match=message):
        load_adapter(lora.model, read_checkpoint(path))


def test_a_model_without_a_trainable_parameter_is_refused(lora, checkpoint):
    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    for param in lora.model.parameters():
        param.requires_grad_(False)
    with pytest.raises(ValueError, match="the model has no trainable parameter to load"):
        load_adapter(lora.model, read_checkpoint(checkpoint))


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("replaced", "loading the adapter replaced parameter {name}$"),
        ("frozen", "loading the adapter changed parameter {name}: requires_grad=False, cpu"),
        (
            "dtype",
            r"loading the adapter changed parameter {name}: requires_grad=True, cpu "
            r"torch.float64 \(was cpu torch.float32\)",
        ),
    ],
)
def test_a_load_that_disturbs_a_trainable_parameter_is_refused(
    lora, checkpoint, monkeypatch, damage, message
):
    """What ``load_adapter`` checks after PEFT returns, with PEFT misbehaving on purpose."""
    from soup_cli.trainer.native.checkpoint import load_adapter, read_checkpoint

    name, param = next(
        (name, param) for name, param in lora.model.named_parameters() if param.requires_grad
    )
    calls = []

    def misbehaving(path, adapter_name, **kwargs):
        calls.append((path, adapter_name, kwargs))
        if damage == "replaced":
            owner, attribute = name.rsplit(".", 1)
            setattr(
                lora.model.get_submodule(owner),
                attribute,
                torch.nn.Parameter(param.detach().clone()),
            )
        elif damage == "frozen":
            param.requires_grad_(False)
        else:
            param.data = param.data.to(torch.float64)

    monkeypatch.setattr(lora.model, "load_adapter", misbehaving)
    with pytest.raises(ValueError, match=message.format(name=re.escape(name))):
        load_adapter(lora.model, read_checkpoint(checkpoint))
    assert calls == [
        (
            checkpoint,
            "default",
            {
                "is_trainable": True,
                "torch_device": "cpu",
                "autocast_adapter_dtype": False,
                "strict_adapter_check": "error",
            },
        )
    ]


# --------------------------------------------------------------------------- resume_point


def _state(step, *, batch_size: Any = 2, native=None, rng=None, path="runs/checkpoint-N"):
    """A ``CheckpointState`` with only what ``resume_point`` looks at."""
    from soup_cli.trainer.native.checkpoint import CheckpointState

    trainer_state = {"global_step": step}
    if batch_size is not _ABSENT:
        trainer_state["train_batch_size"] = batch_size
    return CheckpointState(
        path=path,
        global_step=step,
        trainer_state=trainer_state,
        native_state=native,
        adapter_config={},
        adapter_weights="adapter_model.safetensors",
        optimizer_state={"param_groups": []},
        scheduler_state={},
        rng_state={} if rng is None else rng,
    )


def _native(plan, order=None, **changes):
    from soup_cli.trainer.native.checkpoint import DataOrder, _data_fingerprint

    data = _data_fingerprint(plan, DataOrder() if order is None else order)
    data.update(changes)
    return {"format": 1, "data": data, "pending_loss": 0.0, "last_logged_step": 0}


@pytest.mark.parametrize("accumulation", [1, 2, 3, 4, 7, 9])
@pytest.mark.parametrize("batches_per_epoch", [1, 2, 6, 7])
@pytest.mark.parametrize("max_steps", [-1, 1, 5, 8], ids=lambda value: f"max_steps={value}")
def test_resume_point_is_where_a_walk_over_the_windows_ends(
    batches_per_epoch, accumulation, max_steps
):
    """Every step of every plan, 0 and the last included; one step further is refused."""
    from soup_cli.trainer.native.checkpoint import resume_point
    from soup_cli.trainer.native.optim import plan_steps

    plan = plan_steps(batches_per_epoch, accumulation, 3, max_steps)
    walked = _walked_positions(batches_per_epoch, accumulation, plan.num_epochs)
    assert plan.total_steps < len(walked)
    for step in range(plan.total_steps + 1):
        point = resume_point(
            _state(step, native=_native(plan)), plan, device="cpu", train_batch_size=2
        )
        assert (point.step, point.epoch_index, point.batches_done) == (step, *walked[step])
        assert point.batches_done < batches_per_epoch  # what the loop requires
        assert callable(point.restore_rng)
    with pytest.raises(
        ValueError,
        match=(
            f"checkpoint runs/checkpoint-N: global_step={plan.total_steps + 1} is past this "
            f"run's {plan.total_steps} steps"
        ),
    ):
        resume_point(
            _state(plan.total_steps + 1, native=_native(plan)),
            plan,
            device="cpu",
            train_batch_size=2,
        )


def test_resume_point_at_the_boundaries_of_the_default_plan():
    """7 batches, accumulation 3: windows of 3, 3 and 1; 3 updates per epoch; 9 in all."""
    from soup_cli.trainer.native.checkpoint import resume_point
    from soup_cli.trainer.native.optim import plan_steps

    plan = plan_steps(7, 3, 3)

    def position(step, plan=plan):
        point = resume_point(_state(step), plan, device="cpu", train_batch_size=2)
        return point.epoch_index, point.batches_done

    assert position(0) == (0, 0)  # nothing trained yet
    assert position(2) == (0, 6)  # before the short window: 6 of 7 batches done
    assert position(3) == (1, 0)  # after it: the next epoch, not (0, 7)
    assert position(9) == (3, 0)  # finished: an epoch that does not exist
    assert position(5, plan_steps(7, 3, 3, max_steps=5)) == (1, 6)  # finished mid-epoch
    assert position(9, plan_steps(7, 3, 5)) == (3, 0)  # extended: epoch 3 now exists
    assert position(4, plan_steps(1, 3, 6)) == (4, 0)  # one batch per epoch


@pytest.mark.parametrize("train_batch_size", [0, -2, 2.0, "2", None, False])
def test_resume_point_refuses_a_bad_batch_size_argument(train_batch_size):
    from soup_cli.trainer.native.checkpoint import resume_point
    from soup_cli.trainer.native.optim import plan_steps

    with pytest.raises(
        ValueError, match=re.escape(f"train_batch_size={train_batch_size!r} must be an int >= 1")
    ):
        resume_point(
            _state(1), plan_steps(7, 3, 3), device="cpu", train_batch_size=train_batch_size
        )


@pytest.mark.parametrize(
    ("recorded", "shown"),
    [(_ABSENT, "None"), (None, "None"), ("2", "'2'"), (1, "1"), (2.5, "2.5")],
    ids=["absent", "null", "str", "smaller", "float"],
)
def test_a_recorded_batch_size_that_is_not_this_runs_is_refused(recorded, shown):
    from soup_cli.trainer.native.checkpoint import resume_point
    from soup_cli.trainer.native.optim import plan_steps

    with pytest.raises(
        ValueError,
        match=(
            f"checkpoint runs/checkpoint-N: was trained with train_batch_size={shown}, "
            "this run uses 2"
        ),
    ):
        resume_point(
            _state(1, batch_size=recorded), plan_steps(7, 3, 3), device="cpu", train_batch_size=2
        )


def test_every_difference_in_the_data_position_is_named():
    from soup_cli.trainer.native.checkpoint import DataOrder, resume_point
    from soup_cli.trainer.native.optim import plan_steps

    recorded = _native(plan_steps(8, 2, 3), _order())
    with pytest.raises(
        ValueError,
        match=(
            "checkpoint runs/checkpoint-N: its data position means something else in this "
            "run: batches_per_epoch: checkpoint 8, this run 7; accumulation: checkpoint 2, "
            "this run 3; num_rows: checkpoint 13, this run 14; sampling: checkpoint "
            "'random', this run 'sequential'$"
        ),
    ):
        resume_point(
            _state(1, native=recorded),
            plan_steps(7, 3, 3),
            device="cpu",
            train_batch_size=2,
            data_order=DataOrder(num_rows=14, seed=SEED, sampling="sequential"),
        )


def test_no_data_order_is_compared_as_no_data_order():
    """``data_order=None`` is ``DataOrder()``: equal to a recorded one, unequal to a real one."""
    from soup_cli.trainer.native.checkpoint import resume_point
    from soup_cli.trainer.native.optim import plan_steps

    plan = plan_steps(7, 3, 3)
    assert resume_point(
        _state(4, native=_native(plan)), plan, device="cpu", train_batch_size=2
    ).batches_done == 3
    with pytest.raises(
        ValueError,
        match=(
            "num_rows: checkpoint 13, this run None; "
            f"seed: checkpoint {SEED}, this run None; "
            "sampling: checkpoint 'random', this run None$"
        ),
    ):
        resume_point(
            _state(4, native=_native(plan, _order())), plan, device="cpu", train_batch_size=2
        )


@pytest.mark.parametrize("key", ["batches_per_epoch", "accumulation", "num_rows", "seed"])
def test_a_recorded_data_field_that_is_absent_or_mistyped_is_refused(key):
    from soup_cli.trainer.native.checkpoint import resume_point
    from soup_cli.trainer.native.optim import plan_steps

    plan = plan_steps(7, 3, 3)
    ours = _native(plan, _order())["data"][key]
    absent = _native(plan, _order())
    del absent["data"][key]
    cases = ((absent, "None"), (_native(plan, _order(), **{key: str(ours)}), f"'{ours}'"))
    for native, shown in cases:
        with pytest.raises(ValueError, match=f"{key}: checkpoint {shown}, this run {ours}$"):
            resume_point(
                _state(4, native=native),
                plan,
                device="cpu",
                train_batch_size=2,
                data_order=_order(),
            )


def test_an_hf_checkpoint_skips_the_data_check_but_not_the_batch_size(checkpoint, tmp_path):
    from soup_cli.trainer.native.checkpoint import DataOrder, read_checkpoint, resume_point
    from soup_cli.trainer.native.optim import plan_steps

    path = _copy(checkpoint, tmp_path)
    os.remove(os.path.join(path, "native_state.json"))
    state = read_checkpoint(path)
    assert state.native_state is None
    other = DataOrder(num_rows=99, seed=1, data_seed=2, sampling="sequential")
    point = resume_point(
        state, plan_steps(8, 2, 3), device="cpu", train_batch_size=2, data_order=other
    )
    assert (point.step, point.epoch_index, point.batches_done) == (4, 1, 0)
    with pytest.raises(ValueError, match="train_batch_size=2, this run uses 4"):
        resume_point(state, plan_steps(8, 2, 3), device="cpu", train_batch_size=4)


@pytest.mark.parametrize("device", ["cuda", "cuda:1", "torch.device"])
def test_a_cuda_run_needs_and_restores_the_cuda_rng_state(checkpoint, monkeypatch, device):
    """No CUDA call is made here: the setter is replaced."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint, resume_point
    from soup_cli.trainer.native.optim import plan_steps

    if device == "torch.device":
        device = torch.device("cuda", 0)
    state = read_checkpoint(checkpoint)
    state.rng_state.pop("cuda", None)
    arguments = {"device": device, "train_batch_size": 2, "data_order": _order()}
    with pytest.raises(
        ValueError, match="checkpoint-4: rng_state.pth has no 'cuda' state for a CUDA run"
    ):
        resume_point(state, plan_steps(7, 3, 3), **arguments)

    marker = torch.arange(5, dtype=torch.uint8)
    state.rng_state["cuda"] = marker
    calls = []
    monkeypatch.setattr(torch.cuda.random, "set_rng_state", lambda *args: calls.append(args))
    point = resume_point(state, plan_steps(7, 3, 3), **arguments)
    assert calls == []  # nothing is restored before the loop asks
    point.restore_rng()
    assert len(calls) == 1 and len(calls[0]) == 1 and calls[0][0] is marker


def test_restoring_the_rng_twice_gives_the_same_state_twice(lora, tmp_path):
    """The loop calls it once; the closure does not use up or change what was read."""
    import random

    import numpy as np

    from soup_cli.trainer.native.checkpoint import read_checkpoint, resume_point

    random.seed(11)
    np.random.seed(12)
    torch.manual_seed(13)
    state = read_checkpoint(lora.checkpointer(tmp_path).save(1.0, 3))
    point = resume_point(
        state, lora.plan, device="cpu", train_batch_size=2, data_order=_order()
    )

    def draws():
        return random.random(), float(np.random.rand()), torch.rand(3).tolist()

    point.restore_rng()
    first = draws()
    point.restore_rng()
    assert draws() == first
    random.seed(11)
    np.random.seed(12)
    torch.manual_seed(13)
    assert draws() == first  # and it is the state at the save


# --------------------------------------------------------------------------- cadence


def _plan_windows(plan, start_epoch=0, skip_batches=0):
    """What ``data.epoch_windows`` yields for ``plan``, as lists of empty batches."""
    for epoch in range(start_epoch, plan.num_epochs):
        left = plan.batches_per_epoch - (skip_batches if epoch == start_epoch else 0)
        windows = []
        while left > 0:
            windows.append([{} for _ in range(min(plan.accumulation, left))])
            left -= len(windows[-1])
        yield windows


def _drive(checkpointer, plan, resume_step=None):
    """The real loop on a toy model, reporting to ``checkpointer``; returns its events."""
    from soup_cli.trainer.native.contract import ResumePoint
    from soup_cli.trainer.native.optim import resume_position
    from tests.test_native_trainer_loop import _train as loop_train

    point, start_epoch, skip = None, 0, 0
    if resume_step is not None:
        start_epoch, skip = resume_position(resume_step, plan)
        point = ResumePoint(resume_step, start_epoch, skip, lambda: None)
    return loop_train(
        windows=_plan_windows(plan, start_epoch, skip),
        batches_per_epoch=plan.batches_per_epoch,
        max_steps=plan.total_steps,
        checkpointer=checkpointer,
        resume=point,
    ).events


def _expected_saves(plan, strategy, save_steps):
    """The rule, written out: the steps a whole run saves at."""
    steps = range(1, plan.total_steps + 1)
    if strategy == "steps":
        return [
            step
            for step in steps
            if (save_steps > 0 and step % save_steps == 0) or step == plan.total_steps
        ]
    if strategy == "epoch":
        return [
            step
            for step in steps
            if step % plan.updates_per_epoch == 0 or step == plan.total_steps
        ]
    return []


CADENCE_PLANS = [
    (7, 3, 3, -1),  # windows of 3, 3, 1
    (7, 3, 3, 5),  # stopped in the middle of epoch 1
    (7, 3, 3, 6),  # stopped at the end of epoch 1
    (7, 3, 3, 7),  # stopped one update into epoch 2
    (1, 3, 4, -1),  # one batch, one update per epoch
    (4, 2, 2, -1),  # accumulation divides the epoch
    (5, 1, 2, 7),  # no accumulation
    (2, 5, 3, -1),  # accumulation larger than the epoch
]


@pytest.mark.parametrize(
    ("strategy", "save_steps"),
    [
        ("steps", 1),
        ("steps", 2),
        ("steps", 3),
        ("steps", 0),  # upstream: never a multiple, only the last step
        ("steps", 1000),  # larger than any of the runs: only the last step
        ("epoch", None),
        ("no", None),
    ],
)
def test_saves_happen_exactly_where_the_rule_says(lora, tmp_path, strategy, save_steps):
    """Whole runs and runs resumed after every step: each step saved once, never twice."""
    from soup_cli.trainer.native.optim import plan_steps

    for arguments in CADENCE_PLANS:
        plan = plan_steps(*arguments)
        expected = _expected_saves(plan, strategy, save_steps)
        assert strategy == "no" or expected[-1] == plan.total_steps
        for resume_step in (None, *range(plan.total_steps + 1)):
            checkpointer = lora.checkpointer(
                tmp_path, plan=plan, strategy=strategy, save_steps=save_steps, logging_steps=1
            )
            saves = []
            checkpointer.save = lambda epoch, step, saves=saves: saves.append((epoch, step))
            events = _drive(checkpointer, plan, resume_step)
            start = 0 if resume_step is None else resume_step
            assert [record.step for record in events.records] == list(
                range(start + 1, plan.total_steps + 1)
            ), (arguments, resume_step)
            epoch_at = {record.step: record.epoch for record in events.records}
            assert saves == [
                (epoch_at[step], step) for step in expected if step > start
            ], (arguments, resume_step)
            assert [entry["step"] for entry in checkpointer.log_history] == list(epoch_at)
    assert os.listdir(tmp_path) == []  # nothing was written by the stand-in


def test_save_steps_larger_than_the_run_writes_the_last_step_only(lora, tmp_path):
    checkpointer = lora.checkpointer(tmp_path, strategy="steps", save_steps=500)
    _drive(checkpointer, lora.plan)
    assert _listing(tmp_path) == ["checkpoint-9"]
    state = _trainer_state(checkpointer.saved[0])
    assert (state["global_step"], state["save_steps"], state["max_steps"]) == (9, 500, 9)
    assert state["epoch"] == 3.0
    control = state["stateful_callbacks"]["TrainerControl"]["args"]
    assert control["should_training_stop"] is True and control["should_save"] is True


def test_strategy_no_writes_nothing_but_still_logs_and_saves_on_request(lora, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    checkpointer = lora.checkpointer(tmp_path / "out", strategy="no", logging_steps=2)
    _drive(checkpointer, lora.plan)
    assert checkpointer.saved == [] and not os.path.exists(tmp_path / "out")
    assert [entry["step"] for entry in checkpointer.log_history] == [2, 4, 6, 8]
    # An explicit request (the Ctrl-C save) is honoured, with the history so far.
    path = checkpointer.save(3.0, 9)
    state = read_checkpoint(path)
    assert [entry["step"] for entry in state.trainer_state["log_history"]] == [2, 4, 6, 8]
    assert state.native_state["last_logged_step"] == 8
    assert state.native_state["pending_loss"] == 1.0  # update 9, not logged yet
    assert state.trainer_state["save_steps"] == 500  # the ``TrainingArguments`` default


def test_the_epoch_strategy_saves_the_epoch_cut_by_max_steps(lora, tmp_path):
    """Epoch ends at 3 and 6, then ``max_steps=7`` stops one update into the last epoch."""
    from soup_cli.trainer.native.optim import plan_steps

    plan = plan_steps(7, 3, 3, max_steps=7)
    checkpointer = lora.checkpointer(
        tmp_path, plan=plan, strategy="epoch", save_total_limit=None
    )
    _drive(checkpointer, plan)
    assert [os.path.basename(path) for path in checkpointer.saved] == [
        "checkpoint-3", "checkpoint-6", "checkpoint-7",
    ]
    states = [_trainer_state(path) for path in checkpointer.saved]
    assert [state["epoch"] for state in states] == [1.0, 2.0, 2 + 3 / 7]
    assert [
        state["stateful_callbacks"]["TrainerControl"]["args"]["should_training_stop"]
        for state in states
    ] == [False, False, True]
    assert all(state["save_steps"] == 500 and state["max_steps"] == 7 for state in states)
    assert all(state["num_train_epochs"] == 3 for state in states)


def test_a_step_that_is_periodic_final_and_an_epoch_end_is_written_once(
    lora, tmp_path, monkeypatch
):
    """Step 9 of 9 with ``save_steps=3``: three reasons, one ``checkpoint-9``."""
    from soup_cli.trainer.native import checkpoint as module

    moves = []
    move = module._move_into_place

    def counting(building, final):
        moves.append(os.path.basename(final))
        return move(building, final)

    monkeypatch.setattr(module, "_move_into_place", counting)
    checkpointer = lora.checkpointer(
        tmp_path, strategy="steps", save_steps=3, save_total_limit=None
    )
    _drive(checkpointer, lora.plan)
    assert moves == ["checkpoint-3", "checkpoint-6", "checkpoint-9"]
    assert [os.path.basename(path) for path in checkpointer.saved] == moves
    assert _listing(tmp_path) == moves


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (0, "step=0 must be an int >= 1"),
        (-3, "step=-3 must be an int >= 1"),
        (True, "step=True must be an int >= 1"),
        (3.0, "step=3.0 must be an int >= 1"),
        (None, "step=None must be an int >= 1"),
    ],
)
def test_save_refuses_a_step_that_is_no_step(lora, tmp_path, step, message):
    checkpointer = lora.checkpointer(tmp_path / "out")
    with pytest.raises(ValueError, match=message):
        checkpointer.save(1.0, step)
    assert not os.path.exists(tmp_path / "out") and checkpointer.saved == []


def test_an_update_without_micro_batch_losses_is_refused(lora, tmp_path):
    checkpointer = lora.checkpointer(tmp_path, strategy="steps", save_steps=1)
    with pytest.raises(ValueError, match="step 1: StepRecord.losses is empty"):
        checkpointer.after_step(_record(1, []))
    assert checkpointer.saved == [] and checkpointer.log_history == []


@pytest.mark.parametrize("output_dir", [None, 4, b"out"])
def test_an_output_dir_of_the_wrong_type_is_refused(lora, output_dir):
    from soup_cli.trainer.native.checkpoint import NativeCheckpointer

    with pytest.raises(ValueError, match="output_dir must be a str or os.PathLike, got"):
        NativeCheckpointer(
            lora.model, lora.optimizer, lora.scheduler,
            output_dir=output_dir, plan=lora.plan, strategy="no", save_steps=None,
            logging_steps=1, train_batch_size=2,
        )


def test_the_default_limit_is_the_three_of_the_hf_path(lora, tmp_path):
    from soup_cli.trainer.native.checkpoint import NativeCheckpointer
    from soup_cli.trainer.save_args import SAVE_TOTAL_LIMIT

    checkpointer = NativeCheckpointer(
        lora.model, lora.optimizer, lora.scheduler,
        output_dir=tmp_path, plan=lora.plan, strategy="steps", save_steps=1,
        logging_steps=1, train_batch_size=2,
    )
    assert checkpointer.save_total_limit == SAVE_TOTAL_LIMIT == 3
    assert checkpointer.output_dir == str(tmp_path)  # a PathLike is taken as its path
    _drive(checkpointer, lora.plan)
    assert _listing(tmp_path) == ["checkpoint-7", "checkpoint-8", "checkpoint-9"]
    assert len(checkpointer.saved) == 9  # every path written, rotated away or not


def test_saving_does_not_disturb_the_run(lora, tmp_path):
    """No RNG draw, no change of mode, parameters, optimizer or scheduler."""
    import random

    import numpy as np

    random.seed(1)
    np.random.seed(2)
    torch.manual_seed(3)
    lora.model.train()

    def snapshot():
        optimizer = lora.optimizer.state_dict()
        return {
            "python": random.getstate(),
            "numpy": [np.array(item).tolist() for item in np.random.get_state()[1:]],
            "torch": torch.get_rng_state().tolist(),
            "training": [module.training for module in lora.model.modules()],
            "trainable": [name for name, p in lora.model.named_parameters() if p.requires_grad],
            "parameters": [param.detach().clone() for param in lora.model.parameters()],
            "groups": [
                {key: value for key, value in group.items() if key != "params"}
                for group in optimizer["param_groups"]
            ],
            "scheduler": lora.scheduler.state_dict(),
        }

    before = snapshot()
    lora.checkpointer(tmp_path).save(1.0, 3)
    after = snapshot()
    parameters, expected = after.pop("parameters"), before.pop("parameters")
    assert after == before
    assert all(torch.equal(mine, theirs) for mine, theirs in zip(parameters, expected))


def test_a_run_that_saves_is_the_run_that_does_not(base_dir, reference, tmp_path):
    """Exact: checkpointing after every update changes no step and no weight."""
    quiet = _train(base_dir, str(tmp_path / "out"), strategy="no", save_steps=None)
    assert quiet.checkpointer.saved == [] and not os.path.exists(tmp_path / "out")
    assert quiet.records == reference.records
    for name, tensor in reference.final.items():
        assert torch.equal(quiet.final[name], tensor), name
    assert quiet.checkpointer.log_history == _trainer_state(reference.checkpointer.saved[-1])[
        "log_history"
    ]


# --------------------------------------------------------------------------- resumed checkpointer


def test_a_resumed_checkpointer_continues_history_and_rotation(lora, tmp_path):
    """Same output directory: the loaded entries first, the newest three kept across runs."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    out = tmp_path / "out"
    first = lora.checkpointer(out, logging_steps=2, save_total_limit=3)
    for step in range(1, 5):
        first.after_step(_record(step, [0.25 * step]))
        first.save(step / 3, step)
    assert _listing(out) == ["checkpoint-2", "checkpoint-3", "checkpoint-4"]

    state = read_checkpoint(first.saved[-1])
    loaded = [dict(entry) for entry in state.trainer_state["log_history"]]
    assert [entry["step"] for entry in loaded] == [2, 4]
    second = lora.checkpointer(out, logging_steps=2, save_total_limit=3, resumed_from=state)
    assert second.saved == [] and second.log_history == loaded
    for step in range(5, 8):
        second.after_step(_record(step, [0.25 * step]))
        second.save(step / 3, step)
    assert _listing(out) == ["checkpoint-5", "checkpoint-6", "checkpoint-7"]
    assert [os.path.basename(path) for path in second.saved] == [
        "checkpoint-5", "checkpoint-6", "checkpoint-7",
    ]
    history = _trainer_state(second.saved[-1])["log_history"]
    assert history[:2] == loaded
    assert [entry["step"] for entry in history] == [2, 4, 6]
    assert history[2]["loss"] == (0.25 * 5 + 0.25 * 6) / 2
    # The state that was read shares neither the list nor its entries with the checkpointer.
    second.log_history[0]["loss"] = -1.0
    assert state.trainer_state["log_history"] == loaded
    assert read_checkpoint(second.saved[-1]).native_state["pending_loss"] == 0.25 * 7


def test_resumed_from_an_hf_checkpoint_the_loss_sum_starts_at_the_checkpoint(
    lora, tmp_path
):
    """No sidecar: nothing pending, and the next entry averages the updates since the resume."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    first = lora.checkpointer(tmp_path / "out", logging_steps=4)
    for step in range(1, 4):
        first.after_step(_record(step, [1.0]))
    path = first.save(1.0, 3)
    with open(os.path.join(path, "native_state.json"), encoding="utf-8") as handle:
        assert json.load(handle)["pending_loss"] == 3.0
    os.remove(os.path.join(path, "native_state.json"))  # what the HF path writes

    second = lora.checkpointer(
        tmp_path / "next", logging_steps=4, resumed_from=read_checkpoint(path)
    )
    assert (second._pending_loss, second._last_logged_step) == (0.0, 3)
    second.after_step(_record(4, [0.5]))
    assert second.log_history == [
        {"loss": 0.5, "grad_norm": 0.5, "learning_rate": 1e-3, "epoch": 4 / 3, "step": 4}
    ]


# --------------------------------------------------------------------------- failed saves


def _failing_renames(monkeypatch, fail):
    """Fail the checkpoint's own ``os.rename`` calls whose 1-based number is in ``fail``."""
    real = os.rename
    seen = []

    def rename(source, target, *args, **kwargs):
        names = os.path.basename(source), os.path.basename(target)
        if not any(name.startswith(".native-") for name in names):
            return real(source, target, *args, **kwargs)
        seen.append(names)
        if len(seen) in fail:
            raise OSError("rename failed")
        return real(source, target, *args, **kwargs)

    monkeypatch.setattr(os, "rename", rename)
    return seen


def _fail(error):
    def failing(*args, **kwargs):
        raise error

    return failing


@pytest.mark.parametrize(
    "where", ["adapter", "optimizer", "scheduler", "rng", "trainer-state", "sidecar", "rename"]
)
@pytest.mark.parametrize("error", [OSError("disk full"), KeyboardInterrupt()], ids=["os", "ctrl-c"])
def test_a_save_that_fails_anywhere_leaves_the_directory_as_it_was(
    lora, tmp_path, monkeypatch, where, error
):
    """No ``checkpoint-4``, no temporary directory, and none of the three kept is rotated."""
    from soup_cli.trainer.native import checkpoint as module
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    out = tmp_path / "out"
    checkpointer = lora.checkpointer(out, save_total_limit=3)
    for step in (1, 2, 3):
        checkpointer.save(step / 3, step)
    kept = list(checkpointer.saved)
    assert _listing(out) == ["checkpoint-1", "checkpoint-2", "checkpoint-3"]

    with monkeypatch.context() as patch:
        if where == "adapter":
            patch.setattr(lora.model, "save_pretrained", _fail(error))
        elif where in ("optimizer", "scheduler", "rng"):
            target = {"optimizer": "optimizer.pt", "scheduler": "scheduler.pt"}.get(
                where, "rng_state.pth"
            )
            save = torch.save

            def torch_save(obj, file, *args, **kwargs):
                if os.path.basename(str(file)) == target:
                    raise error
                return save(obj, file, *args, **kwargs)

            patch.setattr(torch, "save", torch_save)
        elif where == "trainer-state":
            patch.setattr(checkpointer, "_trainer_state", _fail(error))
        elif where == "sidecar":
            patch.setattr(checkpointer, "_native_state", _fail(error))
        else:
            patch.setattr(module, "_move_into_place", _fail(error))
        with pytest.raises(type(error)):
            checkpointer.save(4 / 3, 4)

    assert _listing(out) == ["checkpoint-1", "checkpoint-2", "checkpoint-3"]
    assert checkpointer.saved == kept
    assert [read_checkpoint(path).global_step for path in kept] == [1, 2, 3]
    # The next attempt is an ordinary save.
    assert os.path.basename(checkpointer.save(4 / 3, 4)) == "checkpoint-4"
    assert _listing(out) == ["checkpoint-2", "checkpoint-3", "checkpoint-4"]
    assert read_checkpoint(checkpointer.saved[-1]).global_step == 4


def test_a_failed_rename_of_a_new_checkpoint_leaves_nothing(lora, tmp_path, monkeypatch):
    checkpointer = lora.checkpointer(tmp_path / "out")
    checkpointer.save(1.0, 3)
    with monkeypatch.context() as patch:
        seen = _failing_renames(patch, fail={1})
        with pytest.raises(OSError, match="rename failed"):
            checkpointer.save(4 / 3, 4)
    assert len(seen) == 1 and seen[0][1] == "checkpoint-4"
    assert seen[0][0].startswith(".native-checkpoint-4.")
    assert _listing(tmp_path / "out") == ["checkpoint-3"]
    assert checkpointer.saved == [str(tmp_path / "out" / "checkpoint-3")]


@pytest.mark.parametrize("failing", [1, 2], ids=["moving-the-old-aside", "moving-the-new-in"])
def test_a_failed_replacement_keeps_the_checkpoint_that_was_there(
    lora, tmp_path, monkeypatch, failing
):
    """``checkpoint-3`` exists and is saved again; the rename fails; the old one stays whole."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    out = tmp_path / "out"
    checkpointer = lora.checkpointer(out, logging_steps=1)
    path = checkpointer.save(1.0, 3)
    with open(os.path.join(path, "trainer_state.json"), "rb") as handle:
        original = handle.read()
    checkpointer.after_step(_record(3, [0.5]))  # the second save would differ

    with monkeypatch.context() as patch:
        seen = _failing_renames(patch, fail={failing})
        with pytest.raises(OSError, match="rename failed"):
            checkpointer.save(1.0, 3)
    assert len(seen) == (1 if failing == 1 else 3)  # the third one puts the old one back
    assert _listing(out) == ["checkpoint-3"]
    with open(os.path.join(path, "trainer_state.json"), "rb") as handle:
        assert handle.read() == original
    assert read_checkpoint(path).trainer_state["log_history"] == []
    assert checkpointer.saved == [path]

    assert checkpointer.save(1.0, 3) == path  # and the retry replaces it
    assert _listing(out) == ["checkpoint-3"]
    assert len(read_checkpoint(path).trainer_state["log_history"]) == 1


def test_a_replacement_that_cannot_be_undone_still_loses_no_file(lora, tmp_path, monkeypatch):
    """Both the move in and the move back fail: the old checkpoint survives, set aside."""
    out = tmp_path / "out"
    checkpointer = lora.checkpointer(out)
    path = checkpointer.save(1.0, 3)
    files = _listing(path)
    with monkeypatch.context() as patch:
        _failing_renames(patch, fail={2, 3})
        with pytest.raises(OSError, match="rename failed"):
            checkpointer.save(1.0, 3)
    left = _listing(out)
    assert len(left) == 1 and left[0].startswith(".native-replaced-checkpoint-3.")
    assert _listing(out / left[0]) == files


def test_leftovers_of_a_crashed_save_are_ignored(lora, tmp_path):
    """A process killed mid-save leaves ``.native-*`` directories; nothing trips over them."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint, rotate_checkpoints

    out = tmp_path / "out"
    checkpointer = lora.checkpointer(out, save_total_limit=2)
    first = checkpointer.save(1 / 3, 1)
    half = out / ".native-checkpoint-5.k3j2h1g0"  # killed after the adapter was written
    half.mkdir()
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copy(os.path.join(first, name), half)
    whole = out / ".native-checkpoint-2.abcdefgh"  # killed just before the rename
    shutil.copytree(first, whole)
    aside = out / ".native-replaced-checkpoint-1.zyxwvuts"  # killed between the two renames
    shutil.copytree(first, aside)
    leftovers = sorted(path.name for path in (half, whole, aside))

    # Not a checkpoint to rotation: never counted towards the limit, never deleted.
    assert rotate_checkpoints(str(out), 1) == []
    for step in (2, 5, 6):
        checkpointer.save(step / 3, step)  # 2 and 5 have a leftover with their number
    assert _listing(out) == sorted([*leftovers, "checkpoint-5", "checkpoint-6"])
    assert [read_checkpoint(str(out / name)).global_step for name in (
        "checkpoint-5", "checkpoint-6",
    )] == [5, 6]
    # What ``--resume auto`` looks for (``checkpoint-`` prefix) does not see them either.
    assert [name for name in leftovers if name.startswith("checkpoint-")] == []
    # Named explicitly, the half-written one is refused for what it lacks.
    with pytest.raises(
        ValueError,
        match="missing optimizer.pt, scheduler.pt, rng_state.pth, trainer_state.json; refusing",
    ):
        read_checkpoint(str(half))


# --------------------------------------------------------------------------- paths


@pytest.mark.requires_symlink
def test_a_symlinked_output_dir_saves_and_rotates_in_its_target(lora, tmp_path):
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    real = tmp_path / "volume" / "run"
    real.mkdir(parents=True)
    (real / "keep.txt").write_text("not a checkpoint")
    link = tmp_path / "out"
    link.symlink_to(real, target_is_directory=True)

    checkpointer = lora.checkpointer(link, save_total_limit=3)
    for step in range(1, 6):
        checkpointer.save(step / 3, step)
    assert checkpointer.saved[-1] == str(link / "checkpoint-5")  # as given, not resolved
    assert _listing(real) == ["checkpoint-3", "checkpoint-4", "checkpoint-5", "keep.txt"]
    assert link.is_symlink() and _listing(tmp_path) == ["out", "volume"]
    assert read_checkpoint(checkpointer.saved[-1]).global_step == 5
    assert read_checkpoint(str(real / "checkpoint-5")).global_step == 5


def test_a_relative_output_dir_with_a_trailing_separator(lora, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checkpointer = lora.checkpointer("runs" + os.sep, save_total_limit=2)
    for step in range(1, 5):
        checkpointer.save(step / 3, step)
    assert _listing(tmp_path / "runs") == ["checkpoint-3", "checkpoint-4"]
    assert checkpointer.saved[-1] == os.path.join("runs" + os.sep, "checkpoint-4")
    assert os.path.isdir(checkpointer.saved[-1])


def test_a_missing_output_dir_is_created_with_its_parents(lora, tmp_path):
    checkpointer = lora.checkpointer(tmp_path / "a" / "b" / "out")
    path = checkpointer.save(1.0, 3)
    assert path == str(tmp_path / "a" / "b" / "out" / "checkpoint-3") and os.path.isdir(path)


#: Names beside which rotation runs; none of them is ``checkpoint-<digits>``.
DECOYS = (
    "checkpoint-",
    "checkpoint-best",
    "checkpoint-1.bak",
    "checkpoint-1 ",
    " checkpoint-1",
    "checkpoint- 1",
    "checkpoint--1",
    "checkpoint-+1",
    "checkpoint-1e3",
    "checkpoint-0x1",
    "checkpoint_1",
    "checkpoint1",
    "xcheckpoint-1",
    "Checkpoint-1",
    "checkpoint-1-1",
    "checkpoint-١",  # ARABIC-INDIC DIGIT ONE: a digit to ``\d`` and to ``int``
    "checkpoint-１",  # FULLWIDTH DIGIT ONE
    ".native-checkpoint-1.abcdefgh",
    ".native-replaced-checkpoint-1.abcdefgh",
    "runs",
)


def _rotation_layout(root):
    """Three real checkpoints under ``root``, decoys beside, below and above them."""
    root.mkdir(parents=True)
    for step in (1, 2, 3):
        (root / f"checkpoint-{step}").mkdir()
        (root / f"checkpoint-{step}" / "adapter_model.safetensors").write_text(str(step))
    kept = []
    for name in DECOYS:
        if os.path.exists(root / name):  # folded onto another name (case, trailing space)
            continue
        (root / name).mkdir()
        kept.append(root / name / "file")
    (root / "runs" / "checkpoint-1").mkdir()  # not directly inside
    kept.append(root / "runs" / "checkpoint-1" / "file")
    (root.parent / "checkpoint-1").mkdir()  # a sibling of the output directory
    kept.append(root.parent / "checkpoint-1" / "file")
    (root / "checkpoint-3" / "checkpoint-1").mkdir()  # inside the checkpoint that stays
    kept.append(root / "checkpoint-3" / "checkpoint-1" / "file")
    for path in kept:
        path.write_text("keep")
    (root / "checkpoint-9").write_text("a file with a checkpoint's name")
    kept.append(root / "checkpoint-9")
    return kept


@pytest.mark.requires_symlink
@pytest.mark.parametrize("limit", [1, 2])
@pytest.mark.parametrize("through_a_link", [False, True])
def test_rotation_deletes_numbered_checkpoints_directly_inside_only(
    tmp_path, limit, through_a_link
):
    from soup_cli.trainer.native.checkpoint import rotate_checkpoints

    root = tmp_path / "parent" / "out"
    kept = _rotation_layout(root)
    output_dir = root
    if through_a_link:
        output_dir = tmp_path / "link"
        output_dir.symlink_to(root, target_is_directory=True)
    before = set(os.listdir(root))

    deleted = rotate_checkpoints(str(output_dir), limit)
    gone = [f"checkpoint-{step}" for step in range(1, 4 - limit)]
    assert deleted == [os.path.join(str(output_dir), name) for name in gone]
    assert before - set(os.listdir(root)) == set(gone)
    for path in kept:
        assert path.read_text() in ("keep", "a file with a checkpoint's name"), path
    if limit == 2:
        assert (root / "checkpoint-2" / "adapter_model.safetensors").read_text() == "2"
    assert (root / "checkpoint-3" / "adapter_model.safetensors").read_text() == "3"
    # Run again: within the limit now, so nothing more goes.
    assert rotate_checkpoints(str(output_dir), limit) == []


@pytest.mark.requires_symlink
def test_rotation_follows_no_link_named_like_a_checkpoint(tmp_path):
    """Neither a link out of the output directory nor one to a checkpoint inside it."""
    from soup_cli.trainer.native.checkpoint import rotate_checkpoints

    out, outside = tmp_path / "out", tmp_path / "elsewhere" / "checkpoint-1"
    out.mkdir()
    outside.mkdir(parents=True)
    (outside / "precious").write_text("keep")
    for step in (5, 6, 7):
        (out / f"checkpoint-{step}").mkdir()
    (out / "checkpoint-1").symlink_to(outside, target_is_directory=True)
    (out / "checkpoint-2").symlink_to(out / "checkpoint-7", target_is_directory=True)
    (out / "checkpoint-3").symlink_to(tmp_path / "gone", target_is_directory=True)

    assert rotate_checkpoints(str(out), 1) == [
        str(out / "checkpoint-5"), str(out / "checkpoint-6"),
    ]
    assert (outside / "precious").read_text() == "keep"
    assert _listing(out) == ["checkpoint-1", "checkpoint-2", "checkpoint-3", "checkpoint-7"]
    assert all((out / f"checkpoint-{step}").is_symlink() for step in (1, 2, 3))
    assert (out / "checkpoint-7").is_dir() and not (out / "checkpoint-7").is_symlink()


@pytest.mark.skipif(sys.platform == "win32", reason="a file name cannot hold a newline")
def test_rotation_leaves_a_name_with_a_trailing_newline_alone(tmp_path):
    from soup_cli.trainer.native.checkpoint import rotate_checkpoints

    for step in (2, 3):
        (tmp_path / f"checkpoint-{step}").mkdir()
    odd = tmp_path / "checkpoint-1\n"
    odd.mkdir()
    (odd / "file").write_text("keep")
    deleted = rotate_checkpoints(str(tmp_path), 2)
    assert odd.is_dir() and (odd / "file").read_text() == "keep"
    assert deleted == []


@pytest.mark.parametrize("limit", [None, 0, -1, 3, 4, 100])
def test_rotation_within_the_limit_or_without_one_deletes_nothing(tmp_path, limit):
    from soup_cli.trainer.native.checkpoint import rotate_checkpoints

    for step in (1, 2, 3):
        (tmp_path / f"checkpoint-{step}").mkdir()
    assert rotate_checkpoints(str(tmp_path), limit) == []
    assert _listing(tmp_path) == ["checkpoint-1", "checkpoint-2", "checkpoint-3"]


def test_rotation_orders_by_number_not_by_text(tmp_path):
    """``checkpoint-10`` is newer than ``checkpoint-9``, though it sorts before it."""
    from soup_cli.trainer.native.checkpoint import rotate_checkpoints

    for name in ("checkpoint-9", "checkpoint-10", "checkpoint-100", "checkpoint-8"):
        (tmp_path / name).mkdir()
    assert rotate_checkpoints(str(tmp_path), 2) == [
        str(tmp_path / "checkpoint-8"), str(tmp_path / "checkpoint-9"),
    ]
    assert _listing(tmp_path) == ["checkpoint-10", "checkpoint-100"]


@pytest.mark.requires_symlink
def test_saving_over_a_link_leaves_what_it_pointed_at(lora, tmp_path):
    """``checkpoint-3`` is a link to a directory elsewhere: replaced, its target untouched."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    (elsewhere / "precious").write_text("keep")
    (out / "checkpoint-3").symlink_to(elsewhere, target_is_directory=True)

    path = lora.checkpointer(out).save(1.0, 3)
    assert not os.path.islink(path) and read_checkpoint(path).global_step == 3
    assert _listing(elsewhere) == ["precious"]
    assert (elsewhere / "precious").read_text() == "keep"


# --------------------------------------------------------------------------- chained resume


class _InterruptedError(Exception):
    """The process dying right after an update's ``after_step``."""


class _Interrupter:
    """Records every update the checkpointer is told about and kills the run after one."""

    def __init__(self, monkeypatch):
        from soup_cli.trainer.native.checkpoint import NativeCheckpointer

        self.stop_after: int | None = None
        self.records: list[Any] = []
        original = NativeCheckpointer.after_step
        interrupter = self

        def after_step(checkpointer, record):
            interrupter.records.append(record)
            original(checkpointer, record)
            if record.step == interrupter.stop_after:
                raise _InterruptedError(f"killed after update {record.step}")

        monkeypatch.setattr(NativeCheckpointer, "after_step", after_step)

    def leg(self, stop_after):
        self.stop_after, self.records = stop_after, []


def _latest(output_dir: str) -> str:
    """What ``--resume auto`` picks: the highest-numbered ``checkpoint-N``."""
    names = [name for name in os.listdir(output_dir) if name.startswith("checkpoint-")]
    return os.path.join(output_dir, max(names, key=lambda name: int(name.split("-")[-1])))


@pytest.mark.parametrize(
    ("strategy", "save_steps", "stops", "resumed_from", "left"),
    [
        ("steps", 1, (2, 5), (2, 5), (7, 8, 9)),  # mid-epoch, mid-epoch
        ("steps", 1, (3, 6), (3, 6), (7, 8, 9)),  # epoch boundary twice
        ("steps", 1, (1, 2), (1, 2), (7, 8, 9)),  # stopped again after a single update
        ("steps", 1, (4, 8), (4, 8), (7, 8, 9)),  # after a short window; one from the end
        ("steps", 3, (5, 7), (3, 6), (3, 6, 9)),  # killed between checkpoints: updates redone
        ("epoch", None, (5, 8), (3, 6), (3, 6, 9)),
        ("steps", 2, (3, 3), (2, 2), (6, 8, 9)),  # killed twice at the same update
    ],
)
def test_interrupted_and_resumed_twice_equals_uninterrupted(
    base_dir, reference, tmp_path, monkeypatch, strategy, save_steps, stops, resumed_from, left
):
    """Train, die, resume, die, resume: exact equality with the run that never stopped."""
    interrupter = _Interrupter(monkeypatch)
    out = str(tmp_path / "out")
    arguments = {"strategy": strategy, "save_steps": save_steps, "save_total_limit": 3}

    interrupter.leg(stops[0])
    with pytest.raises(_InterruptedError):
        _train(base_dir, out, **arguments)
    assert interrupter.records == reference.records[: stops[0]]

    first = _latest(out)
    assert first == os.path.join(out, f"checkpoint-{resumed_from[0]}")
    interrupter.leg(stops[1])
    with pytest.raises(_InterruptedError):
        _train(base_dir, out, resume=first, **arguments)
    assert interrupter.records == reference.records[resumed_from[0] : stops[1]]

    second = _latest(out)
    assert second == os.path.join(out, f"checkpoint-{resumed_from[1]}")
    interrupter.leg(None)
    last = _train(base_dir, out, resume=second, **arguments)
    assert last.point.step == resumed_from[1]
    assert last.records == interrupter.records == reference.records[resumed_from[1] :]
    assert last.epoch_ends == [end for end in reference.epoch_ends if end[1] > resumed_from[1]]
    assert (last.result.steps, last.result.epoch) == (9, reference.result.epoch)
    assert last.result.final_loss == reference.result.final_loss
    assert last.final.keys() == reference.final.keys()
    for name, tensor in reference.final.items():
        assert torch.equal(last.final[name], tensor), name

    expected = _trainer_state(reference.checkpointer.saved[-1])
    final = _trainer_state(os.path.join(out, "checkpoint-9"))
    assert final["log_history"] == expected["log_history"]
    if (strategy, save_steps) == ("steps", 1):  # the reference's own settings
        assert final == expected
    assert _listing(out) == [f"checkpoint-{step}" for step in left]


def test_the_final_checkpoint_of_a_chained_run_holds_the_uninterrupted_state(
    base_dir, reference, tmp_path, monkeypatch
):
    """Optimizer, scheduler and RNG files after two resumes, against the straight run's."""
    from soup_cli.trainer.native.checkpoint import read_checkpoint

    interrupter = _Interrupter(monkeypatch)
    out = str(tmp_path / "out")
    interrupter.leg(2)
    with pytest.raises(_InterruptedError):
        _train(base_dir, out)
    interrupter.leg(7)
    with pytest.raises(_InterruptedError):
        _train(base_dir, out, resume=_latest(out))
    interrupter.leg(None)
    _train(base_dir, out, resume=_latest(out))

    for step in (7, 8, 9):
        mine = read_checkpoint(os.path.join(out, f"checkpoint-{step}"))
        theirs = read_checkpoint(reference.checkpointer.saved[step - 1])
        assert mine.trainer_state == theirs.trainer_state
        assert mine.native_state == theirs.native_state
        assert mine.scheduler_state == theirs.scheduler_state
        assert mine.optimizer_state["param_groups"] == theirs.optimizer_state["param_groups"]
        assert mine.optimizer_state["state"].keys() == theirs.optimizer_state["state"].keys()
        for index, values in theirs.optimizer_state["state"].items():
            for key, value in values.items():
                assert torch.equal(mine.optimizer_state["state"][index][key], value), (index, key)
        assert torch.equal(mine.rng_state["cpu"], theirs.rng_state["cpu"])
        assert mine.rng_state["python"] == theirs.rng_state["python"]
        assert mine.rng_state["numpy"][0] == theirs.rng_state["numpy"][0]
        assert (mine.rng_state["numpy"][1] == theirs.rng_state["numpy"][1]).all()
        assert mine.rng_state["numpy"][2:] == theirs.rng_state["numpy"][2:]
