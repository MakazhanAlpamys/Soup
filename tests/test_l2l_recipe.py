"""The L2L run recipe: the closed codec gate, the effective k and the resume check.

Seam: ``soup_cli.utils.l2l_recipe`` (pure logic and one JSON file in the output directory).
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from soup_cli.utils import l2l_recipe
from soup_cli.utils.l2l_recipe import (
    AVAILABLE_CODECS,
    RECIPE_NAME,
    load_recipe,
    refuse_distributed_l2l,
    resolve_l2l_recipe,
    validate_l2l_options,
    validate_resume,
    write_recipe,
)


def _tcfg(**overrides):
    values = dict(
        l2l=True,
        l2l_activation_codec="none",
        l2l_auto_k=False,
        l2l_spill_dir=None,
        gradient_accumulation_steps=8,
        batch_size=1,
        stream_expert_layout="fused",
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_the_launch_accepts_the_none_codec_only():
    assert AVAILABLE_CODECS == ("none",)


def test_fp8_is_refused_with_the_exact_message():
    with pytest.raises(ValueError) as caught:
        validate_l2l_options(_tcfg(l2l_activation_codec="fp8_e4m3"))
    assert str(caught.value) == (
        "training.l2l_activation_codec='fp8_e4m3' is not available yet: the launch "
        "supports 'none'. Set it to 'none'."
    )


def test_resolving_a_recipe_refuses_fp8_too():
    with pytest.raises(ValueError, match="is not available yet"):
        resolve_l2l_recipe(_tcfg(l2l_activation_codec="fp8_e4m3"))


def test_block64_launch_gate_refuses_routing_replay_too():
    with pytest.raises(ValueError) as caught:
        resolve_l2l_recipe(_tcfg(
            l2l_activation_codec="fp8_e4m3_block64", l2l_route_preserving_mbr=True,
            l2l_routing_oracle=True,
        ))
    assert str(caught.value) == (
        "training.l2l_activation_codec='fp8_e4m3_block64' is not available yet: the launch "
        "supports 'none'. Set it to 'none'."
    )


def test_the_gate_opens_only_through_available_codecs(monkeypatch):
    monkeypatch.setattr(l2l_recipe, "AVAILABLE_CODECS", ("none", "fp8_e4m3"))
    validate_l2l_options(_tcfg(l2l_activation_codec="fp8_e4m3"))


def test_the_effective_k_is_the_configured_accumulation():
    recipe = resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=16))
    assert (recipe.requested_k, recipe.effective_k, recipe.auto_k) == (16, 16, False)
    assert recipe.activation_codec == "none"


_AUTO_K = (
    "training.l2l_auto_k requires DeepSeek-V3 per_expert streaming and a fixed batch_size"
)


@pytest.mark.parametrize("layout,batch_size", [("fused", 1), ("per_expert", "auto")])
def test_auto_k_requires_per_expert_streaming_and_a_fixed_batch(layout, batch_size):
    tcfg = _tcfg(l2l_auto_k=True, stream_expert_layout=layout, batch_size=batch_size)
    with pytest.raises(ValueError) as caught:
        validate_l2l_options(tcfg)
    assert str(caught.value) == _AUTO_K
    with pytest.raises(ValueError) as caught:
        resolve_l2l_recipe(tcfg, effective_k=2)
    assert str(caught.value) == _AUTO_K


@pytest.mark.parametrize("effective_k", [None, 0, 9, True])
def test_auto_k_requires_a_resolved_window_within_the_requested_limit(effective_k):
    with pytest.raises(ValueError) as caught:
        resolve_l2l_recipe(
            _tcfg(l2l_auto_k=True, stream_expert_layout="per_expert"), effective_k=effective_k
        )
    assert str(caught.value) == (
        "training.l2l_auto_k requires a resolved, RAM-fitting effective k"
    )


def test_auto_k_refuses_an_explicit_spill_directory():
    with pytest.raises(ValueError) as caught:
        validate_l2l_options(
            _tcfg(l2l_auto_k=True, stream_expert_layout="per_expert", l2l_spill_dir="spill")
        )
    assert str(caught.value) == "training.l2l_auto_k uses RAM only; unset training.l2l_spill_dir"


def test_auto_k_refuses_an_mbr_group_that_exceeds_the_resolved_window():
    with pytest.raises(ValueError) as caught:
        resolve_l2l_recipe(
            _tcfg(l2l_auto_k=True, stream_expert_layout="per_expert", l2l_mbr_group_size=4),
            effective_k=2,
        )
    assert str(caught.value) == (
        "training.l2l_mbr_group_size=4 exceeds the effective L2L window of 2 micro-batches"
    )


def test_a_spill_dir_outside_the_allowed_roots_is_refused(tmp_path, monkeypatch):
    from soup_cli.utils import l2l_spill
    from soup_cli.utils.terminal import for_terminal

    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = str(tmp_path / "outside")
    monkeypatch.setattr(l2l_spill, "_allowed_roots", lambda: (str(allowed),))
    with pytest.raises(ValueError) as caught:
        validate_l2l_options(_tcfg(l2l_spill_dir=outside))
    reason = (
        f"{for_terminal(outside)} resolves to {for_terminal(os.path.realpath(outside))}, "
        "which is outside $HOME, $CWD and $TMPDIR, the only places the spill may be written"
    )
    assert str(caught.value) == (
        f"training.l2l_spill_dir is refused: {reason}. Set it to a directory under "
        "$HOME, the working directory or the temp directory."
    )
    assert not os.path.exists(outside)
    validate_l2l_options(_tcfg(l2l_spill_dir=str(allowed / "spill")))


def test_the_distributed_refusal_names_l2l_and_the_distributed_stream():
    refuse_distributed_l2l(False)
    with pytest.raises(ValueError) as caught:
        refuse_distributed_l2l(True)
    assert str(caught.value) == (
        "training.l2l cannot run on a distributed layer stream: the L2L step runs its "
        "own backward, so the adapter-gradient average between ranks would be skipped. "
        "Run one process, or set training.l2l to false."
    )


def test_the_recipe_round_trips_through_the_output_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    recipe = resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=8))
    path = write_recipe(out, recipe)
    assert path.endswith(RECIPE_NAME)
    assert load_recipe(out) == recipe


def test_a_missing_recipe_loads_as_none(tmp_path):
    assert load_recipe(tmp_path) is None


def test_a_malformed_recipe_is_refused_with_its_path(tmp_path):
    (tmp_path / RECIPE_NAME).write_text(json.dumps({"effective_k": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"is not a valid L2L recipe: recipe is missing"):
        load_recipe(tmp_path)


def test_resume_accepts_a_directory_without_a_recipe(tmp_path):
    validate_resume(tmp_path, resolve_l2l_recipe(_tcfg()))


def test_resume_refuses_another_k(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write_recipe(tmp_path, resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=4)))
    with pytest.raises(ValueError, match=r"cannot resume: .*effective_k=4.*effective_k=8"):
        validate_resume(tmp_path, resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=8)))


def test_resume_refuses_another_codec(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with monkeypatch.context() as opened:
        opened.setattr(l2l_recipe, "AVAILABLE_CODECS", ("none", "fp8_e4m3"))
        write_recipe(tmp_path, resolve_l2l_recipe(_tcfg(l2l_activation_codec="fp8_e4m3")))
    with pytest.raises(ValueError, match=r"cannot resume: .*activation_codec='fp8_e4m3'.*'none'"):
        validate_resume(tmp_path, resolve_l2l_recipe(_tcfg()))


def test_resume_accepts_the_same_recipe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    recipe = resolve_l2l_recipe(_tcfg())
    write_recipe(tmp_path, recipe)
    validate_resume(tmp_path, recipe)


def test_resume_source_reads_the_recipe_of_the_checkpoint_run_not_the_output(
    tmp_path, monkeypatch
):
    from soup_cli.utils.l2l_recipe import validate_resume_source

    monkeypatch.chdir(tmp_path)
    run = tmp_path / "runA"
    (run / "checkpoint-3").mkdir(parents=True)
    write_recipe(run, resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=4)))
    with pytest.raises(ValueError, match=r"cannot resume: .*effective_k=4.*effective_k=8"):
        validate_resume_source(run / "checkpoint-3", resolve_l2l_recipe(_tcfg()))
    validate_resume_source(
        run / "checkpoint-3", resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=4))
    )


def test_resume_source_prefers_a_recipe_inside_the_checkpoint(tmp_path, monkeypatch):
    from soup_cli.utils.l2l_recipe import validate_resume_source

    monkeypatch.chdir(tmp_path)
    (tmp_path / "run" / "checkpoint-1").mkdir(parents=True)
    write_recipe(tmp_path / "run", resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=4)))
    write_recipe(
        tmp_path / "run" / "checkpoint-1",
        resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=8)),
    )
    validate_resume_source(tmp_path / "run" / "checkpoint-1", resolve_l2l_recipe(_tcfg()))


def test_resume_source_refuses_an_l2l_checkpoint_when_l2l_is_off(tmp_path, monkeypatch):
    from soup_cli.utils.l2l_recipe import validate_resume_source

    monkeypatch.chdir(tmp_path)
    (tmp_path / "run" / "checkpoint-1").mkdir(parents=True)
    write_recipe(tmp_path / "run", resolve_l2l_recipe(_tcfg()))
    with pytest.raises(ValueError, match=r"cannot resume: .*training\.l2l off"):
        validate_resume_source(tmp_path / "run" / "checkpoint-1", None)


def test_resume_source_accepts_a_checkpoint_without_a_recipe(tmp_path):
    from soup_cli.utils.l2l_recipe import validate_resume_source

    (tmp_path / "run" / "checkpoint-1").mkdir(parents=True)
    validate_resume_source(tmp_path / "run" / "checkpoint-1", None)
    validate_resume_source(tmp_path / "run" / "checkpoint-1", resolve_l2l_recipe(_tcfg()))


def test_resume_source_scopes_a_parent_recipe_by_start_step(tmp_path, monkeypatch):
    import dataclasses

    from soup_cli.utils.l2l_recipe import load_recipe, validate_resume_source

    monkeypatch.chdir(tmp_path)
    run = tmp_path / "run"
    for step in (2, 4, 6):
        (run / f"checkpoint-{step}").mkdir(parents=True)
    recipe = resolve_l2l_recipe(_tcfg())
    # a recipe written when checkpoint-4 was resumed: 2 and 4 predate it, 6 follows it
    write_recipe(run, dataclasses.replace(recipe, start_step=4))
    assert validate_resume_source(run / "checkpoint-2", None) is None
    assert validate_resume_source(run / "checkpoint-4", None) is None
    with pytest.raises(ValueError, match=r"training\.l2l off"):
        validate_resume_source(run / "checkpoint-6", None)
    # resuming 6 with l2l on carries the run's start; resuming 2 starts a new one at 2
    assert validate_resume_source(run / "checkpoint-6", recipe).start_step == 4
    assert validate_resume_source(run / "checkpoint-2", recipe).start_step == 2
    # a recipe without the field counts as start_step 0
    (run / "l2l_recipe.json").write_text(
        '{"activation_codec": "none", "auto_k": false, "effective_k": 8, "requested_k": 8}',
        encoding="utf-8",
    )
    assert load_recipe(run).start_step == 0
    with pytest.raises(ValueError, match=r"training\.l2l off"):
        validate_resume_source(run / "checkpoint-2", None)


def test_resume_source_reads_the_step_from_trainer_state(tmp_path, monkeypatch):
    import dataclasses

    from soup_cli.utils.l2l_recipe import checkpoint_step, validate_resume_source

    monkeypatch.chdir(tmp_path)
    run = tmp_path / "run"
    (run / "last").mkdir(parents=True)
    (run / "last" / "trainer_state.json").write_text('{"global_step": 4}', encoding="utf-8")
    assert checkpoint_step(run / "last") == 4
    write_recipe(run, dataclasses.replace(resolve_l2l_recipe(_tcfg()), start_step=4))
    assert validate_resume_source(run / "last", None) is None


@pytest.mark.requires_symlink
def test_publishing_a_recipe_does_not_write_through_a_checkpoint_link(tmp_path, monkeypatch):
    from soup_cli.utils.l2l_recipe import write_run_recipe

    monkeypatch.chdir(tmp_path)
    run, other = tmp_path / "run", tmp_path / "other" / "checkpoint-3"
    (run / "checkpoint-4").mkdir(parents=True)
    other.mkdir(parents=True)
    (run / "checkpoint-3").symlink_to(other, target_is_directory=True)
    write_recipe(run, resolve_l2l_recipe(_tcfg(gradient_accumulation_steps=4)))

    write_run_recipe(run, resolve_l2l_recipe(_tcfg()))

    assert load_recipe(run / "checkpoint-4").effective_k == 4
    assert list(other.iterdir()) == []
    assert load_recipe(run).effective_k == 8


@pytest.mark.parametrize("should_save", [True, False])
def test_only_the_saving_process_records_a_checkpoint(tmp_path, monkeypatch, should_save):
    pytest.importorskip("transformers")
    from soup_cli.utils.l2l_recipe import checkpoint_recipe_context

    monkeypatch.chdir(tmp_path)
    (tmp_path / "run" / "checkpoint-2").mkdir(parents=True)
    callbacks = []
    trainer = SimpleNamespace(
        add_callback=callbacks.append, remove_callback=callbacks.remove
    )
    recipe = resolve_l2l_recipe(_tcfg())
    with checkpoint_recipe_context(trainer, str(tmp_path / "run"), recipe):
        callbacks[0].on_save(
            SimpleNamespace(should_save=should_save, output_dir=str(tmp_path / "run")),
            SimpleNamespace(global_step=2),
            None,
        )
    assert callbacks == []
    assert (tmp_path / "run" / "checkpoint-2" / RECIPE_NAME).is_file() is should_save
