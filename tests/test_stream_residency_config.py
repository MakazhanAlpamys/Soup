"""Opt-in residency must validate early and reach the real streaming setup."""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from soup_cli.config.schema import SoupConfig


def _payload(mode=0):
    return {
        "base": "local-model",
        "task": "sft",
        "data": {"train": "train.jsonl", "format": "alpaca"},
        "training": {
            "batch_size": 1,
            "quantization": "none",
            "stream_layers": True,
            "stream_resident_layers": mode,
        },
    }


@pytest.mark.parametrize("mode", [0, 1, 4, "auto"])
def test_residency_mode_round_trips(mode):
    config = SoupConfig.model_validate(_payload(mode))
    assert config.training.stream_resident_layers == mode
    restored = SoupConfig.model_validate_json(config.model_dump_json())
    assert restored.training.stream_resident_layers == mode


@pytest.mark.parametrize("mode", [True, False, -1, 1.0, "4", "AUTO", None, []])
def test_residency_mode_is_strict(mode):
    with pytest.raises(ValidationError, match="stream_resident_layers"):
        SoupConfig.model_validate(_payload(mode))


@pytest.mark.parametrize("mode", [1, "auto"])
def test_residency_without_streaming_refuses(mode):
    payload = _payload(mode)
    payload["training"]["stream_layers"] = False
    with pytest.raises(ValidationError, match="stream_resident_layers"):
        SoupConfig.model_validate(payload)


@pytest.mark.parametrize("task", ["dpo", "orpo", "simpo", "kto"])
def test_residency_refuses_unmeasured_tasks(task):
    payload = _payload("auto")
    payload["task"] = task
    payload["training"]["batch_size"] = 2
    with pytest.raises(ValidationError, match="stream_resident_layers"):
        SoupConfig.model_validate(payload)


@pytest.mark.parametrize("mode", [2, "auto"])
def test_disk_accepts_residency_with_or_without_ram_hotset(mode):
    payload = _payload(mode)
    payload["training"]["stream_source"] = "disk"
    assert SoupConfig.model_validate(payload).training.stream_source == "disk"
    payload["training"]["stream_ram_cache_mb"] = 4096
    config = SoupConfig.model_validate(payload)
    assert config.training.stream_resident_layers == mode
    assert config.training.stream_ram_cache_mb == 4096


@pytest.mark.parametrize("mode", [2, "auto"])
def test_residency_refuses_unbudgeted_optimizer(mode):
    payload = _payload(mode)
    payload["training"]["optimizer"] = "sgd"
    with pytest.raises(ValidationError, match="requires an AdamW optimizer"):
        SoupConfig.model_validate(payload)


def _text(excinfo):
    return " ".join(str(excinfo.value).split())


@pytest.mark.parametrize("mode", [True, False, -1, 1.0, "4", "AUTO", None, []])
def test_residency_mode_error_names_the_accepted_values(mode):
    with pytest.raises(ValidationError) as excinfo:
        SoupConfig.model_validate(_payload(mode))
    if isinstance(mode, bool):
        expected = "stream_resident_layers must be an int, not a bool"
    else:
        expected = (
            "training.stream_resident_layers must be 0, a positive int or 'auto'; "
            f"got {type(mode).__name__} {mode!r}"
        )
    assert [(error["loc"], error["msg"]) for error in excinfo.value.errors()] == [
        (("training", "stream_resident_layers"), f"Value error, {expected}")
    ]


@pytest.mark.parametrize("mode", [1, "auto"])
def test_residency_without_streaming_names_the_gate(mode):
    payload = _payload(mode)
    payload["training"]["stream_layers"] = False
    with pytest.raises(ValidationError) as excinfo:
        SoupConfig.model_validate(payload)
    assert "training.stream_resident_layers set but stream_layers is false" in _text(excinfo)


@pytest.mark.parametrize("recompute", ["off", "auto"])
def test_residency_refuses_a_non_default_recompute(recompute):
    payload = _payload("auto")
    payload["training"]["stream_recompute"] = recompute
    with pytest.raises(ValidationError) as excinfo:
        SoupConfig.model_validate(payload)
    assert (
        "training.stream_resident_layers cannot be combined with "
        f"training.stream_recompute='{recompute}'"
    ) in _text(excinfo)


def test_residency_refuses_activation_offloading():
    payload = _payload(2)
    payload["training"]["activation_offloading"] = "cpu"
    with pytest.raises(ValidationError) as excinfo:
        SoupConfig.model_validate(payload)
    assert (
        "training.stream_resident_layers cannot be combined with "
        "training.activation_offloading='cpu'"
    ) in _text(excinfo)


@pytest.mark.parametrize("task", ["dpo", "orpo"])
def test_residency_task_refusal_names_the_task(task):
    payload = _payload("auto")
    payload["task"] = task
    payload["training"]["batch_size"] = 2
    with pytest.raises(ValidationError) as excinfo:
        SoupConfig.model_validate(payload)
    assert (
        f"training.stream_resident_layers supports task='sft' only; got task='{task}'"
        in _text(excinfo)
    )


@pytest.mark.parametrize("backend", ["unsloth", "mlx"])
def test_residency_is_refused_where_streaming_is(backend):
    payload = _payload("auto")
    payload["backend"] = backend
    with pytest.raises(ValidationError) as excinfo:
        SoupConfig.model_validate(payload)
    assert "training.stream_layers requires backend='transformers'" in _text(excinfo)


def test_non_streamed_default_is_unchanged():
    payload = _payload()
    payload["training"].pop("stream_resident_layers")
    payload["training"]["stream_layers"] = False
    assert SoupConfig.model_validate(payload).training.stream_resident_layers == 0


@pytest.mark.parametrize("mode", [2, "auto"])
def test_real_setup_passes_configured_worst_shape(tmp_path, monkeypatch, mode):
    import soup_cli.utils.stream_residency as residency
    from tests.test_issue623_stream_pin_allocation import _drive_wiring

    calls = []

    def configure(model, runtime, selection, **kwargs):
        calls.append((model, runtime, selection, kwargs))
        return SimpleNamespace(indices=())

    monkeypatch.setattr(residency, "configure_stream_residency", configure)
    spelling = "auto" if mode == "auto" else str(mode)
    _drive_wiring(
        tmp_path,
        monkeypatch,
        stream_pin_yaml="",
        extra_training_yaml=f"  stream_resident_layers: {spelling}\n",
    )
    assert len(calls) == 1
    _model, _runtime, selection, kwargs = calls[0]
    assert selection == mode
    assert kwargs["rows"] == 1
    assert kwargs["seq_len"] == SoupConfig.model_validate(_payload()).data.max_length
    assert kwargs["vocab_size"] == 64
    assert callable(kwargs["notify"])


def test_disabled_setup_does_not_probe(tmp_path, monkeypatch):
    import soup_cli.utils.stream_residency as residency
    from tests.test_issue623_stream_pin_allocation import _drive_wiring

    def fail(*_args, **_kwargs):
        pytest.fail("default residency must not measure or allocate")

    monkeypatch.setattr(residency, "configure_stream_residency", fail)
    _drive_wiring(tmp_path, monkeypatch, stream_pin_yaml="")


def test_residency_failure_closes_created_runtime(tmp_path, monkeypatch):
    import soup_cli.utils.stream_residency as residency
    from tests.test_issue623_stream_pin_allocation import _drive_wiring

    seen = []

    def fail(_model, runtime, *_args, **_kwargs):
        seen.append(runtime)
        raise RuntimeError("ownership failure")

    monkeypatch.setattr(residency, "configure_stream_residency", fail)
    with pytest.raises(RuntimeError, match="ownership failure"):
        _drive_wiring(
            tmp_path,
            monkeypatch,
            stream_pin_yaml="",
            extra_training_yaml="  stream_resident_layers: auto\n",
        )
    assert len(seen) == 1
    seen[0].close.assert_called_once()


PLACEMENTS = {
    "stream_resident_layers": 2,
    "stream_ram_cache_mb": 64,
    "stream_partial_ram": {"limit_bytes": 100000, "reserved_bytes": 100, "cache_bytes": 1000},
}


@pytest.mark.parametrize("placement", PLACEMENTS)
@pytest.mark.parametrize(
    ("other", "settings"),
    [
        ("training.l2l: the placement", {"l2l": True}),
        (
            "training.l2l: the placement",
            {"l2l": True, "stream_expert_layout": "per_expert", "stream_experts": {}},
        ),
        (
            "training.stream_expert_layout='per_expert': the placement",
            {"stream_expert_layout": "per_expert"},
        ),
    ],
)
def test_a_placement_is_refused_beside_the_layer_major_step_and_expert_reads(
    placement, other, settings
):
    payload = _payload()
    del payload["training"]["stream_resident_layers"]
    payload["training"].update(
        {placement: PLACEMENTS[placement], "stream_source": "disk", **settings}
    )
    if placement == "stream_partial_ram" and "l2l" in settings:
        # One host envelope serves both, so only the separate expert reads are refused.
        other = "training.stream_expert_layout='per_expert': the placement"
        if "stream_expert_layout" not in settings:
            assert SoupConfig.model_validate(payload)
            return
    with pytest.raises(ValidationError) as caught:
        SoupConfig.model_validate(payload)
    text = " ".join(str(caught.value).split())
    assert f"training.{placement} cannot be combined with {other}" in text
    for key in settings:
        del payload["training"][key]
    assert SoupConfig.model_validate(payload)


@pytest.mark.parametrize("settings", [{"l2l": True}, {"stream_expert_layout": "per_expert"}])
def test_l2l_and_expert_reads_without_a_placement_load_as_before(settings):
    payload = _payload()
    payload["training"].update(settings)
    assert SoupConfig.model_validate(payload)


@pytest.mark.parametrize(
    "settings",
    [
        {"optimizer": "adafactor"},
        {"stream_recompute": "auto"},
        {"activation_offloading": "cpu"},
    ],
)
def test_the_residency_gates_do_not_touch_a_run_without_resident_layers(settings):
    payload = _payload(0)
    payload["training"].update(settings)
    config = SoupConfig.model_validate(payload)
    assert config.training.stream_resident_layers == 0
    payload["training"]["stream_resident_layers"] = 1
    with pytest.raises(ValidationError, match="training.stream_resident_layers"):
        SoupConfig.model_validate(payload)


@pytest.mark.parametrize("resident", [False, True])
def test_the_ready_line_names_persistent_layers_only_when_there_are_any(
    tmp_path, monkeypatch, resident
):
    import io

    from rich.console import Console

    from soup_cli.trainer import stream_setup
    from soup_cli.utils.layer_stream_runtime import StreamRuntime
    from tests.test_v07200 import TestStreamingEndToEndSetup

    wrapper, dataset = TestStreamingEndToEndSetup()._wrapper(tmp_path, monkeypatch)
    real = StreamRuntime.stats

    def stats(self):
        found = real(self)
        if resident:
            found.update(resident_layer_bytes=2_000_000, resident_layer_indices=(0, 1))
        return found

    out = io.StringIO()
    monkeypatch.setattr(StreamRuntime, "stats", stats)
    monkeypatch.setattr(stream_setup, "console", Console(file=out, width=400))
    wrapper.setup(dataset)
    text = " ".join(out.getvalue().split())
    assert "Layer streaming ready:" in text
    assert ("2 persistent decoder layers (2 MB)" in text) is resident
    assert ("persistent decoder layers" in text) is resident


@pytest.mark.parametrize("experts", [0, 1, 2])
def test_resident_layers_are_refused_on_a_routed_base(monkeypatch, experts):
    from types import SimpleNamespace

    from soup_cli.trainer.stream_setup import StreamingSetupMixin
    from soup_cli.utils import stream_residency

    planned = []
    wrapper = StreamingSetupMixin()
    monkeypatch.setattr(
        stream_residency, "configure_stream_residency",
        lambda *_args, **_kwargs: planned.append(1),
    )
    monkeypatch.setattr(wrapper, "_stream_total_experts", lambda _config: experts, raising=False)
    monkeypatch.setattr(wrapper, "_stream_step_shape", lambda *_args: (1, 2, 3), raising=False)

    def run():
        wrapper._configure_stream_residency(
            None, None, None, SimpleNamespace(stream_resident_layers=1), model_config=None
        )

    if experts > 1:
        with pytest.raises(
            ValueError, match="training.stream_resident_layers supports dense decoders only"
        ):
            run()
        assert planned == []
    else:
        run()
        assert planned == [1]
