"""Partial RAM source: real CPU tensors/files, bounded residency, identical backward order."""

import pytest

from soup_cli.utils.partial_ram_source import PartialRamBudget, PartialRamSource


def shards(tmp_path, count=5):
    import torch
    from safetensors.torch import save_file

    paths = []
    for idx in range(count):
        path = tmp_path / f"layer{idx}.safetensors"
        save_file(
            {
                "weight": torch.arange(16, dtype=torch.float32).reshape(4, 4) + idx,
                "offset": torch.tensor(float(idx)),
            },
            str(path),
        )
        paths.append(str(path))
    return paths, [{"weight": ((4, 4), "float32"), "offset": ((), "float32")}] * count


@pytest.mark.parametrize("bad", [True, -1, 1.5, float("inf")])
def test_budget_rejects_invalid_bytes(bad):
    with pytest.raises(ValueError):
        PartialRamBudget(limit_bytes=bad, reserved_bytes=0, cache_bytes=64)


def test_reservations_cannot_exceed_total():
    with pytest.raises(ValueError):
        PartialRamBudget(limit_bytes=100, reserved_bytes=101, cache_bytes=64)


@pytest.mark.parametrize("cached", [0, 1, 3, 5])
def test_exact_values_both_directions_and_cleanup(tmp_path, cached):
    import torch
    from safetensors.torch import load_file

    paths, specs = shards(tmp_path)
    source = PartialRamSource(
        str(tmp_path),
        5,
        specs,
        pin=False,
        shard_paths=paths,
        budget=PartialRamBudget(1_000_000, 1000, cached * 68),
    )
    try:
        assert source.resident_indices == tuple(range(cached))
        assert source.accounted_peak_bytes <= 1_000_000
        for idx in list(range(5)) + list(reversed(range(5))) + [0, 4, 0, 4]:
            reference = load_file(paths[idx])
            for key in reference:
                assert torch.equal(source.get(idx, key), reference[key])
            source.release(idx)
        assert source.resident_bytes == cached * 68
        if cached:
            assert source.resident_tensor_bytes_served > 0
    finally:
        source.close()
    assert source.nbytes == 0
    assert source.host_allocated_bytes == 0
    source.close()
    with pytest.raises(RuntimeError, match="closed"):
        source.get(0, "weight")


def test_cached_layers_are_never_opened_by_async_reader(tmp_path, monkeypatch):
    from soup_cli.utils.async_disk_source import AsyncDiskSource

    paths, specs = shards(tmp_path)
    opened = []
    original = AsyncDiskSource._read_layer

    def observe(self, idx, region):
        opened.append(self._paths[idx])
        return original(self, idx, region)

    monkeypatch.setattr(AsyncDiskSource, "_read_layer", observe)
    source = PartialRamSource(
        str(tmp_path),
        5,
        specs,
        pin=False,
        shard_paths=paths,
        budget=PartialRamBudget(1_000_000, 0, 136),
        read_ahead=1,
    )
    try:
        for idx in list(range(5)) + list(reversed(range(5))):
            source.get(idx, "weight")
            source.release(idx)
    finally:
        source.close()
    assert opened
    assert set(opened).issubset(set(paths[2:]))
    assert not set(opened).intersection(paths[:2])


def test_partial_ram_refuses_disk_staging_over_budget_before_allocation(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from soup_cli.utils.async_disk_source import AsyncDiskSource

    paths, specs = shards(tmp_path, count=1)
    allocate = Mock(side_effect=AssertionError("disk staging allocated over budget"))
    monkeypatch.setattr(AsyncDiskSource, "_allocate_staging", allocate)
    # No cached layer means no loading transient. The singleton needs one
    # 4096-byte staging region plus 4096 bytes of pageable alignment slack.
    with pytest.raises(ValueError) as excinfo:
        PartialRamSource(
            str(tmp_path),
            1,
            specs,
            pin=False,
            shard_paths=paths,
            budget=PartialRamBudget(limit_bytes=9191, reserved_bytes=1000, cache_bytes=0),
        )
    assert str(excinfo.value) == (
        "disk staging needs 8192 bytes, exceeding remaining host RAM budget 8191"
    )
    allocate.assert_not_called()


def test_memory_reserves_load_transient_even_all_cached(tmp_path):
    paths, specs = shards(tmp_path)
    with pytest.raises(ValueError, match="budget"):
        PartialRamSource(
            str(tmp_path),
            5,
            specs,
            pin=False,
            shard_paths=paths,
            budget=PartialRamBudget(340, 0, 340),
        )


def test_large_weights_not_selected_as_decoder_cache(tmp_path):
    paths, specs = shards(tmp_path)
    source = PartialRamSource(
        str(tmp_path),
        5,
        specs,
        pin=False,
        shard_paths=paths,
        cacheable_layers=3,
        budget=PartialRamBudget(1_000_000, 0, 10000),
    )
    try:
        assert source.resident_indices == (0, 1, 2)
        assert source.disk_indices == (3, 4)
    finally:
        source.close()


def test_bad_index_cannot_alias_last_layer(tmp_path):
    paths, specs = shards(tmp_path)
    source = PartialRamSource(
        str(tmp_path),
        5,
        specs,
        pin=False,
        shard_paths=paths,
        budget=PartialRamBudget(1_000_000, 0, 68),
    )
    try:
        for idx in (-1, 5, True):
            with pytest.raises((IndexError, TypeError)):
                source.get(idx, "weight")
    finally:
        source.close()


def test_runtime_factory_routes_explicit_budget(tmp_path):
    from soup_cli.utils.layer_stream_runtime import _build_source

    paths, specs = shards(tmp_path)
    source, pinned = _build_source(
        str(tmp_path),
        5,
        specs,
        False,
        None,
        "disk",
        shard_paths=paths,
        partial_ram_budget=PartialRamBudget(1_000_000, 0, 68),
        cacheable_layers=5,
    )
    try:
        assert isinstance(source, PartialRamSource)
        assert source.resident_indices == (0,)
        assert not pinned
    finally:
        source.close()


def test_runtime_refuses_nf4_with_partial_ram(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from soup_cli.utils import layer_stream_runtime
    from soup_cli.utils.layer_shard import QUANT_NF4, NF4WeightSpec

    model = SimpleNamespace(config=SimpleNamespace(model_type="llama"))
    index = SimpleNamespace(
        quant=QUANT_NF4,
        quant_specs={
            "mlp.down_proj.weight": NF4WeightSpec((8, 8), "float32", 64, "nf4", False, 0),
        },
    )
    decoder_owner = Mock(side_effect=AssertionError("decoder lookup preceded NF4 refusal"))
    monkeypatch.setattr(layer_stream_runtime, "decoder_owner", decoder_owner)

    with pytest.raises(ValueError) as excinfo:
        layer_stream_runtime.install_streaming(
            model,
            shard_dir=str(tmp_path),
            index=index,
            device="cpu",
            pin=False,
            tier="disk",
            partial_ram_budget=PartialRamBudget(1_000_000, 0, 68),
        )
    assert str(excinfo.value) == "partial RAM NF4 model validation is pending; use quant='none'"
    decoder_owner.assert_not_called()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_synthetic_training_matches_disk_exactly(tmp_path, device):
    import torch

    from soup_cli.utils.layer_shard import shard_checkpoint
    from soup_cli.utils.layer_stream_runtime import build_streamed_model
    from tests.test_v07200 import _tiny_llama_dir, _tiny_lora

    weights, _, _ = _tiny_llama_dir(tmp_path, n_layers=4, tie=False)
    directory = str(tmp_path / "shards")
    index = shard_checkpoint(weights, directory, dtype="float32", arch="llama")
    results = []
    for budget in (
        None,
        PartialRamBudget(10_000_000, 0, 90_000 if device.startswith("cuda") else 45_000),
    ):
        model, runtime = build_streamed_model(
            model_id=weights,
            shard_dir=directory,
            index=index,
            lora_config=_tiny_lora(),
            device=device,
            dtype="float32",
            pin=device.startswith("cuda"),
            seed=3,
            tier="disk",
            read_ahead=1,
            partial_ram_budget=budget,
        )
        try:
            model.train()
            params = {
                name: value for name, value in model.named_parameters() if value.requires_grad
            }
            initial = {name: value.detach().clone() for name, value in params.items()}
            optimizer = torch.optim.AdamW(params.values(), lr=0.001)
            records = []
            for step in range(3):
                ids = ((torch.arange(8).reshape(1, 8) + step) % 64).to(device)
                optimizer.zero_grad()
                loss = model(input_ids=ids, labels=ids).loss
                loss.backward()
                records.append(
                    (
                        loss.detach().clone(),
                        {name: value.grad.detach().clone() for name, value in params.items()},
                    )
                )
                optimizer.step()
            final = {name: value.detach().clone() for name, value in params.items()}
            assert any(not torch.equal(initial[name], value) for name, value in final.items())
            if budget:
                assert 0 < len(runtime.source.resident_indices) < 4
                assert runtime.stats()["resident_bytes"] > 0
            results.append((records, final))
        finally:
            runtime.close()
    for (loss_a, grad_a), (loss_b, grad_b) in zip(results[0][0], results[1][0]):
        assert torch.equal(loss_a, loss_b)
        assert grad_a.keys() == grad_b.keys()
        for name in grad_a:
            assert torch.equal(grad_a[name], grad_b[name]), name
    for name in results[0][1]:
        assert torch.equal(results[0][1][name], results[1][1][name]), name


@pytest.mark.parametrize(
    "override",
    [
        {"stream_layers": False},
        {"stream_source": "auto"},
    ],
)
def test_schema_rejects_unwired_modes(override):
    from soup_cli.config.schema import SoupConfig

    training = {
        "batch_size": 1,
        "quantization": "none",
        "stream_layers": True,
        "stream_source": "disk",
        "stream_partial_ram": {"limit_bytes": 100000, "reserved_bytes": 100, "cache_bytes": 1000},
        **override,
    }
    with pytest.raises(ValueError, match="stream_partial_ram"):
        SoupConfig(
            base="local-model", data={"train": "./data.jsonl"}, task="sft", training=training
        )


def _partial_payload(**training):
    return {
        "base": "local-model",
        "data": {"train": "./data.jsonl"},
        "task": "sft",
        "training": {
            "batch_size": 1,
            "quantization": "none",
            "stream_layers": True,
            "stream_source": "disk",
            "stream_partial_ram": {
                "limit_bytes": 100000, "reserved_bytes": 100, "cache_bytes": 1000,
            },
            **training,
        },
    }


def _message(payload):
    from pydantic import ValidationError

    from soup_cli.config.schema import SoupConfig

    with pytest.raises(ValidationError) as excinfo:
        SoupConfig.model_validate(payload)
    return " ".join(str(excinfo.value).split())


def test_schema_refusals_name_the_gate():
    assert (
        "training.stream_partial_ram set but stream_layers is false"
        in _message(_partial_payload(stream_layers=False))
    )
    assert (
        "training.stream_partial_ram requires unquantized transformers SFT, "
        "stream_layers=true and stream_source='disk'"
        in _message(_partial_payload(stream_source="auto"))
    )
    assert "stream_partial_ram requires unquantized transformers SFT" in _message(
        _partial_payload(quantization="4bit")
    )
    payload = _partial_payload()
    payload["task"] = "dpo"
    payload["training"]["batch_size"] = 2
    assert "stream_partial_ram requires unquantized transformers SFT" in _message(payload)


@pytest.mark.parametrize(
    ("other", "value"), [("stream_ram_cache_mb", 64), ("stream_resident_layers", "auto")]
)
def test_schema_refuses_a_second_host_or_vram_planner(other, value):
    assert (
        f"training.stream_partial_ram cannot be combined with training.{other}"
        in _message(_partial_payload(**{other: value}))
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"limit_bytes": 0, "reserved_bytes": 0, "cache_bytes": 0},
        {"limit_bytes": 100, "reserved_bytes": 101, "cache_bytes": 0},
        {"limit_bytes": True, "reserved_bytes": 0, "cache_bytes": 0},
        {"limit_bytes": 100, "reserved_bytes": 0, "cache_bytes": 0, "extra": 1},
    ],
)
def test_schema_refuses_an_invalid_envelope(bad):
    from pydantic import ValidationError

    from soup_cli.config.schema import SoupConfig

    payload = _partial_payload()
    payload["training"]["stream_partial_ram"] = bad
    with pytest.raises(ValidationError):
        SoupConfig.model_validate(payload)


def test_default_config_has_no_partial_ram():
    from soup_cli.config.schema import SoupConfig

    payload = _partial_payload()
    del payload["training"]["stream_partial_ram"]
    assert SoupConfig.model_validate(payload).training.stream_partial_ram is None


def test_setup_refuses_a_non_llama_base_before_building(tmp_path, monkeypatch):
    from soup_cli.config.schema import SoupConfig
    from tests.test_v07200 import TestStreamingEndToEndSetup

    wrapper, dataset = TestStreamingEndToEndSetup()._wrapper(tmp_path, monkeypatch)
    config = wrapper.config.model_dump()
    config["training"].update(
        {
            "stream_source": "disk",
            "stream_disk_kind": "nvme",
            "stream_partial_ram": {
                "limit_bytes": 10_000_000, "reserved_bytes": 100_000, "cache_bytes": 45_000,
            },
        }
    )
    wrapper.config = SoupConfig.model_validate(config)
    monkeypatch.setattr("soup_cli.utils.layer_stream.stream_arch_of", lambda _config: "qwen3")
    with pytest.raises(
        ValueError, match="training.stream_partial_ram currently supports dense Llama"
    ):
        wrapper.setup(dataset)


def test_schema_retains_explicit_budget():
    from soup_cli.config.schema import SoupConfig

    cfg = SoupConfig(
        base="local-model",
        data={"train": "./data.jsonl"},
        task="sft",
        training={
            "batch_size": 1,
            "quantization": "none",
            "stream_layers": True,
            "stream_source": "disk",
            "stream_partial_ram": {
                "limit_bytes": 100000,
                "reserved_bytes": 100,
                "cache_bytes": 1000,
            },
        },
    )
    assert cfg.training.stream_partial_ram.cache_bytes == 1000


def test_close_waits_for_cached_transfer(tmp_path):
    paths, specs = shards(tmp_path)
    source = PartialRamSource(
        str(tmp_path),
        5,
        specs,
        pin=False,
        shard_paths=paths,
        budget=PartialRamBudget(1_000_000, 0, 68),
    )

    class Event:
        completed = False

        def query(self):
            return self.completed

        def synchronize(self):
            assert source._ram is not None
            self.completed = True

    event = Event()
    source.get(0, "weight")
    source.release(0, event)
    source.close()
    assert event.completed
    assert source._ram is None


def test_cache_load_failure_closes_disk_reader(tmp_path, monkeypatch):
    from soup_cli.utils import layer_stream_runtime
    from soup_cli.utils.async_disk_source import AsyncDiskSource

    paths, specs = shards(tmp_path)
    closed = []
    original = AsyncDiskSource.close

    def close(self):
        result = original(self)
        closed.append(not self._thread.is_alive())
        return result

    def fail(*args, **kwargs):
        raise OSError("injected cache read failure")

    monkeypatch.setattr(AsyncDiskSource, "close", close)
    monkeypatch.setattr(layer_stream_runtime.RamSource, "__init__", fail)
    with pytest.raises(OSError, match="injected"):
        PartialRamSource(
            str(tmp_path),
            5,
            specs,
            pin=False,
            shard_paths=paths,
            budget=PartialRamBudget(1_000_000, 0, 68),
        )
    assert len(closed) >= 1
    assert all(closed)


def test_cli_source_summary_separates_residency_and_staging():
    from soup_cli.trainer.stream_setup import _stream_source_line

    text = _stream_source_line(
        {
            "tier": "disk",
            "pinned": False,
            "resident_bytes": 2_000_000,
            "staging_bytes": 3_000_000,
            "host_allocated_bytes": 5_000_000,
            "read_ahead": 2,
        }
    )
    assert "2.0 MB resident decoder" in text
    assert "3.0 MB disk staging" in text
    assert "5.0 MB owned host" in text


def test_pool_failure_releases_partial_source(tmp_path, monkeypatch):
    from soup_cli.utils import layer_stream_runtime as runtime
    from soup_cli.utils.layer_shard import shard_checkpoint
    from tests.test_v07200 import _tiny_llama_dir, _tiny_lora

    weights, _, _ = _tiny_llama_dir(tmp_path, n_layers=4, tie=False)
    directory = str(tmp_path / "shards")
    index = shard_checkpoint(weights, directory, dtype="float32", arch="llama")
    closed = []
    original = PartialRamSource.close

    def close(self):
        original(self)
        closed.append(self)

    def fail(*args, **kwargs):
        raise MemoryError("injected device buffer failure")

    monkeypatch.setattr(PartialRamSource, "close", close)
    monkeypatch.setattr(runtime, "LayerBufferPool", fail)
    with pytest.raises(MemoryError, match="injected"):
        runtime.build_streamed_model(
            model_id=weights,
            shard_dir=directory,
            index=index,
            lora_config=_tiny_lora(),
            device="cpu",
            dtype="float32",
            pin=False,
            seed=3,
            tier="disk",
            read_ahead=1,
            partial_ram_budget=PartialRamBudget(10_000_000, 0, 45_000),
        )
    assert len(closed) == 1
    assert closed[0]._closed
    assert closed[0]._ram is None


def test_pinned_rounding_is_charged_before_allocation(tmp_path, monkeypatch):
    from soup_cli.utils import layer_stream_runtime as runtime
    from soup_cli.utils.async_disk_source import AsyncDiskSource

    paths, specs = shards(tmp_path, count=1)
    allocations = []
    monkeypatch.setattr(
        AsyncDiskSource, "_allocate_staging", lambda *args: allocations.append(True)
    )
    rounded = runtime.plan_pinned_arenas([4, 64]).pinned_bytes
    assert rounded > 68
    # The cap fits tensor payload, but not the pinned allocation. The layer must
    # remain on disk; that staging also exceeds this deliberately tiny envelope.
    with pytest.raises(ValueError, match="budget"):
        PartialRamSource(
            str(tmp_path), 1, specs, pin=True, shard_paths=paths, budget=PartialRamBudget(68, 0, 68)
        )
    assert not allocations


def _partial_ram_trainer(tmp_path, monkeypatch):
    from soup_cli.config.schema import SoupConfig
    from tests.test_v07200 import TestStreamingEndToEndSetup

    wrapper, dataset = TestStreamingEndToEndSetup()._wrapper(tmp_path, monkeypatch)
    config = wrapper.config.model_dump()
    config["training"].update(
        {
            "stream_source": "disk",
            "stream_disk_kind": "nvme",
            "stream_pin": False,
            "stream_partial_ram": {
                "limit_bytes": 10_000_000,
                "reserved_bytes": 100_000,
                "cache_bytes": 45_000,
            },
        }
    )
    wrapper.config = SoupConfig.model_validate(config)
    return wrapper, dataset


def _mock_host_memory(tmp_path, monkeypatch, *, available, cgroup_limit):
    from functools import partial

    from soup_cli.utils import layer_stream, stream_ram_cache
    from tests.test_stream_ram_cache_memory import fixture, write

    _root, own, files = fixture(tmp_path)
    write(
        own,
        **{"memory.max": cgroup_limit, "memory.current": 2_000_000, "memory.stat": "file 0\n"},
    )
    monkeypatch.setattr(layer_stream, "free_ram_bytes", lambda: available)
    monkeypatch.setattr(layer_stream, "total_ram_bytes", lambda: 64 * 2**30)
    monkeypatch.setattr(
        stream_ram_cache, "available_memory", partial(stream_ram_cache.available_memory, **files)
    )


@pytest.mark.parametrize(
    ("available", "cgroup_limit", "message"),
    [
        (
            32 * 2**30,
            10_000_000,
            "training.stream_partial_ram.limit_bytes exceeds the current safe host RAM budget",
        ),
        (None, "max", "training.stream_partial_ram requires a known host RAM budget"),
        (
            32 * 2**30,
            "unreadable",
            "training.stream_partial_ram requires a known host RAM budget",
        ),
    ],
    ids=["cgroup-limit", "unknown-host", "unreadable-cgroup"],
)
def test_trainer_refuses_unadmitted_partial_ram_before_runtime_build(
    tmp_path, monkeypatch, available, cgroup_limit, message
):
    from unittest.mock import Mock

    from soup_cli.utils import layer_stream_runtime

    wrapper, dataset = _partial_ram_trainer(tmp_path, monkeypatch)
    _mock_host_memory(tmp_path, monkeypatch, available=available, cgroup_limit=cgroup_limit)
    build = Mock(side_effect=AssertionError("partial RAM must be admitted before runtime build"))
    monkeypatch.setattr(layer_stream_runtime, "build_streamed_model", build)

    with pytest.raises(ValueError) as excinfo:
        wrapper.setup(dataset)

    assert str(excinfo.value) == message
    build.assert_not_called()


def test_trainer_setup_consumes_budget_and_reports_cache(tmp_path, monkeypatch):
    wrapper, dataset = _partial_ram_trainer(tmp_path, monkeypatch)
    _mock_host_memory(tmp_path, monkeypatch, available=32 * 2**30, cgroup_limit=32_000_000)
    try:
        wrapper.setup(dataset)
        source = wrapper._stream_runtime.source
        assert isinstance(source, PartialRamSource)
        assert source.budget.reserved_bytes >= 100_000
        assert source.resident_bytes > 0
        assert source.accounted_peak_bytes <= 10_000_000
    finally:
        runtime = getattr(wrapper, "_stream_runtime", None)
        if runtime is not None:
            runtime.close()


@pytest.mark.parametrize("cgroup_limit", ["max", "unreadable"])
def test_trainer_refuses_a_ram_cache_without_a_ram_reading(tmp_path, monkeypatch, cgroup_limit):
    from unittest.mock import Mock

    from soup_cli.utils import layer_stream_runtime

    wrapper, dataset = _partial_ram_trainer(tmp_path, monkeypatch)
    wrapper.config.training.stream_partial_ram = None
    wrapper.config.training.stream_ram_cache_mb = 64
    available = None if cgroup_limit == "max" else 32 * 2**30
    _mock_host_memory(tmp_path, monkeypatch, available=available, cgroup_limit=cgroup_limit)
    build = Mock(side_effect=AssertionError("the cache must be admitted before runtime build"))
    monkeypatch.setattr(layer_stream_runtime, "build_streamed_model", build)
    with pytest.raises(ValueError, match="training.stream_ram_cache_mb requires a known host RAM"):
        wrapper.setup(dataset)
    build.assert_not_called()


def test_a_run_without_a_ram_placement_is_not_resized_by_the_cgroup(tmp_path, monkeypatch):
    from soup_cli.utils import layer_stream_runtime, stream_ram_cache

    wrapper, dataset = _partial_ram_trainer(tmp_path, monkeypatch)
    wrapper.config.training.stream_partial_ram = None

    def available_memory(**_kwargs):
        raise AssertionError("only a RAM placement reads the memory cgroup here")

    class BuiltError(Exception):
        pass

    def build(*_args, **_kwargs):
        raise BuiltError

    monkeypatch.setattr(stream_ram_cache, "available_memory", available_memory)
    monkeypatch.setattr(layer_stream_runtime, "build_streamed_model", build)
    with pytest.raises(BuiltError):
        wrapper.setup(dataset)


@pytest.mark.parametrize(
    ("total", "refused"), [(10_000_000, True), (64 * 2**30, False), (None, False)]
)
def test_the_physical_ram_caps_the_partial_ram_envelope(tmp_path, monkeypatch, total, refused):
    from soup_cli.utils import layer_stream, layer_stream_runtime

    class BuiltError(Exception):
        pass

    def build(*_args, **_kwargs):
        raise BuiltError

    wrapper, dataset = _partial_ram_trainer(tmp_path, monkeypatch)
    _mock_host_memory(tmp_path, monkeypatch, available=32 * 2**30, cgroup_limit="max")
    monkeypatch.setattr(layer_stream, "total_ram_bytes", lambda: total)
    monkeypatch.setattr(layer_stream_runtime, "build_streamed_model", build)
    if refused:
        with pytest.raises(ValueError, match="limit_bytes exceeds the current safe host RAM"):
            wrapper.setup(dataset)
    else:
        with pytest.raises(BuiltError):
            wrapper.setup(dataset)


def test_a_ram_cache_on_the_ram_tier_is_reported_and_not_configured(tmp_path, monkeypatch):
    import io

    from rich.console import Console

    from soup_cli.trainer import stream_setup
    from soup_cli.utils.layer_stream_runtime import RamSource

    wrapper, dataset = _partial_ram_trainer(tmp_path, monkeypatch)
    wrapper.config.training.stream_partial_ram = None
    wrapper.config.training.stream_source = "ram"
    wrapper.config.training.stream_ram_cache_mb = 64
    _mock_host_memory(tmp_path, monkeypatch, available=32 * 2**30, cgroup_limit="max")
    configured = []
    monkeypatch.setattr(RamSource, "configure_ram_cache", configured.append, raising=False)
    out = io.StringIO()
    monkeypatch.setattr(stream_setup, "console", Console(file=out, width=400))
    wrapper.setup(dataset)
    assert "RAM cache is unnecessary: the complete streamed store fits in RAM." in out.getvalue()
    assert configured == []


@pytest.mark.parametrize(("tier", "kind"), [("ram", "llama"), ("disk", "qwen2")])
def test_the_runtime_refuses_partial_ram_off_its_route(tmp_path, monkeypatch, tier, kind):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from soup_cli.utils import layer_stream_runtime

    owner = Mock(side_effect=AssertionError("decoder lookup preceded the refusal"))
    monkeypatch.setattr(layer_stream_runtime, "decoder_owner", owner)
    with pytest.raises(ValueError) as excinfo:
        layer_stream_runtime.install_streaming(
            SimpleNamespace(config=SimpleNamespace(model_type=kind)),
            shard_dir=str(tmp_path), index=SimpleNamespace(quant="none", quant_specs={}),
            device="cpu", pin=False, tier=tier,
            partial_ram_budget=PartialRamBudget(1_000_000, 0, 68),
        )
    assert str(excinfo.value) == "partial RAM currently requires disk streaming of dense Llama"


def test_the_source_factory_refuses_partial_ram_off_the_disk_tier(tmp_path):
    from soup_cli.utils.layer_stream_runtime import _build_source

    paths, specs = shards(tmp_path)
    with pytest.raises(ValueError, match="partial RAM needs the disk tier"):
        _build_source(
            str(tmp_path), 5, specs, False, None, "ram", shard_paths=paths,
            partial_ram_budget=PartialRamBudget(1_000_000, 0, 68), cacheable_layers=5,
        )


def _partial(tmp_path, *, cached=1, **options):
    paths, specs = shards(tmp_path)
    settings = {
        "budget": PartialRamBudget(1_000_000, 0, cached * 68), "pin": False,
        "shard_paths": paths, **options,
    }
    return PartialRamSource(str(tmp_path), settings.pop("n_layers", 5), specs, **settings)


@pytest.mark.parametrize(
    ("options", "error", "message"),
    [
        ({"budget": None}, TypeError, "An explicit PartialRamBudget is required"),
        ({"n_layers": 0}, ValueError, "n_layers must be positive"),
        ({"n_layers": True}, ValueError, "n_layers must be positive"),
        ({"cacheable_layers": -1}, ValueError, "cacheable_layers must name a decoder prefix"),
        ({"cacheable_layers": 6}, ValueError, "cacheable_layers must name a decoder prefix"),
        ({"cacheable_layers": True}, ValueError, "cacheable_layers must name a decoder prefix"),
    ],
)
def test_a_bad_source_argument_is_refused(tmp_path, options, error, message):
    with pytest.raises(error) as excinfo:
        _partial(tmp_path, **options)
    assert str(excinfo.value) == message


@pytest.mark.parametrize("case", ["limit", "reserved", "type"])
def test_a_shared_budget_that_differs_from_the_envelope_is_refused(tmp_path, case):
    from types import SimpleNamespace

    from soup_cli.utils.host_memory_budget import HostMemoryBudget

    shared = {
        "limit": HostMemoryBudget(999_999, 0),
        "reserved": HostMemoryBudget(1_000_000, 1),
        "type": SimpleNamespace(limit_bytes=1_000_000, reserved_bytes=0),
    }[case]
    with pytest.raises(ValueError) as excinfo:
        _partial(tmp_path, host_budget=shared)
    assert str(excinfo.value) == (
        "shared host budget must match the explicit limit and fixed reservation"
    )


@pytest.mark.parametrize(("cached", "ram", "disk"), [(0, False, True), (5, True, False)])
def test_a_source_opens_only_the_parts_it_uses(tmp_path, cached, ram, disk):
    source = _partial(tmp_path, cached=cached)
    try:
        assert (source._ram is not None, source._disk is not None) == (ram, disk)
    finally:
        source.close()


def test_release_passes_the_event_to_the_disk_source(tmp_path, monkeypatch):
    source = _partial(tmp_path)
    released = []
    monkeypatch.setattr(source._disk, "release", lambda *args: released.append(args))
    try:
        event = object()
        source.release(3, event)
        assert released == [(2, event)]
        assert source._events == []
    finally:
        source._events.clear()
        source.close()


def test_close_returns_the_lease_and_waits_for_pending_disk_copies(tmp_path):
    from soup_cli.utils.host_memory_budget import HostMemoryBudget

    shared = HostMemoryBudget(1_000_000, 0)
    source = _partial(tmp_path, host_budget=shared)
    assert shared.used_bytes == source.host_allocated_bytes > 0

    class Event:
        waited = 0

        def synchronize(self):
            self.waited += 1

    event = Event()
    source._disk._drain = [event]
    source.close()
    assert event.waited >= 1
    assert shared.used_bytes == 0


def test_a_live_reader_keeps_the_lease_until_a_later_close(tmp_path, monkeypatch):
    from soup_cli.utils.host_memory_budget import HostMemoryBudget

    shared = HostMemoryBudget(1_000_000, 0)
    source = _partial(tmp_path, host_budget=shared)
    charged = shared.used_bytes

    class Reader:
        name, alive, joined = "reader-sentinel", True, 0

        def __init__(self, ident):
            self.ident = ident

        def is_alive(self):
            return self.alive

        def join(self, timeout):
            assert timeout >= 0
            self.joined += 1

    started, unstarted = Reader(1), Reader(None)
    unstarted.alive = False
    monkeypatch.setattr(source, "_disk_threads", lambda _disk: [started, unstarted])
    with pytest.raises(RuntimeError, match="still owned by .'reader-sentinel'.; the stream"):
        source.close()
    assert (started.joined, unstarted.joined) == (1, 0)
    assert shared.used_bytes == charged and source._ram is not None
    with pytest.raises(RuntimeError, match="closed or closing"):
        source.get(0, "weight")
    started.alive = False
    source.close()
    assert shared.used_bytes == 0
