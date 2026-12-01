"""The SSD hotset must preserve bytes, reader liveness, and DMA ownership."""

import os
from collections import Counter

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

from soup_cli.utils.async_disk_source import AsyncDiskSource  # noqa: E402
from soup_cli.utils.layer_stream_runtime import DiskSource, RamSource  # noqa: E402
from tests.test_issue971_async_disk_source import _raw_bytes, _shards  # noqa: E402


def source(tmp_path, monkeypatch, *, depth=2, budget=16384):
    from soup_cli.utils import stream_ram_cache

    monkeypatch.setattr(
        stream_ram_cache,
        "available_memory",
        lambda: {
            "available_bytes": 8 * 2**30,
            "constraints": [],
            "host_available_bytes": 8 * 2**30,
        },
    )
    folder = _shards(tmp_path, n_layers=8)
    specs = RamSource.layer_specs_from_shards(folder, 8)
    ours = AsyncDiskSource(folder, 8, specs, pin=False, read_ahead=depth, ram_cache_bytes=budget)
    return folder, specs, ours


@pytest.mark.parametrize("depth", [1, 2, 4])
def test_cached_mixed_dtypes_scalars_match_disk_in_both_directions(tmp_path, monkeypatch, depth):
    folder, specs, ours = source(tmp_path, monkeypatch, depth=depth)
    shipped = DiskSource(folder, 8, specs)
    try:
        assert len(ours.ram_cache_stats()["indices"]) == 2
        for idx in list(range(8)) + list(reversed(range(8))) + list(range(8)):
            for name in specs[idx]:
                actual, expected = ours.get(idx, name), shipped.get(idx, name)
                assert (actual.dtype, actual.shape) == (expected.dtype, expected.shape)
                assert torch.equal(_raw_bytes(actual), _raw_bytes(expected))
            ours.release(idx)
        stats = ours.ram_cache_stats()
        assert stats["allocated_bytes"] <= 16384
        assert stats["payload_bytes"] > 0 and stats["tensor_hits"] > 0
    finally:
        ours.close()
        shipped.close()


def test_cached_layers_are_never_requeued_for_disk_reads(tmp_path, monkeypatch):
    counts = Counter()
    original = AsyncDiskSource._range_works

    def observed(self, idx, region):
        counts[idx] += 1
        return original(self, idx, region)

    monkeypatch.setattr(AsyncDiskSource, "_range_works", observed)
    _folder, specs, ours = source(tmp_path, monkeypatch)
    cached = ours.ram_cache_stats()["indices"]
    try:
        for _ in range(3):
            for idx in list(range(8)) + list(reversed(range(8))):
                for name in specs[idx]:
                    ours.get(idx, name)
                ours.release(idx)
        assert {idx: counts[idx] for idx in cached} == {idx: 1 for idx in cached}
        assert counts[0] > 1
    finally:
        ours.close()


def test_default_source_does_not_probe_or_allocate_cache(tmp_path, monkeypatch):
    from soup_cli.utils import stream_ram_cache

    def fail():
        pytest.fail("cache disabled must not probe memory")

    monkeypatch.setattr(stream_ram_cache, "available_memory", fail)
    folder = _shards(tmp_path)
    ours = AsyncDiskSource(folder, 4, RamSource.layer_specs_from_shards(folder, 4), pin=False)
    try:
        assert ours.ram_cache_stats()["allocated_bytes"] == 0
    finally:
        ours.close()


@pytest.mark.parametrize("budget", [True, False, -1, 1.5, "1", None])
def test_noninteger_or_negative_budget_refuses_before_io(tmp_path, budget):
    with pytest.raises(ValueError, match="ram_cache_bytes"):
        AsyncDiskSource(str(tmp_path), 8, {}, pin=False, ram_cache_bytes=budget)


def test_budget_smaller_than_one_real_allocation_uses_no_hotset(tmp_path, monkeypatch):
    _folder, _specs, ours = source(tmp_path, monkeypatch, budget=4095)
    try:
        assert ours.ram_cache_stats()["indices"] == []
        assert ours.ram_cache_stats()["allocated_bytes"] == 0
    finally:
        ours.close()


def test_hotset_refuses_actual_allocation_above_admitted_budget(tmp_path, monkeypatch):
    from soup_cli.utils import stream_ram_cache

    _folder, _specs, ours = source(tmp_path, monkeypatch, budget=0)
    # Simulate a planner that admits one sector of payload but misses the
    # alignment slack. The real pageable allocation charges both sectors.
    monkeypatch.setattr(
        stream_ram_cache,
        "plan_hotset",
        lambda *args, **kwargs: {"indices": [3], "allocated_bytes": 4096},
    )
    try:
        with pytest.raises(RuntimeError) as excinfo:
            ours.configure_ram_cache(4096)
        assert str(excinfo.value) == "RAM cache allocation exceeds its admitted arena plan"
        assert ours.ram_cache_stats()["indices"] == []
    finally:
        ours.close()


def test_cached_hit_still_refuses_changed_shard(tmp_path, monkeypatch):
    _folder, specs, ours = source(tmp_path, monkeypatch)
    idx = ours.ram_cache_stats()["indices"][0]
    try:
        path = ours._paths[idx]
        before = os.stat(path)
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1000000000))
        with pytest.raises(RuntimeError, match="changed"):
            ours.get(idx, next(iter(specs[idx])))
    finally:
        ours.close()


def test_cached_hit_does_not_hide_reader_failure_or_closed_state(tmp_path, monkeypatch):
    _folder, specs, ours = source(tmp_path, monkeypatch)
    idx = ours.ram_cache_stats()["indices"][0]
    name = next(iter(specs[idx]))
    ours._fail(ValueError("reader failure sentinel"))
    with pytest.raises(ValueError, match="sentinel"):
        ours.get(idx, name)
    ours.close()
    ours.close()
    with pytest.raises((ValueError, RuntimeError), match="sentinel|closed"):
        ours.get(idx, name)


def test_cache_close_waits_for_copy_before_freeing_arenas(tmp_path, monkeypatch):
    _folder, specs, ours = source(tmp_path, monkeypatch)
    idx = ours.ram_cache_stats()["indices"][0]
    called = []

    class Event:
        def synchronize(self):
            assert ours._cache_arenas
            called.append(True)

        def query(self):
            return False

    ours.get(idx, next(iter(specs[idx])))
    ours.release(idx, Event())
    ours.close()
    assert called == [True]
    assert not ours._cache_arenas


def test_failed_preload_closes_reader_and_range_workers(tmp_path, monkeypatch):
    from soup_cli.utils import stream_ram_cache

    monkeypatch.setattr(
        stream_ram_cache,
        "available_memory",
        lambda: {
            "available_bytes": 8 * 2**30,
            "constraints": [],
            "host_available_bytes": 8 * 2**30,
        },
    )
    folder = _shards(tmp_path, n_layers=8)
    specs = RamSource.layer_specs_from_shards(folder, 8)
    original = AsyncDiskSource._range_works
    seen = []

    def broken(self, idx, region):
        seen.append(self)
        if idx == 3:
            raise OSError("preload read sentinel")
        return original(self, idx, region)

    monkeypatch.setattr(AsyncDiskSource, "_range_works", broken)
    with pytest.raises(OSError, match="sentinel"):
        AsyncDiskSource(folder, 8, specs, pin=False, ram_cache_bytes=16384)
    assert seen and seen[-1]._closed
    assert not seen[-1]._thread.is_alive()
    assert all(pool._closed for pool in seen[-1]._pools.values())


@pytest.mark.gpu
@pytest.mark.parametrize("depth", [1, 2])
def test_pinned_cache_through_real_cuda_rotating_pool(tmp_path, monkeypatch, depth):
    from soup_cli.utils import stream_ram_cache
    from soup_cli.utils.layer_stream_runtime import LayerBufferPool

    monkeypatch.setattr(
        stream_ram_cache,
        "available_memory",
        lambda: {
            "available_bytes": 8 * 2**30,
            "constraints": [],
            "host_available_bytes": 8 * 2**30,
        },
    )
    folder = _shards(tmp_path, n_layers=8)
    specs = RamSource.layer_specs_from_shards(folder, 8)
    ours = AsyncDiskSource(folder, 8, specs, read_ahead=depth, pin=True, ram_cache_bytes=16384)
    shipped = DiskSource(folder, 8, specs)
    pool = LayerBufferPool(specs[0], n_buffers=2, device="cuda")
    stream = torch.cuda.Stream()
    retained = []
    try:
        for idx in (list(range(8)) + list(reversed(range(8)))) * 3:
            pool.load_async(idx, ours, stream)
            actual = pool.wait(idx)
            retained.append((idx, {name: value.clone() for name, value in actual.items()}))
        # Close while the last copy/consumer can still be pending: cache memory
        # must survive its source release events. No per-layer global synchronize.
        ours.close()
        torch.cuda.synchronize()
        for idx, values in retained:
            for name, actual in values.items():
                expected = shipped.get(idx, name)
                assert torch.equal(_raw_bytes(actual.cpu()), _raw_bytes(expected))
    finally:
        ours.close()
        shipped.close()


def test_a_failed_wait_at_close_still_stops_the_range_workers(tmp_path, monkeypatch):
    _folder, specs, ours = source(tmp_path, monkeypatch)
    idx = ours.ram_cache_stats()["indices"][0]
    waits = []

    class Event:
        def synchronize(self):
            waits.append(1)
            raise RuntimeError("wait failed sentinel")

        def query(self):
            return False

    ours.get(idx, next(iter(specs[idx])))
    ours.release(idx, Event())
    workers = [thread for pool in ours._pools.values() for thread in pool._threads]
    assert workers and all(thread.is_alive() for thread in workers)
    with pytest.raises(RuntimeError, match="sentinel"):
        ours.close()
    for thread in workers:
        thread.join(timeout=10.0)
    assert not any(thread.is_alive() for thread in workers)
    assert ours._cache_arenas  # the copy may still read them
    ours.close()
    assert waits == [1]


def test_an_unknown_ram_figure_is_the_reason_the_cache_is_empty(tmp_path, monkeypatch):
    from functools import partial

    from soup_cli.utils import layer_stream, stream_ram_cache

    monkeypatch.setattr(layer_stream, "free_ram_bytes", lambda: None)
    missing = tmp_path / "missing"
    monkeypatch.setattr(
        stream_ram_cache, "available_memory",
        partial(stream_ram_cache.available_memory, cgroup_file=missing, mountinfo_file=missing),
    )
    folder = _shards(tmp_path, n_layers=8)
    specs = RamSource.layer_specs_from_shards(folder, 8)
    ours = AsyncDiskSource(folder, 8, specs, pin=False, read_ahead=2, ram_cache_bytes=16384)
    try:
        stats = ours.ram_cache_stats()
        assert stats["indices"] == []
        assert stats["reason"] == (
            "the available RAM is unknown: available host RAM is unknown"
        )
    finally:
        ours.close()


def test_a_small_budget_keeps_its_own_reason(tmp_path, monkeypatch):
    _folder, _specs, ours = source(tmp_path, monkeypatch, budget=1)
    try:
        assert ours.ram_cache_stats()["reason"] == (
            "no repeated layer fits the safe allocation budget"
        )
    finally:
        ours.close()


def test_dropping_the_cache_allocates_nothing_again(tmp_path, monkeypatch):
    _folder, _specs, ours = source(tmp_path, monkeypatch)
    try:
        assert ours.ram_cache_stats()["indices"]
        calls = []
        monkeypatch.setattr(ours, "_initialize_ram_cache", calls.append)
        ours.configure_ram_cache(0)
        assert calls == []
        assert ours.ram_cache_stats()["indices"] == []
        assert "reason" not in ours.ram_cache_stats()
        ours.configure_ram_cache(16384)
        assert calls == [16384]
    finally:
        ours.close()


def test_pageable_staging_is_charged_one_sector_per_region(tmp_path, monkeypatch):
    from soup_cli.utils.async_disk_source import SECTOR_BYTES

    _folder, _specs, ours = source(tmp_path, monkeypatch)
    try:
        assert ours._staging_allocation_bytes([100, 5000]) == 5100 + 2 * SECTOR_BYTES
    finally:
        ours.close()


def test_cached_layers_do_not_use_up_the_read_ahead_window(tmp_path, monkeypatch):
    """A layer served from RAM needs no staging slot, so the window reaches past it."""
    _folder, specs, ours = source(tmp_path, monkeypatch, budget=0)
    try:
        ours.get(0, next(iter(specs[0])))
        span = ours._window_span(ours._group_of[0])
        assert span < 4
        assert ours._still_wanted(span - 1) and not ours._still_wanted(span)
        with ours._ready:
            ours._cache = {idx: {} for idx in range(1, span)}
        assert ours._still_wanted(2 * span - 2)
        assert not ours._still_wanted(2 * span)
    finally:
        ours.close()


@pytest.mark.parametrize("budget", [-1, True, 1.5, "8"])
def test_a_bad_host_budget_is_refused_before_staging(tmp_path, monkeypatch, budget):
    folder = _shards(tmp_path, n_layers=2)
    specs = RamSource.layer_specs_from_shards(folder, 2)
    monkeypatch.setattr(
        AsyncDiskSource, "_allocate_staging", lambda *_args: pytest.fail("staging was allocated")
    )
    with pytest.raises(ValueError, match="host RAM budget must be non-negative integer bytes"):
        AsyncDiskSource(folder, 2, specs, pin=False, read_ahead=1, max_host_bytes=budget)


def test_a_reader_error_during_the_preload_is_raised(tmp_path, monkeypatch):
    _folder, _specs, ours = source(tmp_path, monkeypatch, budget=0)
    try:
        with ours._ready:
            ours._error = RuntimeError("reader failed sentinel")
        with pytest.raises(RuntimeError, match="reader failed sentinel"):
            ours._initialize_ram_cache(16384)
        assert ours._cache == {}
    finally:
        ours.close()


@pytest.mark.parametrize("pinned", [False, True])
def test_only_a_pinned_cache_adds_to_the_pinned_bytes(tmp_path, monkeypatch, pinned):
    _folder, _specs, ours = source(tmp_path, monkeypatch, budget=0)
    allocate = ours._allocate_staging

    def pageable(sizes):
        ours.pinned = False
        try:
            return allocate(sizes)
        finally:
            ours.pinned = pinned

    monkeypatch.setattr(ours, "_allocate_staging", pageable)
    try:
        ours.pinned = pinned
        ours._initialize_ram_cache(4 * 2**20)
        stats = ours.ram_cache_stats()
        assert stats["allocated_bytes"] > 0
        assert ours.pinned_bytes == (stats["allocated_bytes"] if pinned else 0)
    finally:
        ours.pinned = False
        ours.close()


@pytest.mark.parametrize("error", [RuntimeError, MemoryError])
def test_a_cache_the_host_cannot_allocate_names_the_settings(tmp_path, monkeypatch, error):
    _folder, _specs, ours = source(tmp_path, monkeypatch, budget=0)

    def refuse(_sizes):
        raise error("no memory sentinel")

    monkeypatch.setattr(ours, "_allocate_staging", refuse)
    try:
        with pytest.raises(MemoryError, match="lower training.stream_ram_cache_mb") as excinfo:
            ours.configure_ram_cache(16384)
        assert "no memory sentinel" in str(excinfo.value.__cause__)
        assert ours.ram_cache_stats()["indices"] == []
    finally:
        ours.close()


def test_a_preload_past_its_deadline_is_refused(tmp_path, monkeypatch):
    import threading
    from types import SimpleNamespace

    from soup_cli.utils import async_disk_source

    _folder, _specs, ours = source(tmp_path, monkeypatch, budget=0)
    pool = ours._pools[ours._root_of[0]]
    monkeypatch.setattr(async_disk_source, "_MAX_READ_SECONDS", -1.0)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(
                pool, "submit", lambda _works: [SimpleNamespace(done=threading.Event())]
            )
            patch.setattr(pool, "_check_workers", lambda: pytest.fail("waited past the deadline"))
            with pytest.raises(
                RuntimeError, match=r"preload for layer \d+ exceeded read deadline"
            ):
                ours.configure_ram_cache(16384)
    finally:
        ours.close()


def test_resident_layers_already_chosen_do_not_rebuild_the_cache(tmp_path, monkeypatch):
    _folder, _specs, ours = source(tmp_path, monkeypatch)
    try:
        ours.set_resident_layers([2])
        rebuilt = []
        monkeypatch.setattr(ours, "_replace_ram_cache", lambda *args: rebuilt.append(args))
        ours.set_resident_layers([2])
        assert rebuilt == []
        ours.set_resident_layers([3])
        assert rebuilt == [(16384, frozenset({3}))]
    finally:
        ours.close()


def test_a_closed_or_failed_source_is_not_reconfigured(tmp_path, monkeypatch):
    _folder, _specs, ours = source(tmp_path, monkeypatch)
    before = ours.ram_cache_stats()["indices"]
    try:
        with ours._ready:
            ours._error = RuntimeError("reader failed sentinel")
        for action in (lambda: ours.set_resident_layers([2]), lambda: ours.configure_ram_cache(0)):
            with pytest.raises(RuntimeError, match="reader failed sentinel"):
                action()
        assert ours.ram_cache_stats()["indices"] == before
    finally:
        ours.close()
    for action in (lambda: ours.set_resident_layers([2]), lambda: ours.configure_ram_cache(0)):
        with pytest.raises(RuntimeError, match="layer-stream disk source is closed"):
            action()


@pytest.mark.parametrize(
    ("pinned", "borrowed", "waits"), [(True, True, 1), (True, False, 0), (False, True, 0)]
)
def test_close_waits_for_the_device_only_for_a_pinned_cache_on_loan(
    tmp_path, monkeypatch, pinned, borrowed, waits
):
    _folder, _specs, ours = source(tmp_path, monkeypatch)
    waited = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_args: waited.append(1))
    ours.pinned = pinned
    if borrowed:
        ours._cache_borrowed.add(ours.ram_cache_stats()["indices"][0])
    ours.close()
    assert len(waited) == waits
