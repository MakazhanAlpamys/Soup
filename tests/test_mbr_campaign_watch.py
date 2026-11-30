from benchmarks.harness import mbr_campaign_watch as watch


def test_foreign_read_bounds_account_for_other_disks():
    gigabyte = 10**9
    assert watch.foreign_read_outcome((0, 0), (3 * gigabyte, 0), 3 * gigabyte) == "ok"
    assert watch.foreign_read_outcome((0, 0), (3 * gigabyte, 0), gigabyte) == "void"
    assert watch.foreign_read_outcome((0, 0), (3 * gigabyte, gigabyte), 3 * gigabyte) == "unknown"
    assert watch.foreign_read_outcome((0, 0), (gigabyte, 0), None) == "unknown"


def test_unavailable_sampling_does_not_certify_clock(monkeypatch):
    monkeypatch.setattr(watch, "gpu_sample", lambda: None)
    sampler = watch.GpuWatch()
    with sampler:
        pass
    assert sampler.peak_bytes is None
    assert sampler.clock == {"outcome": "unknown", "sm_clock_mhz": {"max": None}}
