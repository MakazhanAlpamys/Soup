"""Setup refusals and byte budgets of grouped expert computation."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace

import pytest

from soup_cli.utils import expert_training

SHAPES = {"gate_up": (2048, 2048), "down": (2048, 1024)}


def _options(**values):
    from soup_cli.config.schema import ExpertStreamConfig

    if values.get("backend") == "fused_nf4":
        values = {"native_rows_max": 128, "native_rows_from": None, **values}
    return ExpertStreamConfig(**values)


def _spec(*, nested):
    return SimpleNamespace(nested=nested, blocksize=64)


def test_a_group_without_rows_needs_no_call_buffer():
    assert expert_training.group_call_bytes([0, 0], SHAPES, packed=False) == 0
    assert expert_training.group_call_bytes([], SHAPES, packed=True) == 0


def test_rows_at_the_native_boundary_add_a_dense_weight():
    def packed(rows, **kwargs):
        return expert_training.group_call_bytes([rows], SHAPES, packed=True, **kwargs)

    rows_only = {rows: rows * 2048 * 2 + 512 for rows in (128, 129)}
    assert packed(129) == rows_only[129]
    assert packed(128) == rows_only[128] + 2048 * 2048 * 2
    other = {"gate_up": (2048, 1024), "down": (2048, 1024)}
    assert expert_training.group_call_bytes([16], other, packed=True) == 16 * 2048 * 2 + 512


def test_nested_quantization_adds_both_restored_statistics():
    def packed(specs):
        return expert_training.group_call_bytes([1], SHAPES, packed=True, quant_specs=specs)

    flat = packed({"gate_up": _spec(nested=False)})
    assert flat == packed(None)
    assert packed({"gate_up": _spec(nested=True)}) == flat + 2 * (2048 * 2048 // 64) * 4


@pytest.mark.parametrize(
    ("backend", "device", "blas"),
    [
        ("grouped", "cpu", 0),
        ("grouped", "cuda:0", 4 * 2**20),
        ("triton", "cuda", 4 * 2**20),
        ("fused_nf4", "cuda", 0),
        ("sequential", "cuda", 0),
    ],
)
def test_reservations_take_the_ceiling_on_cuda_and_the_plan_on_cpu(
    monkeypatch, backend, device, blas
):
    from soup_cli.utils import expert_stream

    asked = {}

    def plan(reader, **kwargs):
        asked.update(kwargs)
        return SimpleNamespace(weight_bytes=100, host_staging_bytes=7)

    monkeypatch.setattr(expert_stream, "plan_grouped_expert_buffer", plan)
    options = _options(
        backend=backend, weight_budget_bytes=1000, activation_budget_bytes=20, call_budget_bytes=3,
        cublas_library="/opt/libcublas.so.12" if backend in ("grouped", "triton") else None,
    )
    total, staging = expert_training.expert_training_reservations(
        object(), options, dtype="bfloat16", device=device
    )
    assert total == (100 if device == "cpu" else 1000) + 20 + 3 + blas
    assert staging == 7
    assert asked["group_width"] == (1 if backend == "sequential" else 4)
    assert asked["packed_only"] is (backend == "fused_nf4")


def test_reservations_refuse_an_arena_above_the_weight_ceiling(monkeypatch):
    from soup_cli.utils import expert_stream

    plan = SimpleNamespace(weight_bytes=101, host_staging_bytes=0)
    monkeypatch.setattr(expert_stream, "plan_grouped_expert_buffer", lambda *a, **k: plan)

    def reserve(ceiling):
        return expert_training.expert_training_reservations(
            object(), _options(weight_budget_bytes=ceiling), dtype="float32", device="cpu"
        )

    with pytest.raises(ValueError, match="weight_budget_bytes is too small for the expert arena"):
        reserve(100)
    assert reserve(101)[1] == 0


def _validate(backend, *, device="cuda:0", dtype="bfloat16", library=None):
    options = SimpleNamespace(backend=backend, cublas_library=library)
    expert_training.validate_expert_training(options, device=device, dtype=dtype)


@pytest.fixture
def capability(monkeypatch):
    import torch

    def set_to(major, minor=0):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda device=None: (major, minor)
        )

    set_to(8)
    return set_to


def test_only_cpu_and_cuda_devices_are_accepted():
    with pytest.raises(ValueError, match="stream_experts requires CPU or CUDA"):
        _validate("sequential", device="mps")


@pytest.mark.parametrize("backend", ["triton", "fused_nf4"])
def test_cuda_backends_are_refused_on_cpu(backend):
    with pytest.raises(ValueError, match=f"backend='{backend}' requires CUDA BF16"):
        _validate(backend, device="cpu")


@pytest.mark.parametrize("backend", ["sequential", "grouped"])
def test_cpu_backends_need_neither_bf16_nor_a_gpu(backend):
    _validate(backend, device="cpu", dtype="float32")


def test_sequential_on_cuda_has_no_further_requirement(capability):
    capability(7)
    _validate("sequential", dtype="float32")


@pytest.mark.parametrize("backend", ["grouped", "triton", "fused_nf4"])
def test_grouped_cuda_backends_require_bf16(capability, backend):
    with pytest.raises(ValueError, match=f"backend='{backend}' requires CUDA BF16"):
        _validate(backend, dtype="float16")


def test_grouped_cuda_backends_require_capability_eight(capability):
    _validate("fused_nf4")
    capability(7, 5)
    with pytest.raises(ValueError, match="requires CUDA compute capability 8.0 or newer"):
        _validate("fused_nf4")


@pytest.mark.parametrize("backend", ["grouped", "triton"])
@pytest.mark.parametrize("name", ["libcublas.so.12", "libcublas.so.13"])
def test_cublas_backends_accept_an_absolute_linux_library(
    capability, monkeypatch, tmp_path, backend, name
):
    monkeypatch.setattr(expert_training.sys, "platform", "linux")
    (tmp_path / name).write_bytes(b"")
    _validate(backend, library=str(tmp_path / name))


@pytest.mark.parametrize("case", ["unset", "relative", "missing", "directory", "name", "platform"])
def test_cublas_backends_refuse_any_other_library(capability, monkeypatch, tmp_path, case):
    monkeypatch.setattr(
        expert_training.sys, "platform", "win32" if case == "platform" else "linux"
    )
    monkeypatch.chdir(tmp_path)
    (tmp_path / "libcublas.so.12").write_bytes(b"")
    (tmp_path / "libcublas.so.11").write_bytes(b"")
    (tmp_path / "libcublas.so.13").mkdir()
    library = {
        "unset": None,
        "relative": "libcublas.so.12",
        "missing": str(tmp_path / "none" / "libcublas.so.12"),
        "directory": str(tmp_path / "libcublas.so.13"),
        "name": str(tmp_path / "libcublas.so.11"),
        "platform": str(tmp_path / "libcublas.so.12"),
    }[case]
    with pytest.raises(ValueError, match="must name an absolute Linux cuBLAS 12/13 library"):
        _validate("grouped", library=library)


def _compute(backend="sequential", *, device="cpu", shapes=SHAPES, specs=None, **options):
    reader = SimpleNamespace(shapes=shapes, quant_specs=specs or {})
    return expert_training.ExpertGroupCompute(
        reader, _options(backend=backend, **options), device=device, dtype="bfloat16"
    )


def test_cpu_compute_changes_no_process_policy(monkeypatch):
    monkeypatch.setattr(
        expert_training, "_math_policy", lambda stack: pytest.fail("policy was changed")
    )
    for compute in (_compute(), _compute("grouped"), _compute(device="cuda:0")):
        assert compute.gemm is None
        assert compute.reference_policy is False
        compute.check_reference_policy()
        compute.close()


def test_owned_policy_is_checked_again_at_each_use(monkeypatch):
    from soup_cli.utils import expert_group_gemm

    calls = []
    monkeypatch.setattr(
        expert_group_gemm, "require_reference_policy", lambda: calls.append(1)
    )
    compute = _compute()
    compute.check_reference_policy()
    assert calls == []
    compute.reference_policy = True
    compute.check_reference_policy()
    assert calls == [1]


def test_a_busy_policy_is_refused_and_not_released():
    stack = contextlib.ExitStack()
    with expert_training._MATH_LOCK:
        with pytest.raises(RuntimeError, match="another expert runtime owns the CUDA math policy"):
            expert_training._math_policy(stack)
        stack.close()
        assert expert_training._MATH_LOCK.locked()


def test_activation_budget_is_inclusive():
    need = expert_training.group_activation_bytes(
        tokens=8, top_k=2, experts=4, hidden=2048, intermediate=1024, width=1
    )
    where = dict(tokens=8, top_k=2, experts=4)
    _compute(activation_budget_bytes=need).check_activations(**where)
    with pytest.raises(ValueError, match="activation_budget_bytes exceeded before expert reads"):
        _compute(activation_budget_bytes=need - 1).check_activations(**where)


def test_packed_calls_hold_at_most_512_rows_per_expert():
    compute = _compute()
    compute.check_call([513])
    compute.packed = True
    compute.check_call([])
    compute.check_call([512])
    with pytest.raises(ValueError, match="supports at most 512 rows per expert"):
        compute.check_call([1, 513])


def test_fused_olmoe_is_limited_to_linux_sm_86(capability, monkeypatch):
    taken = []
    monkeypatch.setattr(expert_training, "_math_policy", lambda stack: taken.append(1))
    for platform, version in (("win32", (8, 6)), ("linux", (8, 0)), ("linux", (9, 0))):
        monkeypatch.setattr(expert_training.sys, "platform", platform)
        capability(*version)
        with pytest.raises(ValueError, match="'fused_nf4' on OLMoE needs Linux sm_86"):
            _compute("fused_nf4", device="cuda:0")
    assert taken == []


def test_backends_that_compile_kernels_name_triton_when_it_is_absent(
    capability, monkeypatch, tmp_path
):
    monkeypatch.setattr(expert_training.sys, "platform", "linux")
    monkeypatch.setattr(expert_training, "find_spec", lambda name: None)
    monkeypatch.setattr(
        expert_training, "_math_policy", lambda stack: pytest.fail("policy was changed")
    )
    library = tmp_path / "libcublas.so.12"
    library.write_bytes(b"")
    small = {"gate_up": (64, 32), "down": (32, 32)}
    with pytest.raises(ValueError, match="backend='fused_nf4' requires Triton"):
        _compute("fused_nf4", device="cuda:0", shapes=small)
    for backend, specs in (("triton", None), ("grouped", {"down": _spec(nested=False)})):
        with pytest.raises(ValueError, match="needs Triton for CUDA NF4 restore or activation"):
            _compute(
                backend, device="cuda:0", shapes=small, specs=specs, cublas_library=str(library)
            )


def test_a_failed_setup_restores_the_process_policy(capability, monkeypatch, tmp_path):
    import torch

    from soup_cli.utils import expert_group_gemm

    restored = []
    monkeypatch.setattr(expert_training.sys, "platform", "linux")
    monkeypatch.setattr(
        expert_training, "_math_policy", lambda stack: stack.callback(restored.append, 1)
    )
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())

    def refuse(*args, **kwargs):
        raise ValueError("library refused")

    monkeypatch.setattr(expert_group_gemm, "GroupedGemm", refuse)
    library = tmp_path / "libcublas.so.12"
    library.write_bytes(b"")
    with pytest.raises(ValueError, match="library refused"):
        _compute("grouped", device="cuda:0", cublas_library=str(library))
    assert restored == [1]


def test_the_policy_needs_the_split_k_control_and_restores_the_lock(monkeypatch):
    from soup_cli.utils import expert_group_gemm

    monkeypatch.setattr(expert_group_gemm, "bf16_policy", lambda matmul: (True, None))
    stack = contextlib.ExitStack()
    with pytest.raises(ValueError, match="torch build with a BF16 split-K control"):
        expert_training._math_policy(stack)
    stack.close()
    assert not expert_training._MATH_LOCK.locked()


@pytest.mark.gpu(reason="the grouped backend calls cuBLAS on CUDA")
@pytest.mark.parametrize("backend", ["grouped", "triton"])
def test_cuda_grouped_backend_equals_native_linear_and_restores_the_policy(backend):
    import sys
    from pathlib import Path

    import torch

    if backend == "triton":
        pytest.importorskip("triton")
    # The gpu marker gates CUDA presence; this only checks for native BF16.
    if torch.cuda.get_device_capability()[0] < 8 or sys.platform != "linux":
        pytest.skip("the grouped backend needs Linux and native CUDA BF16")
    packages = Path(torch.__file__).parents[1] / "nvidia"
    found = [p for p in packages.glob("**/libcublas.so.1[23]") if p.is_file()]
    if not found:
        pytest.skip("no cuBLAS 12/13 library beside torch")
    cuda = torch.backends.cuda

    def policy():
        from soup_cli.utils.expert_group_gemm import bf16_policy

        return (
            str(cuda.preferred_blas_library()), cuda.matmul.allow_tf32, bf16_policy(cuda.matmul),
        )

    before = policy()
    device = f"cuda:{torch.cuda.current_device()}"
    shapes = {"gate_up": (64, 32), "down": (32, 32)}
    compute = _compute(
        backend, device=device, shapes=shapes, cublas_library=str(found[0].absolute()),
    )
    try:
        assert compute.reference_policy
        compute.check_reference_policy()
        assert policy()[1:] == (False, (False, False))
        with pytest.raises(RuntimeError, match="another expert runtime owns"):
            _compute("grouped", device=device, shapes=shapes, cublas_library=str(found[0]))
        torch.manual_seed(9)

        def values(*size):
            return torch.randn(*size, dtype=torch.bfloat16, device=device)

        inputs = [values(rows, 32) for rows in (40, 3, 200)]
        pairs = [(values(64, 32) / 8, values(32, 32) / 8) for _ in inputs]
        act = torch.nn.SiLU()
        with torch.no_grad():
            outputs = compute.forward(inputs, pairs, act)
            for states, (gate_up, down), output in zip(inputs, pairs, outputs):
                gate, up = torch.nn.functional.linear(states, gate_up).chunk(2, dim=-1)
                expected = torch.nn.functional.linear(act(gate) * up, down)
                torch.testing.assert_close(output, expected, rtol=0.02, atol=1e-3)
        stats = compute.gemm.stats()
        assert (stats["grouped_matrices"], stats["native_matrices"]) == (4, 2)
    finally:
        compute.close()
    assert policy() == before
    assert not expert_training._MATH_LOCK.locked()


def test_fused_olmoe_on_sm_86_takes_the_hybrid_route_and_owns_the_policy(capability, monkeypatch):
    released = []
    monkeypatch.setattr(expert_training.sys, "platform", "linux")
    monkeypatch.setattr(expert_training, "find_spec", lambda name: None)
    monkeypatch.setattr(
        expert_training, "_math_policy", lambda stack: stack.callback(released.append, 1)
    )
    capability(8, 6)
    compute = _compute("fused_nf4", device="cuda:0", call_budget_bytes=4096)
    assert (compute.gemm.backend, compute.gemm.call_budget_bytes) == ("hybrid_wmma", 4096)
    assert compute.packed and compute.reference_policy
    compute.close()
    assert released == [1]


def test_other_fused_geometries_use_triton_and_leave_the_policy_alone(capability, monkeypatch):
    monkeypatch.setattr(expert_training, "find_spec", lambda name: object())
    monkeypatch.setattr(
        expert_training, "_math_policy", lambda stack: pytest.fail("policy was changed")
    )
    small = {"gate_up": (64, 32), "down": (32, 32)}
    compute = _compute("fused_nf4", device="cuda:0", shapes=small)
    assert compute.gemm.backend == "triton" and not compute.reference_policy
    with pytest.raises(ValueError, match="32-aligned"):
        _compute("fused_nf4", device="cuda:0", shapes={"gate_up": (64, 40), "down": (32, 32)})


@pytest.mark.parametrize("backend", ["grouped", "triton"])
def test_only_the_triton_backend_uses_the_fused_activation(monkeypatch, backend):
    import torch

    from soup_cli.utils import expert_group_activation

    budgets = []
    act = torch.nn.SiLU()

    def fused(matrix, *, output_budget_bytes):
        budgets.append(output_budget_bytes)
        gate, up = matrix.chunk(2, dim=-1)
        return act(gate) * up

    monkeypatch.setattr(expert_group_activation, "fused_swiglu", fused)
    compute = _compute("grouped", activation_budget_bytes=4096)
    compute.options = compute.options.model_copy(update={"backend": backend})
    torch.manual_seed(1)
    states, gate_up, down = torch.randn(3, 8), torch.randn(12, 8), torch.randn(8, 6)
    (output,) = compute.forward([states], [(gate_up, down)], act)
    gate, up = (states @ gate_up.T).chunk(2, dim=-1)
    torch.testing.assert_close(output, (act(gate) * up) @ down.T)
    assert budgets == ([4096] if backend == "triton" else [])
