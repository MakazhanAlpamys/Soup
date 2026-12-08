"""Bounds, refusals and call descriptors of the grouped expert GEMM, without a GPU."""

from __future__ import annotations

import contextlib
import ctypes
import threading
from types import SimpleNamespace

import pytest

from soup_cli.utils import expert_group_gemm
from soup_cli.utils.expert_group_gemm import (
    GroupedGemm,
    column_major_problem,
    plan_grouped_linear,
)


@pytest.mark.parametrize("cutoff", [0, 17, 64, True, 16.0, "16"])
def test_the_native_row_cutoff_is_16_or_128(cutoff):
    for valid in (16, 128):
        assert plan_grouped_linear([(1, 32, 32)], native_olmoe_rows_max=valid)
    with pytest.raises(ValueError, match="native row policy must be 16 or 128"):
        plan_grouped_linear([(1, 32, 32)], native_olmoe_rows_max=cutoff)


@pytest.mark.parametrize("boundary", [16, 2**31, True, 17.0])
def test_the_large_row_boundary_lies_above_the_cutoff(boundary):
    for valid in (17, 2**31 - 1, None):
        assert plan_grouped_linear([(1, 32, 32)], native_olmoe_rows_from=valid)
    with pytest.raises(ValueError, match="boundary must exceed the small-row cutoff"):
        plan_grouped_linear([(1, 32, 32)], native_olmoe_rows_from=boundary)


@pytest.mark.parametrize("count", [0, 5])
def test_a_call_holds_one_to_four_matrices(count):
    for valid in (1, 4):
        assert plan_grouped_linear([(20, 32, 32)] * valid)["grouped_matrices"] == valid
    with pytest.raises(ValueError, match="1 through 4 matrix triples required"):
        plan_grouped_linear([(20, 32, 32)] * count)


@pytest.mark.parametrize(
    "shape",
    [(-1, 32, 32), (2**31, 32, 32), (True, 32, 32), (1, 0, 32), (1, 32, 0), (1, 64, 32)],
)
def test_a_shape_outside_the_supported_set_is_refused(shape):
    with pytest.raises(ValueError, match="unsupported grouped GEMM shape"):
        plan_grouped_linear([shape])


def test_the_supported_set_can_be_replaced():
    assert plan_grouped_linear([(1, 64, 32)], supported_shapes={(64, 32)})
    with pytest.raises(ValueError, match="unsupported grouped GEMM shape"):
        plan_grouped_linear([(1, 32, 32)], supported_shapes={(64, 32)})


def test_rows_select_the_native_or_the_grouped_path():
    def paths(rows, inner=2048, **kwargs):
        plan = plan_grouped_linear([(rows, inner, inner)], **kwargs)
        return plan["native_matrices"], plan["grouped_matrices"]

    assert paths(0) == (0, 0)
    assert [paths(rows) for rows in (1, 16, 17)] == [(1, 0), (1, 0), (0, 1)]
    wide = {"native_olmoe_rows_max": 128, "native_olmoe_rows_from": 512}
    assert [paths(rows, **wide) for rows in (128, 129, 511, 512)] == [
        (1, 0), (0, 1), (0, 1), (1, 0),
    ]
    # a small projection keeps the cutoff of 16 and has no large-row boundary
    assert [paths(rows, 32, **wide) for rows in (16, 17, 512)] == [(1, 0), (0, 1), (0, 1)]


def test_the_call_bound_adds_pointer_arrays_only_for_grouped_matrices():
    grouped = plan_grouped_linear([(17, 32, 32), (3, 32, 32)])
    assert grouped["output_bytes"] == 1536 + 512
    assert (grouped["pointer_bytes"], grouped["call_bytes"]) == (1536, 3584)
    native = plan_grouped_linear([(3, 32, 32)])
    assert (native["pointer_bytes"], native["call_bytes"]) == (0, 512)


def _policy(monkeypatch, *, library="_BlasBackend.Cublaslt", reduction=False, split=False):
    import torch

    cuda = SimpleNamespace(
        preferred_blas_library=lambda: library,
        matmul=SimpleNamespace(
            allow_bf16_reduced_precision_reduction=reduction,
            allow_bf16_reduced_precision_reduction_split_k=split,
        ),
    )
    monkeypatch.setattr(torch.backends, "cuda", cuda)


@pytest.mark.parametrize(
    "wrong", [{"library": "_BlasBackend.Cublas"}, {"reduction": True}, {"split": True}]
)
def test_the_reference_policy_is_cublaslt_without_reduced_reductions(monkeypatch, wrong):
    _policy(monkeypatch)
    expert_group_gemm.require_reference_policy()
    _policy(monkeypatch, **wrong)
    with pytest.raises(ValueError, match="requires caller-selected cuBLASLt and BF16"):
        expert_group_gemm.require_reference_policy()


@pytest.mark.parametrize("dims", [(0, 1, 1), (1, 2**31, 1), (1, 1, 1.0), (True, 1, 1)])
def test_a_problem_needs_nonempty_32_bit_dimensions(dims):
    assert column_major_problem(5, 64, 32) == {
        "transa": 1, "transb": 0, "m": 32, "n": 5, "k": 64,
        "lda": 64, "ldb": 64, "ldc": 32, "group_size": 1,
    }
    with pytest.raises(ValueError, match="nonempty 32-bit matrix dimensions required"):
        column_major_problem(*dims)


def _write_maps(path, *libraries):
    """A process map: one code and one data row per library, and rows without a file."""
    rows = ["7f00-7f01 rw-p 00000000 00:00 0", "7f02-7f03 rw-p 00000000 00:00 0 [heap]"]
    for library in libraries:
        name = library.as_posix()
        rows += [f"7f10-7f11 {mode} 00000000 08:01 42   {name}" for mode in ("r-xp", "rw-p")]
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A Linux CUDA host that satisfies every check before the library is opened."""
    import torch

    library = (tmp_path / "libcublas.so.12").resolve()
    library.write_bytes(b"")
    maps = tmp_path / "maps"
    _write_maps(maps, library)
    monkeypatch.setattr(expert_group_gemm, "_MAPS", maps)
    state = SimpleNamespace(library=library, maps=maps, capability=(8, 0), bf16=True, opened=[])
    _policy(monkeypatch)
    monkeypatch.setattr(expert_group_gemm.sys, "platform", "linux")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: state.bf16)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: state.capability)

    def opened(path):
        state.opened.append(path)
        raise OSError("opened")

    monkeypatch.setattr(expert_group_gemm.ctypes, "CDLL", opened)
    return state


def _refused(host, message, *, budget=1024, **kwargs):
    with pytest.raises(ValueError, match=message):
        GroupedGemm(call_budget_bytes=budget, **kwargs)
    assert host.opened == []


def test_a_valid_setup_reaches_the_library(host):
    with pytest.raises(OSError, match="opened"):
        GroupedGemm(call_budget_bytes=1024)
    assert host.opened == [str(host.library)]


@pytest.mark.parametrize("budget", [0, True, 1.0])
def test_the_call_budget_is_a_positive_integer(host, budget):
    _refused(host, "positive integer call budget required", budget=budget)


def test_the_process_policy_is_checked_before_the_library(host, monkeypatch):
    _policy(monkeypatch, split=True)
    _refused(host, "requires caller-selected cuBLASLt")


@pytest.mark.parametrize("name", [
    "libcublas.so.12", "libcublas.so.13", "libcublas.so.12.1.105", "lib cublas/libcublas.so.13",
])
def test_the_library_is_the_one_the_process_maps(host, tmp_path, name):
    library = (tmp_path / "torch" / name).resolve()
    library.parent.mkdir(parents=True)
    library.write_bytes(b"")
    _write_maps(host.maps, library)
    assert expert_group_gemm.loaded_cublas() == library


@pytest.mark.parametrize("name", [
    "libcublas.so.11", "libcublas.so.14", "libcublas.so", "libcublasLt.so.13",
    "xlibcublas.so.13", "libcublas.so.13.bak", "libcublas.so.13 (deleted)", "libcublasXso.13",
])
def test_another_mapped_file_is_not_the_library(host, tmp_path, name):
    _write_maps(host.maps, tmp_path / name)
    _refused(host, "one cuBLAS 12/13 library loaded by PyTorch; found 0")


def test_a_library_that_is_only_on_disk_is_never_loaded(host):
    assert host.library.is_file()
    _write_maps(host.maps)
    _refused(host, "one cuBLAS 12/13 library loaded by PyTorch; found 0")


def test_two_mapped_libraries_are_ambiguous(host, tmp_path):
    _write_maps(host.maps, host.library, tmp_path / "other" / "libcublas.so.13")
    _refused(host, "one cuBLAS 12/13 library loaded by PyTorch; found 2")


def test_the_grouped_gemm_is_linux_only(host, monkeypatch):
    monkeypatch.setattr(expert_group_gemm.sys, "platform", "win32")
    _refused(host, "grouped GEMM needs Linux")


def test_no_setting_names_the_library(host, monkeypatch):
    from soup_cli.config.schema import ExpertStreamConfig

    assert not [name for name in ExpertStreamConfig.model_fields if "librar" in name]
    with pytest.raises(ValueError, match="cublas_library"):
        ExpertStreamConfig(cublas_library=str(host.library))
    with pytest.raises(TypeError):
        GroupedGemm(host.library, call_budget_bytes=1024)
    assert host.opened == []


@pytest.mark.parametrize("change", [{"bf16": False}, {"capability": (7, 5)}])
def test_the_gpu_needs_native_bf16(host, change):
    vars(host).update(change)
    _refused(host, r"native BF16 sm_80\+ required")


def test_the_row_policy_is_checked_before_the_library(host):
    _refused(host, "native row policy must be 16 or 128", native_olmoe_rows_max=17)


class _Library:
    """Records the calls; a name in ``fail`` returns a non-zero status."""

    def __init__(self, fail=()):
        self.fail, self.calls, self.problem = set(fail), [], None

    def __getattr__(self, name):
        def call(*args):
            self.calls.append(name)
            if name == "cublasGemmGroupedBatchedEx":
                self.problem = args
            return 7 if name in self.fail else 0

        return call


@pytest.fixture
def gemm(monkeypatch):
    """The call path on CPU tensors: only the library and the CUDA stream are replaced."""
    import torch

    _policy(monkeypatch)
    waits = []
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device: SimpleNamespace(cuda_stream=None)
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: waits.append(1))
    value = object.__new__(GroupedGemm)
    value.device = torch.device("cpu")
    value.native_olmoe_rows_max, value.native_olmoe_rows_from = 16, None
    value.supported_shapes, value.call_budget_bytes = {(32, 16)}, 2**20
    value.calls = value.grouped_matrices = value.native_matrices = 0
    value._poisoned, value._lock, value.waits = False, threading.Lock(), waits
    value.lib, value.handle = _Library(), ctypes.c_void_p(1)
    value.workspace = torch.empty(64, dtype=torch.uint8)
    value.version = 120000
    return value


def _aligned(shape, **kwargs):
    import torch

    kwargs.setdefault("dtype", torch.bfloat16)
    return torch.ones(shape, **kwargs)


def _pair(rows):
    return _aligned((rows, 32)), _aligned((16, 32))


def test_small_rows_multiply_natively_and_large_rows_go_to_the_library(gemm):
    import torch

    pairs = [_pair(16), _pair(17), _pair(0), _pair(40)]
    outputs = gemm.linear([hidden for hidden, _ in pairs], [weight for _, weight in pairs])
    assert torch.equal(outputs[0], torch.full((16, 16), 32, dtype=torch.bfloat16))
    assert [tuple(output.shape) for output in outputs] == [(16, 16), (17, 16), (0, 16), (40, 16)]
    assert gemm.lib.calls == [
        "cublasSetStream_v2", "cublasSetWorkspace_v2", "cublasGemmGroupedBatchedEx",
    ]
    problem = gemm.lib.problem
    assert [list(problem[i]) for i in (1, 2, 3, 4, 5, 9, 12, 16)] == [
        [1, 1], [0, 0], [16, 16], [17, 40], [32, 32], [32, 32], [32, 32], [16, 16],
    ]
    assert (list(problem[6]), list(problem[13])) == ([1.0, 1.0], [0.0, 0.0])
    assert problem[17] == 2 and list(problem[18]) == [1, 1]
    stats = gemm.stats()
    assert (stats["calls"], stats["grouped_matrices"], stats["native_matrices"]) == (1, 2, 1)
    assert len(gemm.waits) == 1


def test_native_only_and_empty_calls_do_not_use_the_library(gemm):
    gemm.linear([_pair(3)[0]], [_pair(3)[1]])
    assert len(gemm.waits) == 1
    gemm.linear([_pair(0)[0]], [_pair(0)[1]])
    assert gemm.lib.calls == [] and len(gemm.waits) == 1


def test_the_large_row_boundary_returns_to_the_native_path(gemm):
    gemm.supported_shapes = {(1024, 16)}
    gemm.native_olmoe_rows_from = 20

    def run(rows):
        gemm.lib.calls.clear()
        gemm.linear([_aligned((rows, 1024))], [_aligned((16, 1024))])
        return bool(gemm.lib.calls)

    assert [run(rows) for rows in (16, 17, 19, 20)] == [False, True, True, False]
    gemm.native_olmoe_rows_from, gemm.native_olmoe_rows_max = None, 128
    assert [run(rows) for rows in (128, 129)] == [False, True]


@pytest.mark.parametrize("count", [(0, 0), (5, 5), (1, 2)])
def test_a_call_needs_matching_pairs(gemm, count):
    hidden, weight = _pair(17)
    with pytest.raises(ValueError, match="live handle and 1 through 4 input/weight pairs"):
        gemm.linear([hidden] * count[0], [weight] * count[1])


@pytest.mark.parametrize("which", ["hidden", "weight"])
def test_matrices_are_two_dimensional(gemm, which):
    hidden, weight = _pair(17)
    if which == "hidden":
        hidden = hidden[0]
    else:
        weight = weight[0]
    with pytest.raises(ValueError, match="matrices must be two-dimensional"):
        gemm.linear([hidden], [weight])


def test_the_call_budget_is_inclusive(gemm):
    hidden, weight = _pair(17)
    gemm.call_budget_bytes = plan_grouped_linear(
        [(17, 32, 16)], supported_shapes={(32, 16)}
    )["call_bytes"]
    gemm.linear([hidden], [weight])
    gemm.call_budget_bytes -= 1
    with pytest.raises(ValueError, match="output/metadata exceeds call budget"):
        gemm.linear([hidden], [weight])


@pytest.mark.parametrize(
    "case", ["columns", "hidden dtype", "weight dtype", "strided", "gradient", "unaligned"]
)
def test_only_contiguous_aligned_frozen_bf16_pairs_are_taken(gemm, case):
    import torch

    hidden, weight = _pair(17)
    if case == "columns":
        hidden = _aligned((17, 16))
    elif case == "hidden dtype":
        hidden = hidden.half()
    elif case == "weight dtype":
        weight = weight.half()
    elif case == "strided":
        weight = _aligned((32, 16)).T
    elif case == "gradient":
        weight.requires_grad_(True)
    else:
        hidden = _aligned((17 * 32 + 1,))[1:].reshape(17, 32)
        assert hidden.is_contiguous() and hidden.data_ptr() % 16
    with pytest.raises(ValueError, match="contiguous aligned non-autograd CUDA BF16 pairs"):
        gemm.linear([hidden], [weight])
    assert gemm.lib.calls == [] and torch.is_tensor(weight)


@pytest.mark.parametrize(
    ("function", "operation"),
    [
        ("cublasSetStream_v2", "stream"),
        ("cublasSetWorkspace_v2", "workspace"),
        ("cublasGemmGroupedBatchedEx", "grouped GEMM"),
    ],
)
def test_a_library_status_is_raised_after_the_wait(gemm, function, operation):
    gemm.lib = _Library({function})
    hidden, weight = _pair(17)
    with pytest.raises(RuntimeError, match=f"cuBLAS {operation} returned status 7"):
        gemm.linear([hidden], [weight])
    assert len(gemm.waits) == 1 and gemm.calls == 0
    assert not gemm._lock.locked()


def test_an_unknown_completion_retires_the_object(gemm, monkeypatch):
    import torch

    def fail(device):
        raise RuntimeError("wait failed")

    hidden, weight = _pair(17)
    with monkeypatch.context() as patch:
        patch.setattr(torch.cuda, "synchronize", fail)
        with pytest.raises(RuntimeError, match="wait failed"):
            gemm.linear([hidden], [weight])
    with pytest.raises(RuntimeError, match="closed or completion is unknown"):
        gemm.linear([hidden], [weight])


def test_an_active_object_refuses_a_second_use(gemm):
    hidden, weight = _pair(17)
    with gemm._lock:
        with pytest.raises(RuntimeError, match="grouped GEMM is already active"):
            gemm.linear([hidden], [weight])
        with pytest.raises(RuntimeError, match="cannot close an active grouped cuBLAS GEMM"):
            gemm.close()
    gemm.linear([hidden], [weight])


def test_close_destroys_the_handle_once(gemm):
    hidden, weight = _pair(17)
    outputs, launch, _plan = gemm._prepare([hidden], [weight])
    gemm.close()
    gemm.close()
    assert gemm.lib.calls == ["cublasDestroy_v2"]
    assert gemm.workspace is None and gemm.stats()["closed"] is True
    with pytest.raises(RuntimeError, match="grouped cuBLAS GEMM is closed"):
        launch()
    with pytest.raises(RuntimeError, match="closed or completion is unknown"):
        gemm.linear([hidden], [weight])
    with pytest.raises(ValueError, match="live handle"):
        gemm._prepare([hidden], [weight])
    assert len(outputs) == 1


def test_a_failed_destroy_is_raised(gemm):
    gemm.lib = _Library({"cublasDestroy_v2"})
    with pytest.raises(RuntimeError, match="cuBLAS destroy returned status 7"):
        gemm.close()
    assert gemm.handle


@pytest.mark.parametrize("values", [(True, 8), (-1, 8), (1, 0), (1, 8.0)])
def test_the_activation_plan_refuses_invalid_sizes(values):
    from soup_cli.utils.expert_group_activation import plan_swiglu

    plan = plan_swiglu(3, 64)
    assert (plan["input_bytes"], plan["output_bytes"]) == (1024, 512)
    assert plan["fused_live_bytes"] == 1536 and plan["eager_live_bytes"] == 2048
    with pytest.raises(ValueError, match="nonnegative rows and positive intermediate"):
        plan_swiglu(*values)


@pytest.mark.parametrize("budget", [0, True, 1.0])
def test_the_activation_budget_is_a_positive_integer(budget):
    from soup_cli.utils.expert_group_activation import fused_swiglu

    with pytest.raises(ValueError, match="positive integer output budget required"):
        fused_swiglu(_aligned((2, 4)), output_budget_bytes=budget)


@pytest.mark.parametrize("case", ["list", "vector", "empty", "odd", "dtype", "strided"])
def test_the_activation_takes_a_contiguous_bf16_matrix(case):
    from soup_cli.utils.expert_group_activation import fused_swiglu

    matrix = {
        "list": [[1.0, 2.0]],
        "vector": _aligned((4,)),
        "empty": _aligned((2, 0)),
        "odd": _aligned((2, 3)),
        "dtype": _aligned((2, 4)).half(),
        "strided": _aligned((4, 2)).T,
    }[case]
    with pytest.raises(ValueError, match="contiguous two-dimensional BF16 gate/up matrix"):
        fused_swiglu(matrix, output_budget_bytes=1024)


def test_the_activation_requires_cuda():
    from soup_cli.utils.expert_group_activation import fused_swiglu

    with pytest.raises(ValueError, match="Triton SwiGLU requires CUDA"):
        fused_swiglu(_aligned((2, 4)), output_budget_bytes=1024)


@pytest.mark.gpu(reason="the fused activation kernel requires CUDA")
def test_cuda_activation_equals_the_native_pointwise_operations():
    import torch

    pytest.importorskip("triton")
    # The gpu marker gates CUDA presence; this only checks for native BF16.
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native CUDA BF16")
    from soup_cli.utils.expert_group_activation import fused_swiglu, plan_swiglu

    torch.manual_seed(5)
    matrix = torch.randn(37, 2 * 24, dtype=torch.bfloat16, device="cuda") * 4
    gate, up = matrix.chunk(2, dim=-1)
    expected = torch.nn.functional.silu(gate) * up
    budget = plan_swiglu(37, 24)["output_bytes"]
    with torch.no_grad():
        for _ in range(2):
            assert torch.equal(fused_swiglu(matrix, output_budget_bytes=budget), expected)
        empty = fused_swiglu(matrix[:0], output_budget_bytes=budget)
        assert empty.shape == (0, 24) and empty.dtype == torch.bfloat16
        with pytest.raises(ValueError, match="SwiGLU output exceeds declared budget"):
            fused_swiglu(matrix, output_budget_bytes=budget - 1)
        with pytest.raises(ValueError, match="forward-only and requires no_grad"):
            fused_swiglu(matrix.clone().requires_grad_(True), output_budget_bytes=budget)
    with pytest.raises(ValueError, match="forward-only and requires no_grad"):
        fused_swiglu(matrix, output_budget_bytes=budget)


@pytest.mark.gpu(reason="the grouped NF4 restore kernel requires CUDA")
@pytest.mark.parametrize("nested", [False, True])
def test_cuda_group_restore_equals_the_per_expert_restore(tmp_path, nested):
    import torch

    pytest.importorskip("triton")
    pytest.importorskip("bitsandbytes")
    # The gpu marker gates CUDA presence; this only checks for native BF16.
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native CUDA BF16")
    from soup_cli.utils.expert_shard import ExpertShardReader, write_expert_shard
    from soup_cli.utils.expert_stream import ExpertBufferPool
    from soup_cli.utils.layer_shard import NF4_CODE_KEY, NF4_NESTED_CODE_KEY

    device = f"cuda:{torch.cuda.current_device()}"
    torch.manual_seed(17)
    path = str(tmp_path / "experts.safetensors")
    pairs = [
        (torch.randn(64, 32, dtype=torch.bfloat16) / 16,
         torch.randn(32, 32, dtype=torch.bfloat16) / 16)
        for _ in range(3)
    ]
    info = write_expert_shard(path, iter(pairs), quantise=True, double_quant=nested, device=device)
    reader = ExpertShardReader(
        path, count=info.count, shapes=info.shapes, quant_specs=info.quant_specs, dtype="bfloat16",
    )
    codes = {NF4_CODE_KEY: info.codes[0]}
    if nested:
        codes[NF4_NESTED_CODE_KEY] = info.codes[1]

    def pool(**kwargs):
        return ExpertBufferPool(
            reader, device=device, dtype=reader.dtype, codes=codes, weight_budget_bytes=2**24,
            **kwargs,
        )

    single, group = pool(), pool(group_width=3)
    group.group_compute = SimpleNamespace(
        gemm=object(), check_reference_policy=lambda: None, close=lambda: None,
    )
    try:
        expected = []
        for expert in range(3):
            with single.lease(reader, expert) as pair:
                expected.append([value.clone() for value in pair])
        for experts in ((0, 1, 2), (0, 2), (1,)):
            with group.lease_group(
                reader, experts, phase=None, layer_idx=None, read_bytes=[],
            ) as leased:
                for expert, pair in zip(experts, leased):
                    for value, reference in zip(pair, expected[expert]):
                        assert torch.equal(value, reference)
        assert float(expected[0][0].abs().sum()) > 0
    finally:
        single.close()
        group.close()
        reader.close()
