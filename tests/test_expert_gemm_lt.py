"""Selection, toolchain failures and segmented dispatch without a CUDA build."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_l2l_mbr import MBR, PREREQUISITES, _load

MODE = "lt_fused"
FIELD = "training.stream_expert_gemm='lt_fused'"


def test_lt_selection_is_opt_in_and_recorded(tmp_path, monkeypatch):
    from soup_cli.utils.l2l_recipe import resolve_l2l_recipe

    monkeypatch.chdir(tmp_path)
    options = {**PREREQUISITES, MBR: True}
    assert resolve_l2l_recipe(_load(**options)).expert_gemm == "native"
    training = _load(**options, stream_expert_gemm=MODE)
    assert resolve_l2l_recipe(training).expert_gemm == MODE
    assert training.stream_expert_gemm_strict is None
    assert _load(
        **options, stream_expert_gemm=MODE, stream_expert_gemm_strict=False,
    ).stream_expert_gemm_strict is False


@pytest.mark.parametrize(
    "override", [{"l2l": False}, {"stream_expert_layout": "fused"}, {MBR: False}],
)
def test_lt_requires_segmented_training(override):
    options = {**PREREQUISITES, MBR: True, "stream_expert_gemm": MODE, **override}
    with pytest.raises(ValueError) as error:
        _load(**options)
    assert str(error.value) == (
        f": Value error, {FIELD} requires training.l2l=true, "
        "training.stream_expert_layout='per_expert' and training.l2l_route_preserving_mbr=true"
    )


def test_lt_refuses_the_alternate_group_compute_backend():
    with pytest.raises(ValueError) as error:
        _load(**PREREQUISITES, **{MBR: True}, stream_expert_gemm=MODE, stream_experts={})
    assert str(error.value) == (
        f": Value error, {FIELD} requires training.stream_experts to be unset"
    )


@pytest.mark.parametrize("strict", [True, False])
def test_strict_option_requires_lt(strict):
    with pytest.raises(ValueError) as error:
        _load(**PREREQUISITES, **{MBR: True}, stream_expert_gemm_strict=strict)
    assert str(error.value) == (
        ": Value error, training.stream_expert_gemm_strict requires " + FIELD
    )


def test_strict_option_refuses_an_integer():
    with pytest.raises(ValueError, match="Input should be a valid boolean"):
        _load(
            **PREREQUISITES, **{MBR: True}, stream_expert_gemm=MODE,
            stream_expert_gemm_strict=0,
        )


@pytest.mark.parametrize(
    "device,available,capability,version,message",
    [
        ("cpu", True, (8, 0), "2.14.1", "requires a CUDA device"),
        ("cuda:1", False, (8, 0), "2.14.1", "requires a CUDA device"),
        ("cuda:1", True, (7, 5), "2.14.1", "requires CUDA sm_80 or newer (found sm_75)"),
        ("cuda:1", True, (8, 0), "2.15.0", "requires PyTorch 2.14.x (found 2.15.0)"),
        ("cuda:1", True, (8, 0), "2.14.1+cu130", None),
    ],
)
def test_lt_environment_gate(monkeypatch, device, available, capability, version, message):
    torch = pytest.importorskip("torch")
    from soup_cli.utils.expert_gemm_lt import ExactGemmUnavailableError, check_supported

    def get_capability(target):
        assert str(target) == device
        return capability

    monkeypatch.setattr(torch, "__version__", version)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "get_device_capability", get_capability)
    if message is None:
        check_supported(device)
    else:
        with pytest.raises(ExactGemmUnavailableError) as error:
            check_supported(device)
        assert str(error.value) == f"{FIELD} {message}"


def test_lt_training_launch_refuses_cpu_before_model_setup():
    pytest.importorskip("torch")
    from soup_cli.trainer.stream_setup import StreamingSetupMixin
    from soup_cli.utils.expert_gemm_lt import ExactGemmUnavailableError

    training = _load(**PREREQUISITES, **{MBR: True}, stream_expert_gemm=MODE)
    with pytest.raises(ExactGemmUnavailableError) as error:
        StreamingSetupMixin._setup_streaming_transformers(
            SimpleNamespace(device="cpu"), None, training,
        )
    assert str(error.value) == f"{FIELD} requires a CUDA device"


@pytest.mark.parametrize(
    "missing,message",
    [
        ("compiler", "no C++ compiler found"),
        ("ninja", "Ninja is required"),
        ("nvcc", "nvcc was not found"),
        ("headers", "CUDA headers are missing: cublasLt.h"),
    ],
)
def test_strict_build_names_the_missing_tool(monkeypatch, tmp_path, missing, message):
    from soup_cli.utils import expert_gemm_lt as lt

    cpp = SimpleNamespace(
        get_cxx_compiler=lambda: "c++", is_ninja_available=lambda: missing != "ninja",
        CUDA_HOME=None,
    )
    monkeypatch.setattr(lt.shutil, "which", lambda _: None if missing == "compiler" else "c++")
    monkeypatch.setattr(lt, "_cuda_roots", lambda _: (tmp_path,))
    (tmp_path / "bin").mkdir()
    if missing != "nvcc":
        (tmp_path / "bin" / lt.NVCC).touch()
    monkeypatch.setattr(
        lt, "_build_extension",
        lambda device, kernels: lt._build_spec(cpp, "13.0", kernels=kernels),
    )
    with pytest.raises(lt.ExactGemmUnavailableError) as error:
        lt.load_extension("cuda:0", strict=True)
    assert str(error.value) == f"{FIELD} extension build failed: {message}"


def test_cuda_major_mismatch_is_refused_before_jit(monkeypatch, tmp_path):
    from soup_cli.utils import expert_gemm_lt as lt

    cpp = SimpleNamespace(get_cxx_compiler=lambda: "c++", is_ninja_available=lambda: True)
    monkeypatch.setattr(lt.shutil, "which", lambda _: "c++")
    monkeypatch.setattr(lt, "_cuda_roots", lambda _: (tmp_path,))
    include = tmp_path / "include"
    include.mkdir()
    for name in ("cublasLt.h", "cuda_runtime.h", "cuda.h"):
        (include / name).touch()
    (include / "cublas_api.h").write_text("#define CUBLAS_VER_MAJOR 12\n", encoding="utf-8")
    with pytest.raises(RuntimeError) as error:
        lt._build_spec(cpp, "13.0", kernels=False)
    assert str(error.value) == "CUDA headers (cublas_api.h) do not match PyTorch CUDA 13.0"


@pytest.mark.parametrize("aten_available", [True, False])
def test_non_strict_build_warns_once_and_caches_its_fallback(
    monkeypatch, capsys, aten_available,
):
    from soup_cli.utils import expert_gemm_lt as lt
    from tests.conftest import strip_ansi

    attempts = []
    backend = object()

    def build(device, kernels):
        assert device == "cuda:0"
        attempts.append(kernels)
        if kernels or not aten_available:
            raise RuntimeError("nvcc was not found" if kernels else "Ninja is required")
        return backend

    monkeypatch.setattr(lt, "_build_extension", build)
    runtime = lt.FusedExpert("cuda:0", strict=False)
    assert runtime.backend() is runtime.backend() is (backend if aten_available else None)
    assert attempts == [True, False]
    warning = strip_ansi(capsys.readouterr().err).replace("\n", " ").strip()
    expected = (
        "using the ATen CUDA extension" if aten_available else
        "using native segmented GEMMs (ATen extension build failed: Ninja is required)"
    )
    assert warning == f"Warning: {FIELD} extension build failed: nvcc was not found; {expected}"


def test_installed_native_sources_are_located_next_to_loader():
    from soup_cli.utils import expert_gemm_lt as lt

    assert lt.SOURCE_DIR == Path(lt.__file__).parent
    assert lt._sources(kernels=True) == [
        str(lt.SOURCE_DIR / "expert_gemm_lt.cpp"), str(lt.SOURCE_DIR / "expert_gemm_lt.cu"),
    ]


def test_jit_module_cache_keys_include_target_arch(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from torch.utils import cpp_extension

    from soup_cli.utils import expert_gemm_lt as lt

    runtime = tmp_path / "libcudart.so"
    runtime.touch()
    spec = lt.BuildSpec(tmp_path, [], runtime, runtime)
    loads = []

    def load(**options):
        loads.append((options["name"], lt.os.environ["TORCH_CUDA_ARCH_LIST"]))
        return SimpleNamespace(ExpertContext=object)

    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.setattr(lt, "_build_spec", lambda *args, **kwargs: spec)
    monkeypatch.setattr(cpp_extension, "load", load)
    capabilities = {"cuda:0": (8, 0), "cuda:1": (9, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", capabilities.__getitem__)
    previous_home = cpp_extension.CUDA_HOME
    lt._build_extension("cuda:0", kernels=True)
    lt._build_extension("cuda:1", kernels=True)
    assert loads[0][0] != loads[1][0]
    assert [arch for _, arch in loads] == ["8.0", "9.0"]
    assert "TORCH_CUDA_ARCH_LIST" not in lt.os.environ
    assert cpp_extension.CUDA_HOME == previous_home


def test_lt_visit_limit_and_projection_alignment():
    from soup_cli.utils import expert_gemm_lt as lt

    gate_up = SimpleNamespace(shape=(256, 384))
    down = SimpleNamespace(shape=(384, 128))
    assert lt.visit_supported((63, 65), gate_up, down)
    assert not lt.visit_supported((64, 65), gate_up, down)
    with pytest.raises(lt.ExactGemmUnavailableError) as error:
        lt.visit_supported((4,), gate_up, SimpleNamespace(shape=(384, 129)))
    assert str(error.value) == (
        f"{FIELD} requires projection widths aligned to 128 BF16 values (256 bytes); "
        "found expert intermediate size=129"
    )


def test_lt_algorithm_lookup_reuses_exact_matches_and_caches_refusals():
    torch = pytest.importorskip("torch")
    from soup_cli.utils.expert_gemm_lt import AlgoTable

    queries = []

    def candidates(x, w, transposed):
        queries.append(x.shape[0])
        return [torch.tensor([1]), torch.tensor([2])]

    def matmul(x, w, transposed, algo):
        result = x @ w.T
        return result if algo.item() == 2 and len(x) != 5 else result + 1

    table = AlgoTable(SimpleNamespace(heuristics=candidates, matmul=matmul))
    w = torch.ones(2, 3, dtype=torch.bfloat16)
    rng_state = torch.random.get_rng_state()
    for rows in (3, 4, 5, 5):
        match = table.lookup(torch.ones(rows, 3, dtype=w.dtype), w, True)
        assert (None if match is None else match.item()) == (2 if rows != 5 else None)
    assert queries == [3, 5]
    assert torch.equal(torch.random.get_rng_state(), rng_state)


@pytest.mark.parametrize("use_extension", [True, False])
def test_streamed_lt_preserves_segment_order_and_replay_geometry(
    tmp_path, use_extension,
):
    torch = pytest.importorskip("torch")
    from soup_cli.utils.direct_expert_backward import expert_vjp
    from tests.test_streamed_experts_pool import _experts, _inputs, _store, _streamed

    visits = []

    class FakeExpert:
        def prepare(self, hidden, gate_up, down, counts):
            visits.append((counts, hidden[:, 0].tolist()))
            return self if use_extension else None

        def expert_forward(self, hidden, weights, gate_up, down, counts):
            return torch.cat([
                (torch.nn.functional.silu(gate) * up) @ down.T * routing
                for rows, routing in zip(hidden.split(counts), weights.split(counts))
                for gate, up in [(rows @ gate_up.T).chunk(2, dim=-1)]
            ])

        def expert_backward(self, hidden, weights, gate_up, down, grad, counts, dx, dw):
            pairs = [expert_vjp(rows, routing, gate_up, down, grad_rows,
                                need_hidden=dx, need_weights=dw)
                     for rows, routing, grad_rows in
                     zip(hidden.split(counts), weights.split(counts), grad.split(counts))]
            return tuple(torch.cat(part) for part in zip(*pairs))

    module = _experts()
    reader, pool = _store(tmp_path, module)
    try:
        common = dict(two_reads=True, grouped_expert_routes=True)
        segmented = _streamed(module, reader, pool, expert_gemm="segmented", **common)
        lt = _streamed(module, reader, pool, expert_gemm=MODE, expert_lt=FakeExpert(), **common)
        hidden, _, weights, grad = _inputs(tokens=6, top_k=2)
        hidden[:, 0] = torch.arange(6)
        hidden.requires_grad_(True)
        weights.requires_grad_(True)
        # The expert's top-k-major rows cross the micro-batch boundary before sorting.
        indices = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]])
        expected = segmented(hidden, indices, weights, group_sizes=(2, 4))
        actual = lt(hidden, indices, weights, group_sizes=(2, 4))
        later = lt(hidden, indices, weights, group_sizes=(3, 3))
        assert torch.equal(actual, expected)
        assert all(torch.equal(a, b) for a, b in zip(
            torch.autograd.grad(actual, (hidden, weights), grad),
            torch.autograd.grad(expected, (hidden, weights), grad),
        ))
        assert visits[:2] == [((2, 4), [0, 1, 2, 4, 3, 5]), ((2, 4), [1, 0, 3, 5, 2, 4])]
        assert [counts for counts, _ in visits[2:]] == [(3, 3)] * 2 + [(2, 4)] * 2
        assert later.shape == actual.shape
    finally:
        pool.close()
        reader.close()
