"""Build and compare the fused expert with the native segmented forward and VJP."""

import pytest

torch = pytest.importorskip("torch")
pytestmark = pytest.mark.gpu


def _bits(tensor):
    return tensor.contiguous().view(torch.int32 if tensor.dtype == torch.float32 else torch.int16)


def _require_build_tools():
    """Skip only when a build tool is absent; a failed compile still fails the test."""
    from torch.utils import cpp_extension

    from soup_cli.utils.expert_gemm_lt import _build_spec

    absent = ("no C++ compiler found", "Ninja is required", "nvcc was not found")
    try:
        _build_spec(cpp_extension, str(torch.version.cuda), kernels=True)
    except RuntimeError as exc:
        if str(exc) in absent:
            pytest.skip(f"lt_fused needs a local CUDA build: {exc}")
        raise


@pytest.fixture
def runtime():
    from soup_cli.utils.expert_gemm_lt import FusedExpert, check_supported

    if torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("lt_fused needs CUDA sm_80 or newer")
    if torch.__version__.split(".")[:2] != ["2", "14"]:
        pytest.skip("lt_fused needs PyTorch 2.14.x")
    check_supported("cuda")
    _require_build_tools()
    return FusedExpert("cuda", strict=True)


def test_lt_fused_outputs_and_gradients_and_reuses_scratch(runtime):
    from soup_cli.utils.direct_expert_backward import expert_vjp

    generator = torch.Generator(device="cuda").manual_seed(27)

    def sample(*shape):
        return (torch.randn(shape, device="cuda", generator=generator) * 0.1).bfloat16()

    stream = torch.cuda.Stream()
    scratch = None
    with torch.cuda.stream(stream):
        for counts in ((3, 1, 7, 3), (3, 1, 7, 3), (2, 3, 2)):
            gate_up, down = sample(2816, 2048), sample(2048, 1408)
            rows = sum(counts)
            hidden, grad = sample(rows, 2048), sample(rows, 2048)
            weights = torch.rand(rows, 1, device="cuda", generator=generator)
            backend = runtime.prepare(hidden, gate_up, down, counts)
            assert backend is not None and backend.module.has_kernels
            output = backend.expert_forward(hidden, weights, gate_up, down, counts)
            dx, dw = backend.expert_backward(
                hidden, weights, gate_up, down, grad, counts, True, True,
            )
            expected, expected_dx, expected_dw = [], [], []
            for part, routing, grad_rows in zip(
                hidden.split(counts), weights.split(counts), grad.split(counts),
            ):
                gate, up = (part @ gate_up.T).chunk(2, dim=-1)
                expected.append(((torch.nn.functional.silu(gate) * up) @ down.T) * routing)
                gx, gw = expert_vjp(
                    part, routing, gate_up, down, grad_rows, need_hidden=True, need_weights=True,
                )
                expected_dx.append(gx)
                expected_dw.append(gw)
            for actual, parts in [(output, expected), (dx, expected_dx), (dw, expected_dw)]:
                assert torch.equal(_bits(actual), _bits(torch.cat(parts)))
            stats = backend.context.scratch_stats()
            assert stats["arenas"] == 1 and stats["bytes"] > 0
            scratch = stats if scratch is None else scratch
            assert stats == scratch
        stream.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        repeated = backend.expert_forward(hidden, weights, gate_up, down, counts)
        assert torch.equal(_bits(repeated), _bits(output))
        assert backend.context.scratch_stats() == {"arenas": 2, "bytes": scratch["bytes"] * 2}


def test_lt_wide_routing_gradient_uses_aten_reduction_tree(runtime):
    from soup_cli.utils.direct_expert_backward import expert_vjp

    width, intermediate = 8192, 128
    tensor_options = dict(device="cuda", dtype=torch.bfloat16)
    hidden = torch.zeros(2, width, **tensor_options)
    gate_up = torch.zeros(intermediate * 2, width, **tensor_options)
    down = torch.zeros(width, intermediate, **tensor_options)
    hidden[:, 0] = 1
    gate_up[0, 0], gate_up[intermediate, 0] = 8, 0.125
    down[:, 0] = 1
    weights = torch.ones(2, 1, device="cuda", dtype=torch.float32)
    grad = torch.zeros(2, width, device="cuda", dtype=torch.float32)
    grad[:, 0], grad[:, 4], grad[:, 1024] = 2.0**80, 1, -(2.0**80)

    backend = runtime.prepare(hidden, gate_up, down, (2,))
    assert backend is not None and backend.module.has_kernels
    _, expected = expert_vjp(
        hidden, weights, gate_up, down, grad, need_hidden=False, need_weights=True,
    )
    _, actual = backend.expert_backward(hidden, weights, gate_up, down, grad, (2,), False, True)
    assert torch.equal(_bits(actual), _bits(expected))
