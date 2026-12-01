"""Packed NF4 bounds and CUDA launches for grouped forward and input gradients."""

from __future__ import annotations

from dataclasses import replace

import pytest

from soup_cli.utils.expert_group_fused import PackedNF4, plan_fused_group


@pytest.mark.parametrize("rows", [[True], [-1], [513], [1] * 5])
def test_fused_plan_refuses_invalid_rows(rows):
    with pytest.raises(ValueError):
        plan_fused_group(rows, (32, 64))


def test_call_budget_includes_outputs_descriptors_and_one_dense_fallback():
    shape = (2048, 1024)
    plan = plan_fused_group([0, 128, 256, 512], shape, native_small_rows=True, transpose=True)
    assert plan["output_bytes"] == (128 + 256 + 512) * 1024 * 2
    assert plan["descriptor_bytes"] == 512
    assert plan["dense_weight_bytes"] == 2048 * 1024 * 2
    assert plan["call_bytes"] == sum(
        plan[field] for field in ("output_bytes", "descriptor_bytes", "dense_weight_bytes")
    )
    assert (plan["fallback_experts"], plan["fused_experts"]) == (1, 2)


def _packed(torch, shape, *, nested, device):
    rows, columns = shape
    blocks = rows * columns // 64
    # High nibble 1 and low nibble 2. These values make forward and transposed
    # sums exactly representable, so decoding or orientation bugs are visible.
    packed = torch.full((rows * columns // 2,), 0x12, dtype=torch.uint8, device=device)
    code = torch.zeros(16, dtype=torch.float32, device=device)
    code[1], code[2] = 0.5, -0.25
    if not nested:
        return PackedNF4(packed, torch.ones(blocks, device=device), code, shape)
    nested_code = torch.zeros(256, device=device)
    nested_code[3] = 0.5
    return PackedNF4(
        packed, torch.full((blocks,), 3, dtype=torch.uint8, device=device), code, shape,
        nested_scales=torch.ones((blocks + 255) // 256, device=device),
        nested_code=nested_code, offset=torch.tensor([0.5], device=device),
    )


@pytest.mark.parametrize("nested", [False, True])
def test_packed_metadata_validation_and_budget_boundary(nested):
    import torch

    from soup_cli.utils.expert_group_fused import fused_group_linear, validate_fused_group

    weight = _packed(torch, (32, 64), nested=nested, device="cpu")
    inputs = [torch.ones((17, 64), dtype=torch.bfloat16)]
    budget = plan_fused_group([17], weight.shape)["call_bytes"]
    assert validate_fused_group(inputs, [weight], call_budget_bytes=budget)["call_bytes"] == budget
    with pytest.raises(ValueError, match="fused group exceeds call budget before allocation"):
        validate_fused_group(inputs, [weight], call_budget_bytes=budget - 1)
    with pytest.raises(ValueError, match="invalid frozen NF4 tensor extent"):
        validate_fused_group(
            inputs, [replace(weight, packed=weight.packed[:-1])], call_budget_bytes=budget,
        )
    with pytest.raises(ValueError, match="requires CUDA compute capability"):
        fused_group_linear(inputs, [weight], call_budget_bytes=budget)


@pytest.mark.gpu(reason="packed expert kernels require CUDA")
@pytest.mark.parametrize("backend", ["triton", "wmma"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_cuda_grouped_packed_forward_and_transposed_projection(
    monkeypatch, backend, nested, transpose
):
    import sys

    import torch

    pytest.importorskip("triton")
    # The gpu marker gates CUDA presence; this only checks for native BF16.
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native CUDA BF16")
    if backend == "wmma" and sys.platform != "linux":
        pytest.skip("WMMA uses Linux NVRTC and the CUDA driver")
    from soup_cli.utils import expert_group_fused_wmma
    from soup_cli.utils.expert_group_fused import fused_group_linear

    device = torch.device("cuda", torch.cuda.current_device())
    weights = [_packed(torch, (32, 64), nested=nested, device=device) for _ in range(3)]
    others = weights[1].code
    others[1], others[2] = 0.25, -0.5
    inputs = [
        torch.ones((rows, 32 if transpose else 64), dtype=torch.bfloat16, device=device)
        for rows in (129, 17, 0)
    ]
    launches = []
    launch = expert_group_fused_wmma.launch_grouped
    monkeypatch.setattr(
        expert_group_fused_wmma, "launch_grouped",
        lambda *args, **kwargs: (launches.append(1), launch(*args, **kwargs)),
    )
    outputs = fused_group_linear(
        inputs, weights, transpose=transpose, call_budget_bytes=2**20, backend=backend,
    )
    assert len(launches) == (1 if backend == "wmma" else 0)
    for states, weight, output in zip(inputs, weights, outputs):
        dense = weight.code[1:3].repeat(1024).reshape(32, 64).to(torch.bfloat16)
        expected = states @ (dense if transpose else dense.T)
        assert torch.equal(output, expected)


@pytest.mark.parametrize("tuple_api", [False, True])
def test_bf16_policy_uses_the_torch_api_variant(tuple_api):
    from soup_cli.utils.expert_group_gemm import bf16_policy, set_bf16_policy

    class Matmul:
        allow_bf16_reduced_precision_reduction_split_k = True
        reduction = (True, True) if tuple_api else True

        @property
        def allow_bf16_reduced_precision_reduction(self):
            return self.reduction

        @allow_bf16_reduced_precision_reduction.setter
        def allow_bf16_reduced_precision_reduction(self, value):
            if isinstance(value, tuple) != tuple_api:
                raise RuntimeError("wrong setting type")
            self.reduction = value

    matmul = Matmul()
    assert bf16_policy(matmul) == (True, True)
    set_bf16_policy(matmul, False, False)
    assert bf16_policy(matmul) == (False, False)
    set_bf16_policy(matmul, True, True)
    assert bf16_policy(matmul) == (True, True)


@pytest.mark.gpu(reason="packed expert training requires CUDA")
@pytest.mark.parametrize("two_reads", [False, True])
def test_cuda_packed_expert_adapter_step(tmp_path, two_reads):
    import torch

    pytest.importorskip("triton")
    # The gpu marker gates CUDA presence; this only checks for native BF16.
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native CUDA BF16")
    pytest.importorskip("bitsandbytes")
    from soup_cli.config.schema import ExpertStreamConfig
    from soup_cli.utils.expert_shard import ExpertShardReader, write_expert_shard
    from soup_cli.utils.expert_stream import ExpertBufferPool, streamed_experts_class
    from soup_cli.utils.expert_training import ExpertGroupCompute
    from soup_cli.utils.layer_shard import NF4_CODE_KEY

    device = f"cuda:{torch.cuda.current_device()}"
    torch.manual_seed(17)
    path = str(tmp_path / "experts.safetensors")
    pairs = (
        (torch.randn(64, 32, dtype=torch.bfloat16) / 16,
         torch.randn(32, 32, dtype=torch.bfloat16) / 16)
        for _ in range(2)
    )
    info = write_expert_shard(path, pairs, quantise=True, double_quant=False, device=device)
    reader = ExpertShardReader(
        path, count=info.count, shapes=info.shapes, quant_specs=info.quant_specs,
        dtype="bfloat16",
    )
    codes = {NF4_CODE_KEY: info.codes[0]}
    options = ExpertStreamConfig(backend="fused_nf4", native_rows_from=None, group_width=2)
    dense_pool = ExpertBufferPool(
        reader, device=device, dtype=reader.dtype, codes=codes,
        weight_budget_bytes=options.weight_budget_bytes,
    )
    packed_pool = ExpertBufferPool(
        reader, device=device, dtype=reader.dtype, codes=codes,
        weight_budget_bytes=options.weight_budget_bytes, group_width=2, packed_only=True,
    )
    try:
        packed_pool.group_compute = ExpertGroupCompute(
            reader, options, device=device, dtype=reader.dtype,
        )
        cls = streamed_experts_class()
        modules = [
            cls(reader, pool, torch.nn.SiLU(), 0, two_reads=two_reads)
            for pool in (dense_pool, packed_pool)
        ]
        index = torch.arange(258, device=device).reshape(-1, 1) % 2
        hidden = torch.randn(258, 32, dtype=torch.bfloat16, device=device)
        parameters = [
            torch.nn.Parameter(torch.full((32,), 0.125, device=device)) for _ in modules
        ]
        optimizers = [torch.optim.SGD([parameter], lr=0.5) for parameter in parameters]
        for _ in range(2):
            observed = []
            for module, parameter, optimizer in zip(modules, parameters, optimizers):
                optimizer.zero_grad()
                route = (hidden.float() @ parameter).sigmoid().to(hidden.dtype)[:, None]
                output = module(hidden + parameter.to(hidden.dtype), index, route)
                output.float().square().mean().backward()
                observed.append((output.detach(), parameter.grad.detach().clone()))
                optimizer.step()
            for actual, reference in zip(observed[1], observed[0]):
                torch.testing.assert_close(actual, reference, rtol=0.03, atol=2e-4)
            torch.testing.assert_close(parameters[1], parameters[0], rtol=0.001, atol=2e-5)
        assert not torch.equal(parameters[1], torch.full_like(parameters[1], 0.125))
        assert packed_pool.plan.dense_bytes == 0 and packed_pool.groups_loaded == 2
    finally:
        packed_pool.close()
        dense_pool.close()
        reader.close()


@pytest.mark.parametrize(
    ("rows", "shape", "flags", "message"),
    [
        ([], (32, 64), {}, "one through four expert row counts required"),
        ((1,), (32, 64), {}, "one through four expert row counts required"),
        ([513], (32, 64), {}, "expert rows must be integers from zero through 512"),
        ([1], [32, 64], {}, "projection dimensions must be positive 32-aligned integers"),
        ([1], (32,), {}, "projection dimensions must be positive 32-aligned integers"),
        ([1], (32, 48), {}, "projection dimensions must be positive 32-aligned integers"),
        ([1], (0, 64), {}, "projection dimensions must be positive 32-aligned integers"),
        ([1], (32.0, 64), {}, "projection dimensions must be positive 32-aligned integers"),
        ([1], (32, 64), {"transpose": 1}, "transpose must be boolean"),
        ([1], (32, 64), {"native_small_rows": 1}, "native_small_rows must be boolean"),
        ([1], (32, 64), {"native_small_rows": True}, "restricted to OLMoE projection geometry"),
    ],
)
def test_fused_plan_names_the_refused_argument(rows, shape, flags, message):
    with pytest.raises(ValueError, match=message):
        plan_fused_group(rows, shape, **flags)


def _validate(inputs=None, weights=None, *, nested=True, **kwargs):
    import torch

    from soup_cli.utils.expert_group_fused import validate_fused_group

    if inputs is None:
        inputs = [torch.ones((17, 64), dtype=torch.bfloat16)]
    if weights is None:
        weights = [_packed(torch, (32, 64), nested=nested, device="cpu") for _ in inputs]
    return validate_fused_group(inputs, weights, **{"call_budget_bytes": 2**30, **kwargs})


@pytest.mark.parametrize("budget", [0, True, 1.0])
def test_the_fused_call_budget_is_a_positive_integer(budget):
    with pytest.raises(ValueError, match="positive integer call budget required"):
        _validate(call_budget_bytes=budget)


def test_an_unknown_fused_backend_is_refused():
    assert all(_validate(backend=name) for name in ("triton", "wmma"))
    with pytest.raises(ValueError, match="unknown fused expert backend"):
        _validate(backend="other")


@pytest.mark.parametrize("case", ["tuple", "weights tuple", "empty", "five", "pairs", "type"])
def test_a_fused_group_needs_matching_pairs(case):
    import torch

    hidden = torch.ones((17, 64), dtype=torch.bfloat16)
    weight = _packed(torch, (32, 64), nested=False, device="cpu")
    inputs, weights = {
        "tuple": ((hidden,), [weight]),
        "weights tuple": ([hidden], (weight,)),
        "empty": ([], []),
        "five": ([hidden] * 5, [weight] * 5),
        "pairs": ([hidden, hidden], [weight]),
        "type": ([hidden], [torch.ones(2)]),
    }[case]
    with pytest.raises(ValueError, match="one through four matching input/packed-weight pairs"):
        _validate(inputs, weights)


@pytest.mark.parametrize("value", [[[1.0] * 64], "vector"])
def test_fused_inputs_are_matrices(value):
    import torch

    value = torch.ones(64, dtype=torch.bfloat16) if value == "vector" else value
    with pytest.raises(ValueError, match="two-dimensional tensor inputs required"):
        _validate([value])


@pytest.mark.parametrize("field", ["blocksize", "nested_blocksize"])
@pytest.mark.parametrize("size", [8, 8192, 48, 64.0])
def test_fused_block_sizes_are_bounded_powers_of_two(field, size):
    import torch

    weight = _packed(torch, (32, 64), nested=True, device="cpu")
    name = "nested NF4 blocksize" if field == "nested_blocksize" else "NF4 blocksize"
    with pytest.raises(ValueError, match=f"invalid {name}"):
        _validate(weights=[replace(weight, **{field: size})])


def test_fused_weights_share_one_layout():
    import torch

    hidden = [torch.ones((17, 64), dtype=torch.bfloat16)] * 2
    flat = _packed(torch, (32, 64), nested=False, device="cpu")
    for other in (
        _packed(torch, (32, 64), nested=True, device="cpu"),
        _packed(torch, (64, 64), nested=False, device="cpu"),
        replace(flat, blocksize=32),
        replace(flat, nested_blocksize=128),
    ):
        with pytest.raises(ValueError, match="must share projection geometry and NF4 block"):
            _validate(hidden, [flat, other])


@pytest.mark.parametrize("field", ["nested_code", "offset"])
def test_a_flat_weight_has_no_nested_state(field):
    import torch

    flat = _packed(torch, (32, 64), nested=False, device="cpu")
    with pytest.raises(ValueError, match="partial nested NF4 state"):
        _validate(weights=[replace(flat, **{field: torch.ones(1)})])


@pytest.mark.parametrize("field", ["packed", "scales", "code", "nested_scales", "nested_code"])
@pytest.mark.parametrize("case", ["list", "dtype", "strided", "gradient"])
def test_fused_tensors_are_frozen_contiguous_and_typed(field, case):
    import torch

    weight = _packed(torch, (32, 64), nested=True, device="cpu")
    tensor = getattr(weight, field)
    if case == "gradient":
        if not tensor.is_floating_point():
            pytest.skip("integer tensors hold no gradient")
        changed = tensor.clone().requires_grad_(True)
    elif case == "strided":
        if tensor.numel() < 2:
            pytest.skip("one element is always contiguous")
        changed = tensor.repeat_interleave(2)[::2]
        assert not changed.is_contiguous()
    else:
        changed = tensor.tolist() if case == "list" else tensor.double()
    with pytest.raises(ValueError, match="invalid frozen NF4 tensor extent, dtype"):
        _validate(weights=[replace(weight, **{field: changed})])


@pytest.mark.parametrize("case", ["dtype", "columns", "strided", "gradient"])
def test_fused_inputs_are_frozen_contiguous_bf16(case):
    import torch

    hidden = torch.ones((17, 64), dtype=torch.bfloat16)
    changed = {
        "dtype": hidden.half(),
        "columns": torch.ones((17, 32), dtype=torch.bfloat16),
        "strided": torch.ones((64, 17), dtype=torch.bfloat16).T,
        "gradient": hidden.clone().requires_grad_(True),
    }[case]
    with pytest.raises(ValueError, match="contiguous frozen BF16 inputs with matching"):
        _validate([changed])
    swapped = [torch.ones((17, 32), dtype=torch.bfloat16)]
    assert _validate(swapped, transpose=True)
    with pytest.raises(ValueError, match="contiguous frozen BF16 inputs with matching"):
        _validate([hidden], transpose=True)


def test_the_hybrid_budget_adds_restored_nested_statistics():
    import torch

    def call_bytes(nested, rows):
        shape = (2048, 1024)
        hidden = [torch.ones((rows, 1024), dtype=torch.bfloat16)]
        weights = [_packed(torch, shape, nested=nested, device="cpu")]
        return _validate(hidden, weights, backend="hybrid_wmma")["call_bytes"]

    scratch = 2 * (2048 * 1024 // 64) * 4
    assert call_bytes(True, 128) == call_bytes(False, 128) + scratch
    assert call_bytes(True, 129) == call_bytes(False, 129)


def test_fused_block_sizes_are_checked_before_any_division():
    import torch

    shape = (2048, 1024)
    weight = _packed(torch, shape, nested=True, device="cpu")
    hidden = [torch.ones((8, 1024), dtype=torch.bfloat16)]
    with pytest.raises(ValueError, match="invalid NF4 blocksize"):
        _validate(hidden, [replace(weight, blocksize=0)], backend="hybrid_wmma")


def test_every_member_of_a_fused_group_has_an_integer_blocksize():
    import torch

    hidden = [torch.ones((17, 64), dtype=torch.bfloat16)] * 2
    flat = _packed(torch, (32, 64), nested=False, device="cpu")
    with pytest.raises(ValueError, match="invalid NF4 blocksize"):
        _validate(hidden, [flat, replace(flat, blocksize=64.0)])


@pytest.mark.parametrize("sizes", [(0, 256), (-1, 256), (64, -1)])
def test_the_wmma_kernel_refuses_invalid_block_sizes(sizes):
    import torch

    from soup_cli.utils.expert_group_fused_wmma import compile_kernel

    with pytest.raises(ValueError, match="invalid NF4 scale block sizes"):
        compile_kernel(torch.bfloat16, *sizes)


def test_a_library_status_names_the_failed_function():
    from types import SimpleNamespace

    from soup_cli.utils.expert_group_fused_wmma import check

    library = SimpleNamespace(ok=lambda *args: 0, bad=lambda *args: 5)
    check(library, "ok", 1)
    with pytest.raises(RuntimeError, match="bad failed: 5"):
        check(library, "bad")


@pytest.mark.gpu(reason="the hybrid route runs WMMA and bitsandbytes on CUDA")
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_cuda_hybrid_groups_keep_order_across_both_routes(monkeypatch, nested, transpose):
    import sys

    import torch

    pytest.importorskip("bitsandbytes")
    # The gpu marker gates CUDA presence; this only checks for native BF16.
    if torch.cuda.get_device_capability()[0] < 8 or sys.platform != "linux":
        pytest.skip("WMMA uses Linux NVRTC and native CUDA BF16")
    from soup_cli.utils import expert_group_fused, expert_group_gemm
    from soup_cli.utils.expert_group_fused import fused_group_linear

    policy = []
    monkeypatch.setattr(expert_group_gemm, "require_reference_policy", lambda: policy.append(1))
    native = []
    route = expert_group_fused._native_small_linear
    monkeypatch.setattr(
        expert_group_fused, "_native_small_linear",
        lambda x, *args: (native.append(x.shape[0]), route(x, *args)),
    )
    device = torch.device("cuda", torch.cuda.current_device())
    shape = (2048, 1024)
    weight = _packed(torch, shape, nested=nested, device=device)
    # bitsandbytes decodes with its own NF4 table, so this weight holds the same values.
    weight.code[1], weight.code[2] = -0.6961928009986877, -0.5250729918479919
    owner = []
    weight.packed._soup_stream_owner_check = lambda: owner.append(1)
    columns = shape[0 if transpose else 1]
    dense = weight.code[1:3].repeat(shape[0] * shape[1] // 2).reshape(shape).to(torch.bfloat16)

    def run(*rows):
        native.clear()
        inputs = [torch.ones((r, columns), dtype=torch.bfloat16, device=device) for r in rows]
        outputs = fused_group_linear(
            inputs, [weight] * len(rows), transpose=transpose, call_budget_bytes=2**30,
            backend="hybrid_wmma",
        )
        for states, output in zip(inputs, outputs):
            assert torch.equal(output, states @ (dense if transpose else dense.T))
        return list(native)

    assert run(128, 129, 0) == [128]
    assert run(16, 8) == [16, 8]
    assert run(200) == []
    assert run(0) == []
    assert (len(policy), len(owner)) == (4, 7)


class _DenseGemm:
    """The packed runtime over dense float32 matrices."""

    def __new__(cls):
        from soup_cli.utils.expert_group_fused_runtime import PackedGemm

        class Dense(PackedGemm):
            calls = []

            def linear(self, inputs, weights, *, transpose=False):
                self.calls.append(transpose)
                return [
                    states.detach() @ (weight if transpose else weight.T)
                    for states, weight in zip(inputs, weights)
                ]

        return Dense(backend="triton", call_budget_bytes=1)


@pytest.mark.parametrize(
    ("routed", "need_hidden", "need_routing"),
    [
        (False, True, False), (True, True, True), (True, True, False), (True, False, True),
    ],
)
def test_the_packed_gradients_equal_autograd(routed, need_hidden, need_routing):
    import torch

    torch.manual_seed(3)
    act = torch.nn.SiLU()
    gate_up, down = torch.randn(12, 8), torch.randn(8, 6)
    hidden = torch.randn(5, 8, requires_grad=need_hidden)
    routing = torch.rand(5, 1, requires_grad=need_routing) if routed else None
    gate, up = (hidden @ gate_up.T).chunk(2, dim=-1)
    output = (act(gate) * up) @ down.T
    if routed:
        output = output * routing
    grad = torch.randn_like(output)
    wanted = [value for value in (hidden, routing) if value is not None and value.requires_grad]
    expected = list(torch.autograd.grad(output, wanted, grad))
    gemm = _DenseGemm()
    grad_hidden, grad_routing = gemm.vjp(
        act, hidden.detach(), (gate_up, down), grad,
        routing.detach() if routed else None, need_hidden=need_hidden, need_routing=need_routing,
    )
    if need_hidden:
        torch.testing.assert_close(grad_hidden, expected.pop(0))
    else:
        assert grad_hidden is None
    if need_routing:
        torch.testing.assert_close(grad_routing, expected.pop(0))
    else:
        assert grad_routing is None
    assert expected == []
    # forward gate_up, forward down (only for the routing product), then both transposes
    assert gemm.calls == (
        [False] + [False] * routed + [True, True] * need_hidden
    )


def test_wmma_names_a_missing_nvrtc(monkeypatch):
    import torch

    from soup_cli.utils import expert_group_fused_wmma

    class _Empty:
        def __init__(self, *args):
            self.parents = [self, self]

        def glob(self, pattern):
            return []

    monkeypatch.setattr(expert_group_fused_wmma, "Path", _Empty)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(expert_group_fused_wmma, "_CACHE", {})
    with pytest.raises(RuntimeError, match="CUDA NVRTC library not installed"):
        expert_group_fused_wmma.compile_kernel(torch.bfloat16)


@pytest.mark.gpu(reason="NVRTC compiles for the CUDA device")
def test_cuda_wmma_kernel_is_compiled_once_and_reports_its_log(monkeypatch):
    import sys

    import torch

    if sys.platform != "linux":
        pytest.skip("WMMA uses Linux NVRTC and the CUDA driver")
    from soup_cli.utils import expert_group_fused_wmma

    first = expert_group_fused_wmma.compile_kernel(torch.bfloat16)
    assert expert_group_fused_wmma.compile_kernel(torch.bfloat16) is first
    monkeypatch.setattr(expert_group_fused_wmma, "_CACHE", {})
    monkeypatch.setattr(expert_group_fused_wmma, "SOURCE", "this is not C++")
    with pytest.raises(RuntimeError, match="(?s)NVRTC compile failed: .*error"):
        expert_group_fused_wmma.compile_kernel(torch.bfloat16)
    assert expert_group_fused_wmma._CACHE == {}
