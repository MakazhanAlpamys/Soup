"""Grouped expert execution through the regular streamed L2L model."""

from __future__ import annotations

import pytest

from tests.test_l2l_moe import (
    _assert_same,
    _build,
    _l2l,
    _micro_batches,
    _ReachedRuntimeBuilderError,
    _yaml,
    expert_setup,  # noqa: F401 - the streamed setup fixture
)


def _config(**training):
    from soup_cli.config.loader import load_config_from_string

    return load_config_from_string(_yaml(**training)).training


def test_grouped_experts_default_off():
    assert _config().stream_experts is None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (
            {"stream_expert_layout": "per_expert"},
            "training.stream_experts requires training.l2l=true",
        ),
        (
            {"l2l": True},
            "training.stream_experts requires training.stream_expert_layout='per_expert'",
        ),
        (
            {"l2l": True, "stream_expert_layout": "per_expert", "stream_layers": False},
            "training.stream_experts requires training.stream_layers=true",
        ),
    ],
)
def test_grouped_experts_names_the_missing_requirement(settings, message):
    with pytest.raises(ValueError) as caught:
        _config(stream_experts={}, **settings)
    assert str(caught.value) == f": Value error, {message}"


@pytest.mark.parametrize(
    "field",
    ["group_width", "weight_budget_bytes", "activation_budget_bytes", "call_budget_bytes",
     "native_rows_max", "native_rows_from"],
)
def test_grouped_experts_refuses_boolean_integers(field):
    message = f"training.stream_experts.{field} must be an int, not a bool"
    with pytest.raises(ValueError) as caught:
        _config(l2l=True, stream_expert_layout="per_expert", stream_experts={field: True})
    assert str(caught.value) == f"training -> stream_experts -> {field}: Value error, {message}"


def test_resume_checks_grouped_expert_recipe(tmp_path, monkeypatch):
    from soup_cli.utils.l2l_recipe import (
        resolve_l2l_recipe,
        validate_resume_source,
        write_recipe,
    )

    monkeypatch.chdir(tmp_path)
    common = {"l2l": True, "stream_expert_layout": "per_expert"}
    default = resolve_l2l_recipe(_config(**common))
    group = resolve_l2l_recipe(_config(stream_experts={}, **common))
    changed = resolve_l2l_recipe(_config(stream_experts={"group_width": 2}, **common))
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint.mkdir()
    with pytest.raises(ValueError, match="checkpoint has no L2L recipe"):
        validate_resume_source(checkpoint, group)
    write_recipe(tmp_path, default)
    with pytest.raises(ValueError, match=r"cannot resume.*training\.stream_experts=None"):
        validate_resume_source(checkpoint, group)
    write_recipe(tmp_path, group)
    assert validate_resume_source(checkpoint, group) == group
    with pytest.raises(ValueError, match="checkpoint used training.stream_experts"):
        validate_resume_source(checkpoint, None)
    with pytest.raises(ValueError, match=r"cannot resume.*training\.stream_experts="):
        validate_resume_source(checkpoint, changed)


@pytest.mark.parametrize("two_reads", [False, True])
@pytest.mark.parametrize("bf16", [False, True], ids=["fp32", "bf16-autocast"])
def test_cpu_l2l_grouped_trained_steps_equal_per_expert(tmp_path, two_reads, bf16):
    import torch

    from soup_cli.config.schema import ExpertStreamConfig

    grouped_dir = tmp_path / "grouped"
    grouped_dir.mkdir()
    common = dict(expert_pool=True, two_read_experts=two_reads, grouped_expert_routes=True)
    plain, plain_runtime = _build(tmp_path, **common)
    try:
        grouped, grouped_runtime = _build(
            grouped_dir, stream_experts=ExpertStreamConfig(), **common,
        )
        try:
            models = plain, grouped
            parameters = [
                {name: param for name, param in model.named_parameters() if param.requires_grad}
                for model in models
            ]
            assert parameters[0].keys() == parameters[1].keys()
            initial = {name: p.detach().clone() for name, p in parameters[0].items()}
            optimizers = [torch.optim.SGD(values.values(), lr=0.25) for values in parameters]
            for run in range(2):
                batches = [ids.add(run) % 128 for ids in _micro_batches(2)]
                baseline = _l2l(plain, plain_runtime, batches, bf16)
                result = _l2l(grouped, grouped_runtime, batches, bf16)
                _assert_same(result[:2], baseline[:2])
                assert result[2].counters.expert_fetches == baseline[2].counters.expert_fetches
                for optimizer in optimizers:
                    optimizer.step()
                for name, parameter in parameters[0].items():
                    assert torch.equal(parameter, parameters[1][name]), name
            assert any(not torch.equal(p, initial[n]) for n, p in parameters[0].items())
            assert grouped_runtime.expert_pool.group_width == 4
            assert grouped_runtime.expert_pool.groups_loaded > 0
        finally:
            grouped_runtime.close()
    finally:
        plain_runtime.close()


def test_call_budget_uses_widest_bucket_and_all_group_members():
    from soup_cli.utils.expert_training import group_call_bytes

    shapes = {"gate_up": (2048, 2048), "down": (2048, 1024)}
    assert group_call_bytes([128] * 4, shapes, packed=False) == 4 * 128 * 2048 * 2 + 1536
    assert group_call_bytes([512] * 4, shapes, packed=False) == 4 * 512 * 2048 * 2 + 1536
    assert group_call_bytes([512, 1], shapes, packed=True) > 512 * 2048 * 2


def test_grouped_sft_can_preserve_hf_tensor_denominator():
    import torch

    from soup_cli.trainer.l2l_trainer import SFT_WINDOW_LOSS

    supplied = torch.tensor(13)
    assert SFT_WINDOW_LOSS.divisor(2, supplied) == 13
    assert SFT_WINDOW_LOSS.divisor(2, supplied, preserve_item_tensor=True) is supplied


@pytest.mark.parametrize("mode", ["split", "ordered"])
def test_grouped_compute_keeps_micro_batch_route_segments(tmp_path, mode):
    from soup_cli.config.schema import ExpertStreamConfig
    from tests.test_l2l_mbr import _capture_window, _run

    directory = tmp_path / "grouped"
    directory.mkdir()
    common = dict(expert_pool=True, two_read_experts=True, grouped_expert_routes=True)
    plain, plain_runtime = _build(tmp_path, **common)
    try:
        grouped, grouped_runtime = _build(directory, stream_experts=ExpertStreamConfig(), **common)
        try:
            options = dict(
                route_preserving_mbr=True, mbr_group_size=3,
                mbr_split_backward=mode == "split", mbr_ordered_backward=mode == "ordered",
                collect_phase_stats=True,
            )
            baseline = _capture_window(plain, plain_runtime)
            candidate = _capture_window(grouped, grouped_runtime)
            pool = grouped_runtime.expert_pool
            leases, calls = [], []
            lease_group, compute_forward = pool.lease_group, pool.group_compute.forward

            def counted_lease(*args, **kwargs):
                leases.append(1)
                return lease_group(*args, **kwargs)

            def counted_forward(inputs, *args, **kwargs):
                calls.append([rows.shape[0] for rows in inputs])
                return compute_forward(inputs, *args, **kwargs)

            pool.lease_group = counted_lease
            pool.group_compute.forward = counted_forward
            _assert_same(_run(candidate, **options), _run(baseline, **options))
            # Routes spanning micro-batches are computed one segment per call, so some
            # leased group needs more than one call; an unsegmented route needs exactly one.
            assert leases and len(calls) > len(leases)
            assert candidate[1].counters.expert_fetches == baseline[1].counters.expert_fetches
            assert grouped_runtime.expert_pool.groups_loaded > 0
        finally:
            grouped_runtime.close()
    finally:
        plain_runtime.close()


def test_budget_refusal_precedes_any_group_read(tmp_path):
    from soup_cli.config.schema import ExpertStreamConfig
    from soup_cli.utils.expert_stream import streamed_experts_class

    model, runtime = _build(
        tmp_path, expert_pool=True, stream_experts=ExpertStreamConfig(call_budget_bytes=1),
    )
    try:
        import torch

        experts = next(module for module in model.modules()
                       if isinstance(module, streamed_experts_class()))
        with pytest.raises(ValueError, match="training.stream_experts.call_budget_bytes"):
            experts(torch.zeros(4, 64), torch.zeros(4, 1, dtype=torch.long), torch.ones(4, 1))
        assert runtime.expert_pool.fetches == runtime.expert_pool.logical_bytes_read == 0
    finally:
        runtime.close()


def _tiny_olmoe(tmp_path):
    import torch
    from safetensors.torch import save_file
    from transformers import OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(11)
    base = OlmoeForCausalLM(OlmoeConfig(
        vocab_size=128, hidden_size=64, intermediate_size=32, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=4, num_experts=4, num_experts_per_tok=2,
        tie_word_embeddings=False, output_router_logits=False,
    ))
    weights = tmp_path / "weights"
    weights.mkdir()
    base.config.save_pretrained(weights)
    save_file(base.state_dict(), str(weights / "model.safetensors"))
    return weights, base


def test_an_olmoe_config_reaches_the_streamed_runtime(
    expert_setup, monkeypatch, tmp_path  # noqa: F811
):
    from soup_cli.utils import kimi_k2, spectrum_scan

    setup, builder = expert_setup
    root = tmp_path / "olmoe"
    root.mkdir()
    weights, model = _tiny_olmoe(root)
    monkeypatch.setattr(kimi_k2, "load_stream_model_config", lambda *_a, **_k: model.config)
    monkeypatch.setattr(spectrum_scan, "resolve_model_weights", lambda *_a, **_k: str(weights))
    with pytest.raises(_ReachedRuntimeBuilderError):
        lora = {"r": 4, "alpha": 8, "dropout": 0.0, "target_modules": ["q_proj", "v_proj"]}
        setup(l2l=True, stream_experts={}, lora=lora)
    assert builder.call_args.kwargs["stream_experts"].backend == "grouped"


def test_olmoe_fused_checkpoint_uses_the_same_l2l_pool(tmp_path):
    pytest.importorskip("peft")
    from peft import LoraConfig, TaskType

    from soup_cli.config.schema import ExpertStreamConfig
    from soup_cli.utils.layer_shard import (
        _discover_safetensors,
        estimate_shard_cache_bytes,
        shard_checkpoint,
    )
    from soup_cli.utils.layer_stream_runtime import build_streamed_model

    weights, _ = _tiny_olmoe(tmp_path)
    shard_dir = str(tmp_path / "shards")
    cache = dict(dtype="float32", arch="olmoe", expert_layout="per_expert")
    estimate = estimate_shard_cache_bytes(_discover_safetensors(str(weights)), **cache)
    assert estimate.expert_file_bytes > 0
    index = shard_checkpoint(str(weights), shard_dir, **cache)
    assert tuple(index.expert_layers) == (0, 1, 2)
    lora = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"],
        task_type=TaskType.CAUSAL_LM,
    )

    def trained_result(backend):
        model, runtime = build_streamed_model(
            model_id=str(weights), shard_dir=shard_dir, index=index, lora_config=lora,
            device="cpu", dtype="float32", pin=False, seed=7, expert_pool=True,
            stream_experts=ExpertStreamConfig(backend=backend),
        )
        try:
            return _l2l(model, runtime, _micro_batches(2), False)[:2]
        finally:
            runtime.close()

    _assert_same(trained_result("grouped"), trained_result("sequential"))


def test_a_recipe_without_grouped_experts_writes_no_new_field(tmp_path, monkeypatch):
    import json

    from soup_cli.utils.l2l_recipe import RECIPE_NAME, resolve_l2l_recipe, write_recipe

    monkeypatch.chdir(tmp_path)
    common = {"l2l": True, "stream_expert_layout": "per_expert"}
    write_recipe(tmp_path, resolve_l2l_recipe(_config(**common)))
    assert "stream_experts" not in json.loads((tmp_path / RECIPE_NAME).read_text("utf-8"))
    write_recipe(tmp_path, resolve_l2l_recipe(_config(stream_experts={}, **common)))
    assert "stream_experts" in json.loads((tmp_path / RECIPE_NAME).read_text("utf-8"))


def test_olmoe_l2l_requires_grouped_experts_and_no_router_loss():
    from types import SimpleNamespace

    from soup_cli.trainer.l2l_trainer import refuse_unsupported_l2l

    def check(stream_experts=None, **config):
        refuse_unsupported_l2l(
            SimpleNamespace(model_type="olmoe", **config), n_gpu=1, expert_layout="per_expert",
            stream_experts=stream_experts,
        )

    check(object())
    check(object(), output_router_logits=False)
    with pytest.raises(ValueError, match="on OLMoE requires training.stream_experts"):
        check()
    with pytest.raises(ValueError, match="on OLMoE requires output_router_logits=false"):
        check(object(), output_router_logits=True)


def test_olmoe_step_refuses_the_router_loss():
    from transformers import OlmoeConfig, OlmoeForCausalLM

    from soup_cli.utils.l2l_step import model_parts

    model = OlmoeForCausalLM(OlmoeConfig(
        vocab_size=16, hidden_size=16, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, num_experts=2, num_experts_per_tok=1,
    ))
    model.config.output_router_logits = False
    assert model_parts(model)[0] is model
    model.config.output_router_logits = True
    with pytest.raises(ValueError, match="on OLMoE requires output_router_logits=false"):
        model_parts(model)


def _reader(tmp_path, count=3):
    import torch

    from soup_cli.utils.expert_stream import ExpertShardReader, write_expert_shard

    path = str(tmp_path / "experts_001.safetensors")
    pairs = [(torch.full((6, 4), float(e)), torch.full((4, 3), float(e))) for e in range(count)]
    info = write_expert_shard(path, pairs, quantise=False)
    return ExpertShardReader(
        path, count=count, shapes=info.shapes, quant_specs={}, dtype="float32",
    )


def test_an_expert_file_changed_in_place_is_refused_before_a_group_read(tmp_path):
    import os

    reader = _reader(tmp_path)
    reader.validate_identity()
    with open(reader.path, "r+b") as handle:
        handle.seek(-1, os.SEEK_END)
        handle.write(b"!")
    later = os.stat(reader.path).st_mtime_ns + 10**9
    os.utime(reader.path, ns=(later, later))
    with pytest.raises(ValueError, match="changed on disk"):
        reader.validate_identity()
    assert reader._handle is None


@pytest.mark.parametrize("width", [0, 5, True, 2.0, "2"])
def test_the_group_buffer_refuses_a_width_outside_one_to_four(tmp_path, width):
    from soup_cli.utils.expert_stream import plan_grouped_expert_buffer

    reader = _reader(tmp_path)
    one = plan_grouped_expert_buffer(reader, dtype="float32", group_width=1)
    four = plan_grouped_expert_buffer(reader, dtype="float32", group_width=4)
    assert (four.dense_bytes, four.weight_bytes) == (4 * one.dense_bytes, 4 * one.weight_bytes)
    assert four.host_staging_bytes == one.host_staging_bytes
    with pytest.raises(ValueError, match="group_width must be an integer from 1 to 4"):
        plan_grouped_expert_buffer(reader, dtype="float32", group_width=width)


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
def test_packed_groups_need_bf16_and_quantized_weights(tmp_path, dtype):
    from soup_cli.utils.expert_stream import plan_grouped_expert_buffer

    reader = _reader(tmp_path)
    with pytest.raises(ValueError, match="backend='fused_nf4' requires BF16 NF4 weights"):
        plan_grouped_expert_buffer(reader, dtype=dtype, group_width=1, packed_only=True)


def _pool(reader, **kwargs):
    from soup_cli.utils.expert_stream import ExpertBufferPool

    return ExpertBufferPool(
        reader, device="cpu", dtype="float32", weight_budget_bytes=2**20, **kwargs
    )


@pytest.mark.parametrize("extra", [{"prefetch": True}, {"transfer": "packed"}])
def test_groups_use_the_synchronous_transfer_only(tmp_path, extra):
    with pytest.raises(ValueError, match="stream_experts needs synchronous expert transfer"):
        _pool(_reader(tmp_path), group_width=2, **extra)


def test_a_group_lease_takes_ascending_unique_ids_within_the_width(tmp_path):
    import torch

    reader = _reader(tmp_path)
    pool = _pool(reader, group_width=2)

    def lease(experts):
        sizes = []
        with pool.lease_group(
            reader, experts, phase="init_forward", layer_idx=1, read_bytes=sizes
        ) as pairs:
            values = [(gate[0, 0].item(), down[0, 0].item()) for gate, down in pairs]
            assert all(torch.equal(gate, gate[0, 0].expand(6, 4)) for gate, _ in pairs)
        return values, sizes

    try:
        for experts in ((), (0, 1, 2), (1, 0), (1, 1), (0, 3), (-1, 0), (True,), (0.0,)):
            with pytest.raises(ValueError, match="group IDs must be unique, ascending"):
                lease(experts)
        assert pool.fetches == pool.groups_loaded == 0
        values, sizes = lease((0, 2))
        assert values == [(0.0, 0.0), (2.0, 2.0)]
        assert len(sizes) == 2 and sum(sizes) == pool.logical_bytes_read > 0
        assert (pool.fetches, pool.groups_loaded) == (2, 1)
    finally:
        pool.close()
        reader.close()


def test_a_grouped_pool_checks_its_policy_and_file_before_each_lease(tmp_path, monkeypatch):
    reader = _reader(tmp_path)
    pool = _pool(reader, group_width=2)
    calls = []

    class Compute:
        gemm = None

        def check_reference_policy(self):
            calls.append("policy")

        def close(self):
            calls.append("close")

    monkeypatch.setattr(reader, "validate_identity", lambda: calls.append("file"))
    with pool.lease(reader, 0):
        pass
    assert calls == []
    pool.group_compute = Compute()
    with pool.lease(reader, 0):
        assert calls == ["policy", "file"]
    pool.close()
    assert calls == ["policy", "file", "close"]
    reader.close()


@pytest.mark.parametrize("grouped", [False, True])
def test_an_unknown_end_of_a_group_lease_retires_the_arena(tmp_path, monkeypatch, grouped):
    from types import SimpleNamespace

    reader = _reader(tmp_path)
    pool = _pool(reader)
    if grouped:
        pool.group_compute = SimpleNamespace(
            gemm=None, check_reference_policy=lambda: None, close=lambda: None,
        )

    def fail():
        raise RuntimeError("wait failed")

    with monkeypatch.context() as patch:
        patch.setattr(pool, "_lease_end", fail)
        with pytest.raises(RuntimeError, match="wait failed"):
            with pool.lease(reader, 0):
                pass
    assert pool._closed is grouped
    pool.close()
    reader.close()


def test_a_failed_group_lease_waits_in_full_and_closes_the_file(tmp_path, monkeypatch):
    reader = _reader(tmp_path)
    pool = _pool(reader)
    ends = []
    monkeypatch.setattr(pool, "_synchronize", lambda: ends.append("full"))
    monkeypatch.setattr(pool, "_lease_end", lambda: ends.append("lease"))
    with pool.lease(reader, 0):
        pass
    assert ends[-1] == "lease"
    ends.clear()
    with pytest.raises(RuntimeError, match="expert failed"):
        with pool.lease(reader, 0):
            ends.clear()
            raise RuntimeError("expert failed")
    assert ends == ["full"]
    assert reader._handle is None
    pool.close()
    reader.close()


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({}, "OLMoE streaming requires training.stream_experts"),
        (
            {"stream_experts": {}, "l2l_two_read_experts": True},
            "OLMoE streaming requires training.l2l_two_read_experts=false",
        ),
    ],
)
def test_olmoe_setup_names_the_missing_setting(
    expert_setup, monkeypatch, settings, message  # noqa: F811
):
    from types import SimpleNamespace

    from soup_cli.utils import kimi_k2

    setup, builder = expert_setup
    monkeypatch.setattr(
        kimi_k2, "load_stream_model_config", lambda *_a, **_k: SimpleNamespace(model_type="olmoe")
    )
    with pytest.raises(ValueError, match=message):
        setup(l2l=True, **settings)
    builder.assert_not_called()


def test_the_setup_checks_the_backend_before_the_runtime_is_built(expert_setup):  # noqa: F811
    setup, builder = expert_setup
    with pytest.raises(ValueError, match="backend='triton' requires CUDA BF16"):
        setup(l2l=True, stream_experts={
            "backend": "triton",
        })
    builder.assert_not_called()


@pytest.mark.parametrize("grouped", [False, True])
def test_the_setup_reserves_the_memory_of_the_grouped_plan(tmp_path, monkeypatch, grouped):
    from soup_cli.trainer.stream_setup import _expert_buffer_requirements
    from soup_cli.utils import expert_training
    from tests.test_expert_stream import _shard, _tiny_deepseek_v3

    weights, _ = _tiny_deepseek_v3(tmp_path)
    index = _shard(tmp_path, weights, expert_layout="per_expert")
    monkeypatch.setattr(
        expert_training, "expert_training_reservations", lambda *_a, **_k: (11, 13)
    )
    options = object() if grouped else None
    reserved = _expert_buffer_requirements(
        str(tmp_path / "shards"), index, device="cpu", stream_experts=options
    )
    assert (reserved == (11, 13)) is grouped


# The fixture has a 6 GB decoder store, 10 GB of free RAM and 100 GB of physical RAM.
# A run stays in RAM while 70% of the free RAM, minus the staging, holds the store.
@pytest.mark.parametrize(
    ("pool_bytes", "tier"), [(0, "ram"), (400_000_000, "ram"), (1_000_000_000, "disk")]
)
def test_the_cpu_arena_is_charged_to_free_ram_once(
    expert_setup, pool_bytes, tier  # noqa: F811
):
    setup, builder = expert_setup
    with pytest.raises(_ReachedRuntimeBuilderError):
        setup(
            l2l=True, stream_source="auto", staging_bytes=500_000_000, pool_bytes=pool_bytes,
            stream_experts={},
        )
    assert builder.call_args.kwargs["tier"] == tier
    assert builder.call_args.kwargs["stream_experts"].backend == "grouped"


@pytest.mark.parametrize(("pool_bytes", "fits"), [(9_499_999_999, True), (9_500_000_000, False)])
def test_the_arena_and_staging_stay_below_free_ram(
    expert_setup, pool_bytes, fits  # noqa: F811
):
    setup, builder = expert_setup
    with pytest.raises((ValueError, RuntimeError)) as caught:
        setup(
            l2l=True, stream_source="auto", staging_bytes=500_000_000, pool_bytes=pool_bytes,
            stream_experts={},
        )
    refused = "training.stream_experts exceeds available host RAM" in str(caught.value)
    assert refused is not fits
    builder.assert_not_called()


@pytest.mark.parametrize("known", [True, False])
def test_the_cpu_arena_is_charged_to_physical_ram(
    expert_setup, monkeypatch, known  # noqa: F811
):
    from soup_cli.utils import layer_stream

    setup, builder = expert_setup
    monkeypatch.setattr(layer_stream, "free_ram_bytes", lambda: 50_000_000_000)
    monkeypatch.setattr(
        layer_stream, "total_ram_bytes", lambda: 14_000_000_000 if known else None
    )
    with pytest.raises((ValueError, _ReachedRuntimeBuilderError)) as caught:
        setup(
            l2l=True, stream_source="ram", staging_bytes=1_000_000_000,
            pool_bytes=2_000_000_000, stream_experts={},
        )
    # 7 GB is below 55% of 14 GB (7.7) and above 55% of the 12 GB the arena leaves (6.6)
    assert ("exceeds 55% of physical RAM (12.0 GB)" in str(caught.value)) is known
    assert builder.called is not known


def test_the_setup_without_a_ram_probe_leaves_the_free_figure_alone(
    expert_setup, monkeypatch  # noqa: F811
):
    from soup_cli.utils import layer_stream

    setup, builder = expert_setup
    monkeypatch.setattr(layer_stream, "free_ram_bytes", lambda: None)
    with pytest.raises(_ReachedRuntimeBuilderError):
        setup(
            l2l=True, staging_bytes=500_000_000, pool_bytes=400_000_000, stream_experts={},
        )
    builder.assert_called_once()


@pytest.mark.parametrize("grouped", [False, True])
def test_the_trainer_hands_the_item_tensor_to_a_grouped_step_only(monkeypatch, grouped):
    import contextlib
    from types import SimpleNamespace

    import torch

    from soup_cli.trainer import l2l_trainer

    class _StepError(Exception):
        pass

    seen = []

    def run_window(state, model, ids, labels, n_items, device, scaler=None):
        seen.append(n_items)
        raise _StepError

    monkeypatch.setattr(l2l_trainer, "run_window", run_window)
    trainer = l2l_trainer.make_l2l_trainer_class(type("Base", (), {}))()
    trainer.args = SimpleNamespace(device="cpu", neftune_noise_alpha=None)
    trainer.accelerator = SimpleNamespace(autocast=contextlib.nullcontext)
    pool = SimpleNamespace(group_compute=object() if grouped else None)
    trainer._soup_l2l = SimpleNamespace(
        runtime=SimpleNamespace(device="cpu", expert_pool=pool), window=[{}], position=0,
        has_dropout=False, routing_oracle=False, loss=SimpleNamespace(
            divisor=lambda *_a, **_k: 1, read_window=lambda *_a, **_k: ([], [])
        ),
    )
    supplied = torch.tensor(13)
    with pytest.raises(_StepError):
        trainer.training_step(torch.nn.Identity(), {}, supplied)
    assert (seen[0] is supplied) is grouped
    assert int(seen[0]) == 13
    trainer._soup_l2l.window, trainer._soup_l2l.position = [{}], 0
    with pytest.raises(_StepError):
        trainer.training_step(torch.nn.Identity(), {}, None)
    assert seen[1] is None


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"stream_expert_gemm": "batch_invariant"}, "training.stream_expert_gemm='native'"),
        (
            {"stream_experts": {"backend": "fused_nf4", "native_rows_from": None}},
            "backend='fused_nf4' requires training.quantization=4bit",
        ),
        ({"task": "dpo"}, "training.stream_experts requires task='sft'"),
    ],
)
def test_grouped_experts_refuses_an_unsupported_combination(settings, message):
    fields = {"l2l": True, "stream_expert_layout": "per_expert", "stream_experts": {}}
    if settings.get("stream_expert_gemm"):
        fields["l2l_route_preserving_mbr"] = True
    with pytest.raises(ValueError) as caught:
        _config(**{**fields, **settings})
    assert message in str(caught.value)


@pytest.mark.parametrize("field", [
    "group_width", "weight_budget_bytes", "activation_budget_bytes", "call_budget_bytes",
    "native_rows_max", "native_rows_from",
])
@pytest.mark.parametrize("value", [128.0, "128"])
def test_grouped_experts_names_a_field_that_is_not_an_integer(field, value):
    from soup_cli.config.schema import ExpertStreamConfig

    with pytest.raises(ValueError, match=f"stream_experts.{field} must be an integer"):
        ExpertStreamConfig(**{field: value})


@pytest.mark.parametrize("row_policy", [
    {}, {"native_rows_max": 16, "native_rows_from": None}, {"native_rows_from": 481},
])
def test_packed_experts_have_one_row_policy(row_policy):
    from soup_cli.config.schema import ExpertStreamConfig

    assert ExpertStreamConfig(backend="fused_nf4", native_rows_from=None).native_rows_max == 128
    with pytest.raises(ValueError, match="uses native_rows_max=128 and requires"):
        ExpertStreamConfig(backend="fused_nf4", **row_policy)


@pytest.mark.parametrize("grouped", [False, True])
def test_a_cpu_run_with_grouped_experts_keeps_the_trainer_on_the_cpu(
    tmp_path, monkeypatch, grouped
):
    from soup_cli.config.schema import ExpertStreamConfig
    from tests.test_issue341_seed_and_fullft import _wrapper

    pytest.importorskip("peft")
    wrapper, dataset = _wrapper(tmp_path, monkeypatch)
    if grouped:
        wrapper.config.training.stream_experts = ExpertStreamConfig()
    wrapper.setup(dataset)
    assert wrapper.trainer.args.use_cpu is True


def test_the_cuda_arena_is_not_charged_to_host_ram(expert_setup, monkeypatch):  # noqa: F811
    import torch

    from soup_cli.trainer import stream_setup
    from soup_cli.utils import layer_stream

    setup, builder = expert_setup
    monkeypatch.setattr(stream_setup, "refuse_if_data_parallel", lambda device: None)
    monkeypatch.setattr(layer_stream, "resolve_stream_dtype", lambda device: "float32")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (10**11, 10**11))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device=None: 0)
    with pytest.raises(_ReachedRuntimeBuilderError):
        setup(
            l2l=True, stream_source="auto", staging_bytes=500_000_000,
            pool_bytes=20_000_000_000, device="cuda:0", stream_experts={"backend": "sequential"},
        )
    assert builder.call_args.kwargs["tier"] == "ram"


@pytest.mark.parametrize(
    ("levers", "message"),
    [
        ({"expert_pool": False}, "training.stream_experts needs expert_pool=True"),
        ({"expert_prefetch": True}, "requires synchronous expert transfer and native expert GEMM"),
        (
            {"expert_gemm": "batch_invariant"},
            "requires synchronous expert transfer and native expert GEMM",
        ),
        (
            {"expert_gemm": "segmented", "stream_experts": {"backend": "triton"}},
            "segmented' requires training.stream_experts.backend='sequential' or CPU 'grouped'",
        ),
    ],
)
def test_the_runtime_names_a_lever_grouped_experts_cannot_use(tmp_path, levers, message):
    from soup_cli.config.schema import ExpertStreamConfig

    options = {"expert_pool": True, **levers}
    options["stream_experts"] = ExpertStreamConfig(**options.pop("stream_experts", {}))
    with pytest.raises(ValueError, match=message):
        _build(tmp_path, **options)


def test_the_builder_refuses_olmoe_without_grouped_experts():
    from types import SimpleNamespace

    from soup_cli.utils.layer_stream_runtime import build_streamed_model

    with pytest.raises(ValueError, match="OLMoE streaming requires training.stream_experts"):
        build_streamed_model(
            model_id="unused", shard_dir="unused", index=SimpleNamespace(arch="olmoe"),
            lora_config=None,
        )


@pytest.mark.parametrize("stage", ["pool", "install"])
def test_a_failed_expert_setup_closes_what_it_opened(tmp_path, monkeypatch, caplog, stage):
    from soup_cli.config.schema import ExpertStreamConfig
    from soup_cli.utils import expert_stream
    from soup_cli.utils.expert_training import ExpertGroupCompute

    closed = []

    def fail(*args, **kwargs):
        raise RuntimeError("setup failed")

    compute_close = ExpertGroupCompute.close
    pool_close = expert_stream.ExpertBufferPool.close
    monkeypatch.setattr(
        ExpertGroupCompute, "close", lambda self: (closed.append("compute"), compute_close(self))
    )
    monkeypatch.setattr(
        expert_stream.ExpertBufferPool, "close",
        lambda self: (closed.append("pool"), pool_close(self)),
    )
    target = (expert_stream.ExpertBufferPool, "__init__") if stage == "pool" else (
        expert_stream, "install_expert_streaming"
    )
    monkeypatch.setattr(*target, fail)
    with pytest.raises(RuntimeError, match="setup failed"):
        _build(tmp_path, expert_pool=True, stream_experts=ExpertStreamConfig())
    assert closed == (["compute"] if stage == "pool" else ["pool", "compute"])
    assert "failed to clean up" not in caplog.text


def test_a_failed_plain_expert_setup_without_a_pool_reports_only_its_own_error(
    tmp_path, monkeypatch, caplog
):
    from soup_cli.utils import expert_stream

    def fail(*args, **kwargs):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(expert_stream, "install_expert_streaming", fail)
    with pytest.raises(RuntimeError, match="setup failed"):
        _build(tmp_path, expert_pool=False)
    assert "failed to clean up" not in caplog.text


@pytest.mark.parametrize("closable", [False, True])
def test_a_failed_streaming_setup_closes_a_source_that_can_close(
    tmp_path, monkeypatch, caplog, closable
):
    from soup_cli.utils import layer_stream_runtime

    closed = []
    source = layer_stream_runtime.RamSource
    if closable:
        monkeypatch.setattr(source, "close", lambda self: closed.append(1), raising=False)
    else:
        monkeypatch.setattr(source, "close", None, raising=False)

    def fail(*args, **kwargs):
        raise RuntimeError("setup failed")

    monkeypatch.setattr(layer_stream_runtime, "LayerBufferPool", fail)
    with pytest.raises(RuntimeError, match="setup failed"):
        _build(tmp_path)
    assert closed == ([1] if closable else [])
    assert "failed to clean up" not in caplog.text


@pytest.mark.parametrize("grouped", [False, True])
def test_the_step_keeps_the_item_tensor_for_grouped_experts_only(tmp_path, monkeypatch, grouped):
    import torch

    from soup_cli.config.schema import ExpertStreamConfig
    from soup_cli.utils import l2l_step
    from tests.test_l2l_moe import _store

    seen = []
    head = l2l_step.sft_head
    monkeypatch.setattr(
        l2l_step, "sft_head", lambda labels, total: (seen.append(total), head(labels, total))[1]
    )
    model, runtime = _build(
        tmp_path, expert_pool=True,
        **({"stream_experts": ExpertStreamConfig()} if grouped else {}),
    )
    try:
        batches = _micro_batches(2)
        step = l2l_step.L2LStep(
            model, runtime, l2l_step.capture_layer_call(model, batches[0])
        )
        supplied = torch.tensor(13)
        step.run(batches, _store(2), labels=batches, n_items=supplied)
    finally:
        runtime.close()
    assert (seen[0] is supplied) is grouped
    assert int(seen[0]) == 13


def test_the_packed_arena_holds_no_dense_weight():
    from types import SimpleNamespace

    from soup_cli.utils.expert_stream import plan_grouped_expert_buffer
    from tests.test_expert_stream import _nf4_spec

    shapes = {"gate_up": (64, 32), "down": (32, 32)}
    reader = SimpleNamespace(
        shapes=shapes, quant_specs={part: _nf4_spec(shape) for part, shape in shapes.items()},
        max_span=4096,
    )
    common = dict(dtype="bfloat16", group_width=1)
    packed = plan_grouped_expert_buffer(reader, packed_only=True, **common)
    # 1024 + 512 packed bytes, 128 + 64 of statistics and the 64-byte table, each at 256 bytes
    assert (packed.weight_bytes, packed.dense_bytes) == (2560, 0)
    dense = plan_grouped_expert_buffer(reader, **common)
    assert dense.weight_bytes >= packed.packed_and_stats_bytes + (64 * 32 + 32 * 32) * 2


def test_a_packed_weight_is_refused_after_its_lease():
    from types import SimpleNamespace

    import torch

    from soup_cli.utils.expert_stream import ExpertBufferPool
    from tests.test_expert_stream import _nf4_spec

    shapes = {"gate_up": (64, 32), "down": (32, 32)}
    buffers = {"code": torch.zeros(16)}
    for part, (rows, columns) in shapes.items():
        buffers[f"{part}:0"] = torch.zeros(rows * columns // 2, dtype=torch.uint8)
        buffers[f"{part}:1"] = torch.zeros(rows * columns // 64)
    token = object()
    pool = SimpleNamespace(
        _specs={part: _nf4_spec(shape) for part, shape in shapes.items()}, _shapes=shapes,
        _closed=False, _lease_token=token,
    )
    pair = ExpertBufferPool._packed_pair(pool, buffers, token)
    check = pair[0].packed._soup_stream_owner_check
    check()
    for change in ({"_closed": True}, {"_lease_token": None}, {"_lease_token": object()}):
        vars(pool).update({"_closed": False, "_lease_token": token, **change})
        with pytest.raises(RuntimeError, match="lease expired or pool was recycled"):
            check()


def _grouped_module(tmp_path, *, gemm=None, two_reads=False, act_fn=None, **options):
    import torch

    from soup_cli.config.schema import ExpertStreamConfig
    from soup_cli.utils.expert_stream import streamed_experts_class
    from soup_cli.utils.expert_training import ExpertGroupCompute

    reader = _reader(tmp_path)
    pool = _pool(reader, group_width=2)
    pool.group_compute = ExpertGroupCompute(
        reader, ExpertStreamConfig(group_width=2, **options), device="cpu", dtype="float32",
    )
    pool.group_compute.gemm = gemm
    module = streamed_experts_class()(
        reader, pool, act_fn or torch.nn.SiLU(), 0, two_reads=two_reads
    )
    return module, pool, reader


@pytest.mark.parametrize("two_reads", [False, True])
def test_a_grouped_forward_builds_the_node_of_its_read_mode(tmp_path, two_reads):
    import torch

    module, pool, reader = _grouped_module(tmp_path, two_reads=two_reads)
    try:
        output = module(
            torch.ones(4, 4, requires_grad=True), torch.tensor([[0], [1], [1], [2]]),
            torch.ones(4, 1, requires_grad=True),
        )
        names, queue = set(), [output.grad_fn]
        while queue:
            node = queue.pop()
            if node is not None and node not in names:
                names.add(node)
                queue.extend(parent for parent, _ in node.next_functions)
        kinds = {type(node).__name__ for node in names}
        assert ("PooledWeightedExpertBackward" in kinds) is two_reads
        assert ("PooledExpertBackward" in kinds) is not two_reads
    finally:
        pool.close()
        reader.close()


def test_the_cuda_gemm_takes_bf16_activations_only(tmp_path):
    import torch

    module, pool, reader = _grouped_module(tmp_path, gemm=object())
    try:
        with pytest.raises(ValueError, match="requires CUDA BF16 activations"):
            module(torch.ones(2, 4), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1))
        assert pool.fetches == 0
    finally:
        pool.group_compute.gemm = None
        pool.close()
        reader.close()


def test_the_activation_budget_is_checked_before_any_read(tmp_path):
    import torch

    module, pool, reader = _grouped_module(tmp_path, activation_budget_bytes=1)
    try:
        with pytest.raises(ValueError, match="activation_budget_bytes exceeded before expert"):
            module(torch.ones(2, 4), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1))
        assert pool.fetches == 0
    finally:
        pool.close()
        reader.close()


def _hooked_silu():
    import torch

    act = torch.nn.SiLU()
    act.register_forward_hook(lambda *_args: None)
    return act


@pytest.mark.parametrize("backend", ["triton", "grouped"])
@pytest.mark.parametrize("case", ["gelu", "hooked"])
def test_the_fused_activation_refuses_another_activation_without_grad(
    tmp_path, monkeypatch, backend, case
):
    import torch

    from soup_cli.utils import expert_group_activation

    monkeypatch.setattr(
        expert_group_activation, "fused_swiglu", lambda *_a, **_k: pytest.fail("kernel was called")
    )
    act = torch.nn.GELU() if case == "gelu" else _hooked_silu()
    module, pool, reader = _grouped_module(tmp_path, act_fn=act)
    compute = pool.group_compute
    compute.options = compute.options.model_copy(update={"backend": backend})
    call = (torch.ones(2, 4), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1))
    try:
        with torch.no_grad():
            if backend == "triton":
                with pytest.raises(
                    ValueError, match=r"backend='triton' computes SiLU and requires an unmodified"
                ):
                    module(*call)
                assert pool.fetches == 0
            else:
                assert module(*call).shape == (2, 4)
    finally:
        pool.close()
        reader.close()


def test_the_fused_activation_runs_for_a_plain_silu_without_grad(tmp_path, monkeypatch):
    import torch

    from soup_cli.utils import expert_group_activation

    kernel = []

    def fused(matrix, *, output_budget_bytes):
        kernel.append(1)
        gate, up = matrix.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    monkeypatch.setattr(expert_group_activation, "fused_swiglu", fused)
    module, pool, reader = _grouped_module(tmp_path)
    compute = pool.group_compute
    compute.options = compute.options.model_copy(update={"backend": "triton"})
    try:
        with torch.no_grad():
            module(torch.ones(2, 4), torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1))
        assert kernel == [1]
    finally:
        pool.close()
        reader.close()
