"""The real Torch 2.13 failure requires joint placement, not two shard counts."""

import os
import sys
import traceback
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def _old_accelerate(request, monkeypatch):
    """Run the placement itself; tests marked ``any_accelerate`` use the installed version."""
    if "any_accelerate" not in request.fixturenames:
        from soup_cli.utils import fsdp

        monkeypatch.setattr(fsdp, "_accelerate_needs_joint_placement", lambda: True)


@pytest.fixture
def any_accelerate():
    """Opt out of ``_old_accelerate``."""


@pytest.mark.parametrize(("version", "needed"), [
    ("1.10.0", True), ("1.14.0", True), ("1.14.1.dev0", True), ("1.15.0", False),
    ("1.16.0", False), ("1.15.0.dev0", False), ("2.0.0", False), ("0.34.2", True),
    ("unknown", False), ("1", False), ("x.y.z", False),
])
def test_only_accelerate_below_1_15_gets_the_placement(
    any_accelerate, monkeypatch, version, needed,
):
    accelerate = pytest.importorskip("accelerate")
    from soup_cli.utils import fsdp

    monkeypatch.setattr(accelerate, "__version__", version)
    placed = []
    monkeypatch.setattr(
        fsdp, "_shard_fsdp2_tied_embeddings", lambda *args: placed.append(args) or True
    )
    _, _, model = _tied_model()
    plugin = SimpleNamespace(fsdp_version=2)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    trainer = SimpleNamespace(model=model, accelerator=accelerator)
    assert fsdp.prepare_fsdp2_tied_embeddings(trainer) is needed
    assert bool(placed) is needed


def test_frozen_tied_embedding_and_head_are_placed_in_one_fsdp2_group(monkeypatch):
    import torch.nn as nn
    from torch.distributed import fsdp

    from soup_cli.utils.fsdp import prepare_fsdp2_tied_embeddings

    embed = nn.Embedding(8, 4)
    head = nn.Linear(4, 8, bias=False)
    head.weight = embed.weight
    embed.weight.requires_grad_(False)
    model = SimpleNamespace(get_input_embeddings=lambda: embed, get_output_embeddings=lambda: head)
    policy = object()
    plugin = SimpleNamespace(fsdp_version=2, mixed_precision_policy=policy, cpu_offload=None)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    calls = []
    monkeypatch.setattr(fsdp, "fully_shard",
                        lambda modules, **kwargs: calls.append((modules, kwargs)))
    assert prepare_fsdp2_tied_embeddings(SimpleNamespace(model=model, accelerator=accelerator))
    assert calls[0][0] == [embed, head]  # embedding alone creates the hardware failure
    assert calls[0][1]["reshard_after_forward"] is False
    assert calls[0][1]["mp_policy"] is policy
    assert embed.weight is head.weight


@pytest.mark.parametrize("variant", ["untied", "trainable", "fsdp1"])
def test_other_routes_are_not_rewritten(monkeypatch, variant):
    import torch.nn as nn
    from torch.distributed import fsdp

    from soup_cli.utils.fsdp import prepare_fsdp2_tied_embeddings

    embed = nn.Embedding(8, 4)
    head = nn.Linear(4, 8, bias=False)
    if variant != "untied":
        head.weight = embed.weight
    for module in (embed, head):
        module.requires_grad_(variant == "trainable")
    model = SimpleNamespace(get_input_embeddings=lambda: embed, get_output_embeddings=lambda: head)
    plugin = SimpleNamespace(fsdp_version=1 if variant == "fsdp1" else 2)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    monkeypatch.setattr(fsdp, "fully_shard", lambda *a, **k: pytest.fail("unexpected placement"))
    assert not prepare_fsdp2_tied_embeddings(SimpleNamespace(model=model, accelerator=accelerator))


def test_non_distributed_trainer_is_a_noop():
    from soup_cli.utils.fsdp import prepare_fsdp2_tied_embeddings

    assert not prepare_fsdp2_tied_embeddings(SimpleNamespace())


def _run_and_leave(rank, *args):
    """Run one rank and end the process without interpreter finalization (#3539, #3561)."""
    code = 0
    try:
        _prepare_two_cpu_ranks(rank, *args)
    except BaseException:
        traceback.print_exc()
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def _prepare_two_cpu_ranks(rank, rendezvous, ram_efficient, precision):
    """Exercise real FSDP2 DTensors and Accelerate full-state broadcast/load."""
    from types import MethodType
    from unittest.mock import patch

    import torch
    import torch.distributed as dist
    from accelerate import Accelerator
    from accelerate.state import PartialState
    from accelerate.utils import fsdp_utils
    from accelerate.utils.dataclasses import DynamoBackend
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import FSDPModule
    from torch.distributed.tensor import DTensor

    from soup_cli.utils.fsdp import (
        _accelerate_needs_joint_placement,
        prepare_fsdp2_tied_embeddings,
    )

    class TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8, bias=False)
            self.tie_weights()
            self.embed.requires_grad_(False)
            self.adapter = torch.nn.Linear(4, 4, bias=False)
            self.register_buffer("scratch", torch.arange(4), persistent=False)

        def tie_weights(self):
            self.head.weight = self.embed.weight

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.head

    PartialState(cpu=True)  # Accelerate's upcast logger requires initialized state.
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        torch.manual_seed(42)
        model = TiedModel()
        if precision == "bf16":
            model.bfloat16()
        expected = {key: value.clone() for key, value in model.state_dict().items()}
        if ram_efficient and rank != 0:
            # Only rank 0 has loaded weights in this mode.
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
        plugin = SimpleNamespace(
            fsdp_version=2, cpu_ram_efficient_loading=ram_efficient,
            mixed_precision_policy=None, cpu_offload=None, ignored_modules=None,
            reshard_after_forward=True, auto_wrap_policy=None,
            set_auto_wrap_policy=lambda model: None, activation_checkpointing=False,
        )
        accelerator = SimpleNamespace(
            state=SimpleNamespace(fsdp_plugin=plugin,
                                  dynamo_plugin=SimpleNamespace(backend=DynamoBackend.NO)),
            device=torch.device("cpu"), fp8_backend=None, _models=[],
            torch_device_mesh=init_device_mesh("cpu", (2,), mesh_dim_names=("fsdp",)),
            parallelism_config=SimpleNamespace(fsdp_dim_names=("fsdp",)),
            mixed_precision=precision, is_main_process=rank == 0, is_fsdp2=True,
        )
        # Leave unrelated object/device preparation out of this CPU fixture;
        # the FSDP2 caller, full-state loader and optimizer remapping are real.
        accelerator._prepare_one = lambda obj, **kwargs: obj
        accelerator._get_named_parameters = MethodType(
            Accelerator._get_named_parameters, accelerator,
        )
        accelerator._prepare_fsdp2 = MethodType(Accelerator._prepare_fsdp2, accelerator)
        optimizer = torch.optim.AdamW([model.adapter.weight], lr=0.01)
        upstream_caller = Accelerator._prepare_fsdp2
        upstream_prepare = fsdp_utils.fsdp2_prepare_model
        original_load = fsdp_utils.fsdp2_load_full_state_dict
        loaded = []

        def checked_load(accelerator, model, full_sd, **kwargs):
            # A global shape on a DTensor is insufficient: the source must
            # still be the full ordinary CPU tensor, before any sharding.
            assert all(not isinstance(value, DTensor) for value in full_sd.values())
            assert full_sd["embed.weight"].shape == (8, 4)
            assert isinstance(model.embed, FSDPModule)
            assert isinstance(model.head, FSDPModule)
            loaded.append(True)
            return original_load(accelerator, model, full_sd, **kwargs)

        with patch.object(fsdp_utils, "fsdp2_load_full_state_dict", checked_load):
            trainer = SimpleNamespace(model=model, accelerator=accelerator)
            # From Accelerate 1.15 on, the same end state must come without this placement.
            needed = _accelerate_needs_joint_placement()
            assert prepare_fsdp2_tied_embeddings(trainer) is needed
            if ram_efficient:
                assert not isinstance(model.embed.weight, DTensor)
                assert not prepare_fsdp2_tied_embeddings(trainer)  # idempotent installation
            model, prepared_optimizer = accelerator._prepare_fsdp2(model, optimizer)

        assert len(loaded) == int(ram_efficient)
        assert prepared_optimizer is optimizer
        assert optimizer.param_groups[0]["params"][0] is model.adapter.weight
        assert Accelerator._prepare_fsdp2 is upstream_caller
        assert fsdp_utils.fsdp2_prepare_model is upstream_prepare
        assert model.embed.weight is model.head.weight
        assert model.embed._get_fsdp_state() is model.head._get_fsdp_state()
        for key, value in model.state_dict().items():
            assert isinstance(value, DTensor)
            assert value.shape == expected[key].shape
            # Accelerate versions differ in which bf16 weights they upcast; the values must not.
            allowed = {torch.float32} if precision == "no" else {torch.float32, torch.bfloat16}
            full = value.full_tensor()
            assert full.dtype in allowed
            torch.testing.assert_close(full, expected[key].to(full.dtype), rtol=0, atol=0)
        assert model.embed.weight.to_local().shape == (4, 4)
        assert torch.equal(model.scratch, torch.arange(4))
    finally:
        dist.destroy_process_group()


def _skip_without_internals():
    """Skip in the parent when the Accelerate/Torch internals the children use are absent."""
    try:
        from accelerate import Accelerator
        from accelerate.utils import fsdp_utils
        from accelerate.utils.dataclasses import DynamoBackend  # noqa: F401
        from torch.distributed.device_mesh import init_device_mesh  # noqa: F401
        from torch.distributed.fsdp import FSDPModule  # noqa: F401
        from torch.distributed.tensor import DTensor  # noqa: F401
    except ImportError as error:
        pytest.skip(f"Accelerate/Torch FSDP2 internals unavailable: {error}")
    needed = (
        hasattr(Accelerator, "_get_named_parameters"),
        hasattr(Accelerator, "_prepare_fsdp2"),
        hasattr(fsdp_utils, "fsdp2_prepare_model"),
        hasattr(fsdp_utils, "fsdp2_load_full_state_dict"),
        hasattr(fsdp_utils, "fsdp2_prepare_auto_wrap_policy"),
    )
    if not all(needed):
        pytest.skip("this Accelerate version lacks the FSDP2 preparation internals")


@pytest.mark.integration
@pytest.mark.parametrize("ram_efficient", [False, True])
@pytest.mark.parametrize("precision", ["no", "bf16"])
def test_real_two_rank_preparation_preserves_full_weights(tmp_path, ram_efficient, precision):
    import time

    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("two-CPU-rank setup regression requires Torch distributed/Gloo")
    _skip_without_internals()
    rendezvous = (tmp_path / "rendezvous").as_uri()
    context = mp.spawn(_run_and_leave, (rendezvous, ram_efficient, precision),
                       nprocs=2, join=False)
    deadline = time.monotonic() + 90
    try:
        while not context.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("FSDP2 setup exceeded 90 seconds (possible collective mismatch)")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)


def _tied_model(frozen=True):
    import torch.nn as nn

    embed = nn.Embedding(8, 4)
    head = nn.Linear(4, 8, bias=False)
    head.weight = embed.weight
    embed.weight.requires_grad_(not frozen)
    model = SimpleNamespace(get_input_embeddings=lambda: embed, get_output_embeddings=lambda: head)
    return embed, head, model


def _squash(text):
    return " ".join(text.split())


def test_unknown_accelerate_boundary_warns_and_leaves_weights_alone(capsys):
    from soup_cli.utils.fsdp import _SKIP_WARNING, prepare_fsdp2_tied_embeddings

    embed, head, model = _tied_model()
    original_weight = embed.weight
    plugin = SimpleNamespace(fsdp_version=2, cpu_ram_efficient_loading=True)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin),
                                  _prepare_fsdp2=lambda *args: None)
    assert prepare_fsdp2_tied_embeddings(
        SimpleNamespace(model=model, accelerator=accelerator)) is False
    out = _squash(capsys.readouterr().out)
    assert _squash(_SKIP_WARNING) in out
    assert _SKIP_WARNING == (
        "FSDP2: tied-embedding joint sharding was skipped on this Accelerate/Torch version; "
        "training continues with Accelerate's default placement."
    )
    assert embed.weight is head.weight is original_weight
    assert not hasattr(accelerator, "_soup_fsdp2_tied_embeddings")


def test_mesh_without_parallelism_config_warns_and_noops(monkeypatch, capsys):
    from torch.distributed import fsdp

    from soup_cli.utils.fsdp import _SKIP_WARNING, prepare_fsdp2_tied_embeddings

    _embed, _head, model = _tied_model()
    plugin = SimpleNamespace(fsdp_version=2, cpu_ram_efficient_loading=False)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin),
                                  torch_device_mesh=object())
    monkeypatch.setattr(fsdp, "fully_shard", lambda *a, **k: pytest.fail("unexpected placement"))
    assert prepare_fsdp2_tied_embeddings(
        SimpleNamespace(model=model, accelerator=accelerator)) is False
    assert _squash(_SKIP_WARNING) in _squash(capsys.readouterr().out)


def test_eager_path_skips_modules_that_are_already_fsdp(monkeypatch):
    from torch.distributed import fsdp

    from soup_cli.utils.fsdp import prepare_fsdp2_tied_embeddings

    embed, head, model = _tied_model()

    class _Marker(fsdp.FSDPModule):
        def __init__(self):  # no real FSDP state: only the isinstance check is exercised
            pass

    embed.__class__ = type("PlacedEmbedding", (_Marker, type(embed)), {})
    plugin = SimpleNamespace(fsdp_version=2, cpu_ram_efficient_loading=False)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    monkeypatch.setattr(fsdp, "fully_shard", lambda *a, **k: pytest.fail("placed twice"))
    assert not prepare_fsdp2_tied_embeddings(SimpleNamespace(model=model, accelerator=accelerator))
    assert head.weight is embed.weight


@pytest.mark.parametrize("candidate", ["not_a_function", "missing_name"])
def test_clone_with_globals_rejects_unsupported_callables(candidate):
    from soup_cli.utils.fsdp import _clone_with_globals, _UnsupportedAccelerateError

    def upstream():
        return other()  # noqa: F821

    def other():
        return 1

    function = {"not_a_function": len, "missing_name": upstream}[candidate]
    replacements = {"other": lambda: 2} if candidate == "not_a_function" else {"absent": 1}
    with pytest.raises(_UnsupportedAccelerateError):
        _clone_with_globals(function, replacements)


def _clone_fixture_helper():
    return 1


def _clone_fixture_upstream():
    return _clone_fixture_helper()


def test_clone_with_globals_rebinds_only_the_clone():
    from soup_cli.utils.fsdp import _clone_with_globals

    # Accelerate's callables resolve their helpers through module globals, so the
    # fixture must too: a function-local helper is a closure cell, not a global.
    clone = _clone_with_globals(_clone_fixture_upstream,
                                {"_clone_fixture_helper": lambda: 2})
    assert clone() == 2 and _clone_fixture_upstream() == 1


def _ram_efficient_accelerator(prepare, plugin=None):
    from types import MethodType

    plugin = plugin or SimpleNamespace(fsdp_version=2, cpu_ram_efficient_loading=True)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=plugin))
    accelerator._prepare_fsdp2 = MethodType(prepare, accelerator)
    return accelerator


def _upstream_caller(monkeypatch):
    """A caller and a preparation function shaped like Accelerate's, on its real module."""
    from types import FunctionType

    pytest.importorskip("accelerate.utils.fsdp_utils")
    from accelerate.utils import fsdp_utils

    calls = []

    def factory(plugin, model):
        calls.append((plugin, model))
        return "policy"

    monkeypatch.setattr(fsdp_utils, "fsdp2_prepare_auto_wrap_policy", factory, raising=False)

    def prepare_model_source(plugin, model):
        return fsdp2_prepare_auto_wrap_policy(plugin, model)  # noqa: F821

    def caller_source(self, plugin, model):
        return fsdp2_prepare_model(plugin, model)  # noqa: F821

    prepare_model = FunctionType(
        prepare_model_source.__code__, {"fsdp2_prepare_auto_wrap_policy": factory}
    )
    caller = FunctionType(caller_source.__code__, {"fsdp2_prepare_model": prepare_model})
    return caller, prepare_model, factory, calls


def test_deferred_hook_shards_only_for_its_own_plugin(monkeypatch):
    from soup_cli.utils import fsdp

    caller, _, _, calls = _upstream_caller(monkeypatch)
    _, _, model = _tied_model()
    accelerator = _ram_efficient_accelerator(caller)
    sharded = []
    monkeypatch.setattr(
        fsdp, "_shard_fsdp2_tied_embeddings", lambda acc, mod: sharded.append((acc, mod))
    )
    trainer = SimpleNamespace(model=model, accelerator=accelerator)
    assert fsdp.prepare_fsdp2_tied_embeddings(trainer)
    assert sharded == []  # deferred until Accelerate has captured the full weights
    other = object()
    assert accelerator._prepare_fsdp2(other, model) == "policy"
    assert sharded == []
    assert accelerator._prepare_fsdp2(accelerator.state.fsdp_plugin, model) == "policy"
    assert sharded == [(accelerator, model)]
    assert calls == [(other, model), (accelerator.state.fsdp_plugin, model)]


def test_a_second_preparation_leaves_the_installed_hook_alone(monkeypatch, capsys):
    from soup_cli.utils.fsdp import prepare_fsdp2_tied_embeddings

    caller, _, _, _ = _upstream_caller(monkeypatch)
    _, _, model = _tied_model()
    accelerator = _ram_efficient_accelerator(caller)
    trainer = SimpleNamespace(model=model, accelerator=accelerator)
    assert prepare_fsdp2_tied_embeddings(trainer)
    installed = accelerator._prepare_fsdp2
    assert prepare_fsdp2_tied_embeddings(trainer) is False
    assert accelerator._prepare_fsdp2 is installed
    assert capsys.readouterr().out == ""


def test_ram_efficient_loading_installs_nothing_for_an_untied_model(monkeypatch):
    import torch.nn as nn

    from soup_cli.utils.fsdp import prepare_fsdp2_tied_embeddings

    caller, _, _, _ = _upstream_caller(monkeypatch)
    embed, head = nn.Embedding(8, 4), nn.Linear(4, 8, bias=False)
    embed.requires_grad_(False)
    head.requires_grad_(False)
    model = SimpleNamespace(get_input_embeddings=lambda: embed, get_output_embeddings=lambda: head)
    accelerator = _ram_efficient_accelerator(caller)
    installed = accelerator._prepare_fsdp2
    trainer = SimpleNamespace(model=model, accelerator=accelerator)
    assert prepare_fsdp2_tied_embeddings(trainer) is False
    assert accelerator._prepare_fsdp2 is installed


def test_placement_skips_a_model_whose_tie_was_lost_before_the_hook_ran(monkeypatch):
    import torch.nn as nn
    from torch.distributed import fsdp as torch_fsdp

    from soup_cli.utils.fsdp import _shard_fsdp2_tied_embeddings

    monkeypatch.setattr(
        torch_fsdp, "fully_shard", lambda *a, **k: pytest.fail("unexpected placement")
    )
    embed, head, model = _tied_model()
    head.weight = nn.Parameter(embed.weight.detach().clone(), requires_grad=False)
    accelerator = SimpleNamespace(state=SimpleNamespace(fsdp_plugin=SimpleNamespace()))
    assert _shard_fsdp2_tied_embeddings(accelerator, model) is False


@pytest.mark.parametrize("missing", [True, False])
def test_an_unknown_policy_factory_is_refused_by_name(monkeypatch, missing):
    from types import FunctionType

    from soup_cli.utils.fsdp import _defer_fsdp2_tied_embeddings, _UnsupportedAccelerateError

    caller, prepare_model, _, _ = _upstream_caller(monkeypatch)
    bindings = {} if missing else {"fsdp2_prepare_auto_wrap_policy": lambda plugin, model: None}
    foreign = FunctionType(prepare_model.__code__, bindings)
    caller = FunctionType(caller.__code__, {"fsdp2_prepare_model": foreign})
    accelerator = _ram_efficient_accelerator(caller)
    message = "unknown FSDP2 auto-wrap-policy boundary"
    with pytest.raises(_UnsupportedAccelerateError, match=message):
        _defer_fsdp2_tied_embeddings(accelerator)
    assert not hasattr(accelerator, "_soup_fsdp2_tied_embeddings")
