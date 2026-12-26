"""Online DPO pairwise-judge gradients under ordinary two-rank DDP (#3469)."""

from datetime import timedelta
from pathlib import Path
from time import monotonic

import pytest

from tests.test_issue1225_online_dpo_unranked_pairs import (
    _ATOL,
    _RTOL,
    _base_trainer_cls,
    _build,
    _fixed_judge,
    _move_off_the_reference,
    _Ranked,
    _Replay,
    needs_pairwise_judge,
)

# Each entry is (prompt index, verdict). The first two go to rank 0.
_LAYOUTS = {
    "all_ranked": [(0, 0), (1, 1), (2, 0), (3, 1)],
    "equal_partial": [(0, 0), (1, -1), (2, 0), (3, -1)],
    "one_plus_two": [(0, 0), (1, -1), (2, 0), (3, 1)],
    "two_plus_one": [(0, 0), (2, 0), (1, -1), (3, 1)],
    "empty_rank": [(0, 0), (1, 1), (2, -1), (3, -1)],
    "rank_zero_empty": [(2, -1), (3, -1), (0, 0), (1, 1)],
    "both_empty": [(0, -1), (1, -1), (2, -1), (3, -1)],
}


def _trainer(root, patch):
    return _build(
        root, patch, _Ranked(), extra="  gradient_accumulation_steps: 2\n"
    ).trainer


def _distributed_steps(rank, root, patch):
    import torch
    from torch.nn.parallel import DistributedDataParallel

    data = torch.load(root / "replay.pt", map_location="cpu", weights_only=True)
    patch.setattr("tests._tiny_hf_models.tiny_model_dir", lambda _arch: data["base"])
    trainer = _trainer(root / f"rank-{rank}", patch)
    assert trainer.accelerator.num_processes == 2
    assert trainer.accelerator.device.type == "cpu"
    trainer.model.load_state_dict(data["params"])
    model = trainer.accelerator.prepare_model(trainer.model)
    assert isinstance(model, DistributedDataParallel)
    trainable = [p for p in model.parameters() if p.requires_grad]

    def step(layout):
        pairs = _LAYOUTS[layout][rank * 2 : rank * 2 + 2]
        indices, verdicts = zip(*pairs, strict=True)
        rows = [*indices, *(i + len(data["prompts"]) for i in indices)]
        generated = tuple(t[rows] for t in data["generated"])
        trainer._generate = lambda *args, **kwargs: generated
        trainer.judge = _fixed_judge(verdicts)
        trainer.training_step(model, {"prompt": [data["prompts"][i] for i in indices]})

    gradients = {}
    for name in _LAYOUTS:
        model.zero_grad(set_to_none=True)
        step(name)
        gradients[name] = torch.cat([p.grad.flatten() for p in trainable])
    for name, second in (("accumulated", "empty_rank"), ("empty_second_step", "both_empty")):
        model.zero_grad(set_to_none=True)
        with model.no_sync():
            step("one_plus_two")
        step(second)
        gradients[name] = torch.cat([p.grad.flatten() for p in trainable])
    torch.save(gradients, root / f"gradients-{rank}.pt")


def _short_reply(rank, _root, _patch):
    import torch
    from torch.nn.parallel import DistributedDataParallel

    from soup_cli.trainer.online_dpo_ranking import _PairStep

    model = DistributedDataParallel(torch.nn.Linear(1, 1))
    step = _PairStep(model, torch.device("cpu"))
    ranks = [0] if rank == 0 else [0, 1]
    message = "returned 1 ranks for 2 completion pairs" if rank == 0 else "another DDP rank"
    with pytest.raises(ValueError, match=message):
        step.record(ranks, n_pairs=2)


def _worker(rank, directory, exercise):
    import gc

    import torch
    import torch.distributed as dist

    root = Path(directory)
    torch.set_num_threads(1)
    with pytest.MonkeyPatch.context() as patch:
        env = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": 2, "LOCAL_WORLD_SIZE": 2}
        for key, value in env.items():
            patch.setenv(key, str(value))
        # Accelerate also passes local GPU IDs to its MULTI_CPU barrier. This group is Gloo.
        patch.setattr(
            "accelerate.state.PartialState.wait_for_everyone", lambda self: dist.barrier()
        )
        dist.init_process_group(
            "gloo", init_method=(root / "rendezvous").as_uri(), rank=rank, world_size=2,
            timeout=timedelta(seconds=90),
        )
        try:
            exercise(rank, root, patch)
            gc.collect()  # Release the trainer and its DDP reducer before group teardown.
            dist.barrier()
        finally:
            dist.destroy_process_group()


def _run_two_ranks(root, exercise):
    import torch

    if not torch.distributed.is_available() or not torch.distributed.is_gloo_available():
        pytest.skip("two CPU ranks require Gloo")
    workers = torch.multiprocessing.spawn(_worker, args=(str(root), exercise), nprocs=2, join=False)
    deadline = monotonic() + 180
    try:
        while not workers.join(timeout=max(0, deadline - monotonic())):
            assert monotonic() < deadline, "Two-rank Online DPO timed out"
    finally:
        for process in workers.processes:
            if process.is_alive():
                process.kill()
            process.join()


@pytest.fixture(scope="module")
def ddp_replay(tmp_path_factory):
    import torch

    root = tmp_path_factory.mktemp("online-dpo-ddp")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ACCELERATE_USE_CPU", "true")
        patch.setenv("ACCELERATE_MIXED_PRECISION", "no")
        patch.setenv("HF_HUB_OFFLINE", "1")
        patch.setenv("OMP_NUM_THREADS", "1")
        patch.setenv("MKL_NUM_THREADS", "1")
        from tests._tiny_hf_models import tiny_model_dir

        base = tiny_model_dir("gpt2")
        trainer = _trainer(root / "reference", patch)
        _move_off_the_reference(trainer.model)
        replay = _Replay(trainer)
        torch.save({
            "base": str(base), "params": trainer.model.state_dict(),
            "prompts": replay.batch["prompt"], "generated": replay.generated,
        }, root / "replay.pt")
        expected = {}
        stock_step = _base_trainer_cls().training_step
        for name, layout in _LAYOUTS.items():
            valid = sorted((i, verdict) for i, verdict in layout if verdict != -1)
            if valid:
                indices, verdicts = zip(*valid, strict=True)
                # Bypass Soup's gradient hook so a common bug cannot corrupt both answers.
                _, expected[name] = replay.step(
                    _fixed_judge(verdicts), pairs=indices, step_fn=stock_step
                )
                assert expected[name].abs().max().item() > _ATOL
            else:
                expected[name] = torch.zeros_like(expected["all_ranked"])
        expected["accumulated"] = expected["one_plus_two"] + expected["empty_rank"]
        expected["empty_second_step"] = expected["one_plus_two"]

        _run_two_ranks(root, _distributed_steps)
    results = [torch.load(root / f"gradients-{r}.pt", weights_only=True) for r in range(2)]
    return expected, results


@needs_pairwise_judge
@pytest.mark.parametrize("layout", [*_LAYOUTS, "accumulated", "empty_second_step"])
def test_ddp_matches_backward_over_only_the_valid_pairs(ddp_replay, layout):
    import torch

    expected, results = ddp_replay
    torch.testing.assert_close(results[0][layout], results[1][layout], atol=0, rtol=0)
    atol = 0 if layout == "both_empty" else _ATOL
    torch.testing.assert_close(results[0][layout], expected[layout], atol=atol, rtol=_RTOL)


@needs_pairwise_judge
def test_one_short_reply_is_refused_by_both_ranks(tmp_path):
    _run_two_ranks(tmp_path, _short_reply)
