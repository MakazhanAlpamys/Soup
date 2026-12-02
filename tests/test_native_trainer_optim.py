"""``soup_cli.trainer.native.optim`` against the installed transformers (CPU).

The native optimizer, parameter groups and LR schedule are built to be the ones
``transformers.Trainer`` builds, so each is compared with what the installed
transformers returns for the same arguments. The step plan and the warmup count
are checked against the numbers ``Trainer`` is known to compute.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")
nn = torch.nn

LR = 3e-3
WEIGHT_DECAY = 0.05


@pytest.fixture(scope="module")
def lora_model():
    from peft import LoraConfig, get_peft_model

    from tests._tiny_hf_models import build_llama, build_tokenizer

    tokenizer = build_tokenizer()
    torch.manual_seed(7)
    config = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0,
        task_type="CAUSAL_LM",
    )
    return get_peft_model(build_llama(tokenizer), config)


class _Names(nn.Module):
    """One parameter for every rule that keeps a name out of weight decay, and its near-misses."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(3, 3)  # weight decays, bias does not
        self.ln = nn.LayerNorm(3)  # excluded by module type
        self.norm = nn.Linear(3, 3, bias=False)  # excluded: a name part equal to "norm"
        self.x_norm = nn.Linear(3, 3, bias=False)  # excluded: ends in "_norm"
        self.normal = nn.Linear(3, 3, bias=False)  # decays: "normal" is not "norm"
        self.block = nn.Sequential(nn.Linear(3, 3), nn.LayerNorm(3))
        self.RMSNorm = nn.Linear(3, 3, bias=False)  # excluded: "rmsnorm", case-insensitive
        self.scale = nn.Parameter(torch.ones(1))  # a bare parameter decays


def test_decay_names_match_the_trainer(lora_model):
    from transformers import Trainer

    from soup_cli.trainer.native.optim import decay_parameter_names

    # The method does not use ``self``.
    assert decay_parameter_names(lora_model) == Trainer.get_decay_parameter_names(None, lora_model)
    names = _Names()
    assert decay_parameter_names(names) == Trainer.get_decay_parameter_names(None, names)
    expected = ["lin.weight", "normal.weight", "block.0.weight", "scale"]
    assert decay_parameter_names(names) == expected


def test_param_groups(lora_model):
    from soup_cli.trainer.native.optim import build_param_groups

    names = _Names()
    names.normal.weight.requires_grad_(False)
    decay, no_decay = build_param_groups(names, WEIGHT_DECAY)
    assert decay["weight_decay"] == WEIGHT_DECAY and no_decay["weight_decay"] == 0.0
    by_name = dict(names.named_parameters())
    # named_parameters order (a module's own parameters first); the frozen one is absent.
    expected_decay = ["scale", "lin.weight", "block.0.weight"]
    assert len(decay["params"]) == len(expected_decay)
    assert all(a is by_name[name] for a, name in zip(decay["params"], expected_decay))
    rest = [n for n, p in names.named_parameters() if p.requires_grad and n not in expected_decay]
    assert rest[0] == "lin.bias"  # named_parameters order, not sorted
    assert len(no_decay["params"]) == len(rest)
    assert all(a is by_name[name] for a, name in zip(no_decay["params"], rest))

    # LoRA: every trainable parameter decays, and the empty second group is kept.
    decay, no_decay = build_param_groups(lora_model, WEIGHT_DECAY)
    trainable = [param for param in lora_model.parameters() if param.requires_grad]
    assert len(decay["params"]) == len(trainable) > 0
    assert all(a is b for a, b in zip(decay["params"], trainable))
    assert no_decay == {"params": [], "weight_decay": 0.0}


def test_supported_names():
    from soup_cli.trainer.native import optim

    assert optim.SUPPORTED_OPTIMIZERS == (
        "adamw_torch", "adamw_torch_fused", "sgd", "adagrad", "rmsprop",
    )
    assert optim.SUPPORTED_SCHEDULERS == ("linear", "cosine", "constant", "constant_with_warmup")


@pytest.mark.parametrize(
    "name", ["adamw_torch", "adamw_torch_fused", "sgd", "adagrad", "rmsprop"]
)
def test_optimizer_matches_the_trainer(tmp_path, lora_model, name):
    from transformers import Trainer, TrainingArguments

    from soup_cli.trainer.native.optim import build_optimizer, build_param_groups

    args = TrainingArguments(
        output_dir=str(tmp_path),
        optim=name,
        learning_rate=LR,
        weight_decay=WEIGHT_DECAY,
        use_cpu=True,
        report_to=[],
    )
    cls, kwargs = Trainer.get_optimizer_cls_and_kwargs(args, lora_model)
    theirs = cls(build_param_groups(lora_model, WEIGHT_DECAY), **kwargs)
    ours = build_optimizer(lora_model, name=name, lr=LR, weight_decay=WEIGHT_DECAY)
    assert type(ours) is cls
    assert ours.defaults == theirs.defaults
    assert [group["weight_decay"] for group in ours.param_groups] == [WEIGHT_DECAY, 0.0]
    assert len(ours.param_groups[0]["params"]) == len(theirs.param_groups[0]["params"])


@pytest.mark.parametrize("name", ["adamw_torch", "adamw_torch_fused", "sgd", "adagrad", "rmsprop"])
def test_betas_and_eps_reach_adamw_only(name):
    from soup_cli.trainer.native.optim import build_optimizer

    plain = build_optimizer(nn.Linear(2, 2), name=name, lr=LR, weight_decay=0.0)
    custom = build_optimizer(
        nn.Linear(2, 2), name=name, lr=LR, weight_decay=0.0, betas=(0.5, 0.6), eps=1e-3
    )
    if name.startswith("adamw"):
        assert custom.defaults["betas"] == (0.5, 0.6) and custom.defaults["eps"] == 1e-3
        assert plain.defaults["betas"] == (0.9, 0.999) and plain.defaults["eps"] == 1e-8
    else:
        assert custom.defaults == plain.defaults


@pytest.mark.parametrize("name", ["adafactor", "adamw_bnb_8bit", "nope"])
def test_unsupported_optimizer_is_refused_by_name(name):
    from soup_cli.trainer.native.optim import build_optimizer

    with pytest.raises(ValueError, match=f"optimizer '{name}' is not supported"):
        build_optimizer(nn.Linear(2, 2), name=name, lr=LR, weight_decay=0.0)


@pytest.mark.parametrize("name", ["linear", "cosine", "constant", "constant_with_warmup"])
@pytest.mark.parametrize("warmup", [0, 1, 3])
@pytest.mark.parametrize("total", [1, 9, 10])
def test_scheduler_matches_get_scheduler(name, warmup, total):
    from torch.optim.lr_scheduler import LambdaLR
    from transformers import get_scheduler

    from soup_cli.trainer.native.optim import build_scheduler

    def rates(build):
        optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.5)
        scheduler = build(optimizer)
        assert isinstance(scheduler, LambdaLR)
        seen = []
        for _ in range(total + 2):  # two steps past the end
            seen.append(scheduler.get_last_lr()[0])
            optimizer.step()
            scheduler.step()
        return seen

    ours = rates(
        lambda optimizer: build_scheduler(
            optimizer, name=name, num_warmup_steps=warmup, num_training_steps=total
        )
    )
    theirs = rates(
        lambda optimizer: get_scheduler(
            name, optimizer, num_warmup_steps=warmup, num_training_steps=total
        )
    )
    assert ours == pytest.approx(theirs, rel=1e-12, abs=1e-15)


@pytest.mark.parametrize("name", ["polynomial", "cosine_with_restarts"])
def test_unsupported_scheduler_is_refused_by_name(name):
    from soup_cli.trainer.native.optim import build_scheduler

    optimizer = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.5)
    with pytest.raises(ValueError, match=f"scheduler '{name}' is not supported"):
        build_scheduler(optimizer, name=name, num_warmup_steps=0, num_training_steps=9)


@pytest.mark.parametrize(
    ("ratio", "total", "expected"),
    [(0.07, 100, 8), (0.3, 9, 3), (0.3, 5, 2), (0, 9, 0), (None, 9, 0), (0.5, 0, 0)],
)
def test_warmup_steps(ratio, total, expected):
    """``ceil(total * ratio)``, as ``TrainingArguments.get_warmup_steps`` for a ratio below 1."""
    from soup_cli.trainer.native.optim import resolve_warmup_steps

    steps = resolve_warmup_steps(ratio, total)
    assert steps == expected and type(steps) is int


@pytest.mark.parametrize(("ratio", "total"), [(0.3, -1), (1.0, 9), (-0.1, 9)])
def test_bad_warmup_is_refused(ratio, total):
    from soup_cli.trainer.native.optim import resolve_warmup_steps

    with pytest.raises(ValueError):
        resolve_warmup_steps(ratio, total)


@pytest.mark.parametrize(
    ("args", "updates_per_epoch", "total_steps", "num_epochs", "last_window"),
    [
        ((7, 3, 3), 3, 9, 3, 1),
        ((8, 4, 3), 2, 6, 3, 4),  # divides evenly: the last window is full
        ((7, 1, 2), 7, 14, 2, 1),
        ((7, 3, 3, 5), 3, 5, 2, 1),  # max_steps wins over epochs
        ((7, 3, 1, 3), 3, 3, 1, 1),
        ((7, 3, 1, 8), 3, 8, 3, 1),  # max_steps past the epochs asked for
        ((2, 4, 1), 1, 1, 1, 2),  # fewer batches than the accumulation
        ((7, 3, 1.5), 3, 5, 2, 1),  # fractional epochs round the step count up
    ],
)
def test_plan_steps(args, updates_per_epoch, total_steps, num_epochs, last_window):
    from soup_cli.trainer.native.optim import StepPlan, plan_steps

    assert plan_steps(*args) == StepPlan(
        batches_per_epoch=args[0],
        accumulation=args[1],
        updates_per_epoch=updates_per_epoch,
        total_steps=total_steps,
        num_epochs=num_epochs,
        last_window_batches=last_window,
    )


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((0, 3, 3), "num_batches_per_epoch"),
        ((7, 0, 3), "accumulation"),
        ((7, 3, 3, 0), "max_steps"),
        ((7, 3, 3, -2), "max_steps"),
        ((7, 3, 0), "epochs"),
    ],
)
def test_bad_plan_is_refused(args, message):
    from soup_cli.trainer.native.optim import plan_steps

    with pytest.raises(ValueError, match=message):
        plan_steps(*args)


@pytest.mark.parametrize(
    ("step", "position"),
    [(0, (0, 0)), (1, (0, 3)), (2, (0, 6)), (3, (1, 0)), (4, (1, 3)), (9, (3, 0))],
)
def test_resume_position_is_trainer_init_training_state(step, position):
    """``global_step // updates_per_epoch`` and ``(global_step % updates) * accumulation``."""
    from soup_cli.trainer.native.optim import plan_steps, resume_position

    assert resume_position(step, plan_steps(7, 3, 3)) == position


@pytest.mark.parametrize("step", [-1, True, 1.0])
def test_resume_position_refuses_a_bad_step(step):
    from soup_cli.trainer.native.optim import plan_steps, resume_position

    with pytest.raises(ValueError, match="step="):
        resume_position(step, plan_steps(7, 3, 3))


def _walked_positions(batches_per_epoch, accumulation, epochs):
    """``(epoch_index, batches_done)`` after 0, 1, 2, ... updates, by walking the windows.

    No arithmetic on step numbers: every epoch is cut into windows of ``accumulation``
    batches with a short last one, as ``data.accumulation_windows`` cuts it, and a
    finished epoch is reported as the start of the next.
    """
    positions = [(0, 0)]
    for epoch in range(epochs):
        done = 0
        while done < batches_per_epoch:
            done += min(accumulation, batches_per_epoch - done)
            positions.append((epoch, done) if done < batches_per_epoch else (epoch + 1, 0))
    return positions


def test_the_walk_is_what_accumulation_windows_yields():
    """The brute-force count itself, against the function that cuts the windows."""
    from soup_cli.trainer.native.data import accumulation_windows

    for batches_per_epoch, accumulation in [(7, 3), (6, 3), (1, 4), (5, 1), (2, 5)]:
        sizes = [len(w) for w in accumulation_windows(range(batches_per_epoch), accumulation)]
        done = [sum(sizes[: count + 1]) for count in range(len(sizes))]
        expected = [(0, 0)] + [(0, count) for count in done[:-1]] + [(1, 0)]
        assert _walked_positions(batches_per_epoch, accumulation, 1) == expected


@pytest.mark.parametrize("accumulation", [1, 2, 3, 4, 5, 8, 16])
@pytest.mark.parametrize("batches_per_epoch", [1, 2, 3, 4, 5, 6, 7, 8, 15, 16, 17])
def test_resume_position_is_where_a_walk_over_the_windows_ends(batches_per_epoch, accumulation):
    """Step 0, every epoch boundary, every short last window and the final step."""
    from soup_cli.trainer.native.optim import plan_steps, resume_position

    plan = plan_steps(batches_per_epoch, accumulation, 4)
    walked = _walked_positions(batches_per_epoch, accumulation, plan.num_epochs)
    assert len(walked) == plan.total_steps + 1
    assert [resume_position(step, plan) for step in range(plan.total_steps + 1)] == walked
    assert resume_position(0, plan) == (0, 0)
    assert resume_position(plan.total_steps, plan) == (plan.num_epochs, 0)
    for step in range(plan.total_steps + 1):
        epoch_index, batches_done = resume_position(step, plan)
        assert 0 <= batches_done < batches_per_epoch
        assert batches_done % accumulation == 0  # a short window only ever ends an epoch
        # What is left of the epoch ends in a window of ``last_window_batches``.
        left = batches_per_epoch - batches_done
        assert (left % accumulation or accumulation) == plan.last_window_batches


@pytest.mark.parametrize(
    ("arguments", "step", "position"),
    [
        ((7, 3, 3, 5), 5, (1, 6)),  # max_steps ends the run before the short window
        ((7, 3, 3, 7), 7, (2, 3)),
        ((7, 3, 3, 6), 6, (2, 0)),  # max_steps on an epoch boundary
        ((7, 3, 0.5), 2, (0, 6)),  # half an epoch, rounded up to 2 updates
        ((1, 1, 3), 3, (3, 0)),  # one batch per epoch
        ((1, 8, 3), 2, (2, 0)),  # one batch per epoch, a window it never fills
        ((4, 8, 2), 1, (1, 0)),  # accumulation larger than the epoch
        ((6, 3, 2), 1, (0, 3)),  # accumulation divides the epoch
        ((6, 3, 2), 2, (1, 0)),
    ],
)
def test_resume_position_at_the_edges_of_a_plan(arguments, step, position):
    from soup_cli.trainer.native.optim import plan_steps, resume_position

    plan = plan_steps(*arguments)
    assert step <= plan.total_steps
    assert resume_position(step, plan) == position


def test_resume_position_past_the_plan_keeps_counting():
    """No refusal here (``checkpoint.resume_point`` owns it): the arithmetic just goes on."""
    from soup_cli.trainer.native.optim import plan_steps, resume_position

    plan = plan_steps(7, 3, 3, max_steps=5)
    assert plan.total_steps == 5
    assert resume_position(6, plan) == (2, 0)
    assert resume_position(10, plan) == (3, 3)
    assert resume_position(3 * 10**12 + 1, plan) == (10**12, 3)


@pytest.mark.parametrize(
    ("step", "shown"),
    [(-1, "-1"), (True, "True"), (False, "False"), (1.0, "1.0"), (None, "None"), ("3", "'3'")],
)
def test_resume_position_names_the_bad_step(step, shown):
    from soup_cli.trainer.native.optim import plan_steps, resume_position

    with pytest.raises(ValueError, match=f"^step={shown} must be an int >= 0$"):
        resume_position(step, plan_steps(7, 3, 3))
