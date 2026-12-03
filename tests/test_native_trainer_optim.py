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
