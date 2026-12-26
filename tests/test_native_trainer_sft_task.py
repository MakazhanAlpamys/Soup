"""``SFTTask`` and ``DefaultExecutor`` of the native trainer (CPU).

The task's loss is the model's own labelled forward divided by the window's
label-token count; the executor runs one forward and one backward per batch,
with autocast around the forward only. A seeded tiny Llama with a LoRA adapter
stands in for a real model; nothing is downloaded.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

IGNORE = -100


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
    model = get_peft_model(build_llama(tokenizer), config)
    for name, param in model.named_parameters():
        if "lora_B" in name:  # zero by default, which would leave lora_A without a gradient
            torch.nn.init.normal_(param, std=0.05)
    return model


def _batch(rows, width, seed):
    """``rows`` sequences of ``width`` tokens; the first two labels of each row are ignored."""
    generator = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(1, 250, (rows, width), generator=generator)
    labels = input_ids.clone()
    labels[:, :2] = IGNORE
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "labels": labels,
    }


def _window():
    return [_batch(2, 12, seed=1), _batch(1, 5, seed=2), _batch(2, 8, seed=3)]


class _Scalar(torch.nn.Module):
    """A model with one weight, no matmul and no logits."""

    def __init__(self, loss=True):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.returns_loss = loss
        self.calls = []

    def forward(self, **kwargs):
        self.calls.append(kwargs)
        loss = self.weight.sum() / kwargs["num_items_in_batch"] if self.returns_loss else None
        return SimpleNamespace(loss=loss, logits=None)


@pytest.mark.parametrize(
    ("amp_dtype", "message"),
    [("float16", "GradScaler"), ("float32", "torch.float32"), ("bf16", "'bf16'")],
)
def test_unsupported_amp_dtypes_are_refused_by_name(amp_dtype, message):
    from soup_cli.trainer.native.executor import DefaultExecutor

    with pytest.raises(ValueError, match=message):
        DefaultExecutor("cpu", amp_dtype=getattr(torch, amp_dtype, amp_dtype))


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu")])
@pytest.mark.parametrize("amp_dtype", [None, torch.bfloat16])
def test_supported_amp_dtypes_and_devices(device, amp_dtype):
    from soup_cli.trainer.native.executor import DefaultExecutor

    executor = DefaultExecutor(device, amp_dtype=amp_dtype)
    assert executor.device == torch.device("cpu")
    assert executor.amp_dtype is amp_dtype


def test_divisor_counts_shifted_labels_over_the_window():
    from soup_cli.trainer.native.sft_task import SFTTask

    window = [
        {"labels": torch.tensor([[IGNORE, 5, 6, 7], [IGNORE, IGNORE, IGNORE, IGNORE]])},  # 3 + 0
        {"labels": torch.tensor([[9, IGNORE]])},  # position 0 is never predicted: 0
        {"labels": torch.tensor([[1, 2, 3, 4, 5, 6]])},  # 5
    ]
    divisor = SFTTask().divisor(window)
    assert divisor == 8
    assert type(divisor) is int


def test_loss_is_sum_ce_over_the_window_divisor(lora_model):
    from torch.nn.functional import cross_entropy

    from soup_cli.trainer.native.sft_task import SFTTask

    task, window = SFTTask(), _window()
    divisor = task.divisor(window)
    assert divisor == 2 * 10 + 3 + 2 * 6  # per row: its width minus the two ignored labels

    lora_model.eval()
    sums, batch_means, total = [], [], 0.0
    with torch.no_grad():
        for batch in window:
            logits = lora_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            pairs = (logits[:, :-1].reshape(-1, logits.shape[-1]), batch["labels"][:, 1:].flatten())
            sums.append(float(cross_entropy(*pairs, ignore_index=IGNORE, reduction="sum")))
            batch_means.append(float(cross_entropy(*pairs, ignore_index=IGNORE)))
            loss = task.loss(lora_model, batch, divisor)
            assert float(loss) == pytest.approx(sums[-1] / divisor, rel=1e-5)
            total += float(loss)

    token_mean = sum(sums) / divisor
    assert total == pytest.approx(token_mean, rel=1e-5)
    assert abs(total - sum(batch_means) / len(batch_means)) > 1e-3


@pytest.mark.parametrize("amp_dtype", [None, torch.bfloat16])
def test_autocast_wraps_the_forward_only(aten_half_matmuls, amp_dtype):
    from soup_cli.trainer.native.executor import DefaultExecutor

    seen = {}

    class Task:
        def divisor(self, batches):
            return 1

        def loss(self, model, batch, divisor):
            seen["forward"] = torch.is_autocast_enabled("cpu")
            loss = model.weight.sum()
            loss.register_hook(lambda grad: seen.update(backward=torch.is_autocast_enabled("cpu")))
            return loss

    DefaultExecutor("cpu", amp_dtype=amp_dtype).run_window(_Scalar(), [{}], Task(), 1)
    assert seen == {"forward": amp_dtype is not None, "backward": False}


def test_run_window(lora_model):
    from soup_cli.trainer.native.executor import DefaultExecutor
    from soup_cli.trainer.native.sft_task import SFTTask

    task, window = SFTTask(), _window()
    divisor = task.divisor(window)
    trainable = [param for param in lora_model.parameters() if param.requires_grad]

    lora_model.train()
    lora_model.zero_grad()
    expected = [torch.zeros_like(param) for param in trainable]
    for batch in window:
        grads = torch.autograd.grad(task.loss(lora_model, batch, divisor), trainable)
        expected = [total + grad for total, grad in zip(expected, grads)]

    lora_model.eval()
    result = DefaultExecutor("cpu").run_window(lora_model, window, task, divisor)
    assert lora_model.training
    assert len(result.losses) == len(window)
    assert all(not loss.requires_grad and loss.dim() == 0 for loss in result.losses)
    assert result.divisor == divisor
    assert result.metrics == {}
    assert any(float(grad.abs().max()) > 0 for grad in expected)
    for param, grad in zip(trainable, expected):
        torch.testing.assert_close(param.grad, grad, rtol=1e-5, atol=1e-8)
    lora_model.zero_grad()


def test_move_batch():
    from soup_cli.trainer.native.executor import move_batch

    batch = {"input_ids": torch.tensor([[1, 2]]), "note": "kept", "count": 3}
    moved = move_batch(batch, torch.device("cpu"))
    assert moved is not batch
    assert list(moved) == list(batch)
    assert torch.equal(moved["input_ids"], batch["input_ids"])
    assert moved["input_ids"].device.type == "cpu"
    assert moved["note"] == "kept" and moved["count"] == 3
    assert list(batch) == ["input_ids", "note", "count"]


@pytest.mark.parametrize(
    ("window", "message"),
    [
        ([], "window is empty"),
        ([{"labels": torch.tensor([[5, IGNORE, IGNORE]])}], "no predicted label token"),
        (
            [
                {"labels": torch.tensor([[1, 2]])},
                {"labels": torch.tensor([[1, 2]]), "shift_labels": torch.tensor([[2]])},
            ],
            "batch 1 carries 'shift_labels'",
        ),
        ([{"input_ids": torch.tensor([[1, 2]]), "attention_mask": None}], "keys: .*input_ids"),
    ],
    ids=["empty", "no-token", "shift-labels", "no-labels"],
)
def test_task_refuses_a_window_it_cannot_scale(window, message):
    from soup_cli.trainer.native.sft_task import SFTTask

    with pytest.raises(ValueError, match=message):
        SFTTask().divisor(window)


def test_task_refuses_a_model_that_returns_no_loss():
    from soup_cli.trainer.native.sft_task import SFTTask

    batch = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])}
    with pytest.raises(ValueError, match="_Scalar returned no loss"):
        SFTTask().loss(_Scalar(loss=False), batch, 1)
    with pytest.raises(ValueError, match="no 'labels'"):
        SFTTask().loss(_Scalar(), {"input_ids": torch.tensor([[1, 2]])}, 1)


def test_the_forward_arguments():
    from soup_cli.trainer.native.sft_task import SFTTask

    model = _Scalar()
    batch = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.ones(1, 3, dtype=torch.long),
        "labels": torch.tensor([[IGNORE, 2, 3]]),
    }
    SFTTask().loss(model, batch, 7)
    call = model.calls[0]
    assert sorted(call) == [
        "attention_mask", "input_ids", "labels", "num_items_in_batch", "use_cache",
    ]
    assert call["input_ids"] is batch["input_ids"]
    assert call["attention_mask"] is batch["attention_mask"]
    assert call["labels"] is batch["labels"]
    assert call["use_cache"] is False
    items = call["num_items_in_batch"]
    assert items.dim() == 0 and items.is_floating_point() and float(items) == 7.0
    assert items.device == batch["input_ids"].device

    del batch["attention_mask"]
    SFTTask().loss(model, batch, 7)
    assert model.calls[1]["attention_mask"] is None
