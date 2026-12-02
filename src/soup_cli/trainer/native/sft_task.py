"""Text SFT as a :class:`~soup_cli.trainer.native.contract.Task`.

The loss is the causal LM's own labelled forward: token-level cross-entropy summed
over one micro-batch and divided by the number of predicted label tokens of the
whole accumulation window. That is what ``transformers.Trainer`` + TRL's
``SFTTrainer`` train on for a (PEFT-wrapped) causal LM. Checked against
transformers 5.24.1, trl 0.29.1, peft 0.22.0:

* ``Trainer.__init__`` unwraps the PEFT model and sets ``model_accepts_loss_kwargs``
  because the base model's ``forward`` takes ``**kwargs``;
* ``Trainer._get_num_items_in_batch`` counts ``labels[..., 1:] != -100`` over the
  window, since ``ForCausalLMLoss`` shifts the labels and position 0 is never a target;
* ``Trainer.compute_loss`` passes that count to the model as ``num_items_in_batch``;
  ``PeftModelForCausalLM.forward`` forwards it, and ``fixed_cross_entropy`` then
  returns ``cross_entropy(reduction="sum") / num_items_in_batch``;
* ``Trainer.training_step`` applies no further ``/ gradient_accumulation_steps``;
* ``SFTTrainer.compute_loss`` adds ``use_cache=False`` and derives metrics (entropy,
  token accuracy) from the logits under ``no_grad``; it does not change the loss.

Nothing here reads logits, so forward-hook kernels that return a loss and no logits
(packed LoRA, chunked loss) fit.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from soup_cli.trainer.native.contract import Batch

if TYPE_CHECKING:
    from torch import Tensor

#: Label value the cross-entropy ignores (``ignore_index`` of ``ForCausalLMLoss``).
IGNORE_INDEX = -100


class SFTTask:
    """Causal-LM SFT over ``input_ids`` / ``attention_mask`` / ``labels`` batches."""

    @staticmethod
    def labels(batch: Batch) -> Tensor:
        """``batch["labels"]``; a batch without labels is refused.

        Falling back to ``input_ids`` would make padding a target and inflate the
        divisor, so the loss mask must come from the collator.
        """
        if "labels" not in batch:
            raise ValueError(f"SFT batch has no 'labels'; keys: {sorted(batch.keys())}")
        return batch["labels"]

    def divisor(self, batches: Sequence[Batch]) -> int:
        """Predicted label tokens in the window: ``labels[..., 1:] != -100``, summed.

        Mirrors ``Trainer._get_num_items_in_batch`` for a loss that shifts labels
        (``ForCausalLMLoss``). Upstream keeps the count as a tensor; :meth:`loss` turns
        the int returned here back into one.
        """
        if len(batches) == 0:
            raise ValueError("SFT window is empty: an accumulation window needs >= 1 batch")
        total = 0
        for index, batch in enumerate(batches):
            if "shift_labels" in batch:
                raise ValueError(
                    f"SFT batch {index} carries 'shift_labels' (pre-shifted labels of a "
                    "padding-free collator), which the native loop does not support"
                )
            total += int((self.labels(batch)[..., 1:] != IGNORE_INDEX).sum())
        if total <= 0:
            raise ValueError(
                f"SFT window of {len(batches)} batch(es) has no predicted label token "
                f"(divisor={total}); every label after position 0 is {IGNORE_INDEX}"
            )
        return total

    def loss(self, model: Any, batch: Batch, divisor: int) -> Tensor:
        """``sum_token_CE(batch) / divisor`` from the model's labelled forward.

        The model receives ``num_items_in_batch`` as a 0-dim float tensor on the batch's
        device, which is what ``Trainer._get_num_items_in_batch`` produces (an int64 count
        true-divided by 1). A Python int gives the same gradients but, on CUDA, a loss
        value that can differ in the last bit: tensor / Python scalar is evaluated there
        as a multiplication by the reciprocal.
        """
        import torch

        input_ids = batch["input_ids"]
        output = model(
            input_ids=input_ids,
            attention_mask=batch.get("attention_mask"),
            labels=self.labels(batch),
            use_cache=False,
            num_items_in_batch=torch.tensor(float(divisor), device=input_ids.device),
        )
        loss = output.loss
        if loss is None:
            raise ValueError(
                f"{type(model).__name__} returned no loss for a labelled forward; "
                "the native SFT task needs a model that computes its own loss"
            )
        return loss
