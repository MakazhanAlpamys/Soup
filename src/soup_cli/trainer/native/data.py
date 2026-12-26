"""Batch pipeline for text SFT matching the TRL ``SFTTrainer`` batch stream.

What the current path does (trl 0.29.1, transformers 5.24.1, single process):

* Soup tokenizes rows itself, so ``SFTTrainer._prepare_dataset`` sees
  ``input_ids`` and only truncates every list column to ``max_length``
  (``trl.data_utils.truncate_dataset``); it does not re-tokenize.
* ``trl.trainer.sft_trainer.DataCollatorForLanguageModeling.torch_call`` pads
  on the right to the longest row of the batch: ``input_ids`` with the pad
  token id, ``labels`` with -100, and builds ``attention_mask`` as ones over
  each row's own length (a row's ``attention_mask`` column is never read).
  Where ``assistant_masks`` is present and 0, labels become -100.
* ``Trainer._get_train_sampler`` returns ``RandomSampler``;
  ``accelerator.prepare`` swaps it for ``accelerate.data_loader.
  SeedableRandomSampler`` (``use_seedable_sampler`` defaults to True), which
  reseeds a private generator with ``initial_seed + epoch`` at the start of
  every epoch, where ``initial_seed`` is ``data_seed`` or, when that is None,
  ``torch.random.initial_seed()`` (``args.seed`` after ``Trainer.__init__``'s
  ``set_seed``). ``drop_last`` is ``dataloader_drop_last`` (False).
* ``Trainer._run_epoch`` cuts each epoch's batches into windows of
  ``gradient_accumulation_steps``; the last window of an epoch may be short
  and is never topped up from the next epoch.

Packing / padding-free batches, completion masks and vision rows are out of
scope and refused or ignored exactly as documented on ``SFTCollator``.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader

IGNORE_INDEX = -100

SUPPORTED_SAMPLING: tuple[str, ...] = ("random", "sequential")


def resolve_pad_token_id(tokenizer: Any) -> int:
    """Pad token id TRL's collator is built with.

    Mirrors ``SFTTrainer.__init__`` with ``args.pad_token`` unset:
    ``tokenizer.pad_token or tokenizer.eos_token`` -> ``convert_tokens_to_ids``.
    """
    pad_token = getattr(tokenizer, "pad_token", None) or getattr(tokenizer, "eos_token", None)
    if pad_token is None:
        raise ValueError("tokenizer has neither a pad_token nor an eos_token to pad with")
    pad_token_id = tokenizer.convert_tokens_to_ids(pad_token)
    if pad_token_id is None:
        raise ValueError(f"pad token {pad_token!r} is not in the tokenizer vocabulary")
    return int(pad_token_id)


def _pad_right(
    tensors: list[torch.Tensor], padding_value: int, pad_to_multiple_of: int | None
) -> torch.Tensor:
    """1-D case of ``trl.trainer.utils.pad`` with ``padding_side="right"``."""
    import torch

    length = max(t.shape[0] for t in tensors)
    if pad_to_multiple_of is not None:
        remainder = length % pad_to_multiple_of
        if remainder != 0:
            length += pad_to_multiple_of - remainder
    output = torch.full((len(tensors), length), padding_value, dtype=tensors[0].dtype)
    for index, tensor in enumerate(tensors):
        output[index, : tensor.shape[0]] = tensor
    return output


class SFTCollator:
    """Collate pre-tokenized text SFT rows into ``input_ids, labels, attention_mask``.

    Mirrors ``DataCollatorForLanguageModeling.torch_call`` (trl 0.29.1) as Soup
    configures it (``padding_free=False``, ``completion_only_loss=False``),
    including key order and int64 dtype, plus the row truncation TRL applies
    at dataset level (``truncate_dataset``: first ``max_length`` items).

    Rows must carry ``input_ids`` and ``labels``. TRL would fall back to
    ``labels = input_ids`` for a label-less row; that trains on the prompt, so
    it is refused here. Rows with ``seq_lengths`` (packing) are refused. A
    ``completion_mask`` or ``attention_mask`` column is ignored, as upstream
    ignores them in this configuration.
    """

    def __init__(
        self,
        pad_token_id: int,
        *,
        max_length: int | None = None,
        pad_to_multiple_of: int | None = None,
    ) -> None:
        if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, int):
            raise ValueError(f"pad_token_id must be an int, got {pad_token_id!r}")
        if max_length is not None and max_length < 1:
            raise ValueError(f"max_length must be >= 1 or None, got {max_length}")
        if pad_to_multiple_of is not None and pad_to_multiple_of < 1:
            raise ValueError(f"pad_to_multiple_of must be >= 1 or None, got {pad_to_multiple_of}")
        self.pad_token_id = pad_token_id
        self.max_length = max_length
        self.pad_to_multiple_of = pad_to_multiple_of

    def _column(self, examples: Sequence[dict[str, Any]], key: str) -> list[torch.Tensor]:
        import torch

        tensors = []
        for example in examples:
            if key not in example:
                raise ValueError(f"row is missing {key!r}; columns: {sorted(example)}")
            value = example[key]
            tensor = torch.as_tensor(value, dtype=torch.long)
            if tensor.dim() != 1 or tensor.numel() == 0:
                raise ValueError(
                    f"{key!r} must be a non-empty 1-D sequence, got shape {tuple(tensor.shape)}"
                )
            tensors.append(tensor[: self.max_length] if self.max_length is not None else tensor)
        return tensors

    def __call__(self, examples: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        import torch

        if not examples:
            raise ValueError("cannot collate an empty batch")
        if any("seq_lengths" in example for example in examples):
            raise ValueError("rows carry 'seq_lengths' (packing), which the native path refuses")

        input_ids = self._column(examples, "input_ids")
        labels = self._column(examples, "labels")
        for ids, row_labels in zip(input_ids, labels, strict=True):
            if ids.shape != row_labels.shape:
                raise ValueError(
                    f"'labels' length {row_labels.shape[0]} != 'input_ids' length {ids.shape[0]}"
                )
        attention_mask = [torch.ones_like(ids) for ids in input_ids]

        multiple = self.pad_to_multiple_of
        output = {
            "input_ids": _pad_right(input_ids, self.pad_token_id, multiple),
            "labels": _pad_right(labels, IGNORE_INDEX, multiple),
            "attention_mask": _pad_right(attention_mask, 0, multiple),
        }
        if "assistant_masks" in examples[0]:
            masks = self._column(examples, "assistant_masks")
            for ids, mask in zip(input_ids, masks, strict=True):
                if ids.shape != mask.shape:
                    raise ValueError(
                        f"'assistant_masks' length {mask.shape[0]} != "
                        f"'input_ids' length {ids.shape[0]}"
                    )
            assistant_masks = _pad_right(masks, 0, multiple)
            output["labels"][assistant_masks == 0] = IGNORE_INDEX
        return output


class EpochSeededRandomSampler:
    """Permutation sampler reseeded with ``initial_seed + epoch`` every epoch.

    Mirrors ``accelerate.data_loader.SeedableRandomSampler`` as the Trainer
    uses it: one ``torch.randperm(n)`` from a private CPU generator seeded with
    ``initial_seed + epoch``; the epoch advances by one after a full pass and
    can be set explicitly (``Trainer._run_epoch`` calls ``set_epoch(epoch)``).
    The global torch RNG is neither read nor advanced.
    """

    def __init__(self, num_rows: int, initial_seed: int) -> None:
        if num_rows < 1:
            raise ValueError(f"num_rows must be >= 1, got {num_rows}")
        self.num_rows = num_rows
        self.initial_seed = int(initial_seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        import torch

        generator = torch.Generator()
        generator.manual_seed(self.epoch + self.initial_seed)
        yield from torch.randperm(self.num_rows, generator=generator).tolist()
        self.epoch += 1

    def __len__(self) -> int:
        return self.num_rows


def build_sft_dataloader(
    dataset: Any,
    *,
    pad_token_id: int,
    batch_size: int,
    seed: int,
    data_seed: int | None = None,
    max_length: int | None = None,
    sampling: str = "random",
    drop_last: bool = False,
    pad_to_multiple_of: int | None = None,
) -> DataLoader:
    """Build the single-process train dataloader the HF path iterates.

    Mirrors ``Trainer.get_train_dataloader`` + ``accelerator.prepare``:
    ``num_workers=0``, row order from ``data_seed`` if set, else ``seed``
    (``sampling="random"``), or dataset order (``sampling="sequential"``, what
    sft.py selects for curriculum runs). Batches stay on CPU.

    ``seed`` must be the value the HF path would have in
    ``torch.random.initial_seed()`` when the dataloader is prepared, which is
    ``TrainingArguments.seed``.
    """
    from torch.utils.data import DataLoader

    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    collator = SFTCollator(
        pad_token_id, max_length=max_length, pad_to_multiple_of=pad_to_multiple_of
    )
    if sampling == "random":
        sampler = EpochSeededRandomSampler(
            len(dataset), data_seed if data_seed is not None else seed
        )
    elif sampling == "sequential":
        sampler = None
    else:
        raise ValueError(
            f"sampling {sampling!r} is not supported by the native trainer; "
            f"supported: {', '.join(SUPPORTED_SAMPLING)}"
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        collate_fn=collator,
        drop_last=drop_last,
        num_workers=0,
    )


class SkipBatchSampler:
    """The batches of ``batch_sampler`` after its first ``skip_batches``.

    Mirrors ``accelerate.data_loader.SkipBatchSampler`` (accelerate 1.16.0): the
    wrapped batch sampler still produces every batch, so the row order is the one
    the full epoch would have had; the skipped index lists are dropped before any
    row is fetched or collated.
    """

    def __init__(self, batch_sampler: Any, skip_batches: int) -> None:
        self.batch_sampler = batch_sampler
        self.skip_batches = skip_batches

    def __iter__(self) -> Iterator[list[int]]:
        for index, indices in enumerate(self.batch_sampler):
            if index >= self.skip_batches:
                yield indices

    def __len__(self) -> int:
        return len(self.batch_sampler) - self.skip_batches


#: ``DataLoader`` settings carried over to the loader that skips batches; batching
#: (``batch_size``, ``shuffle``, ``sampler``, ``drop_last``) is the batch sampler's.
_LOADER_SETTINGS: tuple[str, ...] = (
    "num_workers",
    "collate_fn",
    "pin_memory",
    "timeout",
    "worker_init_fn",
    "multiprocessing_context",
    "generator",
    "persistent_workers",
    "pin_memory_device",
    "in_order",
)


def skip_first_batches(dataloader: DataLoader, skip_batches: int) -> DataLoader:
    """A loader over the same dataset that yields all but the first ``skip_batches`` batches.

    Mirrors ``accelerate.skip_first_batches`` for a plain map-style ``DataLoader``: a
    new ``DataLoader`` whose batch sampler is a :class:`SkipBatchSampler` around the
    original one. The original sampler object is shared, so ``set_epoch`` on it pins
    both. Iterable datasets are refused.
    """
    from torch.utils.data import DataLoader, IterableDataset

    batch_sampler = getattr(dataloader, "batch_sampler", None)
    if isinstance(dataloader.dataset, IterableDataset) or batch_sampler is None:
        raise ValueError(
            "cannot skip batches of an iterable dataset; the native trainer resumes "
            "map-style datasets only"
        )
    if skip_batches > len(batch_sampler):
        raise ValueError(
            f"skip_batches={skip_batches} is more than the {len(batch_sampler)} batches "
            "of an epoch"
        )
    settings = {name: getattr(dataloader, name) for name in _LOADER_SETTINGS}
    if dataloader.num_workers > 0:
        settings["prefetch_factor"] = dataloader.prefetch_factor
    return DataLoader(
        dataloader.dataset, batch_sampler=SkipBatchSampler(batch_sampler, skip_batches), **settings
    )


def _check_count(name: str, value: Any) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name}={value!r} must be an int >= 0")


def iter_epoch(
    dataloader: DataLoader, epoch: int, skip_batches: int = 0
) -> Iterator[dict[str, torch.Tensor]]:
    """Iterate one epoch's batches, pinning the sampler to ``epoch`` first.

    Mirrors the ``set_epoch(epoch)`` + ``iter(train_dataloader)`` pair at the
    top of ``Trainer._run_epoch``. As upstream, starting the iteration draws
    one int64 from the global torch RNG (``DataLoader``'s base seed). Both
    happen at the first ``next()``, so iterators for several epochs can be
    created ahead of time without sharing one epoch's order.

    ``skip_batches`` drops the first batches of the epoch, as ``_run_epoch`` does on
    a resumed epoch through ``skip_first_batches``: the remaining batches are the
    tail of the full epoch, and skipped rows are never collated. The base seed is
    still drawn once, by the loader that skips.
    """
    _check_count("skip_batches", skip_batches)
    sampler = getattr(dataloader, "sampler", None)
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)
    if skip_batches:
        dataloader = skip_first_batches(dataloader, skip_batches)
    yield from dataloader


def accumulation_windows(batches: Iterable[Any], accumulation: int) -> Iterator[list[Any]]:
    """Group one epoch's batches into lists of ``accumulation`` batches.

    Mirrors ``Trainer._run_epoch`` / ``get_batch_samples``: a whole window is
    fetched before it is yielded, and the last window of the epoch holds the
    remainder (1..accumulation batches). Pass one epoch at a time; windows
    never span epochs.
    """
    if accumulation < 1:
        raise ValueError(f"accumulation must be >= 1, got {accumulation}")
    window: list[Any] = []
    for batch in batches:
        window.append(batch)
        if len(window) == accumulation:
            yield window
            window = []
    if window:
        yield window


def epoch_windows(
    dataloader: DataLoader,
    accumulation: int,
    num_epochs: int,
    *,
    start_epoch: int = 0,
    skip_batches: int = 0,
) -> Iterator[Iterator[list[Any]]]:
    """One lazy iterator of accumulation windows per epoch, for ``run_training``.

    Epochs ``start_epoch .. num_epochs - 1``; the first of them skips its first
    ``skip_batches`` batches (a resumed run, see ``loop.run_training``), later ones
    are whole.
    """
    _check_count("start_epoch", start_epoch)
    _check_count("skip_batches", skip_batches)
    for epoch in range(start_epoch, num_epochs):
        skip = skip_batches if epoch == start_epoch else 0
        yield accumulation_windows(iter_epoch(dataloader, epoch, skip), accumulation)
