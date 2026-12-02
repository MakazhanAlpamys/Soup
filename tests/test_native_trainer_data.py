"""``soup_cli.trainer.native.data`` against the installed trl and accelerate (CPU).

The native batch stream is built to be the one TRL's ``SFTTrainer`` iterates:
TRL's collator, Accelerate's per-epoch seeded sampler, and accumulation windows
that never span an epoch. The collator and the sampler are compared with the
installed upstream classes; the rest is checked on small hand-made rows.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
pytest.importorskip("transformers")
pytest.importorskip("trl")

IGNORE = -100


def _rows():
    """Three rows of different lengths, as Soup's tokenization leaves them."""
    return [
        {
            "input_ids": [5, 6, 7, 8, 9],
            "labels": [5, 6, 7, 8, 9],
            "assistant_masks": [0, 0, 1, 1, 1],
            "attention_mask": [1, 1, 1, 1, 1],
        },
        {
            "input_ids": [5, 6],
            "labels": [IGNORE, 6],
            "assistant_masks": [0, 1],
            "attention_mask": [1, 1],
        },
        {
            "input_ids": [1, 2, 3],
            "labels": [1, 2, 3],
            "assistant_masks": [0, 0, 0],
            "attention_mask": [1, 1, 1],
        },
    ]


def _dataset(num_rows=7):
    """Rows told apart by their last token, ``100 + index``."""
    return [{"input_ids": [1, 2, 100 + i], "labels": [1, 2, 100 + i]} for i in range(num_rows)]


def _order(batches):
    """Row indices of ``_dataset`` rows, per batch."""
    return [[token - 100 for token in batch["input_ids"][:, 2].tolist()] for batch in batches]


def _seeded_order(seed, num_rows=7, batch_size=2):
    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(num_rows, generator=generator).tolist()
    return [order[start : start + batch_size] for start in range(0, num_rows, batch_size)]


@pytest.mark.parametrize("pad_to_multiple_of", [None, 4])
def test_collator_matches_trl(pad_to_multiple_of):
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    from soup_cli.trainer.native.data import SFTCollator

    theirs = DataCollatorForLanguageModeling(
        pad_token_id=0,
        completion_only_loss=False,
        padding_free=False,
        pad_to_multiple_of=pad_to_multiple_of,
    )(_rows())
    ours = SFTCollator(0, pad_to_multiple_of=pad_to_multiple_of)(_rows())
    assert list(ours) == list(theirs) == ["input_ids", "labels", "attention_mask"]
    for key in theirs:
        assert ours[key].dtype == theirs[key].dtype == torch.int64
        assert torch.equal(ours[key], theirs[key]), key
    assert ours["input_ids"].shape == (3, 8 if pad_to_multiple_of else 5)


def test_collator_output():
    from soup_cli.trainer.native.data import SFTCollator, resolve_pad_token_id
    from tests._tiny_hf_models import build_tokenizer

    tokenizer = build_tokenizer()
    tokenizer.padding_side = "left"  # ignored, as TRL's collator ignores it
    pad = resolve_pad_token_id(tokenizer)
    rows = _rows()
    rows[1]["attention_mask"] = [0, 0]  # the column is never read
    batch = SFTCollator(pad)(rows)
    assert batch["input_ids"].tolist() == [
        [5, 6, 7, 8, 9],
        [5, 6, pad, pad, pad],
        [1, 2, 3, pad, pad],
    ]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]]
    # Padding and everything outside the assistant mask is not a target.
    assert batch["labels"].tolist() == [
        [IGNORE, IGNORE, 7, 8, 9],
        [IGNORE, 6, IGNORE, IGNORE, IGNORE],
        [IGNORE] * 5,
    ]

    as_int32 = [
        {key: torch.tensor(value, dtype=torch.int32) for key, value in row.items()}
        for row in _rows()
    ]
    from_tensors = SFTCollator(pad)(as_int32)
    from_lists = SFTCollator(pad)(_rows())
    for key in from_lists:
        assert from_tensors[key].dtype == torch.int64
        assert torch.equal(from_tensors[key], from_lists[key])


@pytest.mark.parametrize("pad_to_multiple_of", [None, 4])
def test_padding_is_ignored_without_an_assistant_mask(pad_to_multiple_of):
    """Rows without ``assistant_masks``: only the label padding keeps padding out of the loss.

    The pad id is a real token here, so padding the labels with it would train on it.
    """
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    from soup_cli.trainer.native.data import SFTCollator

    pad = 9
    rows = [
        {"input_ids": [5, 6, 7, 8, pad], "labels": [5, 6, 7, 8, pad]},
        {"input_ids": [5, 6], "labels": [IGNORE, 6]},
        {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
    ]
    batch = SFTCollator(pad, pad_to_multiple_of=pad_to_multiple_of)(rows)
    width = 8 if pad_to_multiple_of else 5
    assert batch["labels"].tolist() == [
        row["labels"] + [IGNORE] * (width - len(row["labels"])) for row in rows
    ]
    assert batch["input_ids"].tolist() == [
        row["input_ids"] + [pad] * (width - len(row["input_ids"])) for row in rows
    ]
    theirs = DataCollatorForLanguageModeling(
        pad_token_id=pad,
        completion_only_loss=False,
        padding_free=False,
        pad_to_multiple_of=pad_to_multiple_of,
    )(rows)
    for key in theirs:
        assert torch.equal(batch[key], theirs[key]), key


def test_truncation():
    """The first ``max_length`` items of every column, before lengths are compared."""
    from soup_cli.trainer.native.data import SFTCollator

    batch = SFTCollator(0, max_length=3)(_rows())
    assert batch["input_ids"].tolist() == [[5, 6, 7], [5, 6, 0], [1, 2, 3]]
    assert batch["labels"].tolist() == [[IGNORE, IGNORE, 7], [IGNORE, 6, IGNORE], [IGNORE] * 3]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0], [1, 1, 1]]


def _second_row(**changes):
    rows = _rows()
    for key, value in changes.items():
        if value is None:
            del rows[1][key]
        else:
            rows[1][key] = value
    return rows


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([], "empty batch"),
        (_second_row(seq_lengths=[2]), "seq_lengths"),
        (_second_row(labels=None), "row is missing 'labels'"),
        (_second_row(labels=[6]), "'labels' length 1 != 'input_ids' length 2"),
        (_second_row(assistant_masks=[0, 1, 1]), "'assistant_masks' length 3 != 'input_ids'"),
        (_second_row(assistant_masks=None), "row is missing 'assistant_masks'"),
        (_second_row(input_ids=[], labels=[], assistant_masks=[]), "non-empty 1-D"),
        (_second_row(input_ids=[[5, 6]]), "non-empty 1-D"),
    ],
    ids=[
        "empty-batch", "packing", "no-labels", "labels-length", "mask-length", "no-mask",
        "empty-row", "2d-row",
    ],
)
def test_collator_refuses_bad_rows(rows, message):
    from soup_cli.trainer.native.data import SFTCollator

    with pytest.raises(ValueError, match=message):
        SFTCollator(0)(rows)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"pad_token_id": True}, "pad_token_id"),
        ({"pad_token_id": "0"}, "pad_token_id"),
        ({"pad_token_id": 0, "max_length": 0}, "max_length"),
        ({"pad_token_id": 0, "pad_to_multiple_of": 0}, "pad_to_multiple_of"),
    ],
)
def test_collator_refuses_bad_arguments(kwargs, message):
    from soup_cli.trainer.native.data import SFTCollator

    with pytest.raises(ValueError, match=message):
        SFTCollator(**kwargs)


class TestSampler:
    def test_order_is_one_permutation_seeded_with_seed_plus_epoch(self):
        from soup_cli.trainer.native.data import EpochSeededRandomSampler

        sampler = EpochSeededRandomSampler(11, 40)
        assert len(sampler) == 11
        for epoch in range(3):
            generator = torch.Generator()
            generator.manual_seed(40 + epoch)
            assert list(sampler) == torch.randperm(11, generator=generator).tolist()

    @pytest.mark.parametrize("seed", [0, 1234])
    def test_matches_accelerate(self, seed):
        from accelerate.data_loader import SeedableRandomSampler

        from soup_cli.trainer.native.data import EpochSeededRandomSampler

        theirs = SeedableRandomSampler(range(11), generator=torch.Generator(), data_seed=seed)
        ours = EpochSeededRandomSampler(11, seed)
        assert [list(ours) for _ in range(3)] == [list(theirs) for _ in range(3)]

    def test_set_epoch_and_partial_pass(self):
        from soup_cli.trainer.native.data import EpochSeededRandomSampler

        sampler = EpochSeededRandomSampler(11, 40)
        first = list(sampler)
        sampler.set_epoch(0)
        assert list(sampler) == first
        sampler.set_epoch(0)
        next(iter(sampler))  # an unfinished pass does not move to the next epoch
        assert sampler.epoch == 0
        assert list(sampler) == first
        assert sampler.epoch == 1

    def test_the_global_rng_is_not_touched(self):
        from soup_cli.trainer.native.data import EpochSeededRandomSampler

        torch.manual_seed(3)
        before = torch.get_rng_state()
        list(EpochSeededRandomSampler(11, 40))
        assert torch.equal(torch.get_rng_state(), before)

    def test_an_empty_dataset_is_refused(self):
        from soup_cli.trainer.native.data import EpochSeededRandomSampler

        with pytest.raises(ValueError, match="num_rows"):
            EpochSeededRandomSampler(0, 40)


def test_dataloader_order():
    from soup_cli.trainer.native.data import build_sft_dataloader, iter_epoch

    loader = build_sft_dataloader(_dataset(), pad_token_id=0, batch_size=2, seed=5)
    assert len(loader) == 4
    for epoch in (0, 1, 2):
        batches = list(iter_epoch(loader, epoch))
        assert _order(batches) == _seeded_order(5 + epoch)
        assert all(batch["input_ids"].device.type == "cpu" for batch in batches)

    with_data_seed = build_sft_dataloader(
        _dataset(), pad_token_id=0, batch_size=2, seed=5, data_seed=9
    )
    assert _order(iter_epoch(with_data_seed, 0)) == _seeded_order(9)  # data_seed wins

    sequential = build_sft_dataloader(
        _dataset(), pad_token_id=0, batch_size=3, seed=5, sampling="sequential"
    )
    for epoch in (0, 1):
        assert _order(iter_epoch(sequential, epoch)) == [[0, 1, 2], [3, 4, 5], [6]]


def test_dataloader_options():
    from soup_cli.trainer.native.data import build_sft_dataloader, iter_epoch

    kept = build_sft_dataloader(_dataset(), pad_token_id=0, batch_size=2, seed=5)
    dropped = build_sft_dataloader(_dataset(), pad_token_id=0, batch_size=2, seed=5, drop_last=True)
    assert (len(kept), len(dropped)) == (4, 3)
    assert [len(batch["input_ids"]) for batch in iter_epoch(kept, 0)] == [2, 2, 2, 1]
    assert [len(batch["input_ids"]) for batch in iter_epoch(dropped, 0)] == [2, 2, 2]

    shaped = build_sft_dataloader(
        _dataset(), pad_token_id=0, batch_size=2, seed=5, max_length=2, pad_to_multiple_of=4
    )
    batch = next(iter_epoch(shaped, 0))
    assert batch["input_ids"].tolist() == [[1, 2, 0, 0], [1, 2, 0, 0]]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"sampling": "length"}, "sampling 'length' is not supported"),
        ({"batch_size": 0}, "batch_size"),
    ],
)
def test_dataloader_refusals(kwargs, message):
    from soup_cli.trainer.native.data import build_sft_dataloader

    arguments = {"pad_token_id": 0, "batch_size": 2, "seed": 5, **kwargs}
    with pytest.raises(ValueError, match=message):
        build_sft_dataloader(_dataset(), **arguments)


def test_iter_epoch_draws_one_int64_per_epoch():
    """Starting an epoch draws the DataLoader's base seed from the global generator."""
    from soup_cli.trainer.native.data import build_sft_dataloader, iter_epoch

    loader = build_sft_dataloader(_dataset(), pad_token_id=0, batch_size=2, seed=5)

    torch.manual_seed(0)
    start = torch.get_rng_state()
    for _ in range(3):
        torch.empty((), dtype=torch.int64).random_()
    after_three_draws = torch.get_rng_state()

    torch.manual_seed(0)
    loader.sampler.set_epoch(7)
    epochs = [iter_epoch(loader, epoch) for epoch in range(3)]
    assert torch.equal(torch.get_rng_state(), start)  # nothing is drawn before the first next()
    assert loader.sampler.epoch == 7  # and the sampler is not pinned yet
    for epoch in epochs:
        list(epoch)
    assert torch.equal(torch.get_rng_state(), after_three_draws)


def test_epoch_windows():
    from soup_cli.trainer.native.data import build_sft_dataloader, epoch_windows

    loader = build_sft_dataloader(_dataset(13), pad_token_id=0, batch_size=2, seed=5)
    # Every epoch's iterator is created before any is consumed.
    epochs = list(epoch_windows(loader, 3, 3))
    assert len(epochs) == 3
    for epoch, windows in enumerate(epochs):
        windows = list(windows)
        assert [len(window) for window in windows] == [3, 3, 1]  # never topped up
        batches = [batch for window in windows for batch in window]
        assert _order(batches) == _seeded_order(5 + epoch, num_rows=13)

    lazy = epoch_windows(loader, 0, 1)  # refused at the first window, not at the call
    with pytest.raises(ValueError, match="accumulation"):
        next(next(lazy))


class _CountingRows:
    """``_dataset`` rows that record which indices were read."""

    def __init__(self, num_rows=13):
        self.rows = _dataset(num_rows)
        self.read = []

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        self.read.append(index)
        return self.rows[index]


@pytest.mark.parametrize("sampling", ["random", "sequential"])
@pytest.mark.parametrize("skip", [0, 1, 3, 6, 7])
def test_skipping_yields_the_tail_of_the_same_epoch(sampling, skip):
    """``skip_batches`` = the first batches of the epoch the sampler is pinned to, dropped."""
    from soup_cli.trainer.native.data import build_sft_dataloader, iter_epoch

    loader = build_sft_dataloader(
        _dataset(13), pad_token_id=0, batch_size=2, seed=5, sampling=sampling
    )
    for epoch in (0, 2):
        full = _order(iter_epoch(loader, epoch))
        assert len(full) == 7
        if sampling == "random":
            loader.sampler.set_epoch(5)  # a stale epoch: iter_epoch pins its own
        assert _order(iter_epoch(loader, epoch, skip)) == full[skip:]


def test_skipped_rows_are_never_read_or_collated():
    from soup_cli.trainer.native.data import build_sft_dataloader, iter_epoch

    rows = _CountingRows()
    loader = build_sft_dataloader(rows, pad_token_id=0, batch_size=2, seed=5)
    calls = []
    collate = loader.collate_fn
    loader.collate_fn = lambda batch: calls.append(len(batch)) or collate(batch)
    tail = _order(iter_epoch(loader, 1, 4))
    full_order = [index for batch in _seeded_order(6, num_rows=13) for index in batch]
    assert sorted(rows.read) == sorted(full_order[8:])
    assert calls == [2, 2, 1]
    assert tail == _seeded_order(6, num_rows=13)[4:]


def test_skipping_is_lazy_and_still_draws_one_base_seed():
    """Nothing happens before the first ``next()``; then exactly one int64 is drawn."""
    from soup_cli.trainer.native.data import build_sft_dataloader, iter_epoch

    loader = build_sft_dataloader(_dataset(13), pad_token_id=0, batch_size=2, seed=5)
    torch.manual_seed(0)
    start = torch.get_rng_state()
    torch.empty((), dtype=torch.int64).random_()
    after_one_draw = torch.get_rng_state()

    torch.manual_seed(0)
    loader.sampler.set_epoch(9)
    epoch = iter_epoch(loader, 1, 3)
    assert torch.equal(torch.get_rng_state(), start)
    assert loader.sampler.epoch == 9  # not pinned yet
    first = next(epoch)
    assert torch.equal(torch.get_rng_state(), after_one_draw)
    assert _order([first]) == [_seeded_order(6, num_rows=13)[3]]
    list(epoch)
    assert torch.equal(torch.get_rng_state(), after_one_draw)


def test_epoch_windows_from_a_resume_point():
    """The first epoch starts at ``start_epoch`` without its first batches; later ones whole."""
    from soup_cli.trainer.native.data import build_sft_dataloader, epoch_windows

    loader = build_sft_dataloader(_dataset(13), pad_token_id=0, batch_size=2, seed=5)
    full = [list(epoch) for epoch in epoch_windows(loader, 3, 3)]
    resumed = [list(epoch) for epoch in epoch_windows(loader, 3, 3, start_epoch=1, skip_batches=3)]
    assert len(resumed) == 2
    assert [len(window) for window in resumed[0]] == [3, 1]
    assert [_order(window) for window in resumed[0]] == [_order(w) for w in full[1][1:]]
    assert [_order(window) for window in resumed[1]] == [_order(w) for w in full[2]]

    # Taking an epoch from the outer iterator starts nothing: the loop restores the RNG
    # between the two at an epoch boundary.
    torch.manual_seed(0)
    before = torch.get_rng_state()
    loader.sampler.set_epoch(9)
    outer = epoch_windows(loader, 3, 3, start_epoch=1, skip_batches=3)
    first = next(outer)
    assert torch.equal(torch.get_rng_state(), before)
    assert loader.sampler.epoch == 9
    assert _order(next(first)) == _order(full[1][1])

    boundary = [list(epoch) for epoch in epoch_windows(loader, 3, 3, start_epoch=2)]
    assert [[_order(w) for w in epoch] for epoch in boundary] == [
        [_order(w) for w in full[2]]
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"skip_batches": -1}, "skip_batches=-1 must be an int >= 0"),
        ({"skip_batches": True}, "skip_batches=True must be an int >= 0"),
        ({"skip_batches": 8}, "skip_batches=8 is more than the 7 batches of an epoch"),
        ({"start_epoch": -1}, "start_epoch=-1 must be an int >= 0"),
    ],
)
def test_bad_skips_are_refused(kwargs, message):
    from soup_cli.trainer.native.data import build_sft_dataloader, epoch_windows

    loader = build_sft_dataloader(_dataset(13), pad_token_id=0, batch_size=2, seed=5)
    windows = epoch_windows(loader, 3, 3, **kwargs)  # refused lazily
    with pytest.raises(ValueError, match=message):
        next(next(windows))


def test_an_iterable_dataset_cannot_skip():
    from torch.utils.data import DataLoader, IterableDataset

    from soup_cli.trainer.native.data import iter_epoch

    class Rows(IterableDataset):
        def __iter__(self):
            yield from range(4)

    with pytest.raises(ValueError, match="cannot skip batches of an iterable dataset"):
        next(iter_epoch(DataLoader(Rows(), batch_size=2), 0, 1))


def _loader(sampling="random", num_rows=13, **kwargs):
    from soup_cli.trainer.native.data import build_sft_dataloader

    return build_sft_dataloader(
        _dataset(num_rows), pad_token_id=0, batch_size=2, seed=5, sampling=sampling, **kwargs
    )


@pytest.mark.parametrize("skip", [0, 1, 3, 4, 5, 100])
def test_skip_batch_sampler_matches_accelerate(skip):
    """Nothing, some, all and more than all of four batches."""
    from accelerate.data_loader import SkipBatchSampler as AccelerateSkipBatchSampler

    from soup_cli.trainer.native.data import SkipBatchSampler

    batches = [[4, 0], [3, 6], [1, 5], [2]]
    mine = SkipBatchSampler(batches, skip)
    theirs = AccelerateSkipBatchSampler(batches, skip)
    for _ in range(2):  # it can be iterated again
        assert [batch for batch in mine] == [batch for batch in theirs] == batches[skip:]
    if skip <= len(batches):
        assert len(mine) == len(theirs) == len(batches) - skip
    else:  # the class itself does not refuse it (``skip_first_batches`` does): no length
        for sampler in (mine, theirs):
            with pytest.raises(ValueError, match="__len__"):
                len(sampler)
    assert batches == [[4, 0], [3, 6], [1, 5], [2]]


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("sampling", ["random", "sequential"])
def test_skip_first_batches_matches_accelerate(sampling, drop_last):
    """Every skip from none to all, against ``accelerate.skip_first_batches``."""
    import accelerate

    from soup_cli.trainer.native.data import skip_first_batches

    loader = _loader(sampling, drop_last=drop_last)
    total = 6 if drop_last else 7
    assert len(loader) == total

    def pinned(build):
        if sampling == "random":
            loader.sampler.set_epoch(2)
        return build()

    whole = pinned(lambda: _order(loader))
    for skip in range(total + 1):
        skipping = skip_first_batches(loader, skip)
        assert len(skipping) == total - skip
        mine = pinned(lambda: _order(skipping))
        theirs = pinned(lambda: _order(accelerate.skip_first_batches(loader, skip)))
        assert mine == theirs == whole[skip:]
    with pytest.raises(
        ValueError, match=f"skip_batches={total + 1} is more than the {total} batches of an epoch"
    ):
        skip_first_batches(loader, total + 1)


def test_the_skipping_loader_shares_dataset_sampler_and_settings():
    from soup_cli.trainer.native.data import SkipBatchSampler, skip_first_batches

    loader = _loader()
    skipping = skip_first_batches(loader, 2)
    assert skipping is not loader
    assert skipping.dataset is loader.dataset
    assert skipping.collate_fn is loader.collate_fn
    assert isinstance(skipping.batch_sampler, SkipBatchSampler)
    assert skipping.batch_sampler.batch_sampler is loader.batch_sampler
    assert skipping.batch_sampler.batch_sampler.sampler is loader.sampler
    for name in ("num_workers", "pin_memory", "timeout", "generator", "persistent_workers"):
        assert getattr(skipping, name) == getattr(loader, name), name
    assert (len(skipping), len(loader)) == (5, 7)  # the original is left as it was
    # One sampler: pinning the original's epoch pins the skipping loader's order.
    loader.sampler.set_epoch(4)
    assert _order(skipping) == _seeded_order(9, num_rows=13)[2:]
    loader.sampler.set_epoch(4)
    assert _order(loader) == _seeded_order(9, num_rows=13)


def test_a_loader_without_a_batch_sampler_cannot_skip():
    from torch.utils.data import DataLoader

    from soup_cli.trainer.native.data import skip_first_batches

    unbatched = DataLoader(_dataset(4), batch_size=None)
    with pytest.raises(ValueError, match="cannot skip batches"):
        skip_first_batches(unbatched, 1)


@pytest.mark.parametrize("sampling", ["random", "sequential"])
@pytest.mark.parametrize(
    ("num_rows", "skip"), [(13, 1), (13, 3), (13, 6), (13, 7), (12, 2), (12, 6)]
)
def test_a_skipped_epoch_leaves_the_rng_and_the_sampler_as_a_whole_one(sampling, num_rows, skip):
    """One base-seed draw and one sampler epoch per epoch, skipped or not; later epochs whole.

    13 rows end in a short batch, 12 do not; the last skip of each drops the whole epoch.
    """
    from soup_cli.trainer.native.data import epoch_windows

    def run(skip_batches):
        loader = _loader(sampling, num_rows)
        torch.manual_seed(0)
        orders, states, sampler_epochs = [], [], []
        for windows in epoch_windows(loader, 3, 4, start_epoch=1, skip_batches=skip_batches):
            orders.append(_order([batch for window in windows for batch in window]))
            states.append(torch.get_rng_state())
            sampler_epochs.append(getattr(loader.sampler, "epoch", None))
        return orders, states, sampler_epochs

    whole, skipped = run(0), run(skip)
    assert len(whole[0]) == len(skipped[0]) == 3
    assert skipped[0][0] == whole[0][0][skip:]
    assert skipped[0][1:] == whole[0][1:]
    assert all(torch.equal(mine, theirs) for mine, theirs in zip(skipped[1], whole[1]))
    assert not torch.equal(whole[1][0], whole[1][1])  # each epoch did draw
    assert skipped[2] == whole[2] == ([2, 3, 4] if sampling == "random" else [None] * 3)


@pytest.mark.parametrize(
    ("skip", "sizes"),
    [(0, [3, 3, 1]), (1, [3, 3]), (2, [3, 2]), (3, [3, 1]), (5, [2]), (6, [1]), (7, [])],
)
def test_a_resumed_epoch_is_cut_into_windows_from_the_skip_on(skip, sizes):
    """After a multiple of the accumulation (all a resume asks for) the windows are the
    whole epoch's own; anything else is still the tail, cut from where it starts."""
    from soup_cli.trainer.native.data import epoch_windows

    loader = _loader()
    whole = [list(epoch) for epoch in epoch_windows(loader, 3, 3)][1]
    resumed = list(next(epoch_windows(loader, 3, 3, start_epoch=1, skip_batches=skip)))
    assert [len(window) for window in resumed] == sizes
    flat = [batch for window in whole for batch in window]
    assert _order([batch for window in resumed for batch in window]) == _order(flat)[skip:]
    if skip % 3 == 0:
        assert [_order(window) for window in resumed] == [
            _order(window) for window in whole[skip // 3 :]
        ]


@pytest.mark.parametrize(("start_epoch", "epochs_left"), [(0, 3), (2, 1), (3, 0), (4, 0), (99, 0)])
def test_epoch_windows_from_the_last_epoch_or_past_it(start_epoch, epochs_left):
    """A finished run resumes at ``start_epoch == num_epochs``: no epoch, nothing touched."""
    from soup_cli.trainer.native.data import epoch_windows

    loader = _loader()
    loader.sampler.set_epoch(9)
    torch.manual_seed(0)
    before = torch.get_rng_state()
    epochs = list(epoch_windows(loader, 3, 3, start_epoch=start_epoch, skip_batches=0))
    assert len(epochs) == epochs_left
    assert torch.equal(torch.get_rng_state(), before) and loader.sampler.epoch == 9
    orders = [_order([batch for window in epoch for batch in window]) for epoch in epochs]
    assert orders == [_seeded_order(5 + epoch, num_rows=13) for epoch in range(start_epoch, 3)]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"skip_batches": 1.0}, "skip_batches=1.0 must be an int >= 0"),
        ({"skip_batches": "1"}, "skip_batches='1' must be an int >= 0"),
        ({"skip_batches": None}, "skip_batches=None must be an int >= 0"),
        ({"start_epoch": True}, "start_epoch=True must be an int >= 0"),
        ({"start_epoch": 1.0}, "start_epoch=1.0 must be an int >= 0"),
        ({"start_epoch": None}, "start_epoch=None must be an int >= 0"),
    ],
)
def test_skips_of_the_wrong_type_are_refused(kwargs, message):
    from soup_cli.trainer.native.data import epoch_windows

    windows = epoch_windows(_loader(), 3, 3, **kwargs)
    with pytest.raises(ValueError, match=message):
        next(next(windows))


@pytest.mark.parametrize(
    ("count", "accumulation", "expected"),
    [(6, 3, [[0, 1, 2], [3, 4, 5]]), (7, 3, [[0, 1, 2], [3, 4, 5], [6]]), (3, 1, [[0], [1], [2]])],
)
def test_accumulation_windows(count, accumulation, expected):
    from soup_cli.trainer.native.data import accumulation_windows

    assert list(accumulation_windows(range(count), accumulation)) == expected


def test_resolve_pad_token_id():
    from soup_cli.trainer.native.data import resolve_pad_token_id
    from tests._tiny_hf_models import build_tokenizer

    tokenizer = build_tokenizer()
    pad = resolve_pad_token_id(tokenizer)
    assert pad == tokenizer.pad_token_id and type(pad) is int

    def stub(ids, **tokens):
        return SimpleNamespace(convert_tokens_to_ids=ids.get, **tokens)

    assert resolve_pad_token_id(stub({"<eos>": 2}, pad_token=None, eos_token="<eos>")) == 2
    assert resolve_pad_token_id(stub({"<pad>": 3, "<eos>": 2}, pad_token="<pad>")) == 3
    with pytest.raises(ValueError, match="neither a pad_token nor an eos_token"):
        resolve_pad_token_id(stub({}, pad_token=None, eos_token=None))
    with pytest.raises(ValueError, match="not in the tokenizer vocabulary"):
        resolve_pad_token_id(stub({}, pad_token="<pad>"))
