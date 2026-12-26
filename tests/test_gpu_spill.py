"""The once-per-run notice when torch holds more memory than the card has."""

from __future__ import annotations

import io
import re
from unittest.mock import MagicMock, patch

import pytest
from rich.console import Console

from soup_cli.monitoring import callback as callback_module
from soup_cli.monitoring.callback import SoupTrainerCallback
from soup_cli.utils.gpu_spill import spill_notice

GIB = 1024**3
CARD = 8123 * 1024**2


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"\x1b\[[0-9;]*m", "", text))


@pytest.mark.parametrize(
    ("reserved_mib", "spills"),
    [(7300, False), (8048, False), (8123, False), (8124, True), (9110, True), (12816, True)],
)
def test_only_more_than_the_card_is_reported(reserved_mib, spills):
    notice = spill_notice(reserved_mib * 1024**2, CARD)
    assert (notice is not None) is spills


def test_the_notice_names_both_sizes_and_what_to_change():
    notice = _plain(spill_notice(12 * GIB, 8 * GIB))
    assert "12.0 GB" in notice and "8.0 GB" in notice
    assert "batch_size" in notice and "max_length" in notice


@pytest.mark.parametrize(
    ("reserved", "total"),
    [(None, CARD), (CARD, None), (True, 0), (2, True), (9 * GIB, 0), (9 * GIB, -1),
     ("9", CARD), (MagicMock(), CARD), (float("nan"), CARD)],
)
def test_a_value_that_is_not_a_size_gives_no_notice(reserved, total):
    assert spill_notice(reserved, total) is None


def _fire(reserved, *, available=True, times=1, total=CARD):
    torch = MagicMock()
    torch.cuda.is_available.return_value = available
    torch.cuda.current_device.return_value = 0
    torch.cuda.memory_reserved.return_value = reserved
    torch.cuda.max_memory_allocated.return_value = 1 * GIB
    torch.cuda.get_device_properties.return_value.total_memory = total
    out = io.StringIO()
    trainer_callback = SoupTrainerCallback(display=MagicMock())
    state = MagicMock(global_step=10, max_steps=100, epoch=1.0)
    with (
        patch.dict("sys.modules", {"torch": torch}),
        patch.object(callback_module, "console", Console(file=out, width=100)),
    ):
        for _ in range(times):
            trainer_callback.on_log(MagicMock(), state, MagicMock(), logs={"loss": 1.0})
    return _plain(out.getvalue())


def test_a_log_step_prints_it_once_per_run():
    out = _fire(12 * GIB, times=4)
    assert out.count("GPU memory") == 1


def test_a_run_that_fits_prints_nothing():
    assert "GPU memory" not in _fire(7 * GIB, times=4)


def test_no_cuda_prints_nothing():
    assert "GPU memory" not in _fire(12 * GIB, available=False)


def test_a_new_run_of_the_same_callback_can_report_again():
    torch = MagicMock()
    torch.cuda.is_available.return_value = True
    torch.cuda.memory_reserved.return_value = 12 * GIB
    torch.cuda.max_memory_allocated.return_value = GIB
    torch.cuda.get_device_properties.return_value.total_memory = CARD
    out = io.StringIO()
    trainer_callback = SoupTrainerCallback(display=MagicMock())
    state = MagicMock(global_step=10, max_steps=100, epoch=1.0)
    with (
        patch.dict("sys.modules", {"torch": torch}),
        patch.object(callback_module, "console", Console(file=out, width=100)),
    ):
        for _ in range(2):
            trainer_callback.on_train_begin(MagicMock(), state, MagicMock())
            trainer_callback.on_log(MagicMock(), state, MagicMock(), logs={"loss": 1.0})
    assert _plain(out.getvalue()).count("GPU memory") == 2
