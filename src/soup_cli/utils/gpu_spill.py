"""A notice for a run whose torch cache is larger than the card.

On Windows and in WSL the driver does not refuse an allocation above the dedicated memory: it
moves part of it to system memory, and the run gets slower. Torch cannot see that happen, but
it knows what it holds: more than the whole card is only possible with part of it elsewhere.
Native Linux has no such paging, so the notice stays silent there.
"""

from __future__ import annotations

from typing import Optional


def spill_notice(reserved_bytes: object, total_bytes: object) -> Optional[str]:
    """One line for the console when torch holds more than the card has, else ``None``."""
    if not isinstance(reserved_bytes, int):
        return None
    if isinstance(total_bytes, bool) or not isinstance(total_bytes, int):
        return None
    if total_bytes <= 0 or reserved_bytes <= total_bytes:
        return None
    gib = 1024**3
    return (
        f"[yellow]GPU memory:[/] torch holds {reserved_bytes / gib:.1f} GB on a "
        f"{total_bytes / gib:.1f} GB card, so part of it is in slower system memory. The run "
        "can be up to about 2x slower. Lower training.batch_size or data.max_length, or "
        "close other programs that use the card."
    )
