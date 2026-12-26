"""The three conservative KV-cache guards accept the Transformers 5.24.1 spelling (#3664).

``past_key_values`` was renamed to ``cache`` in Transformers 5.40; the 5.24.1
forwards declare ``cache`` and accept the old name only through a deprecation
decorator. Each guard here exists to refuse a cache before a shortcut can
mis-gather or ignore it: MoD's ``_gather_block_inputs`` (``mod.py``), the packed
hook's ``_unusable`` (``hook.py``) and route-preserving MBR (``l2l_step.py``).
The tests use tiny CPU fakes and real signature shapes, and fail on an unpatched
tree for each path.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from soup_cli.kernels.packed_lora import hook as packed_hook  # noqa: E402
from soup_cli.kernels.packed_lora.hook import PackedLoraHook  # noqa: E402
from soup_cli.utils.l2l_step import _route_preserving_deepseek_forward  # noqa: E402
from soup_cli.utils.mod import _gather_block_inputs  # noqa: E402


def test_mod_route_refuses_the_renamed_cache():
    hidden = torch.zeros(1, 8, 4)
    topk = torch.tensor([[0, 2, 5, 7]])
    for name in ("cache", "past_key_values", "past_key_value"):
        assert _gather_block_inputs(hidden, topk, (), {name: object()}) is None, name
    assert _gather_block_inputs(hidden, topk, (), {}) is not None  # control: still routes


def test_packed_hook_refuses_the_renamed_cache(monkeypatch):
    class _Model:
        def forward(self, *args, **kwargs):
            return None

    monkeypatch.setattr(packed_hook, "_autocast_dtype", lambda: torch.float16)
    hook = PackedLoraHook(_Model())
    hook._run = SimpleNamespace(
        device=torch.device("cpu"), dtype=torch.float16, closed=False
    )
    base = dict(
        input_ids=torch.zeros(1, 8, dtype=torch.long),
        attention_mask=torch.ones(1, 8, dtype=torch.long),
    )
    for name in ("cache", "past_key_values"):
        assert hook._unusable((), {**base, name: object()}) == f"a batch with {name}"
    assert hook._unusable((), base) is None  # control: the packed path stays available


class _StopError(Exception):
    """Sentinel raised once the guard has passed."""


class _FakeSelfAttn:
    def forward(self, hidden_states):
        return (hidden_states, None)


class _FakeDecoderLayer:
    """A 5.24.1-style signature plus the two next calls the guard leads to."""

    self_attn = _FakeSelfAttn()

    def forward(
        self, hidden_states, cache=None, past_key_values=None, past_key_value=None,
        use_cache=False, attention_mask=None,
    ):
        return hidden_states

    def input_layernorm(self, hidden_states):
        raise _StopError()  # reached only when the guard accepted the call


def test_mbr_guard_refuses_the_renamed_cache():
    for kwargs in (
        {"cache": object()},
        {"past_key_values": object()},
        {"past_key_value": object()},
    ):
        with pytest.raises(ValueError, match="no KV cache"):
            _route_preserving_deepseek_forward(
                _FakeDecoderLayer(), [], object(), **kwargs
            )
    with pytest.raises(_StopError):  # control: a cache-free call passes the guard
        _route_preserving_deepseek_forward(_FakeDecoderLayer(), [], object())
