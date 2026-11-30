"""Version-independent tests for MoE routing's KV-cache capability probe (#3519).

Newer Transformers forwards (5.24.1 included) declare ``cache`` rather than
``past_key_values``; the deprecation decorator for the old spelling names
5.40.0. These tests use real forward signatures for both spellings, for a
positional-only cache, a ``**cache`` catch-all, and a model that only swallows
``**kwargs``, so the cached path is chosen by the declared signature rather
than by whichever Transformers is installed. One end-to-end test uses a fake
whose forward declares only ``cache`` and verifies that generate() takes the
cached path and feeds one token per step under that spelling.

The soup imports live inside each test so that collection still succeeds on
an unpatched tree: every row then fails on its own (new helpers are missing,
or the old probe gives the wrong answer), not the whole file at import.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def legacy_forward(input_ids=None, past_key_values=None, use_cache=None, **kwargs):
    return None


def renamed_forward(input_ids=None, cache=None, use_cache=None, **kwargs):
    return None


def positional_cache_forward(input_ids=None, cache=None, /, use_cache=None, **kwargs):
    return None


def variadic_cache_forward(input_ids=None, use_cache=None, **cache):
    return None


def kwargs_only_forward(input_ids=None, use_cache=None, **kwargs):
    return None


def renamed_without_use_cache(input_ids=None, cache=None, **kwargs):
    return None


def _model(forward) -> object:
    return SimpleNamespace(forward=forward)


def test_legacy_parameter_is_recognised():
    from soup_cli.utils.mole_routing import _kv_cache_parameter, _model_supports_cache

    model = _model(legacy_forward)
    assert _kv_cache_parameter(model) == "past_key_values"
    assert _model_supports_cache(model) is True


def test_renamed_cache_parameter_is_recognised():
    from soup_cli.utils.mole_routing import _kv_cache_parameter, _model_supports_cache

    model = _model(renamed_forward)
    assert _kv_cache_parameter(model) == "cache"
    assert _model_supports_cache(model) is True


def test_positional_only_cache_is_not_passable_by_keyword():
    from soup_cli.utils.mole_routing import _kv_cache_parameter, _model_supports_cache

    model = _model(positional_cache_forward)
    assert _kv_cache_parameter(model) is None
    assert _model_supports_cache(model) is False


def test_variadic_cache_is_not_a_declared_parameter():
    from soup_cli.utils.mole_routing import _kv_cache_parameter, _model_supports_cache

    model = _model(variadic_cache_forward)
    assert _kv_cache_parameter(model) is None
    assert _model_supports_cache(model) is False


def test_kwargs_only_is_not_a_cache_capability():
    from soup_cli.utils.mole_routing import _kv_cache_parameter, _model_supports_cache

    model = _model(kwargs_only_forward)
    assert _kv_cache_parameter(model) is None
    assert _model_supports_cache(model) is False


def test_a_cache_parameter_without_use_cache_is_not_enough():
    from soup_cli.utils.mole_routing import _kv_cache_parameter, _model_supports_cache

    model = _model(renamed_without_use_cache)
    assert _kv_cache_parameter(model) == "cache"
    assert _model_supports_cache(model) is False


def test_peft_wrapper_probes_base_model_with_renamed_spelling():
    from soup_cli.utils.mole_routing import _kv_cache_parameter, _model_supports_cache

    inner = _model(renamed_forward)

    class _Wrapper:
        def forward(self, *args, **kwargs):
            return inner(*args, **kwargs)

        def get_base_model(self):
            return inner

    assert _kv_cache_parameter(_Wrapper()) == "cache"
    assert _model_supports_cache(_Wrapper()) is True


def test_the_output_is_read_under_either_spelling():
    from soup_cli.utils.mole_routing import _output_cache

    legacy = SimpleNamespace(past_key_values="past")
    named = SimpleNamespace(cache="cache")
    assert _output_cache(legacy, "past_key_values") == "past"
    assert _output_cache(named, "cache") == "cache"
    # Read the other spelling when the declared name is absent.
    assert _output_cache(named, "past_key_values") == "cache"
    assert _output_cache(legacy, "cache") == "past"
    assert _output_cache(SimpleNamespace(), "cache") is None


class TestRenamedSpellingCachedPath:
    """A fake whose forward declares only ``cache`` must use the cached path."""

    @staticmethod
    def _make_fake():
        torch = pytest.importorskip("torch")
        from torch import nn

        class _CacheFake(nn.Module):
            """Adapter-switching fake with a prefix-encoded ``cache`` output."""

            def __init__(self):
                super().__init__()
                self._adapter = "task_0"
                self._disabled = False
                self.calls: list[tuple[str, int]] = []

            @property
            def device(self):
                return torch.device("cpu")

            def disable_adapter(self):
                import contextlib

                @contextlib.contextmanager
                def _cm():
                    self._disabled = True
                    try:
                        yield
                    finally:
                        self._disabled = False

                return _cm()

            def set_adapter(self, name):
                self._adapter = name

            def forward(
                self,
                input_ids=None,
                attention_mask=None,
                output_hidden_states=False,
                cache=None,
                use_cache=False,
            ):
                mode = "base" if self._disabled else self._adapter
                self.calls.append((mode, int(input_ids.shape[1])))
                b, t = input_ids.shape
                hs = torch.ones(b, t, 4)
                idx = 0 if self._disabled else int(self._adapter.split("_")[1])
                past = int(cache[0]) if cache is not None else 0
                seen = past + t
                logits = torch.zeros(b, t, 6)
                logits[..., idx % 6] = float(idx + 1) + float(seen)
                out = SimpleNamespace(logits=logits)
                if output_hidden_states:
                    out.hidden_states = (hs,)
                if use_cache:
                    out.cache = (seen,)
                return out

        return _CacheFake()

    def test_renamed_model_takes_cached_path_and_feeds_deltas(self):
        from soup_cli.utils.mole_routing import LoadedMole

        torch = pytest.importorskip("torch")
        from torch import nn

        class _Gate(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Linear(4, 2, bias=False)

            def forward(self, h):
                return torch.full((h.shape[0], 2), 0.5)

        model = self._make_fake()
        mole = LoadedMole(model, object(), _Gate(), ["task_0", "task_1"])
        ids = torch.tensor([[1, 2]])
        mole.generate(ids, torch.ones_like(ids), max_new_tokens=3)
        base_feeds = [t for mode, t in model.calls if mode == "base"]
        a0_feeds = [t for mode, t in model.calls if mode == "task_0"]
        # Prompt (2 tokens) once, then 1 token per subsequent step. On an
        # unpatched tree the probe is False and the legacy path re-feeds
        # [2, 3, 4] instead, so this row fails on its own assertion.
        assert base_feeds == [2, 1, 1]
        assert a0_feeds == [2, 1, 1]
