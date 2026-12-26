"""`gc.freeze()` after collection: the suite's own items are not walked by every collection.

A worker keeps all the items it collected (about 78,000) and they come to about 2.5 million
tracked objects. One ``gc.collect()`` took about 1.5 s on a Linux box with them, and every
trainer test triggers several; after the freeze it takes nothing.
"""

from __future__ import annotations

import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest


def _conftest(request: pytest.FixtureRequest):
    here = Path(__file__).with_name("conftest.py")
    for plugin in request.config.pluginmanager.get_plugins():
        if getattr(plugin, "__file__", None) and Path(plugin.__file__) == here:
            return plugin
    raise AssertionError("tests/conftest.py is not loaded")


def test_the_process_that_runs_the_tests_has_frozen_its_collected_objects(request):
    # The interpreter may freeze a few hundred objects of its own, and a session with one file
    # still has the items, pytest and the plugins: far more than that, in the process that runs
    # this test (under pytest-xdist that is the worker, not the controller). gc.get_objects()
    # leaves frozen objects out, so it cannot see the session.
    assert gc.get_freeze_count() > 10_000
    # By identity: `in` would call the __eq__ of every object in the process.
    assert not any(thing is request.session for thing in gc.get_objects())


def test_garbage_made_after_the_freeze_is_still_collected():
    class Node:
        pass

    node = Node()
    node.self = node
    watch = weakref.ref(node)
    del node
    gc.collect()
    assert watch() is None


def test_collection_is_collected_before_it_is_frozen(request, monkeypatch):
    calls = []
    hook = _conftest(request).pytest_collection_finish
    monkeypatch.setattr(
        hook.__globals__["gc"], "collect", lambda *args: calls.append("collect") or 0
    )
    monkeypatch.setattr(hook.__globals__["gc"], "freeze", lambda: calls.append("freeze"))
    hook(SimpleNamespace(items=[]))
    assert calls == ["collect", "freeze"]
