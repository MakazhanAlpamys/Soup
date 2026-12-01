"""`OMP_NUM_THREADS` on the `test` job: one torch thread per pytest-xdist worker on the runs
people wait for, and the runner's own width on the nightly, dispatched and release runs.

The suite runs ``pytest -n logical``, so a worker already has a core to itself. With no cap,
torch gives every worker a pool of its own, the pools fight for the same cores and the
torch-heavy files take more than twice as long.
"""

from __future__ import annotations

import functools
import os
import subprocess
import sys
from typing import Any

import pytest

from tests.test_ci_full_matrix_on_approval import ALL_MATRICES, _cell_dicts, _jobs, _matrix, _render

VARIABLE = "OMP_NUM_THREADS"
CAPPED = "1"
#: The runners have 3 or 4 cores. A number and not an empty value: libgomp prints "Invalid value
#: for environment variable OMP_NUM_THREADS" to stderr for an empty one, and a test that reads the
#: stderr of a subprocess would see it.
WIDE = "4"


def _job_env() -> dict[str, Any]:
    return dict(_jobs()["test"]["env"])


@functools.lru_cache(maxsize=1)
def _template() -> str:
    return str(_job_env()[VARIABLE])


def _value_for(cell: dict[str, str], event: str, ref: str) -> str:
    context = {"matrix": cell, "github": {"event_name": event, "ref": ref}}
    return _render(_template(), context)


@functools.lru_cache(maxsize=1)
def _every_cell() -> list[dict[str, str]]:
    return [cell for name in ALL_MATRICES for cell in _cell_dicts(_matrix(name))]


class TestWhichRunsAreCapped:
    @pytest.mark.parametrize(
        ("event", "ref"),
        [("pull_request", "refs/pull/7/merge"), ("push", "refs/heads/main")],
    )
    def test_a_pull_request_and_a_push_to_main_are_capped(self, event: str, ref: str) -> None:
        for cell in _every_cell():
            assert _value_for(cell, event, ref) == CAPPED, cell

    @pytest.mark.parametrize(
        ("event", "ref"),
        [
            ("schedule", "refs/heads/main"),
            ("workflow_dispatch", "refs/heads/main"),
            ("push", "refs/heads/release/v9.9.9"),
        ],
    )
    def test_the_nightly_dispatched_and_release_runs_keep_torch_wide(
        self, event: str, ref: str
    ) -> None:
        for cell in _every_cell():
            assert _value_for(cell, event, ref) == WIDE, cell

    def test_a_branch_that_only_looks_like_a_release_is_capped(self) -> None:
        for ref in ("refs/heads/releases", "refs/heads/fix/release/v1", "refs/heads/main"):
            assert _value_for({"os": "ubuntu-latest", "python-version": "3.12"}, "push", ref) == (
                CAPPED
            ), ref

    def test_the_value_is_never_empty(self) -> None:
        for event in ("pull_request", "push", "schedule", "workflow_dispatch", "release"):
            for ref in ("", "refs/heads/main", "refs/heads/release/v1", "refs/tags/v1"):
                for cell in _every_cell():
                    assert _value_for(cell, event, ref).isdigit(), (event, ref, cell)


class TestNothingElseSetsIt:
    def test_no_other_job_and_no_step_sets_it(self) -> None:
        for name, job in _jobs().items():
            if name != "test":
                assert VARIABLE not in dict(job.get("env") or {}), name
            for step in job.get("steps") or []:
                assert VARIABLE not in dict(step.get("env") or {}), (name, step.get("name"))
                assert VARIABLE not in str(step.get("run") or ""), (name, step.get("name"))


class TestTheValueReachesTorch:
    @pytest.mark.parametrize("value", [CAPPED, "2"])
    def test_a_subprocess_inherits_it_and_torch_obeys(self, value: str) -> None:
        pytest.importorskip("torch")
        result = subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
            env={**os.environ, VARIABLE: value, "MKL_NUM_THREADS": ""},
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == value, result.stderr
