"""A pull-request push runs a quick CI subset; the required cells run at approval.

Measured 2026-09-28 07:30Z: the Actions account sat at its free-plan cap of 20
concurrent jobs (8 ubuntu, 8 windows, 4 macos) with 301 jobs queued, and every
push to a pull request cost 15 jobs of ``ci.yml``. So ``plan`` picks one of
four matrices by event:

* RELEASE, every cell of the 3x3 support matrix, for pushes to ``release/**``
  -- the release checklist needs all of them green on the tagged commit;
* FULL, the same minus Windows and macOS on 3.11, for the nightly run on ``main``
  and a manual dispatch;
* APPROVAL, the four cells branch protection requires (the oldest Python and the
  newest one a pull request runs on ubuntu, that newest on Windows and macOS), for
  pull requests a maintainer has labelled ``ci:full``. Since #1805 the support
  matrix also lists 3.13, which FULL and RELEASE run on every OS and no
  pull-request run does;
* QUICK, ``test (ubuntu-latest, 3.12)`` alone, for a push to ``main`` and for any
  other pull-request run.

A draft pull request runs nothing at all: ``plan`` and ``lint`` carry the draft
condition, every other job needs ``plan``, and ``ready_for_review`` starts the
first run.

The merge gate survives that because of one shape, and these tests pin it: the
``test`` job's matrix is whatever the ``plan`` job outputs, so a quick run never
CREATES the other three required ``test (...)`` contexts. Branch protection
passes a skipped job and waits on a missing one, so it is the missing cells --
not the skipped smokes -- that keep the merge button locked until the approval
run has reported. APPROVAL must name exactly the required contexts: a cell it
drops that branch protection still requires would lock every merge, and a
required cell it drops silently would stop being tested before merge at all.

``plan`` makes one more decision with the matrix: which upstream stack the run
installs. QUICK and APPROVAL -- every pull-request run and every push to
``main`` -- install under ``.github/constraints/pinned-upstream.txt``, so a new
release of torch or transformers cannot redden every open pull request at once.
FULL and RELEASE install with no constraints, so the same release does show, on
``main``, within a day. A nightly run that was pinned by mistake would stay
green for ever and say nothing; ``TestPinnedUpstream`` pins both directions.
``TestEveryWorkflow`` holds the other workflows to the same rule: every job of
every workflow that runs ``pip install`` is pinned on a pull request and a
push, or is on a commented list of those that are not, for a checked reason.
``tests/test_ci_pinned_upstream.py`` checks the constraints file itself.

Nothing here talks to GitHub. The workflow is read as YAML, the ``plan`` step's
shell runs under a local bash, and the expressions GitHub would evaluate are
evaluated by a small interpreter for exactly the operators they use.
"""

from __future__ import annotations

import copy
import functools
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
import yaml
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"
DRIFT = ROOT / ".github" / "workflows" / "dependency-drift.yml"
CONTRIBUTING = ROOT / "CONTRIBUTING.md"

LABEL = "ci:full"
GATE = "needs.plan.outputs.full == 'true'"
GATED_JOBS = (
    "type-check",
    "mlx-smoke",
    "torchao-contract",
    "pytorch-smoke",
    "transformers-floor",
    "core-floor",
    "mcp-1-10-floor",
)
NIGHTLY_JOBS = ("typer-vendored",)
#: The two gated jobs that are not required checks and never fail the build: they run in the
#: nightly, manual and release runs but not on a pull request, approval run included
#: (2026-10-19: 206 pull-request runs in 7 days, 480 job-minutes, for a signal that is not a
#: merge gate). The other four gated jobs run on a pull request at approval.
PR_SKIPPED_JOBS = ("type-check", "torchao-contract")
PR_SKIP = "github.event_name != 'pull_request'"
#: The support matrix: what RELEASE runs, and what requires-python must match.
SUPPORT_MATRIX = {
    "os": ["ubuntu-latest", "windows-latest", "macos-latest"],
    "python-version": ["3.11", "3.12", "3.13"],
}
#: The Pythons of the support matrix that no pull-request run tests (#1805, 2026-10-21):
#: 3.13 runs on every OS in FULL and RELEASE, and QUICK and APPROVAL stay on 3.12, so a new
#: interpreter cannot turn every open pull request red at once. Only the newest may be here.
NIGHTLY_ONLY_PYTHONS = ("3.13",)
#: What FULL leaves out of it. 3.11 still runs on ubuntu in every full run.
FULL_EXCLUDE = (
    {"os": "windows-latest", "python-version": "3.11"},
    {"os": "macos-latest", "python-version": "3.11"},
)
#: What APPROVAL leaves out of its two Pythons: the oldest runs on ubuntu only.
APPROVAL_EXCLUDE = (
    {"os": "windows-latest", "python-version": "3.11"},
    {"os": "macos-latest", "python-version": "3.11"},
)
QUICK_MATRIX = {"os": ["ubuntu-latest"], "python-version": ["3.12"]}
#: The four ``test`` contexts a merge waits on: what APPROVAL runs, and what branch
#: protection on ``main`` must list (8 required checks: these plus lint, mlx-smoke,
#: pytorch-smoke, transformers-floor). Read on 2026-10-07 with ``gh api
#: repos/MakazhanAlpamys/Soup/branches/main/protection``, it still listed the seven
#: cells of FULL; the three in NIGHTLY_ONLY_CONTEXTS come off it right after this
#: change merges, never before. A cell named any other way is a context nobody waits on.
#: #1805 (2026-10-21) swapped ``test (ubuntu-latest, 3.10)`` for ``test (ubuntu-latest,
#: 3.11)``: branch protection swaps them when it merges.
REQUIRED_TEST_CONTEXTS = frozenset(
    {
        "test (ubuntu-latest, 3.11)",
        "test (ubuntu-latest, 3.12)",
        "test (windows-latest, 3.12)",
        "test (macos-latest, 3.12)",
    }
)
#: The three cells only the nightly run, a manual dispatch and ``release/**`` run. A
#: failure that exists on one of them alone shows on ``main`` the next night.
NIGHTLY_ONLY_CONTEXTS = frozenset(
    {
        "test (ubuntu-latest, 3.13)",
        "test (windows-latest, 3.13)",
        "test (macos-latest, 3.13)",
    }
)
#: The two cells only a push to ``release/**`` runs. Not required, so not a merge gate.
RELEASE_ONLY_CONTEXTS = frozenset({"test (windows-latest, 3.11)", "test (macos-latest, 3.11)"})
#: The condition on the two jobs that wait for nothing: everything but a draft pull request.
DRAFT_GATE = (
    "github.event_name != 'pull_request' || (github.event.pull_request.draft == false "
    "&& (github.event.action != 'labeled' || github.event.label.name == 'ci:full'))"
)
UNGATED_JOBS = ("plan", "lint")
#: The pinned upstream stack, relative to the checkout: what a pull-request run and a push
#: to ``main`` install under.
PINNED_CONSTRAINTS = ".github/constraints/pinned-upstream.txt"
#: The kinds of run that install under it. FULL and RELEASE resolve the newest release of
#: everything: they are where an upstream break has to show.
PINNED_KINDS = frozenset({"QUICK", "APPROVAL"})
#: The jobs that install the project and follow ``plan``'s choice of stack.
SWITCHED_JOBS = ("test", "pytorch-smoke", "torchao-contract", "mlx-smoke")
#: ``transformers-floor`` installs under its own exact floor on every run it is part of.
FLOOR_JOB = "transformers-floor"
FLOOR_CONSTRAINTS = ".github/constraints/transformers-floor.txt"
MCP_FLOOR_JOB = "mcp-1-10-floor"
#: How a step refers to ``plan``'s choice.
CONSTRAINTS_OUTPUT = "needs.plan.outputs.constraints"


# --- Reading the workflow ----------------------------------------------------


@functools.lru_cache(maxsize=4)
def _parsed_workflow(text: str) -> Any:
    """Keyed by the text, so an edited or patched file is parsed again."""
    return yaml.safe_load(text)


def _workflow() -> dict[str, Any]:
    data = _parsed_workflow(CI.read_text(encoding="utf-8"))
    assert isinstance(data, dict), "ci.yml did not parse to a mapping"
    return copy.deepcopy(data)  # a caller may change what it gets


def _triggers() -> Any:
    data = _workflow()
    # PyYAML (YAML 1.1) reads the bare key `on` as the boolean True.
    return data.get("on", data.get(True))


def _jobs() -> dict[str, Any]:
    return _workflow()["jobs"]


def _plan() -> dict[str, Any]:
    plan = _jobs().get("plan")
    assert isinstance(plan, dict), "ci.yml has no `plan` job"
    return plan


def _needs(job: dict[str, Any]) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else list(needs)


def _decide_step() -> dict[str, Any]:
    steps = [step for step in _plan().get("steps", []) if step.get("id") == "decide"]
    assert len(steps) == 1, "the plan job must have exactly one step with `id: decide`"
    return steps[0]


MATRIX_NAMES = ("RELEASE_MATRIX", "FULL_MATRIX", "APPROVAL_MATRIX", "QUICK_MATRIX")


def _literal(name: str) -> str:
    literal = (_plan().get("env") or {}).get(name)
    assert isinstance(literal, str), (
        f"the plan job must declare {name} once, as a JSON literal in its env"
    )
    return literal


def _matrix(name: str) -> dict[str, Any]:
    return json.loads(_literal(name))


def _cell_dicts(matrix: dict[str, Any]) -> list[dict[str, str]]:
    """The cells GitHub creates for *matrix*, each as a ``matrix`` context.

    The product of the two axes minus every cell an ``exclude`` entry matches --
    GitHub excludes on a PARTIAL match, so ``{"python-version": "3.11"}`` alone
    would drop all three 3.11 cells.
    """
    assert set(matrix) <= {"os", "python-version", "exclude"}, sorted(matrix)
    cells = []
    for runner in matrix["os"]:
        for python in matrix["python-version"]:
            cell = {"os": runner, "python-version": python}
            if any(
                all(cell.get(key) == value for key, value in rule.items())
                for rule in matrix.get("exclude", [])
            ):
                continue
            cells.append(cell)
    return cells


def _cells(matrix: dict[str, Any]) -> set[str]:
    """The ``test (...)`` contexts of *matrix*, titled with the values in key order."""
    return {f"test ({cell['os']}, {cell['python-version']})" for cell in _cell_dicts(matrix)}


def _rules(entries: Any) -> list[tuple[tuple[str, Any], ...]]:
    """Exclude entries compared as a multiset, whatever order they are listed in."""
    return sorted(tuple(sorted(entry.items())) for entry in entries)


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def _gated_pythons() -> list[str]:
    """The support matrix's Pythons that a pull-request run may test."""
    return [
        python
        for python in SUPPORT_MATRIX["python-version"]
        if python not in NIGHTLY_ONLY_PYTHONS
    ]


# --- A small evaluator for the GitHub expressions these tests need -----------
#
# It covers exactly what ci.yml's concurrency key, the plan decision and the time limits of
# the `test` job use: string and number literals, true/false/null, property paths (with one
# `*` object filter), parentheses, ! == != && || and the functions format(), contains()
# and startsWith(). The semantics are GitHub's: && and || return an OPERAND,
# not a boolean; ! binds tighter than == and !=, which bind tighter than &&,
# then ||; strings compare case-insensitively; a missing property is null.
# Anything else fails loudly instead of being guessed at.

_TOKEN = re.compile(
    r"(?P<string>'(?:[^']|'')*')"
    r"|(?P<number>\d+(?:\.\d+)?)"
    r"|(?P<op>==|!=|&&|\|\||!|\(|\)|,)"
    r"|(?P<name>[A-Za-z_][\w-]*(?:\.(?:\*|[A-Za-z_][\w-]*))*)"
)
_TEMPLATE = re.compile(r"\$\{\{(.*?)\}\}", re.DOTALL)
_KEYWORDS = {"true": True, "false": False, "null": None}


def _tokenize(source: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(source):
        if source[position].isspace():
            position += 1
            continue
        match = _TOKEN.match(source, position)
        assert match, f"expression syntax this evaluator does not know: {source[position:]!r}"
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


def _truthy(value: Any) -> bool:
    return value not in (None, False, 0, "")


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _equal(left: Any, right: Any) -> bool:
    if isinstance(left, str) and isinstance(right, str):
        return left.casefold() == right.casefold()
    return left == right


def _lookup(context: dict[str, Any], path: str) -> Any:
    value: Any = context
    spread = False
    for part in path.split("."):
        if part == "*":
            assert not spread, "nested object filters are not modelled"
            if isinstance(value, dict):
                value = list(value.values())
            elif not isinstance(value, list):
                value = []
            spread = True
        elif spread:
            value = [item.get(part) for item in value if isinstance(item, dict)]
        else:
            value = value.get(part) if isinstance(value, dict) else None
    return value


def _call(name: str, args: list[Any]) -> Any:
    function = name.lower()  # GitHub function names are case-insensitive
    if function == "format" and args:
        template, *values = args
        return re.sub(
            r"\{(\d+)\}", lambda match: _text(values[int(match.group(1))]), _text(template)
        )
    if function == "contains" and len(args) == 2:
        haystack, needle = args
        if isinstance(haystack, list):
            return any(_equal(item, needle) for item in haystack)
        return _text(needle).casefold() in _text(haystack).casefold()
    if function == "startswith" and len(args) == 2:
        text, prefix = args
        return _text(text).casefold().startswith(_text(prefix).casefold())
    raise AssertionError(f"{name}() is not modelled by this test's evaluator; add it to _call()")


class _Expression:
    """Recursive descent over GitHub's precedence: || < && < == != < ! < primary."""

    def __init__(self, source: str, context: dict[str, Any]) -> None:
        self._tokens = _tokenize(source)
        self._position = 0
        self._context = context

    def value(self) -> Any:
        result = self._either()
        assert self._position == len(self._tokens), f"unparsed: {self._tokens[self._position:]}"
        return result

    def _take(self, operator: str) -> bool:
        if self._position < len(self._tokens) and self._tokens[self._position] == (
            "op",
            operator,
        ):
            self._position += 1
            return True
        return False

    def _either(self) -> Any:
        result = self._both()
        while self._take("||"):
            right = self._both()
            result = result if _truthy(result) else right
        return result

    def _both(self) -> Any:
        result = self._compare()
        while self._take("&&"):
            right = self._compare()
            result = right if _truthy(result) else result
        return result

    def _compare(self) -> Any:
        result = self._unary()
        while True:
            if self._take("=="):
                result = _equal(result, self._unary())
            elif self._take("!="):
                result = not _equal(result, self._unary())
            else:
                return result

    def _unary(self) -> Any:
        if self._take("!"):
            return not _truthy(self._unary())
        return self._primary()

    def _primary(self) -> Any:
        assert self._position < len(self._tokens), "the expression ends early"
        kind, text = self._tokens[self._position]
        self._position += 1
        if kind == "string":
            return text[1:-1].replace("''", "'")
        if kind == "number":
            return float(text) if "." in text else int(text)
        if (kind, text) == ("op", "("):
            result = self._either()
            assert self._take(")"), "unbalanced parenthesis"
            return result
        assert kind == "name", f"unexpected {text!r}"
        if self._take("("):
            args: list[Any] = []
            if not self._take(")"):
                args.append(self._either())
                while self._take(","):
                    args.append(self._either())
                assert self._take(")"), f"unterminated call to {text}()"
            return _call(text, args)
        if text in _KEYWORDS:
            return _KEYWORDS[text]
        return _lookup(self._context, text)


def _render(template: str, context: dict[str, Any]) -> str:
    """Substitute every ``${{ ... }}`` in *template* the way the runner would."""
    return _TEMPLATE.sub(
        lambda match: _text(_Expression(match.group(1), context).value()), template
    )


def _push(
    ref: str = "refs/heads/main", *, run_id: str = "900", sha: str = "a" * 40
) -> dict[str, Any]:
    return {
        "github": {
            "workflow": "CI",
            "event_name": "push",
            "ref": ref,
            "sha": sha,
            "run_id": run_id,
            "event": {"ref": ref},
        }
    }


def _on_event(
    event_name: str, *, run_id: str = "800", inputs: dict[str, str] | None = None
) -> dict[str, Any]:
    """A ``schedule`` or ``workflow_dispatch`` context: both run on main's tip. A dispatch that
    names an input has an ``inputs`` context (GitHub fills the declared default for the rest)."""
    context: dict[str, Any] = {
        "github": {
            "workflow": "CI",
            "event_name": event_name,
            "ref": "refs/heads/main",
            "sha": "c" * 40,
            "run_id": run_id,
            "event": {},
        }
    }
    if inputs is not None:
        context["inputs"] = inputs
    return context


def _pull_request(
    action: str,
    *,
    labels: tuple[str, ...] = (),
    label: str | None = None,
    draft: bool = False,
    run_id: str = "100",
) -> dict[str, Any]:
    """A pull_request context shaped like GitHub's payload.

    On ``labeled``, ``event.label`` is the label just added and
    ``event.pull_request.labels`` already includes it. ``event.pull_request.draft``
    is a boolean on every pull_request event.
    """
    names = list(labels)
    event: dict[str, Any] = {"action": action, "number": 7}
    if label is not None:
        event["label"] = {"name": label}
        if label not in names:
            names.append(label)
    event["pull_request"] = {"labels": [{"name": name} for name in names], "draft": draft}
    return {
        "github": {
            "workflow": "CI",
            "event_name": "pull_request",
            "ref": "refs/pull/7/merge",
            "sha": "b" * 40,
            "run_id": run_id,
            "event": event,
        }
    }


def _group(context: dict[str, Any]) -> str:
    return _render(_workflow()["concurrency"]["group"], context)


def _full_for(context: dict[str, Any]) -> str:
    return _render(_decide_step()["env"]["FULL"], context)


def _release_for(context: dict[str, Any]) -> str:
    return _render(_decide_step()["env"]["RELEASE"], context)


def _approval_for(context: dict[str, Any]) -> str:
    expression = _decide_step()["env"].get("APPROVAL")
    assert isinstance(expression, str), "the decide step must compute APPROVAL in its env"
    if "steps" not in context:
        # The approval probe's own script and gate are exercised in the head tests.
        context = {**context, "steps": {"approval": {"outputs": {"current": "true"}}}}
    return _render(expression, context)


def _runs(job: str, context: dict[str, Any]) -> bool:
    """Whether *job* starts for *context*: its job-level ``if:``, true when it has none."""
    return _truthy(_Expression(str(_jobs()[job].get("if", "true")), context).value())


#: A job-level ``if:`` that calls one of these runs even when a job it needs was skipped.
_STATUS_FUNCTION = re.compile(r"\b(?:always|cancelled|failure|success)\s*\(")


#: Which matrix each event must get: the one table both the expression tests and
#: the end-to-end run of the step's shell read.
EVENTS = [
    pytest.param(_push("refs/heads/main"), "QUICK", id="push-main"),
    pytest.param(_on_event("schedule"), "FULL", id="nightly"),
    pytest.param(_on_event("workflow_dispatch"), "FULL", id="manual-dispatch"),
    pytest.param(_push("refs/heads/release/v0.76.0"), "RELEASE", id="push-release"),
    pytest.param(_pull_request("opened"), "QUICK", id="pr-opened"),
    pytest.param(_pull_request("synchronize", labels=("bug",)), "QUICK", id="pr-push-other-label"),
    pytest.param(
        _pull_request("synchronize", labels=("bug", LABEL)), "QUICK", id="pr-push-ci-full"
    ),
    pytest.param(_pull_request("labeled", label=LABEL), "APPROVAL", id="adds-ci-full"),
    pytest.param(_pull_request("labeled", label="bug"), "QUICK", id="adds-other"),
    pytest.param(
        _pull_request("labeled", label="bug", labels=(LABEL,)),
        "QUICK",
        id="adds-other-while-ci-full",
    ),
]

#: A draft pull request, whatever starts the run and whatever it is labelled.
DRAFTS = [
    pytest.param(_pull_request("opened", draft=True), id="draft-opened"),
    pytest.param(_pull_request("synchronize", draft=True), id="draft-push"),
    pytest.param(_pull_request("reopened", draft=True), id="draft-reopened"),
    pytest.param(_pull_request("labeled", label=LABEL, draft=True), id="draft-adds-ci-full"),
    pytest.param(
        _pull_request("synchronize", labels=(LABEL,), draft=True), id="draft-push-ci-full"
    ),
]


# --- Tests -------------------------------------------------------------------


class TestTheEvaluatorHasTeeth:
    """CONTROL. The concurrency and plan tests below are only as good as this."""

    def test_and_or_return_operands_with_github_precedence(self):
        context = {"github": {"ref": "r"}}
        assert _Expression("'a' && 'b' || 'c'", context).value() == "b"
        assert _Expression("null && 'b' || 'c'", context).value() == "c"
        assert _Expression("'' || github.ref", context).value() == "r"
        assert _Expression("!('x' == 'y') && 'yes'", context).value() == "yes"

    def test_strings_compare_case_insensitively(self):
        assert _Expression("'CI:Full' == 'ci:full'", {}).value() is True
        assert _Expression("'bug' != 'ci:full'", {}).value() is True

    def test_missing_properties_are_null_and_the_filter_spreads(self):
        context = {"github": {"event": {"items": [{"name": "a"}, {"name": "B"}]}}}
        assert _Expression("github.event.nothing.here", context).value() is None
        assert _Expression("contains(github.event.items.*.name, 'b')", context).value()
        assert not _Expression("contains(github.event.none.*.name, 'b')", context).value()

    def test_templates_and_format(self):
        context = {"github": {"workflow": "CI", "run_id": "42"}}
        rendered = _render("${{ github.workflow }}-${{ format('x-{0}', github.run_id) }}", context)
        assert rendered == "CI-x-42"

    def test_starts_with_is_a_case_insensitive_prefix_test(self):
        context = {"github": {"ref": "refs/heads/Release/v1"}}
        assert _Expression("startsWith(github.ref, 'refs/heads/release/')", context).value()
        assert not _Expression("startsWith(github.ref, 'refs/heads/main')", context).value()
        assert not _Expression("startsWith(github.nothing, 'refs/')", context).value()

    def test_what_it_does_not_model_fails_instead_of_guessing(self):
        with pytest.raises(AssertionError, match="not modelled"):
            _Expression("toJSON(github)", {}).value()
        with pytest.raises(AssertionError, match="does not know"):
            _Expression("github.run_number >= 2", {}).value()


class TestTriggers:
    def test_pull_requests_run_on_these_five_actions(self):
        pull_request = _triggers()["pull_request"]
        assert pull_request["branches"] == ["main"]
        assert sorted(pull_request.get("types", [])) == sorted(
            ["opened", "synchronize", "reopened", "ready_for_review", "labeled"]
        ), "without `labeled`, adding ci:full at approval starts nothing"

    def test_there_is_no_pull_request_target(self):
        """A labelled run stays an ordinary pull_request run, with the same token and secrets
        a push to the pull request gets -- never the privileged _target variant."""
        assert "pull_request_target" not in _triggers()

    def test_pushes_to_main_and_release_branches_still_trigger(self):
        assert _triggers()["push"]["branches"] == ["main", "release/**"]

    def test_a_push_that_only_touches_docs_starts_no_run(self):
        """2026-10-19: 15 of 131 pushes to main in a week were docs-only credit commits, each
        a quick run of about 20 runner-minutes. The filter is `paths-ignore`, so any push that
        also touches one other path still runs, and it is exactly these four."""
        push = _triggers()["push"]
        assert push["paths-ignore"] == [
            "docs/**",
            "changelog.d/**",
            "CONTRIBUTORS.md",
            "CONTRIBUTING.md",
        ]
        assert "paths" not in push, "an allow-list would skip every path it forgot"

    def test_a_pull_request_is_never_path_filtered(self):
        """Every required context must report on every pull request: a filter on the pull_request
        trigger would leave a docs-only pull request with "Expected" checks and no merge."""
        pull_request = _triggers()["pull_request"]
        for key in ("paths", "paths-ignore", "branches-ignore"):
            assert key not in pull_request, key

    def test_the_nightly_full_run_and_the_manual_dispatch_exist(self):
        """A push to main runs only the quick set, so the full matrix on main has to come
        from somewhere: without these two the seven-cell run would never happen on main."""
        triggers = _triggers()
        schedule = triggers.get("schedule")
        assert isinstance(schedule, list) and len(schedule) == 1, schedule
        assert str(schedule[0].get("cron", "")).count(" ") == 4, schedule
        assert "workflow_dispatch" in triggers


class TestPlanDecision:
    def test_plan_is_short_waits_for_nothing_and_exports_its_decision(self):
        plan = _plan()
        assert plan["runs-on"] == "ubuntu-latest"
        assert plan["timeout-minutes"] == 5
        assert plan.get("if") == DRAFT_GATE, "plan decides for everything but a draft"
        assert "needs" not in plan
        assert plan["outputs"] == {
            "full": "${{ steps.decide.outputs.full }}",
            "matrix": "${{ steps.decide.outputs.matrix }}",
            "constraints": "${{ steps.decide.outputs.constraints }}",
            # 2026-10-20: tests/test_ci_docs_only_fast_path.py pins how it is computed.
            "docs_only": "${{ steps.docs.outputs.docs_only }}",
        }

    @pytest.mark.parametrize(("context", "kind"), EVENTS)
    def test_the_decision_follows_the_event_and_the_approved_head(self, context, kind):
        assert _release_for(context) == ("true" if kind == "RELEASE" else "false")
        assert _full_for(context) == ("true" if kind in ("RELEASE", "FULL") else "false")
        assert _approval_for(context) == ("true" if kind == "APPROVAL" else "false")


class TestTheBadgeStep:
    def test_the_test_count_badge_is_updated_by_the_nightly_run(self):
        """The badge step needs the ubuntu / 3.11 cell, which a push to main no longer runs
        (it runs ubuntu / 3.12 only), so it moved to the nightly full run. A condition still
        gated on a push would never fire again and the badge would silently go stale."""
        steps = _jobs()["test"]["steps"]
        badge = [step for step in steps if step.get("name") == "Update test count badge"]
        assert len(badge) == 1, badge
        condition = str(badge[0].get("if", ""))
        assert "github.event_name == 'schedule'" in condition, condition
        assert "github.event_name == 'push'" not in condition, condition
        assert "github.ref == 'refs/heads/main'" in condition, condition


class TestGatedJobs:
    @pytest.mark.parametrize("name", GATED_JOBS)
    def test_the_smoke_and_contract_jobs_run_only_on_a_full_run(self, name):
        job = _jobs()[name]
        assert "plan" in _needs(job), f"{name} does not need plan"
        expected = f"{GATE} && {PR_SKIP}" if name in PR_SKIPPED_JOBS else GATE
        assert job.get("if") == expected, f"{name} is not gated on plan's decision"

    @pytest.mark.parametrize(("context", "kind"), EVENTS)
    @pytest.mark.parametrize("name", GATED_JOBS)
    def test_which_gated_jobs_start_for_each_kind_of_run(self, name, context, kind):
        """The two jobs that are not required checks run in the nightly, manual and release
        runs only; the other four also run at approval; nothing runs for a quick run."""
        full = kind in ("RELEASE", "FULL", "APPROVAL")
        decided = {"needs": {"plan": {"outputs": {"full": "true" if full else "false"}}}}
        expected = full and not (name in PR_SKIPPED_JOBS and kind == "APPROVAL")
        assert _runs(name, {**context, **decided}) is expected, (name, kind)

    def test_nothing_depends_on_the_two_jobs_a_pull_request_skips(self):
        """A job that needs a skipped one is skipped with it, so nothing may wait on them."""
        for name, job in _jobs().items():
            for skipped in PR_SKIPPED_JOBS:
                assert skipped not in _needs(job), f"{name} needs {skipped}"

    def test_lint_waits_for_nothing_and_skips_only_a_draft(self):
        lint = _jobs()["lint"]
        assert lint.get("if") == DRAFT_GATE
        assert "needs" not in lint

    def test_every_job_is_classified(self):
        """Classify quick, approval and nightly jobs so none lands on every PR push."""
        assert sorted(_jobs()) == sorted(["plan", "lint", "test", *GATED_JOBS, *NIGHTLY_JOBS])

    @pytest.mark.parametrize(("context", "kind"), EVENTS)
    def test_vendored_lane_runs_only_on_nightly_and_manual(self, context, kind):
        job = _jobs()["typer-vendored"]
        assert "plan" in _needs(job)
        context = {
            **context,
            "needs": {"plan": {"outputs": {"full": "false" if kind == "QUICK" else "true"}}},
        }
        # FULL is schedule/dispatch; APPROVAL and RELEASE must not add this job.
        assert _runs("typer-vendored", context) == (kind == "FULL")


class TestMatrix:
    def test_the_test_job_takes_its_matrix_from_plan(self):
        """A static matrix with a per-cell `if:` would SKIP the missing cells, and a skipped
        job passes branch protection; a matrix from plan never creates them."""
        test = _jobs()["test"]
        assert "plan" in _needs(test)
        assert "if" not in test
        assert test["strategy"]["fail-fast"] is False
        assert test["strategy"]["matrix"] == "${{ fromJSON(needs.plan.outputs.matrix) }}"
        assert test["runs-on"] == "${{ matrix.os }}"

    def test_release_is_the_support_matrix_with_nothing_excluded(self):
        release = _matrix("RELEASE_MATRIX")
        assert release == SUPPORT_MATRIX, "RELEASE must be every cell: no exclude, no include"
        assert list(release) == ["os", "python-version"], "the key order names the checks"
        assert all(isinstance(python, str) for python in release["python-version"]), (
            "a JSON number 3.10 is 3.1, which renames the check context"
        )

    def test_full_is_the_support_matrix_minus_exactly_two_cells(self):
        full = _matrix("FULL_MATRIX")
        assert list(full) == ["os", "python-version", "exclude"]
        assert full["os"] == SUPPORT_MATRIX["os"]
        assert full["python-version"] == SUPPORT_MATRIX["python-version"]
        assert _rules(full["exclude"]) == _rules(FULL_EXCLUDE)
        # Nothing else excluded, whatever the entries look like (a partial rule
        # such as {"python-version": "3.11"} would drop the ubuntu cell too).
        assert _cells(_matrix("RELEASE_MATRIX")) - _cells(full) == RELEASE_ONLY_CONTEXTS

    def test_approval_is_the_oldest_and_newest_gated_python_with_the_oldest_on_ubuntu_only(self):
        approval = _matrix("APPROVAL_MATRIX")
        assert list(approval) == ["os", "python-version", "exclude"], (
            "the key order names the checks"
        )
        assert approval["os"] == SUPPORT_MATRIX["os"]
        pythons = SUPPORT_MATRIX["python-version"]
        assert approval["python-version"] == [
            min(pythons, key=_version),
            max(_gated_pythons(), key=_version),
        ]
        assert _rules(approval["exclude"]) == _rules(APPROVAL_EXCLUDE)

    def test_the_nightly_only_python_is_the_newest_and_runs_on_every_os_each_night(self):
        """#1805: 3.13 joined the support matrix without joining the pull-request gate. That
        holds only while every nightly run tests it on every OS, and only for the newest
        Python: an ungated floor would let a pull request break the oldest one unseen."""
        gated = _gated_pythons()
        assert gated, "no Python is left for a pull-request run to test"
        assert set(NIGHTLY_ONLY_PYTHONS) <= set(SUPPORT_MATRIX["python-version"])
        for python in NIGHTLY_ONLY_PYTHONS:
            assert _version(python) > max(_version(each) for each in gated), python
            nightly = {
                cell["os"]
                for cell in _cell_dicts(_matrix("FULL_MATRIX"))
                if cell["python-version"] == python
            }
            assert nightly == set(SUPPORT_MATRIX["os"]), (python, nightly)
            for name in ("APPROVAL_MATRIX", "QUICK_MATRIX"):
                assert python not in _matrix(name)["python-version"], (name, python)

    def test_approval_names_exactly_the_required_test_contexts(self):
        assert _cells(_matrix("APPROVAL_MATRIX")) == REQUIRED_TEST_CONTEXTS

    def test_full_runs_every_required_cell_and_the_three_nightly_ones(self):
        assert _cells(_matrix("FULL_MATRIX")) == REQUIRED_TEST_CONTEXTS | NIGHTLY_ONLY_CONTEXTS

    def test_release_runs_every_cell_a_smaller_matrix_leaves_out(self):
        assert _cells(_matrix("RELEASE_MATRIX")) == (
            REQUIRED_TEST_CONTEXTS | NIGHTLY_ONLY_CONTEXTS | RELEASE_ONLY_CONTEXTS
        )

    def test_the_quick_matrix_is_the_newest_gated_python_on_ubuntu(self):
        quick = _matrix("QUICK_MATRIX")
        assert quick == QUICK_MATRIX
        assert list(quick) == ["os", "python-version"]
        names = _cells(quick)
        assert len(names) == 1 and names <= REQUIRED_TEST_CONTEXTS
        assert quick["python-version"] == [max(_gated_pythons(), key=_version)]

    @pytest.mark.parametrize("name", MATRIX_NAMES)
    def test_the_matrix_literals_are_single_lines(self, name):
        """$GITHUB_OUTPUT takes one `name=value` per line; a newline would end the value."""
        assert "\n" not in _literal(name)


class TestConcurrency:
    def test_a_label_other_than_ci_full_cannot_share_the_pull_request_group(self):
        pull_request = _group(_pull_request("synchronize", labels=(LABEL,)))
        for labels in ((), (LABEL,)):
            labelled = _group(_pull_request("labeled", label="bug", labels=labels))
            assert labelled != pull_request, (
                "a run started by an unrelated label shares the pull request's group, "
                "so it cancels a full matrix already running there"
            )

    def test_each_such_run_is_alone_in_its_group(self):
        first = _group(_pull_request("labeled", label="bug", run_id="1"))
        second = _group(_pull_request("labeled", label="bug", run_id="2"))
        assert first != second

    def test_adding_ci_full_has_its_own_group(self):
        quick = _group(_pull_request("synchronize"))
        first = _group(_pull_request("labeled", label=LABEL, run_id="1"))
        second = _group(_pull_request("labeled", label=LABEL, run_id="2"))
        assert first == second != quick

    @pytest.mark.parametrize("action", ["opened", "synchronize", "reopened", "ready_for_review"])
    def test_every_other_pull_request_event_still_supersedes(self, action):
        earlier = _group(_pull_request("synchronize", run_id="1"))
        assert _group(_pull_request(action, run_id="2")) == earlier

    def test_a_push_is_never_in_a_pull_request_or_label_group(self):
        for ref in ("refs/heads/main", "refs/heads/release/v0.76.0"):
            push = _group(_push(ref, run_id="1"))
            assert push != _group(_pull_request("synchronize", run_id="1"))
            assert push != _group(_pull_request("labeled", label="bug", run_id="1"))

    def test_two_pushes_to_main_never_share_a_group(self):
        """Every main commit gets its own run. A shared group keeps one pending run and cancels
        the rest, which is how 22 merges in two hours left 'cancelled' on all but two."""
        first = _group(_push("refs/heads/main", run_id="1", sha="1" * 40))
        second = _group(_push("refs/heads/main", run_id="2", sha="2" * 40))
        assert first != second

    def test_the_nightly_and_manual_runs_are_not_in_the_group_of_a_push_to_the_same_commit(self):
        push = _group(_push("refs/heads/main", run_id="1", sha="c" * 40))
        assert _group(_on_event("schedule")) != push
        assert _group(_on_event("workflow_dispatch")) != push
        assert _group(_on_event("schedule")) != _group(_on_event("workflow_dispatch"))

    def test_cancellation_stays_pull_request_only(self):
        concurrency = _workflow()["concurrency"]
        assert concurrency["cancel-in-progress"] == "${{ github.event_name == 'pull_request' }}"

    @pytest.mark.parametrize("label", [LABEL, LABEL.upper(), "bug"])
    def test_the_group_and_the_plan_agree_on_what_ci_full_is(self, label):
        """Renaming the label in one expression only would make the approval label either
        start a quick run or cancel nothing -- both silently."""
        event = _pull_request("labeled", label=label)
        joins = _group(event) == _group(_pull_request("labeled", label=LABEL))
        assert joins == (_approval_for(event) == "true")


class TestAdapterWorkflow:
    @pytest.fixture
    def workflow(self):
        return yaml.safe_load((ROOT / ".github/workflows/mlx-adapters.yml").read_text())

    def test_dependency_changes_trigger_native_validation(self, workflow):
        triggers = workflow.get("on", workflow.get(True))
        assert "pyproject.toml" in triggers["pull_request"]["paths"]

    def test_unrelated_labels_do_not_cancel_running_or_pending_validation(self, workflow):
        key = workflow["concurrency"]["group"]
        active = _render(key, _pull_request("synchronize", labels=(LABEL,)))
        first = _render(key, _pull_request("labeled", label="bug", labels=(LABEL,), run_id="1"))
        second = _render(key, _pull_request("labeled", label="bug", labels=(LABEL,), run_id="2"))
        assert len({active, first, second}) == 3
        assert _render(key, _pull_request("labeled", label=LABEL)) == active

    def test_manual_runs_are_independent_of_pr_and_each_other(self, workflow):
        key = workflow["concurrency"]["group"]
        pr = _render(key, _pull_request("synchronize", labels=(LABEL,)))
        first = _render(key, _on_event("workflow_dispatch", run_id="1"))
        second = _render(key, _on_event("workflow_dispatch", run_id="2"))
        assert len({pr, first, second}) == 3

    @pytest.mark.parametrize(
        ("context", "runs"),
        [
            (_pull_request("synchronize", labels=(LABEL,)), True),
            (_pull_request("labeled", label=LABEL), True),
            (_pull_request("ready_for_review", labels=(LABEL,)), True),
            (_pull_request("synchronize"), False),
            (_pull_request("labeled", label="bug", labels=(LABEL,)), False),
            (_pull_request("synchronize", labels=(LABEL,), draft=True), False),
            (_on_event("workflow_dispatch"), True),
        ],
    )
    def test_the_job_starts_only_for_a_labelled_ready_run_or_a_manual_one(
        self, workflow, context, runs
    ):
        condition = str(workflow["jobs"]["native-adapters"]["if"])
        assert _truthy(_Expression(condition, context).value()) == runs

    def test_the_token_reads_code_and_nothing_else(self, workflow):
        assert workflow["permissions"] == {"contents": "read"}
        assert "permissions" not in workflow["jobs"]["native-adapters"]
        triggers = workflow.get("on", workflow.get(True))
        assert "pull_request_target" not in triggers

    def test_checkout_does_not_persist_the_token(self, workflow):
        steps = workflow["jobs"]["native-adapters"]["steps"]
        checkout = next(
            step for step in steps if step.get("uses", "").startswith("actions/checkout@")
        )
        assert checkout["with"]["persist-credentials"] is False


def _posix_bash() -> str | None:
    """A bash that runs a POSIX script; on Windows, Git for Windows' copy.

    On Windows ``shutil.which("bash")`` can answer ``System32\\bash.exe``, the WSL
    launcher, which does not run the script at all. Git for Windows ships a real
    bash beside git, and the Windows runners and dev boxes here all have git.
    """
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")
    if git is None:
        return None
    for parent in Path(git).resolve().parents:
        candidate = parent / "bin" / "bash.exe"
        if candidate.is_file():
            return str(candidate)
    return None


BASH = _posix_bash()
NEEDS_BASH = pytest.mark.skipif(
    BASH is None, reason="no POSIX bash found (on Windows: Git for Windows)"
)


def _decide(tmp_path: Path, *, release: str, full: str, approval: str) -> dict[str, str]:
    """Run the plan step's shell with the given decision values; return its outputs.

    The step sees the ``plan`` job's own ``env:`` -- the four matrices and the path of
    the pinned constraints -- as it does on the runner, and what it appends to
    ``$GITHUB_OUTPUT`` comes back as ``{name: value}``: exactly ``full``, ``matrix`` and
    ``constraints``, one line each.
    """
    assert BASH is not None
    output = tmp_path / "github_output"
    output.write_text("", encoding="utf-8")
    script = tmp_path / "decide.sh"
    script.write_bytes(_decide_step()["run"].encode("utf-8"))
    env = {
        **os.environ,
        **{name: str(value) for name, value in (_plan().get("env") or {}).items()},
        **{name: _literal(name) for name in MATRIX_NAMES},
        "RELEASE": release,
        "FULL": full,
        "APPROVAL": approval,
        "EVENT_NAME": "pull_request",
        "GITHUB_OUTPUT": output.as_posix(),
    }
    result = subprocess.run(
        [BASH, "--noprofile", "--norc", "-eo", "pipefail", script.as_posix()],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    lines = output.read_text(encoding="utf-8").splitlines()
    pairs = [line.partition("=") for line in lines]
    assert [key for key, _, _ in pairs] == ["full", "matrix", "constraints"], lines
    return {key: value for key, _, value in pairs}


@NEEDS_BASH
class TestTheDecideStepScript:
    """Run the plan step's own shell, as the runner would, against a fake $GITHUB_OUTPUT."""

    def _outputs(
        self, tmp_path: Path, *, release: str, full: str, approval: str
    ) -> tuple[str, Any]:
        """Run the step with the given decision values; return (full, parsed matrix)."""
        outputs = _decide(tmp_path, release=release, full=full, approval=approval)
        return outputs["full"], json.loads(outputs["matrix"])

    @pytest.mark.parametrize(("context", "kind"), EVENTS)
    def test_each_event_gets_its_matrix(self, tmp_path, context, kind):
        """End to end: the event, through GitHub's expressions, through the shell."""
        full, matrix = self._outputs(
            tmp_path,
            release=_release_for(context),
            full=_full_for(context),
            approval=_approval_for(context),
        )
        assert matrix == _matrix(f"{kind}_MATRIX")
        assert full == ("false" if kind == "QUICK" else "true")

    @pytest.mark.parametrize(
        ("release", "full", "approval", "kind"),
        [
            ("false", "false", "false", "QUICK"),
            ("false", "", "", "QUICK"),
            ("false", "yes", "yes", "QUICK"),
            ("", "true", "false", "FULL"),
            ("yes", "true", "false", "FULL"),
            ("false", "false", "true", "APPROVAL"),
            ("yes", "", "true", "APPROVAL"),
            ("false", "true", "true", "FULL"),
        ],
    )
    def test_only_the_exact_string_true_selects(self, tmp_path, release, full, approval, kind):
        """Quick is the fail-closed answer on a pull request: fewer cells, more missing
        required contexts, a locked merge button. Of two that are set, the larger wins."""
        flag, matrix = self._outputs(tmp_path, release=release, full=full, approval=approval)
        assert matrix == _matrix(f"{kind}_MATRIX")
        assert flag == ("false" if kind == "QUICK" else "true")

    @pytest.mark.parametrize(
        ("release", "full", "approval", "kind"),
        [
            ("true", "true", "false", "RELEASE"),
            ("false", "true", "false", "FULL"),
            ("false", "true", "true", "FULL"),
            ("false", "false", "true", "APPROVAL"),
            ("false", "false", "false", "QUICK"),
            ("yes", "yes", "yes", "QUICK"),
            ("", "", "", "QUICK"),
        ],
    )
    def test_the_stack_travels_with_the_matrix(self, tmp_path, release, full, approval, kind):
        """One chain picks both, so the two cannot disagree: no seven-cell run on the
        pinned stack, and no pull-request cell that resolves the newest release."""
        outputs = _decide(tmp_path, release=release, full=full, approval=approval)
        assert json.loads(outputs["matrix"]) == _matrix(f"{kind}_MATRIX")
        assert outputs["constraints"] == (
            f"-c {PINNED_CONSTRAINTS}" if kind in PINNED_KINDS else ""
        )


def _constraint_files(command: str) -> list[str]:
    """The files a ``pip`` command line constrains itself with, in order.

    Read as the shell reads it: a ``-c`` behind a ``#`` is a comment, not a constraint.
    """
    args = shlex.split(command, comments=True)
    files = []
    for index, arg in enumerate(args):
        if arg in ("-c", "--constraint"):
            assert index + 1 < len(args), f"`{arg}` with no file: {command!r}"
            files.append(args[index + 1])
        elif arg.startswith("--constraint="):
            files.append(arg.split("=", 1)[1])
        elif re.fullmatch(r"-c[^-\s]\S*", arg):
            files.append(arg[2:])
    return files


#: ``pip install`` of the project itself: ``-e .`` or ``-e ".[extra, ...]"``.
_PROJECT_INSTALL = re.compile(r"""\bpip install\b[^\n]*?-e\s+["']?\.(?=[\["'\s]|$)""")


def _project_installs(job: dict[str, Any]) -> list[str]:
    """The ``run`` of every step of *job* that installs the project."""
    runs = [str(step.get("run", "")) for step in job.get("steps", [])]
    return [run for run in runs if _PROJECT_INSTALL.search(run)]


def _install_command(job: str, constraints: str) -> str:
    """The one command of *job* that installs the project, as the runner executes it
    when ``plan`` has output *constraints*."""
    runs = _project_installs(_jobs()[job])
    assert len(runs) == 1, (job, runs)
    return _render(runs[0], {"needs": {"plan": {"outputs": {"constraints": constraints}}}})


def _environments(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    """Every ``env:`` mapping of a workflow: its own, each job's and each step's."""
    found = [workflow.get("env") or {}]
    for job in workflow["jobs"].values():
        found.append(job.get("env") or {})
        found.extend(step.get("env") or {} for step in job.get("steps", []))
    return found


class TestPinnedUpstream:
    """Pull-request runs and pushes to ``main`` install the pinned upstream stack; the
    nightly run, a manual dispatch, ``release/**`` and the weekly drift job resolve the
    newest. Read off the parsed workflow and the rendered commands, never off the text:
    a comment that names the constraints file satisfies nothing here."""

    def test_the_readers_have_teeth(self):
        """CONTROL for every test of this class."""
        assert _constraint_files('pip install -e ".[dev]" "pytest-xdist[psutil]"') == []
        assert _constraint_files('pip install -e ".[dev]" "torch>=2.6.0" ') == []
        assert _constraint_files("pip install -e . -c a.txt --constraint b.txt") == [
            "a.txt",
            "b.txt",
        ]
        assert _constraint_files("pip install --constraint=a.txt -cb.txt -e .") == [
            "a.txt",
            "b.txt",
        ]
        assert _constraint_files("pip install -e .  # -c a.txt") == []
        with pytest.raises(AssertionError, match="with no file"):
            _constraint_files("pip install -e . -c")
        for run in (
            'pip install -e ".[dev]" "pytest-xdist[psutil]"',
            "pip install -e '.[mlx]' pytest",
            "python -m pip install --upgrade pip\npip install -e .\n",
            "pip install -e . --no-deps",
        ):
            assert _project_installs({"steps": [{"run": run}]}) == [run], run
        others = ["pip install ruff", "pip install mypy", "pip install -e ./vendor/x", "pytest"]
        steps = [{"uses": "actions/checkout@v4"}, *({"run": run} for run in others)]
        assert _project_installs({"steps": steps}) == []

    def test_plan_declares_the_constraints_file_and_no_step_names_it(self):
        """The path is written once, in `plan`. A step that names the file itself installs
        under it on every run, the nightly one included."""
        assert (_plan().get("env") or {}).get("PINNED_CONSTRAINTS") == PINNED_CONSTRAINTS
        assert (ROOT / PINNED_CONSTRAINTS).is_file()
        for name, job in _jobs().items():
            for step in job.get("steps", []):
                assert PINNED_CONSTRAINTS not in str(step.get("run", "")), (name, step)

    @NEEDS_BASH
    @pytest.mark.parametrize(("context", "kind"), EVENTS)
    def test_each_event_installs_the_pinned_stack_or_the_newest(self, tmp_path, context, kind):
        """End to end: the event, through GitHub's expressions and the step's shell, into
        the pip command of every job that installs the project."""
        outputs = _decide(
            tmp_path,
            release=_release_for(context),
            full=_full_for(context),
            approval=_approval_for(context),
        )
        pinned = kind in PINNED_KINDS
        assert outputs["constraints"] == (f"-c {PINNED_CONSTRAINTS}" if pinned else "")
        expected = [PINNED_CONSTRAINTS] if pinned else []
        for job in SWITCHED_JOBS:
            command = _install_command(job, outputs["constraints"])
            assert _constraint_files(command) == expected, (job, command)

    @pytest.mark.parametrize("job", SWITCHED_JOBS)
    def test_a_job_installs_under_what_plan_chose_and_nothing_else(self, job):
        """The same, without the shell. With nothing chosen the command has no
        constraints at all: a `-c` of the step's own would pin the nightly run too."""
        assert "plan" in _needs(_jobs()[job])
        pinned = _install_command(job, f"-c {PINNED_CONSTRAINTS}")
        assert _constraint_files(pinned) == [PINNED_CONSTRAINTS], pinned
        newest = _install_command(job, "")
        assert _constraint_files(newest) == [], newest
        assert shlex.split(newest)[:2] == ["pip", "install"], newest

    def test_the_floor_job_installs_under_its_own_floor_on_every_run(self):
        """Its purpose is the lower bound. The pinned stack is near the upper one."""
        (run,) = _project_installs(_jobs()[FLOOR_JOB])
        assert CONSTRAINTS_OUTPUT not in run
        for chosen in (f"-c {PINNED_CONSTRAINTS}", ""):
            assert _constraint_files(_install_command(FLOOR_JOB, chosen)) == [FLOOR_CONSTRAINTS]

    def test_every_job_that_installs_the_project_is_switched_or_is_the_floor(self):
        """A new job that installs `.[dev]` on its own resolves the newest release on
        every pull request, which is the failure this switch removed."""
        installing = {name for name, job in _jobs().items() if _project_installs(job)}
        assert installing == {
            *SWITCHED_JOBS,
            FLOOR_JOB,
            "core-floor",
            "typer-vendored",
            MCP_FLOOR_JOB,
        }

    def test_mcp_floor_pins_exact_versions_and_mcp_extra(self):
        """Issue #3300: mcp-1-10-floor installs [mcp] and pins the MCP 1.10 SDK floor stack."""
        job = _jobs()[MCP_FLOOR_JOB]
        commands = _pip_commands(job)
        assert len(commands) == 1, commands
        command = commands[0]
        names, extras = _requested(command)
        assert extras == {"mcp"}
        args = set(shlex.split(command, comments=True))
        for pin in ("mcp==1.10.0", "pydantic==2.11.10", "pydantic-settings==2.10.1"):
            assert pin in args, f"{pin} missing from {MCP_FLOOR_JOB} install command: {command}"

    def test_no_environment_variable_constrains_a_job_behind_its_command_line(self):
        """`PIP_CONSTRAINT` in an `env:` applies to every pip of that job on every run,
        and shows on no command line."""
        for environment in _environments(_workflow()):
            assert "PIP_CONSTRAINT" not in {str(key).upper() for key in environment}

    def test_the_weekly_drift_job_installs_with_no_constraints(self):
        """It exists to meet the newest release. Pinned, it would report the pins."""
        workflow = yaml.safe_load(DRIFT.read_text(encoding="utf-8"))
        installs = [
            run for job in workflow["jobs"].values() for run in _project_installs(job)
        ]
        assert len(installs) == 1, installs
        assert _constraint_files(installs[0]) == [], installs[0]
        assert CONSTRAINTS_OUTPUT not in installs[0]
        for environment in _environments(workflow):
            assert "PIP_CONSTRAINT" not in {str(key).upper() for key in environment}


# --- Every workflow, not only ci.yml ------------------------------------------
#
# ci.yml is not the only workflow that installs the project. The two recipe
# workflows install `.[dev]` and `.[train]` on a pull request, behind a path filter,
# and they went on resolving the newest release there after ci.yml had stopped. So
# every job of every workflow that runs `pip install` is in exactly one of three
# places: a switched job of ci.yml, PINNED_ON_PR_AND_PUSH, or UNPINNED_ON_PURPOSE
# with the reason that makes it safe -- and the reason is checked, not trusted.

WORKFLOWS = ROOT / ".github" / "workflows"
PR_AND_PUSH = frozenset({"pull_request", "push"})

#: Jobs outside ci.yml that install torch or transformers on a pull request or a push.
#: They have no ``plan``: on those two events their ``pip install`` names the pinned file
#: itself, and on any other event the workflow has (a manual run) it resolves the newest.
PINNED_ON_PR_AND_PUSH = frozenset(
    {
        ("recipe-validation.yml", "validate-recipes"),
        ("recipe-attach.yml", "verify"),
        ("mlx-adapters.yml", "native-adapters"),
    }
)

FLOOR, TOOL, CORE, NEWEST, MCP = "floor", "tool", "core", "newest", "mcp"
#: Every other job that runs ``pip install``, and why it may do so without the pinned
#: file. ``_why_not`` holds each entry to its reason.
UNPINNED_ON_PURPOSE = {
    # FLOOR: its purpose is the lower bound, so it installs under its own exact file.
    (CI.name, FLOOR_JOB): FLOOR,
    # TOOL: one tool and nothing of the stack (ruff, mypy, an exact ruff, build). The
    # project is not installed and no pinned package is asked for by name.
    (CI.name, "lint"): TOOL,
    (CI.name, "type-check"): TOOL,
    ("merge-freshness.yml", "gate"): TOOL,
    ("merge-freshness.yml", "reeval-open-prs"): TOOL,
    ("publish.yml", "publish"): TOOL,
    # CORE: the project with no extra, so no torch and no transformers to pin.
    # Its separate core-floor constraints are checked by test_core_dependency_floors.py.
    (CI.name, "core-floor"): CORE,
    # Dedicated core-only lane with exact Typer/Click pins, asserted at runtime.
    (CI.name, "typer-vendored"): CORE,
    # Dedicated MCP 1.10 SDK floor lane with exact pins, asserted at runtime.
    (CI.name, MCP_FLOOR_JOB): MCP,
    ("codspeed.yml", "benchmark"): CORE,
    # NEWEST: started by a schedule or by hand, never by a pull request or a push, and
    # there to meet the newest release.
    ("dependency-drift.yml", "latest-stack"): NEWEST,
    ("recipe-repo-ids.yml", "resolve"): NEWEST,
}


def _workflows() -> dict[str, dict[str, Any]]:
    """Every workflow file, parsed, by file name."""
    found = {}
    for path in sorted(WORKFLOWS.iterdir()):
        if path.suffix in (".yml", ".yaml"):
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert isinstance(data, dict) and isinstance(data.get("jobs"), dict), path.name
            found[path.name] = data
    return found


def _events(workflow: dict[str, Any]) -> set[str]:
    """The events a workflow starts on. PyYAML reads the bare key ``on`` as ``True``."""
    triggers = workflow.get("on", workflow.get(True))
    return {triggers} if isinstance(triggers, str) else set(triggers or ())


_EXPRESSION = re.compile(r"(\$\{\{.*?\}\})", re.DOTALL)
_PIP_INSTALL = re.compile(r"\bpip3?\s+install\b")
_PROJECT_SPEC = re.compile(r"\.(?:\[([^\]]*)\])?")
#: pip options whose value is the next argument, and is not something to install.
_PIP_VALUE_OPTIONS = frozenset(
    {
        "-c",
        "--constraint",
        "-r",
        "--requirement",
        "-i",
        "--index-url",
        "--extra-index-url",
        "-f",
        "--find-links",
        "-t",
        "--target",
    }
)


def _shell_commands(run: str) -> list[str]:
    """*run* split into its commands: on newlines, ``&&``, ``||`` and ``;``, but never
    inside a ``${{ }}`` expression, which spells its own operators the same way."""
    commands = [""]
    for index, part in enumerate(_EXPRESSION.split(run)):
        if index % 2:  # an expression: it belongs to the command it sits in
            commands[-1] += part
            continue
        first, *rest = re.split(r"\n|&&|\|\||;", part)
        commands[-1] += first
        commands.extend(rest)
    return [command.strip() for command in commands if command.strip()]


def _pip_commands(job: dict[str, Any]) -> list[str]:
    """Every command of *job* that runs ``pip install``, its expressions not yet rendered."""
    commands = []
    for step in job.get("steps", []):
        if "python" in str(step.get("shell", "")):
            continue  # a script for another interpreter, not a command line
        for command in _shell_commands(str(step.get("run", ""))):
            if _PIP_INSTALL.search(command):
                commands.append(command)
    return commands


def _requested(command: str) -> tuple[set[str], set[str] | None]:
    """What a rendered ``pip install`` asks for: the canonical names it spells out, and the
    extras of the project it installs -- an empty set for a bare ``.``, ``None`` when the
    project is not installed at all."""
    args = shlex.split(command, comments=True)
    assert "install" in args, command
    names: set[str] = set()
    extras: set[str] | None = None
    skip = False
    for arg in args[args.index("install") + 1 :]:
        if skip:
            skip = False
        elif arg in _PIP_VALUE_OPTIONS:
            skip = True
        elif arg.startswith("-"):
            continue  # `-e` too: its value is read like any other argument
        elif (project := _PROJECT_SPEC.fullmatch(arg)) is not None:
            listed = {extra.strip() for extra in (project.group(1) or "").split(",")}
            extras = (extras or set()) | (listed - {""})
        else:
            try:
                names.add(canonicalize_name(Requirement(arg).name))
            except InvalidRequirement:
                continue  # a path that is not the project
    return names, extras


def _pinned_names() -> set[str]:
    """The packages the constraints file pins; its format is checked in
    ``tests/test_ci_pinned_upstream.py``."""
    lines = (ROOT / PINNED_CONSTRAINTS).read_text(encoding="utf-8").splitlines()
    names = {
        canonicalize_name(line.split("==")[0].strip())
        for line in lines
        if "==" in line and not line.startswith("#")
    }
    assert names, f"{PINNED_CONSTRAINTS} pins nothing"
    return names


def _contexts(workflow: dict[str, Any]) -> list[dict[str, Any]]:
    """One context per event the workflow starts on and per choice ``plan`` can make."""
    return [
        {
            "github": {"event_name": event},
            "needs": {"plan": {"outputs": {"constraints": chosen}}},
        }
        for event in sorted(_events(workflow))
        for chosen in (f"-c {PINNED_CONSTRAINTS}", "")
    ]


def _why_not(kind: str, workflow: dict[str, Any], job: dict[str, Any]) -> list[str]:
    """What is wrong with *job* installing unpinned for the reason *kind*; empty if it holds."""
    assert kind in (FLOOR, TOOL, CORE, NEWEST, MCP), kind
    problems = set()
    started_by = _events(workflow) & {*PR_AND_PUSH, "pull_request_target"}
    if kind == NEWEST and started_by:
        problems.add(f"starts on {sorted(started_by)}, where the newest release must not decide")
    pinned = _pinned_names()
    for context in _contexts(workflow):
        for command in _pip_commands(job):
            rendered = _render(command, context)
            names, extras = _requested(rendered)
            files = _constraint_files(rendered)
            if kind == FLOOR and files != [FLOOR_CONSTRAINTS]:
                problems.add(f"is not under its floor file alone: {rendered}")
            if kind == NEWEST and files:
                problems.add(f"is constrained, and so does not meet the newest: {rendered}")
            if kind == TOOL and extras is not None:
                problems.add(f"installs the project: {rendered}")
            if kind == CORE and extras:
                problems.add(f"installs the extra {sorted(extras)}: {rendered}")
            if kind in (TOOL, CORE) and names & pinned:
                problems.add(f"asks for {sorted(names & pinned)} by name, unpinned: {rendered}")
            if kind == MCP:
                if extras != {"mcp"}:
                    problems.add(
                        f"installs extras other than [mcp] ({sorted(extras or ())}): {rendered}"
                    )
                if names & pinned:
                    problems.add(f"asks for {sorted(names & pinned)} by name, unpinned: {rendered}")
                expected_pins = {"mcp==1.10.0", "pydantic==2.11.10", "pydantic-settings==2.10.1"}
                args = set(shlex.split(rendered, comments=True))
                missing = expected_pins - args
                if missing:
                    problems.add(
                        f"missing expected pinned dependencies {sorted(missing)}: {rendered}"
                    )
    return sorted(problems)


def pinned_job_extras() -> set[str]:
    """The extras of the project that a pinned job installs, read off the workflows.

    ``tests/test_ci_pinned_upstream.py`` holds every pin to the bounds these extras
    declare and to no others: an extra that no pinned job installs cannot make a
    pull-request cell unresolvable.
    """
    workflows = _workflows()
    context = {
        "github": {"event_name": "pull_request"},
        "needs": {"plan": {"outputs": {"constraints": f"-c {PINNED_CONSTRAINTS}"}}},
    }
    extras: set[str] = set()
    for file, name in {*((CI.name, job) for job in SWITCHED_JOBS), *PINNED_ON_PR_AND_PUSH}:
        for command in _pip_commands(workflows[file]["jobs"][name]):
            extras |= _requested(_render(command, context))[1] or set()
    return extras


def _synthetic(run: str, *events: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """A one-job workflow that starts on *events* and runs *run*."""
    job = {"steps": [{"uses": "actions/checkout@v4"}, {"run": run}]}
    return {"on": {event: None for event in events}, "jobs": {"job": job}}, job


class TestEveryWorkflow:
    """Every job of every workflow that runs ``pip install`` is pinned on a pull request
    and a push, or is on the commented list of those that are not, for a checked reason."""

    def test_the_readers_have_teeth(self):
        """CONTROL for every test of this class."""
        expression = "${{ (a == 'x' || a == 'y') && '-c f.txt' || '' }}"
        assert _shell_commands(f"pip install -e . {expression}\npytest -q && echo ok; ls") == [
            f"pip install -e . {expression}",
            "pytest -q",
            "echo ok",
            "ls",
        ]
        job = {
            "steps": [
                {"run": "python -m pip install --upgrade pip && pip install -e '.[dev]'"},
                {"shell": "python", "run": "print('pip install nothing')"},
                {"run": "pytest tests/"},
                {"uses": "actions/checkout@v4"},
            ]
        }
        assert _pip_commands(job) == [
            "python -m pip install --upgrade pip",
            "pip install -e '.[dev]'",
        ]
        assert _requested('pip install -e ".[dev, qat]" "torch>=2.6.0" -c pins.txt') == (
            {"torch"},
            {"dev", "qat"},
        )
        assert _requested("pip install -e . pytest Pytest_Codspeed") == (
            {"pytest", "pytest-codspeed"},
            set(),
        )
        assert _requested("pip install '.[train]' -r reqs.txt") == (set(), {"train"})
        assert _requested("pip install ruff==0.16.0 -e ./vendor/x") == ({"ruff"}, None)
        assert _events({True: {"push": None, "schedule": []}}) == {"push", "schedule"}
        assert _events({"on": ["push", "pull_request"]}) == {"push", "pull_request"}
        assert _events({"on": "workflow_dispatch"}) == {"workflow_dispatch"}
        assert {"torch", "transformers", "huggingface-hub"} <= _pinned_names()

    @pytest.mark.parametrize(
        ("kind", "run", "events", "problem"),
        [
            (TOOL, "pip install ruff", ("pull_request",), None),
            (TOOL, 'pip install -e ".[dev]"', ("pull_request",), "installs the project"),
            (TOOL, "pip install -e . ruff", ("push",), "installs the project"),
            (TOOL, "pip install ruff && pip install -U torch", ("push",), "by name, unpinned"),
            (TOOL, "pip install huggingface_hub", ("schedule",), "by name, unpinned"),
            (CORE, "pip install -e . pytest", ("pull_request",), None),
            (CORE, 'pip install -e ".[train]" pytest', ("pull_request",), "installs the extra"),
            (CORE, "pip install -e . transformers", ("pull_request",), "by name, unpinned"),
            (NEWEST, 'pip install -e ".[dev,audio]"', ("schedule", "workflow_dispatch"), None),
            (NEWEST, 'pip install -e ".[dev]"', ("schedule", "pull_request"), "starts on"),
            (NEWEST, 'pip install -e ".[dev]"', ("push",), "starts on"),
            (NEWEST, 'pip install -e ".[dev]"', ("pull_request_target",), "starts on"),
            (NEWEST, 'pip install -e ".[dev]" -c x.txt', ("schedule",), "is constrained"),
            (FLOOR, f'pip install -e ".[dev]" -c {FLOOR_CONSTRAINTS}', ("push",), None),
            (FLOOR, 'pip install -e ".[dev]"', ("push",), "not under its floor file"),
            (FLOOR, f'pip install -e ".[dev]" -c {PINNED_CONSTRAINTS}', ("push",), "not under"),
            (
                MCP,
                (
                    'pip install -e ".[mcp]" "pytest>=7,<9" "mcp==1.10.0" '
                    '"pydantic==2.11.10" "pydantic-settings==2.10.1"'
                ),
                ("pull_request",),
                None,
            ),
            (
                MCP,
                (
                    'pip install -e ".[dev]" "mcp==1.10.0" "pydantic==2.11.10" '
                    '"pydantic-settings==2.10.1"'
                ),
                ("pull_request",),
                "other than [mcp]",
            ),
            (
                MCP,
                'pip install -e ".[mcp]" "mcp==1.10.0"',
                ("pull_request",),
                "missing expected pinned dependencies",
            ),
        ],
    )
    def test_a_reason_is_checked_and_not_trusted(self, kind, run, events, problem):
        """CONTROL: listing a job as unpinned on purpose does not make it so."""
        workflow, job = _synthetic(run, *events)
        problems = _why_not(kind, workflow, job)
        if problem is None:
            assert problems == []
        else:
            assert any(problem in found for found in problems), problems

    def test_every_job_that_runs_pip_install_is_on_exactly_one_list(self):
        """A new workflow that installs `.[dev]` or `.[train]` on a pull request lands here:
        it is on no list until someone pins it, or writes down why it need not be."""
        found = {
            (file, name)
            for file, workflow in _workflows().items()
            for name, job in workflow["jobs"].items()
            if _pip_commands(job)
        }
        switched = {(CI.name, job) for job in SWITCHED_JOBS}
        unpinned = set(UNPINNED_ON_PURPOSE)
        assert not switched & PINNED_ON_PR_AND_PUSH
        assert not (switched | PINNED_ON_PR_AND_PUSH) & unpinned
        classified = switched | PINNED_ON_PR_AND_PUSH | unpinned
        assert sorted(found - classified) == [], (
            "these jobs run `pip install` and are on no list: give them the pinned stack "
            "(PINNED_ON_PR_AND_PUSH) or say why not (UNPINNED_ON_PURPOSE)"
        )
        assert sorted(classified - found) == [], "listed, but no such job runs `pip install`"

    @pytest.mark.parametrize(("file", "name"), sorted(PINNED_ON_PR_AND_PUSH))
    def test_a_job_outside_ci_installs_the_pinned_stack_on_a_pull_request_and_a_push(
        self, file, name
    ):
        """Every `pip install` of the job, on every event the workflow starts on: the pinned
        file on a pull request and a push, no constraint on a manual run."""
        workflow = _workflows()[file]
        events = _events(workflow)
        assert events & PR_AND_PUSH, f"{file} starts on neither: it belongs on the NEWEST list"
        commands = _pip_commands(workflow["jobs"][name])
        assert commands, (file, name)
        for event in sorted(events):
            expected = [PINNED_CONSTRAINTS] if event in PR_AND_PUSH else []
            for command in commands:
                rendered = _render(command, {"github": {"event_name": event}})
                assert _constraint_files(rendered) == expected, (event, rendered)

    @pytest.mark.parametrize(("file", "name"), sorted(PINNED_ON_PR_AND_PUSH))
    def test_a_pin_bump_starts_the_path_filtered_job(self, file, name):
        """A pull request that only moves a pin has to run every job that installs under
        it. Filtered out, a bad pin fails the next unrelated pull request to touch a recipe."""
        workflow = _workflows()[file]
        triggers = workflow.get("on", workflow.get(True))
        filtered = 0
        for event in sorted(PR_AND_PUSH & set(triggers)):
            trigger = triggers[event] or {}
            assert "paths-ignore" not in trigger, (file, event)
            if "paths" in trigger:
                filtered += 1
                assert PINNED_CONSTRAINTS in trigger["paths"], (file, event)
        assert filtered, f"{file} has no path filter left: drop it from this test's reach"

    @pytest.mark.parametrize("job", SWITCHED_JOBS)
    def test_every_pip_install_of_a_switched_job_ends_with_what_plan_chose(self, job):
        """Not only the one that installs the project: a later `pip install --upgrade torch`
        in the same job would undo the pin on a pull request without touching that line."""
        commands = _pip_commands(_jobs()[job])
        assert commands, job
        for chosen, expected in ((f"-c {PINNED_CONSTRAINTS}", [PINNED_CONSTRAINTS]), ("", [])):
            context = {"needs": {"plan": {"outputs": {"constraints": chosen}}}}
            for command in commands:
                rendered = _render(command, context)
                assert _constraint_files(rendered) == expected, rendered

    @pytest.mark.parametrize(("file", "name"), sorted(UNPINNED_ON_PURPOSE))
    def test_an_unpinned_install_is_what_its_reason_says(self, file, name):
        workflow = _workflows()[file]
        kind = UNPINNED_ON_PURPOSE[(file, name)]
        assert _why_not(kind, workflow, workflow["jobs"][name]) == [], (file, name, kind)

    def test_the_extras_the_pinned_jobs_install(self):
        """What `tests/test_ci_pinned_upstream.py` checks the pins against. A job that starts
        installing another extra adds its bounds to that check; update this with it."""
        assert pinned_job_extras() == {"dev", "qat", "mlx", "train", "serve"}


class TestADraftRunsNothing:
    """A draft costs no runner: the two jobs that wait for nothing are skipped by their
    own condition, and every other job needs ``plan``."""

    @pytest.mark.parametrize("job", UNGATED_JOBS)
    @pytest.mark.parametrize("context", DRAFTS)
    def test_a_draft_starts_neither_plan_nor_lint(self, job, context):
        assert not _runs(job, context)

    @pytest.mark.parametrize("job", UNGATED_JOBS)
    @pytest.mark.parametrize(("context", "kind"), EVENTS)
    def test_non_draft_events_other_than_unrelated_labels_start_them(self, job, context, kind):
        event = context["github"]["event"]
        unrelated_label = event.get("action") == "labeled" and event["label"]["name"] != LABEL
        assert _runs(job, context) is not unrelated_label, kind

    def test_marking_it_ready_starts_the_first_run(self):
        assert "ready_for_review" in _triggers()["pull_request"].get("types", [])
        ready = _pull_request("ready_for_review")
        assert all(_runs(job, ready) for job in UNGATED_JOBS)

    def test_every_other_job_is_skipped_with_plan(self):
        """A job whose `if:` calls a status function runs even when the job it needs was
        skipped, which is how one of these would start on a draft."""
        for name, job in _jobs().items():
            if name in UNGATED_JOBS:
                continue
            assert "plan" in _needs(job), f"{name} does not need plan"
            condition = str(job.get("if", ""))
            assert not _STATUS_FUNCTION.search(condition), f"{name}: {condition}"


#: Every step of the `test` job also asks `env.RUN_SUITE`, the job's own switch for a cell that
#: does nothing in a docs-only pull request (2026-10-20; tests/test_ci_docs_only_fast_path.py).
#: Here it is the ordinary case, a cell that works.
WORKING_CELL = {"env": {"RUN_SUITE": "true"}}

COVERAGE_STEP = "Run unit tests with coverage"
NO_COVERAGE_STEP = "Run unit tests without coverage"
UPLOAD_STEP = "Upload coverage to Codecov"
BADGE_STEP = "Update test count badge"
#: The one cell that measures coverage, enforces the floor and uploads the report: ubuntu on
#: the oldest supported Python (3.10 until #1805), in a run that is not a pull request
#: (2026-10-21: no pull-request run measures coverage).
COVERAGE_CELL = {"os": "ubuntu-latest", "python-version": "3.11"}
ALL_MATRICES = ("RELEASE_MATRIX", "FULL_MATRIX", "APPROVAL_MATRIX", "QUICK_MATRIX")


def _is_pull_request(run: Any) -> bool:
    return bool(run.values[0]["github"]["event_name"] == "pull_request")


#: The runs of EVENTS that are a pull request (quick, approval), and the ones that are not (a
#: push to main, a push to release/**, the nightly run, a manual dispatch). The coverage rule
#: of 2026-10-21 is about exactly this split.
PULL_REQUEST_RUNS = [run for run in EVENTS if _is_pull_request(run)]
OTHER_RUNS = [run for run in EVENTS if not _is_pull_request(run)]
#: The cells that measure coverage in each kind of run that is not a pull request: exactly one
#: in the runs that have an ubuntu / 3.11 cell, none in a quick run. A push to ``main`` is a
#: quick run (ubuntu / 3.12 only), so it measures nothing; it never did.
MEASURING_CELLS: dict[str, list[dict[str, str]]] = {
    "RELEASE": [COVERAGE_CELL],
    "FULL": [COVERAGE_CELL],
    "QUICK": [],
}


def _test_step(name: str) -> dict[str, Any]:
    steps = [step for step in _jobs()["test"]["steps"] if step.get("name") == name]
    assert len(steps) == 1, (name, steps)
    return steps[0]


def _context(cell: dict[str, str], run: Any) -> dict[str, Any]:
    """What a step's ``if:`` sees in *cell* of a run shaped like *run* (a ``github`` context
    from EVENTS). The event matters: a missing ``github`` would read as null and make
    ``github.event_name != 'pull_request'`` true for every cell."""
    assert run["github"]["event_name"], run
    return {**run, "matrix": cell, **WORKING_CELL}


def _cells_running(step: dict[str, Any], matrix: str, run: Any) -> list[dict[str, str]]:
    condition = str(step.get("if", "true"))
    return [
        cell
        for cell in _cell_dicts(_matrix(matrix))
        if _truthy(_Expression(condition, _context(cell, run)).value())
    ]


def _suite_steps_in(cell: dict[str, str], run: Any) -> list[str]:
    """Which of the two steps that run the suite run in *cell*: exactly one, or it is a bug."""
    context = _context(cell, run)
    return [
        name
        for name in (COVERAGE_STEP, NO_COVERAGE_STEP)
        if _truthy(_Expression(str(_test_step(name).get("if", "true")), context).value())
    ]


class TestCoverageUpload:
    def test_there_is_exactly_one_upload_step(self):
        steps = [s for s in _jobs()["test"]["steps"] if s.get("name") == UPLOAD_STEP]
        assert len(steps) == 1, steps

    @pytest.mark.parametrize(("context", "kind"), OTHER_RUNS)
    def test_a_run_that_is_not_a_pull_request_uploads_from_the_measuring_cell_only(
        self, context, kind
    ):
        """Pinned to a cell the run does not have, it would stop every Codecov report without
        a red mark; pinned to two, they would race. The nightly, manual and release runs have
        the cell; a push to main is a quick run and has none."""
        found = _cells_running(_test_step(UPLOAD_STEP), f"{kind}_MATRIX", context)
        assert found == MEASURING_CELLS[kind], (kind, found)

    @pytest.mark.parametrize(("context", "kind"), PULL_REQUEST_RUNS)
    def test_a_pull_request_uploads_nothing_the_approval_run_included(self, context, kind):
        """2026-10-21: the approval run's ubuntu / 3.11 measured coverage and uploaded it; a
        pull request has no Codecov report now, and no coverage.xml to send."""
        assert _cells_running(_test_step(UPLOAD_STEP), f"{kind}_MATRIX", context) == []


class TestCoverageIsMeasuredInOneCell:
    """2026-10-19: coverage is measured in ubuntu / 3.11 only (3.10 until #1805), the cell
    that uploads it. The floor is enforced there; every other cell runs the suite with
    `--no-cov`. 2026-10-21: and only in a run that is not a pull request (the nightly run, a
    manual dispatch, a push to release/**): a pull-request run measures nothing, the approval
    run's ubuntu / 3.11 included."""

    def test_the_events_table_has_every_kind_of_run_the_rule_tells_apart(self):
        """CONTROL. The loops below are vacuous over a table that lost a kind of run."""
        assert sorted(run.id for run in OTHER_RUNS) == [
            "manual-dispatch",
            "nightly",
            "push-main",
            "push-release",
        ]
        assert {run.values[1] for run in PULL_REQUEST_RUNS} == {"QUICK", "APPROVAL"}
        assert {run.values[1] for run in OTHER_RUNS} == set(MEASURING_CELLS)
        # The change matters because the approval run HAS the cell that used to measure.
        assert COVERAGE_CELL in _cell_dicts(_matrix("APPROVAL_MATRIX"))

    @pytest.mark.parametrize(("context", "kind"), PULL_REQUEST_RUNS)
    def test_no_cell_of_a_pull_request_run_measures_coverage(self, context, kind):
        assert _cells_running(_test_step(COVERAGE_STEP), f"{kind}_MATRIX", context) == []

    @pytest.mark.parametrize(("context", "kind"), PULL_REQUEST_RUNS)
    def test_every_cell_of_a_pull_request_run_runs_the_suite_with_no_cov(self, context, kind):
        """The approval run's ubuntu / 3.11 included: it takes the other step, `--no-cov`, which
        turns the tracer and the floor off."""
        for cell in _cell_dicts(_matrix(f"{kind}_MATRIX")):
            assert _suite_steps_in(cell, context) == [NO_COVERAGE_STEP], cell
        args = shlex.split(str(_test_step(NO_COVERAGE_STEP)["run"]))
        assert "--no-cov" in args
        assert not [arg for arg in args if arg.startswith("--cov")], args

    @pytest.mark.parametrize(("context", "kind"), OTHER_RUNS)
    def test_a_run_that_is_not_a_pull_request_measures_in_exactly_the_uploading_cell(
        self, context, kind
    ):
        """On the nightly run, a manual dispatch and a push to release/**: ubuntu / 3.11 runs
        the measuring step (so the floor applies there), every other cell runs `--no-cov`."""
        matrix = f"{kind}_MATRIX"
        measuring = _cells_running(_test_step(COVERAGE_STEP), matrix, context)
        assert measuring == MEASURING_CELLS[kind], (kind, measuring)
        assert measuring == _cells_running(_test_step(UPLOAD_STEP), matrix, context)
        for cell in _cell_dicts(_matrix(matrix)):
            expected = COVERAGE_STEP if cell in measuring else NO_COVERAGE_STEP
            assert _suite_steps_in(cell, context) == [expected], (kind, cell)

    def test_a_push_to_main_measures_nothing_known_and_accepted(self):
        """A push to main is a quick run: ubuntu / 3.12 only, no ubuntu / 3.11 cell, so there
        is no cell to measure in and the floor is not checked on the merge commit (it never
        was). The nightly run checks it. Making the quick cell measure instead costs the
        tracer on every push to main; that is a ruling for the maintainers, not a default."""
        push = _push("refs/heads/main")
        assert COVERAGE_CELL not in _cell_dicts(_matrix("QUICK_MATRIX"))
        assert _cells_running(_test_step(COVERAGE_STEP), "QUICK_MATRIX", push) == []
        assert _cells_running(_test_step(UPLOAD_STEP), "QUICK_MATRIX", push) == []
        assert _cells_running(_test_step(NO_COVERAGE_STEP), "QUICK_MATRIX", push) == [
            {"os": "ubuntu-latest", "python-version": "3.12"}
        ]

    @pytest.mark.parametrize(("context", "kind"), EVENTS)
    def test_every_cell_runs_the_suite_exactly_once(self, context, kind):
        """A cell that ran neither step would test nothing; one that ran both would run the
        suite twice. The two conditions are opposites, for every kind of run."""
        for cell in _cell_dicts(_matrix(f"{kind}_MATRIX")):
            assert len(_suite_steps_in(cell, context)) == 1, (kind, cell)

    def test_the_coverage_step_measures_and_the_other_one_does_not(self):
        measured = shlex.split(str(_test_step(COVERAGE_STEP)["run"]))
        assert "--cov=soup_cli" in measured
        assert "--cov-report=xml:coverage.xml" in measured  # the Codecov upload sends it
        assert "--no-cov" not in measured
        unmeasured = shlex.split(str(_test_step(NO_COVERAGE_STEP)["run"]))
        assert "--no-cov" in unmeasured
        assert not [arg for arg in unmeasured if arg.startswith("--cov")], unmeasured

    def test_the_floor_is_left_to_pyproject_and_the_measuring_step_does_not_switch_it_off(self):
        """`--cov-fail-under` lives in `addopts`: dropping it, or a `-o addopts=` / `-p no:cov`
        / `--cov-fail-under=0` on the measuring step, would measure coverage and enforce nothing."""
        pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        addopts = re.search(r'^addopts\s*=\s*"(.*)"\s*$', pyproject, re.M)
        assert addopts is not None
        assert "--cov-fail-under=77" in shlex.split(addopts.group(1)), addopts.group(1)
        measured = str(_test_step(COVERAGE_STEP)["run"])
        for switch in ("addopts", "no:cov", "--cov-fail-under", "--no-cov"):
            assert switch not in measured, switch

    @pytest.mark.parametrize("step", (COVERAGE_STEP, NO_COVERAGE_STEP))
    def test_both_steps_still_write_what_later_steps_read(self, step):
        """The nightly test-count badge reads report.xml from ubuntu / 3.11, which runs the
        measuring step (a schedule run is never a pull request) and ran the unmeasured one
        before #1805: `--junitxml` stays in both, so moving the badge or the coverage cell
        cannot leave it without a report, and a pull request writes one as well."""
        args = shlex.split(str(_test_step(step)["run"]))
        assert "--junitxml=report.xml" in args, step

    def test_the_badge_step_runs_only_where_the_measuring_step_wrote_its_report(self):
        """The badge is a nightly step of ubuntu / 3.11; in that cell of that run one of the
        two suite steps ran, and each of them writes report.xml. No pull request gets here."""
        nightly = _on_event("schedule")
        nightly["github"]["repository"] = "MakazhanAlpamys/Soup"
        badge = _test_step(BADGE_STEP)
        assert _cells_running(badge, "FULL_MATRIX", nightly) == [COVERAGE_CELL]
        (name,) = _suite_steps_in(COVERAGE_CELL, nightly)
        assert name == COVERAGE_STEP
        assert "--junitxml=report.xml" in shlex.split(str(_test_step(name)["run"]))
        for run in PULL_REQUEST_RUNS:
            matrix = f"{run.values[1]}_MATRIX"
            assert _cells_running(badge, matrix, run.values[0]) == [], run.id


def _contributing() -> str:
    """CONTRIBUTING.md with its line wrapping collapsed."""
    return " ".join(CONTRIBUTING.read_text(encoding="utf-8").split())


MCP_FLOOR_JUNIT = "mcp-floor-junit.xml"
MCP_FLOOR_TESTS = (
    "tests/test_issue322_mcp2_compat.py",
    "tests/test_mcp_engine_describe.py",
    "tests/test_v07128.py::TestServerRoundTrip",
)


def _mcp_pytest_step_and_index() -> tuple[int, dict[str, Any]]:
    steps = _jobs()[MCP_FLOOR_JOB].get("steps", [])
    matches: list[tuple[int, dict[str, Any]]] = []
    for index, step in enumerate(steps):
        if "python" in str(step.get("shell", "")):
            continue
        for command in _shell_commands(str(step.get("run", ""))):
            tokens = shlex.split(command, comments=True)
            if tokens[:1] == ["pytest"] or tokens[:3] == ["python", "-m", "pytest"]:
                matches.append((index, step))
                break
    assert len(matches) == 1, f"{MCP_FLOOR_JOB} must have one pytest step: {matches}"
    return matches[0]


def _mcp_skip_guard_step_and_script() -> tuple[dict[str, Any], str]:
    pytest_index, _ = _mcp_pytest_step_and_index()
    steps = _jobs()[MCP_FLOOR_JOB].get("steps", [])
    matches: list[tuple[dict[str, Any], str]] = []
    for step in steps[pytest_index + 1 :]:
        run = str(step.get("run", ""))
        match = re.search(r"python\s+-\s+<<['\"]?PY['\"]?\n(.*?)\n\s*PY\b", run, re.S)
        if not match:
            continue
        script = textwrap.dedent(match.group(1))
        if MCP_FLOOR_JUNIT in script and "xml.etree.ElementTree" in script:
            matches.append((step, script))
    assert len(matches) == 1, (
        f"{MCP_FLOOR_JOB} must have one post-pytest JUnit skip-guard step: {matches}"
    )
    return matches[0]


class TestMcpFloorNoSkips:
    """PR #3340 review: mcp-1-10-floor must fail if any selected pytest test skips."""

    def test_mcp_floor_pytest_generates_junit_report_for_all_required_tests(self):
        _, step = _mcp_pytest_step_and_index()
        assert step.get("continue-on-error") is not True
        run = str(step.get("run", ""))
        assert "|| true" not in run
        tokens = shlex.split(run, comments=True)
        assert f"--junitxml={MCP_FLOOR_JUNIT}" in tokens, tokens
        for forbidden in ("-k", "--deselect"):
            assert forbidden not in tokens, tokens
        for target in MCP_FLOOR_TESTS:
            assert target in tokens, (target, tokens)

    def test_mcp_floor_skip_guard_runs_even_after_pytest_failure_and_counts_skips(self):
        _, pytest_step = _mcp_pytest_step_and_index()
        pytest_id = pytest_step.get("id")
        assert pytest_id, f"{MCP_FLOOR_JOB} pytest step must define an id"
        guard_step, script = _mcp_skip_guard_step_and_script()
        assert guard_step.get("continue-on-error") is not True
        condition = str(guard_step.get("if", ""))
        assert "success()" in condition and "failure()" in condition, condition
        assert f"steps.{pytest_id}.outcome == 'success'" in condition, condition
        assert f"steps.{pytest_id}.outcome == 'failure'" in condition, condition
        assert ".//skipped" in script

    @pytest.mark.parametrize(
        ("test_body", "expected_rc", "expected_output"),
        [
            ("def test_ok():\n    assert True\n", 0, "0 skipped"),
            (
                "import pytest\ndef test_skip_me():\n    pytest.skip('sdk mismatch')\n",
                1,
                "sdk mismatch",
            ),
            (
                "import pytest\ndef test_import():\n    pytest.importorskip('no_such_pkg_3300')\n",
                1,
                "no_such_pkg_3300",
            ),
            ("def test_fail():\n    assert False\n", 0, "0 skipped"),
            (
                "import pytest\n"
                "def test_fail():\n    assert False\n"
                "def test_skip():\n    pytest.skip('still skipped')\n",
                1,
                "still skipped",
            ),
        ],
        ids=["pass", "pytest-skip", "importorskip", "failure-no-skip", "failure-with-skip"],
    )
    def test_mcp_floor_skip_guard_behavior_with_real_junit_reports(
        self, tmp_path, test_body, expected_rc, expected_output
    ):
        _, script = _mcp_skip_guard_step_and_script()
        test_file = tmp_path / "test_sample.py"
        test_file.write_text(test_body, encoding="utf-8")
        report_file = tmp_path / MCP_FLOOR_JUNIT
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "-q",
                f"--junitxml={report_file}",
                str(test_file),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert report_file.is_file(), "pytest must emit JUnit XML even on failure"
        guard = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert guard.returncode == expected_rc, (guard.stdout, guard.stderr)
        combined = f"{guard.stdout}\n{guard.stderr}"
        assert expected_output in combined, combined

    def test_mcp_floor_skip_guard_fails_if_junit_report_is_missing(self, tmp_path):
        _, script = _mcp_skip_guard_step_and_script()
        guard = subprocess.run(
            [sys.executable, "-c", script],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert guard.returncode != 0, (guard.stdout, guard.stderr)
        assert MCP_FLOOR_JUNIT in guard.stderr


def test_contributing_tells_contributors_about_the_label():
    assert f"`{LABEL}`" in _contributing()


def test_contributing_says_a_draft_runs_no_ci():
    assert "A draft pull request runs no CI" in _contributing()


class TestTheWorkflowIsParsedOncePerText:
    """Parsing ci.yml takes a quarter of a second, and one test file asked for it 831 times."""

    @pytest.fixture(autouse=True)
    def counted(self, monkeypatch):
        calls = []
        real = yaml.safe_load
        _parsed_workflow.cache_clear()
        monkeypatch.setattr(yaml, "safe_load", lambda text: calls.append(1) or real(text))
        yield calls
        _parsed_workflow.cache_clear()

    def test_the_same_text_is_parsed_once(self, counted):
        first, second = _workflow(), _workflow()
        assert first == second and len(counted) == 1

    def test_changing_a_result_does_not_change_the_next_one(self):
        changed = _workflow()
        changed["jobs"]["test"]["steps"].clear()
        changed["jobs"].pop("lint")
        assert _workflow()["jobs"]["test"]["steps"] and "lint" in _workflow()["jobs"]

    def test_another_text_is_parsed_again(self, counted, monkeypatch, tmp_path):
        before = _workflow()
        other = tmp_path / "ci.yml"
        other.write_text("jobs: {}\n", encoding="utf-8")
        monkeypatch.setattr(sys.modules[__name__], "CI", other)
        assert _workflow() == {"jobs": {}} != before and len(counted) == 2
        other.write_text("jobs: {lint: {}}\n", encoding="utf-8")
        assert _workflow() == {"jobs": {"lint": {}}} and len(counted) == 3

    def test_a_text_that_is_not_a_mapping_is_refused(self, monkeypatch, tmp_path):
        other = tmp_path / "ci.yml"
        other.write_text("- a\n", encoding="utf-8")
        monkeypatch.setattr(sys.modules[__name__], "CI", other)
        with pytest.raises(AssertionError, match="did not parse to a mapping"):
            _workflow()
