"""Display-only destinations for a training run and its previews."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from rich.text import Text

from soup_cli.utils.terminal import for_terminal
from soup_cli.utils.training_output import training_output_dir


def _judge_host(url: str) -> str:
    """Return a terminal-safe host without exposing any other URL component."""
    try:
        parsed = urlsplit(url)
        if parsed.scheme.lower() == "ollama":
            host = "localhost:11434"
        else:
            hostname = parsed.hostname
            if not hostname:
                return "(unavailable)"
            host = f"[{hostname}]" if ":" in hostname else hostname
            try:
                port = parsed.port
            except ValueError:
                port = None
            if port is not None:
                host += f":{port}"
    except ValueError:
        return "(unavailable)"
    # Text removes Rich's escaping after for_terminal has neutralised markup and
    # controls. Callers can safely use the result as plain text or JSON.
    return Text.from_markup(for_terminal(host, single_line=True)).plain


def describe_run_destinations(
    config: Mapping[str, Any], *, gate: str | None = None,
) -> tuple[list[str], str, list[str]]:
    """Describe data, output and judge hosts without changing run validation."""
    data = config.get("data")
    raw_train = data.get("train") if isinstance(data, Mapping) else None
    if isinstance(raw_train, str):
        data_paths = [raw_train]
    elif isinstance(raw_train, list):
        data_paths = [entry if isinstance(entry, str) else str(entry) for entry in raw_train]
    else:
        data_paths = []

    output = config.get("output", "./output")
    experiment = config.get("experiment_name")
    if isinstance(output, str) and (experiment is None or isinstance(experiment, str)):
        output_path = training_output_dir(
            output, experiment, backend=config.get("backend", "transformers"),
            task=config.get("task", "sft"),
        )
    else:
        output_path = output if isinstance(output, str) else repr(output)

    training = config.get("training")
    training = training if isinstance(training, Mapping) else {}
    urls = [training.get("online_dpo_judge"), training.get("grpo_judge")]
    gate_config = training.get("eval_gate")
    if gate is None and isinstance(gate_config, Mapping) and gate_config.get("enabled"):
        gate = gate_config.get("suite")
    if isinstance(gate, str) and gate:
        from soup_cli.eval.gate import load_suite

        try:
            suite = load_suite(gate)
        except (OSError, ValueError, TypeError):
            # A preview must not introduce a new suite refusal.
            pass
        else:
            urls.extend(task.judge_model for task in suite.tasks if task.type == "judge")

    hosts = list(dict.fromkeys(_judge_host(url) for url in urls if isinstance(url, str) and url))
    return data_paths, output_path, hosts
