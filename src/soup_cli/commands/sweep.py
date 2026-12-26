"""soup sweep — hyperparameter search over training configs."""

import itertools
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Optional, get_args

import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from soup_cli.commands._common import refuse_nan
from soup_cli.config.loader import load_config
from soup_cli.trainer.loss_summary import stored_loss_summary_kind, stored_run_losses
from soup_cli.utils.sweep_config import load_sweep_yaml
from soup_cli.utils.terminal import for_terminal, strip_control
from soup_cli.utils.training_output import training_output_dir

if TYPE_CHECKING:  # pragma: no cover - typing only
    from soup_cli.experiment.tracker import ExperimentTracker

console = Console()


def _finite_loss(value: object) -> Optional[float]:
    """Return a numeric finite loss, or ``None`` for missing/diverged values."""
    try:
        loss = float(value)
    except (TypeError, ValueError):
        return None
    return loss if math.isfinite(loss) else None


def _is_diverged_loss(value: object) -> bool:
    """Whether a recorded loss is explicitly non-finite."""
    try:
        return not math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _loss_sort_key(result: dict, metric: str = "final_loss") -> tuple[int, float]:
    """Rank finite completed runs first and keep divergent/failed runs visible last.

    A run with no finite training loss (diverged, #944, or none observed) is never ranked,
    on either metric, even when its validation loss is finite.
    """
    if result.get("status") != "completed":
        return (2, float("inf"))
    if _finite_loss(result.get("final_loss")) is None:
        return (1, float("inf"))
    loss = _finite_loss(result.get(metric))
    return (0, loss) if loss is not None else (1, float("inf"))


def _ranking_metric(results: list[dict]) -> str:
    """``val_loss`` when every ranked run recorded a finite one, else ``final_loss``.

    The final training loss keeps falling while a run memorizes its data, so a run trained
    past its best epoch ranks first on it. The last validation loss is measured on rows the
    run did not train on. Mixing the two in one ranking would compare unlike numbers, so a
    single ranked run without a validation loss puts the whole sweep back on training loss.
    Runs that are never ranked (failed, diverged, no training loss) do not count.
    """
    ranked = [res for res in results if _loss_sort_key(res)[0] == 0]
    if ranked and all(_finite_loss(res.get("val_loss")) is not None for res in ranked):
        return "val_loss"
    return "final_loss"


def _last_val_loss(tracker: "ExperimentTracker", run_id: str) -> Optional[float]:
    """The run's last recorded ``val_loss`` in the tracker, or ``None``.

    Soup evaluates the validation split at the end of every epoch (#1223); the last of
    those evaluations is the number the summary ranks by when every arm has one. A last
    evaluation that is not finite gives ``None``, so the sweep falls back to training loss
    instead of ranking the arm by an earlier evaluation.
    """
    val_losses = [
        row["val_loss"] for row in tracker.get_metrics(run_id)
        if row.get("val_loss") is not None
    ]
    return _finite_loss(val_losses[-1]) if val_losses else None


def _exceeds_early_stop(final_loss: object, best_loss: float, factor: float) -> bool:
    """Treat an explicitly diverged arm as worse than any finite threshold."""
    if _is_diverged_loss(final_loss):
        return True
    loss = _finite_loss(final_loss)
    return loss is not None and math.isfinite(best_loss) and loss > best_loss * factor


def sweep(
    config: str = typer.Option(
        "soup.yaml",
        "--config",
        "-c",
        help="Path to base soup.yaml config file",
    ),
    param: Optional[list[str]] = typer.Option(
        None,
        "--param",
        "-p",
        help="Parameter to sweep: key=val1,val2,val3 (e.g., lr=1e-5,2e-5,5e-5)",
    ),
    sweep_config: Optional[str] = typer.Option(
        None,
        "--sweep-config",
        help=(
            "Path to a standalone sweep YAML (strategy/n_runs/seed/params) "
            "instead of --param; its strategy, n_runs and seed take "
            "precedence over --strategy/--max-runs"
        ),
    ),
    strategy: str = typer.Option(
        "grid",
        "--strategy",
        "-s",
        help="Search strategy: grid, random",
    ),
    max_runs: Optional[int] = typer.Option(
        None,
        "--max-runs",
        min=1,
        help="Max number of runs (>= 1; default: every grid combination, up to 10 random draws)",
    ),
    name: Optional[str] = typer.Option(
        None,
        "--name",
        "-n",
        help="Sweep experiment name prefix",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show planned runs without executing",
    ),
    early_stop: Optional[float] = typer.Option(
        None,
        "--early-stop",
        min=1.0,
        callback=refuse_nan,
        help=(
            "Stop early if run's loss exceeds best loss by this factor, 1.0 or more "
            "(e.g. 1.5 = 50% worse). Unset: no early stop."
        ),
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip confirmation prompt",
    ),
):
    """Run hyperparameter sweep: grid or random search over training parameters."""
    config_path = Path(config)
    if not config_path.exists():
        console.print(f"[red]Config not found: {for_terminal(config_path)}[/]", emoji=False)
        raise typer.Exit(1)

    if param and sweep_config:
        console.print("[red]Use either --param or --sweep-config, not both.[/]")
        raise typer.Exit(1)

    if sweep_config:
        try:
            spec = load_sweep_yaml(sweep_config)
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            console.print(
                f"[red]Failed to load --sweep-config {for_terminal(sweep_config)}: "
                f"{for_terminal(exc)}[/]"
            )
            raise typer.Exit(1) from exc
        sweep_params = {key: list(values) for key, values in spec.params.items()}
        strategy = spec.strategy
        max_runs = spec.n_runs or max_runs
        random.seed(spec.seed)
    elif param:
        sweep_params = _parse_sweep_params(param)
    else:
        console.print(
            "[red]Provide --param, or --sweep-config for a standalone sweep file.[/]"
        )
        raise typer.Exit(1)

    if strategy not in ("grid", "random"):
        console.print(
            f"[red]Invalid strategy: {for_terminal(strategy)}. Must be grid or random.[/]",
            emoji=False,
        )
        raise typer.Exit(1)

    if not sweep_params:
        console.print("[red]No valid sweep parameters provided.[/]")
        raise typer.Exit(1)

    spellings: dict[str, str] = {}
    for key in sweep_params:
        field = _PARAM_SHORTCUTS.get(key, key)
        if field in spellings:
            console.print(
                f"[red]Sweep parameters '{for_terminal(spellings[field])}' and "
                f"'{for_terminal(key)}' target the same config field '{for_terminal(field)}'. "
                "Use one spelling.[/]",
                emoji=False,
            )
            raise typer.Exit(1)
        spellings[field] = key

    # Generate parameter combinations
    combinations = _generate_combinations(sweep_params, strategy, max_runs)

    # Validate before anything is printed (#642). --dry-run used to return
    # below without ever loading the config, so neither the loader's
    # unknown-key warning (#627) nor the sweep-parameter pre-flight (#628)
    # was reachable under it — a dry run whose job is catching mistakes
    # before a long run caught neither. Loading a config file executes
    # nothing, so both paths now validate at the same point and share the
    # single load.
    base_cfg = load_config(config_path)

    # Refuse the whole sweep before any arm starts — and before printing a
    # grid that can never run (#627, #642). The arm loop below wraps each run
    # in `except Exception`, so the guard inside `_run_single` would be
    # caught, recorded as a per-arm failure, and the command would still
    # exit 0 — an entirely invalid sweep that nothing downstream can detect.
    # Every combination carries the same parameter names, so one probe built
    # the way `_run_single` builds its config settles it for the grid.
    if combinations:
        probe = base_cfg.model_dump()
        for key, val in combinations[0].items():
            _set_nested_param(probe, key, val)
        try:
            _reject_unknown_sweep_params(probe)
            # Values differ between arms, so a staged field is looked for in
            # every combination, not only the first (#808).
            for combo in combinations:
                arm = base_cfg.model_dump()
                for key, val in combo.items():
                    _set_nested_param(arm, key, val)
                _reject_staged_sweep_params(arm)
        except ValueError as exc:
            console.print(f"[red]{for_terminal(exc)}[/]", emoji=False)
            raise typer.Exit(1) from exc

    console.print(
        Panel(
            Text.from_markup(
                f"Config:   [bold]{for_terminal(config_path)}[/]\n"
                f"Strategy: [bold]{strategy}[/]\n"
                f"Params:   [bold]{for_terminal(', '.join(sweep_params.keys()))}[/]\n"
                f"Runs:     [bold]{len(combinations)}[/]",
                emoji=False,
            ),
            title="Sweep Plan",
        )
    )

    # Show parameter table
    param_table = Table(title="Parameter Grid")
    param_table.add_column("Run", style="bold")
    for key in sweep_params:
        param_table.add_column(Text(strip_control(key)))

    for idx, combo in enumerate(combinations):
        row_values = [Text(strip_control(combo[key])) for key in sweep_params]
        param_table.add_row(f"#{idx + 1}", *row_values)

    console.print(param_table)

    if dry_run:
        console.print("[yellow]Dry run - no training will be executed.[/]")
        raise typer.Exit()

    if not yes:
        if not typer.confirm(f"Start {len(combinations)} training run(s)?", default=True):
            console.print("[yellow]Cancelled.[/]")
            raise typer.Exit()

    results = []
    best_loss = float("inf")
    skipped = 0

    for idx, combo in enumerate(combinations):
        run_name = f"{name or 'sweep'}_{idx + 1}"
        console.print(
            f"\n[bold]--- Run {idx + 1}/{len(combinations)}: {for_terminal(run_name)} ---[/]",
            emoji=False,
        )

        for key, val in combo.items():
            console.print(f"  {for_terminal(key)} = {for_terminal(val)}", emoji=False)

        try:
            result = _run_single(base_cfg, combo, run_name, config_path)
            final_loss = result.get("final_loss", 0)
            results.append({
                "name": run_name,
                "params": combo,
                "run_id": result.get("run_id", ""),
                "final_loss": final_loss,
                "val_loss": result.get("val_loss"),
                "duration": result.get("duration", ""),
                "status": "completed",
            })

            # A diverged run stays in results but can never become the best arm.
            finite_loss = _finite_loss(final_loss)
            if finite_loss is not None and finite_loss < best_loss:
                best_loss = finite_loss

            if early_stop and _exceeds_early_stop(final_loss, best_loss, early_stop):
                if _is_diverged_loss(final_loss):
                    console.print(
                        f"[yellow]Loss {final_loss} diverged; treating this arm as worse "
                        "than the early-stop threshold.[/]"
                    )
                else:
                    console.print(
                        f"[yellow]Loss {finite_loss:.4f} exceeds threshold "
                        f"({best_loss:.4f} x {early_stop} = {best_loss * early_stop:.4f})[/]"
                    )
        except Exception as exc:
            # #1213 — a `backend: mlx` arm now reaches the MLX wrapper, whose
            # install hint reads `pip install "soup-cli[mlx]"`. Interpolated
            # straight into the markup string, Rich reads `[mlx]` as a style tag
            # and drops it, so the hint that tells the user what to install is
            # the part that disappears. `for_terminal` escapes it.
            console.print(
                f"[red]Run {for_terminal(run_name)} failed:[/] {for_terminal(exc)}", emoji=False
            )
            results.append({
                "name": run_name,
                "params": combo,
                "run_id": "",
                "final_loss": 0,
                "duration": "",
                "status": "failed",
            })

        # Early stopping: skip remaining runs if too many are poor
        if early_stop and len(results) >= 2:
            completed = [r for r in results if r["status"] == "completed"]
            if completed:
                recent = completed[-1]
                if _exceeds_early_stop(recent["final_loss"], best_loss, early_stop):
                    remaining = len(combinations) - idx - 1
                    if remaining > 0:
                        skipped = remaining
                        if _is_diverged_loss(recent["final_loss"]):
                            reason = "Last run diverged."
                        else:
                            reason = (
                                f"Last loss {recent['final_loss']:.4f} exceeded threshold."
                            )
                        console.print(
                            f"[yellow]Early stopping: skipping {remaining} remaining run(s). "
                            f"{reason}[/]"
                        )
                        break

    # Summary table
    _display_summary(results, sweep_params)

    if skipped:
        console.print(f"\n[yellow]Early stopping: {skipped} run(s) skipped.[/]")

    # #1808: a sweep in which no arm completed used to return normally, so a
    # script chaining on the exit code read a table of "failed" rows as success.
    # One completed arm is still a sweep; none is a failure, named as such.
    completed_count = sum(1 for r in results if r["status"] == "completed")
    if results and completed_count == 0:
        console.print(
            f"\n[red]No sweep run completed: {len(results)} of {len(results)} "
            f"run(s) failed.[/] The first error is printed above each run."
        )
        raise typer.Exit(1)


def _parse_sweep_params(params: list[str]) -> dict[str, list]:
    """Parse sweep parameter strings into a dict of {key: [values]}."""
    result = {}
    for param_str in params:
        if "=" not in param_str:
            console.print(
                f"[yellow]Skipping invalid param: {for_terminal(param_str)} (missing '=')[/]",
                emoji=False,
            )
            continue

        key, values_str = param_str.split("=", 1)
        key = key.strip()
        values = []

        for val in values_str.split(","):
            val = val.strip()
            values.append(_parse_value(val))

        if None in values and _refuses_null(_PARAM_SHORTCUTS.get(key, key)):
            values = ["none" if value is None else value for value in values]

        if values:
            result[key] = values

    return result


def _parse_value(val: str):
    """Parse a string value into the appropriate Python type."""
    # Bool
    if val.lower() in ("true", "false"):
        return val.lower() == "true"
    # None
    if val.lower() == "none":
        return None
    # Int
    try:
        return int(val)
    except ValueError:
        pass
    # Float (including scientific notation)
    try:
        return float(val)
    except ValueError:
        pass
    # String
    return val


def _refuses_null(full_key: str) -> bool:
    """Whether the config field at ``full_key`` refuses null.

    :func:`_parse_value` reads ``none`` as null, which an optional field takes
    (``neftune_alpha=none`` leaves NEFTune off). ``training.quantization`` refuses
    null: there ``none`` is one of its values, the one ``soup.yaml`` and
    ``--sweep-config`` pass. A key that names no field is left to the unknown-key
    check.
    """
    from pydantic import BaseModel, TypeAdapter, ValidationError

    from soup_cli.config.schema import SoupConfig

    model, field = SoupConfig, None
    for part in full_key.split("."):
        field = model.model_fields.get(part) if model is not None else None
        if field is None:
            return False
        model = next(
            (
                kind
                for kind in (field.annotation, *get_args(field.annotation))
                if isinstance(kind, type) and issubclass(kind, BaseModel)
            ),
            None,
        )
    try:
        TypeAdapter(field.annotation).validate_python(None)
    except ValidationError:
        return True
    return False


def _generate_combinations(
    sweep_params: dict[str, list],
    strategy: str,
    max_runs: Optional[int],
) -> list[dict]:
    """Generate parameter combinations based on strategy."""
    if max_runs is not None and (isinstance(max_runs, bool) or max_runs < 1):
        raise ValueError(f"max_runs must be >= 1, got {max_runs!r}")

    keys = list(sweep_params.keys())
    value_lists = [sweep_params[k] for k in keys]

    if strategy == "grid":
        combos = [dict(zip(keys, vals)) for vals in itertools.product(*value_lists)]
    elif strategy == "random":
        # Draw from each list's distinct values. A list that names a value twice
        # (`lr=1e-5,2e-5,1e-5`, or `1e-5,0.00001`) has fewer distinct arms than the
        # product of the list lengths; sampling until that many unique arms turned
        # up never finished, and the run-them-all branch repeated an arm.
        value_lists = [list(dict.fromkeys(vals)) for vals in value_lists]
        total_possible = 1
        for vals in value_lists:
            total_possible *= len(vals)

        num_runs = min(total_possible, 10) if max_runs is None else max_runs
        num_runs = min(num_runs, total_possible)

        if num_runs >= total_possible:
            # Just do all of them
            combos = [dict(zip(keys, vals)) for vals in itertools.product(*value_lists)]
        else:
            seen = set()
            combos = []
            while len(combos) < num_runs:
                vals = tuple(random.choice(vals_list) for vals_list in value_lists)
                if vals not in seen:
                    seen.add(vals)
                    combos.append(dict(zip(keys, vals)))
    else:
        combos = []

    if max_runs is not None and len(combos) > max_runs:
        combos = combos[:max_runs]

    return combos


#: ``--param`` short names and the config path each one sets.
_PARAM_SHORTCUTS = {
    "lr": "training.lr",
    "epochs": "training.epochs",
    "batch_size": "training.batch_size",
    "lora_r": "training.lora.r",
    "lora_alpha": "training.lora.alpha",
    "lora_dropout": "training.lora.dropout",
    "quantization": "training.quantization",
    "warmup_ratio": "training.warmup_ratio",
    "weight_decay": "training.weight_decay",
    "gradient_accumulation_steps": "training.gradient_accumulation_steps",
    "max_grad_norm": "training.max_grad_norm",
    "optimizer": "training.optimizer",
    "scheduler": "training.scheduler",
    "val_split": "data.val_split",
    "max_length": "data.max_length",
    "dpo_beta": "training.dpo_beta",
    "kto_beta": "training.kto_beta",
    "grpo_beta": "training.grpo_beta",
    "num_generations": "training.num_generations",
    "reward_fn": "training.reward_fn",
    "ppo_epochs": "training.ppo_epochs",
    "ppo_clip_ratio": "training.ppo_clip_ratio",
    "ppo_kl_penalty": "training.ppo_kl_penalty",
    "reward_model": "training.reward_model",
    "orpo_beta": "training.orpo_beta",
    "simpo_gamma": "training.simpo_gamma",
    "cpo_alpha": "training.cpo_alpha",
    "ipo_tau": "training.ipo_tau",
    "bco_beta": "training.bco_beta",
    "loraplus_lr_ratio": "training.loraplus_lr_ratio",
    "use_dora": "training.lora.use_dora",
    "use_galore": "training.use_galore",
    "galore_rank": "training.galore_rank",
    "moe_lora": "training.moe_lora",
    "moe_aux_loss_coeff": "training.moe_aux_loss_coeff",
    "embedding_loss": "training.embedding_loss",
    "embedding_margin": "training.embedding_margin",
    "embedding_pooling": "training.embedding_pooling",
    "embedding_temperature": "training.embedding_temperature",
    "neftune_alpha": "training.neftune_alpha",
    "use_rslora": "training.lora.use_rslora",
    "backend": "backend",
}


def _set_nested_param(config_dict: dict, key: str, value) -> dict:
    """Set a nested parameter in a config dict using dot notation.

    Supports keys like: lr, lora.r, training.epochs, etc.
    Maps common short names to their full paths.
    """
    full_key = _PARAM_SHORTCUTS.get(key, key)
    parts = full_key.split(".")

    obj = config_dict
    for part in parts[:-1]:
        if part not in obj:
            obj[part] = {}
        obj = obj[part]
    obj[parts[-1]] = value

    return config_dict


def _reject_unknown_sweep_params(config_dict: dict) -> None:
    """Refuse a sweep whose parameter names no config field (#627).

    ``config_dict`` starts from a validated ``model_dump()``, so anything the
    schema cannot place got there from a ``--param`` name. Dropping it silently
    would run the whole grid with the swept knob never applied, producing arms
    that are all identical and a winner that means nothing -- so this raises
    regardless of the loader's severity switch, and carries no deadline: there
    is no partially-useful result to preserve by continuing.

    Kept out of :func:`_run_single` so it is reachable without importing the
    training stack, and so removing it fails a test rather than a review.
    """
    from soup_cli.config.unknown_keys import find_unknown_config_keys, format_unknown_keys

    unknown = find_unknown_config_keys(config_dict)
    if unknown:
        detail = format_unknown_keys(unknown, include_deadline=False)
        raise ValueError(f"sweep parameter does not match any config field: {detail}")


def _reject_staged_sweep_params(config_dict: dict) -> None:
    """Refuse a sweep whose parameter sets a staged field away from its default (#808).

    ``soup train`` refuses such a field at load (``config/loader.py``), but a
    ``--param`` value is applied after the load, to a ``model_dump()``, and would
    otherwise reach ``SoupConfig(**config_dict)`` unchecked. Follows the loader's
    ``STAGED_FIELD_SEVERITY``: under ``"warn"`` nothing is refused here either.
    """
    from soup_cli.config import loader
    from soup_cli.config.staged_fields import (
        STAGED_FIELD_REJECTION_VERSION,
        find_staged_config_fields,
    )

    if loader.STAGED_FIELD_SEVERITY != "error":
        return
    staged = find_staged_config_fields(config_dict)
    if staged:
        paths = ", ".join(item.path for item in staged)
        raise ValueError(
            f"sweep parameter sets a field that is accepted but read by nothing: {paths}; "
            f"refused as of v{STAGED_FIELD_REJECTION_VERSION}. Remove it from --param."
        )


def _run_single(base_cfg, params: dict, run_name: str, config_path: Path) -> dict:
    """Run a single training with modified parameters."""
    # Deep copy and modify config
    config_dict = base_cfg.model_dump()
    for key, val in params.items():
        _set_nested_param(config_dict, key, val)

    # Override experiment name
    config_dict["experiment_name"] = run_name

    # #3393 — the MLX trainers and unlearning write directly to the
    # configured output (see training_output_dir); they never nest under
    # experiment_name the way the other backends do. Every arm of a sweep
    # therefore shared one flat directory, and a later arm replaced the
    # earlier arm's adapters.safetensors and soup_run.json. Route the flat
    # backends through a per-arm subdirectory so each arm's layout matches
    # the output/<experiment_name> directory the other backends produce.
    if config_dict["output"] == training_output_dir(
        config_dict["output"],
        run_name,
        backend=config_dict.get("backend", ""),
        task=config_dict.get("task", ""),
    ):
        config_dict["output"] = str(Path(config_dict["output"]) / run_name)

    # Before the heavy imports, so this refusal is reachable -- and testable --
    # without the training stack. `sweep()` pre-checks the grid too; this stays
    # so a direct caller cannot bypass it.
    _reject_unknown_sweep_params(config_dict)
    _reject_staged_sweep_params(config_dict)

    from soup_cli.config.schema import SoupConfig
    from soup_cli.data.loader import (
        data_config_for_task,
        last_load_outcome,
        load_dataset,
        task_preserves_source_columns,
        validate_mlx_reward_load,
    )
    from soup_cli.experiment.tracker import ExperimentTracker
    from soup_cli.monitoring.display import TrainingDisplay
    from soup_cli.trainer.dispatch import build_trainer
    from soup_cli.utils.eval_schedule import loader_data_config, validation_notice
    from soup_cli.utils.gpu import (
        apply_quantization_guard,
        configure_mps_async_load,
        detect_device,
        get_gpu_info,
    )
    from soup_cli.utils.launcher import is_in_distributed
    from soup_cli.utils.run_provenance import (
        BaseRevision,
        base_revision_scope,
        write_run_provenance,
    )

    cfg = SoupConfig(**config_dict)

    # Detect hardware with backend awareness, as `soup train` does (#423): a mixed
    # MLX + PyTorch environment must record `mlx` for an MLX arm, not the PyTorch
    # probe's `mps`. Backend-aware probes keep each arm's record honest (#3749).
    device, device_name = detect_device(backend=cfg.backend)
    configure_mps_async_load(device)
    gpu_info = get_gpu_info(backend=cfg.backend)

    # The same quantization guard `soup train` applies (#423): bitsandbytes cannot run on a
    # CPU, so an arm that asked for 4bit/8bit there trains with none and says so. Per arm,
    # not per sweep -- `quantization` can itself be swept, so only some arms downgrade, and
    # each arm's output then says what that arm ran. Before `start_run`, which stores `cfg`.
    apply_quantization_guard(cfg, device, console)

    # Load data -- the same split `soup train` would use (#1223).
    val_notice = validation_notice(cfg)
    if val_notice:
        console.print(f"[yellow]Note:[/] {val_notice}")
    dataset = load_dataset(
        data_config_for_task(loader_data_config(cfg), cfg.task),
        preserve_source_columns=task_preserves_source_columns(cfg.task),
    )
    validate_mlx_reward_load(cfg, last_load_outcome())
    console.print(f"[dim]Loaded {len(dataset['train'])} train samples[/]")
    # #2047 -- the judge_rank cost guard, between the data load and the model load.
    from soup_cli.trainer.grpo_judge import check_judge_rank_budget

    check_judge_rank_budget(cfg, dataset)

    # Start tracking
    tracker = ExperimentTracker()
    run_id = tracker.start_run(
        config_dict=cfg.model_dump(),
        device=device,
        device_name=device_name,
        gpu_info=gpu_info,
        experiment_name=run_name,
    )

    try:
        # Build trainer — the same dispatch `soup train` uses (#1213). This used to
        # be a second, shorter chain that never grew past v0.40.0, so ten task
        # values and every `backend: mlx` config were trained as plain SFT here
        # while the tracker recorded the configured task.
        binding_supported = (
            cfg.backend == "transformers" and cfg.training.hub == "hf"
            and not is_in_distributed()
        )
        mlx_binding_reason = None
        if cfg.backend == "mlx" and cfg.training.hub == "hf":
            from soup_cli.utils.mlx import mlx_revision_binding_reason

            # Qualify the imported provider before the arm's first RoPE or model load.
            mlx_binding_reason = mlx_revision_binding_reason()
            binding_supported = mlx_binding_reason is None
        base_identity = BaseRevision(cfg.base, binding_supported=binding_supported)
        with base_revision_scope(base_identity):
            trainer_wrapper = build_trainer(cfg, device=device)
            trainer_wrapper.setup(dataset)
        tracker.record_base_revision(
            run_id, revision=base_identity.revision, source=base_identity.source,
        )
        # Train
        display = TrainingDisplay(cfg, device_name=device_name)
        with base_revision_scope(base_identity):
            result = trainer_wrapper.train(display=display, tracker=tracker, run_id=run_id)
        tracker.record_base_revision(
            run_id, revision=base_identity.revision, source=base_identity.source,
        )
        write_run_provenance(result["output_dir"], base_identity.metadata(run_id))
        if base_identity.source == "hub_commit":
            console.print(f"[dim]Base revision: {base_identity.revision} (bound Hub commit)[/]")
        elif base_identity.source == "cache_path":
            console.print("[dim]Base revision: cache-path metadata; local bytes are unverified[/]")
        elif mlx_binding_reason and base_identity.source == "unsupported_backend":
            console.print(
                f"[dim]Base revision: unknown ({mlx_binding_reason}; "
                "existing loading behavior preserved)[/]"
            )
        else:
            console.print("[dim]Base revision: unknown (existing loading behavior preserved)[/]")
        initial_loss, final_loss = stored_run_losses(result)
        tracker.finish_run(
            run_id=run_id,
            initial_loss=initial_loss,
            final_loss=final_loss,
            total_steps=result["total_steps"],
            duration_secs=result["duration_secs"],
            output_dir=result["output_dir"],
            loss_summary_kind=stored_loss_summary_kind(result),
        )
        # The sweep ranks on what the run stored: an arm that observed no loss has
        # none, and cannot win with the trainer's 0.0 placeholder.
        result["initial_loss"], result["final_loss"] = initial_loss, final_loss
        result["val_loss"] = _last_val_loss(tracker, run_id)
        result["run_id"] = run_id
        return result
    except Exception as exc:
        from soup_cli.commands.train import _describe_exception_for_tracker

        tracker.fail_run(run_id, error=_describe_exception_for_tracker(exc))
        raise


def _display_summary(results: list[dict], sweep_params: dict[str, list]):
    """Display sweep results summary table."""
    table = Table(title="Sweep Results")
    table.add_column("Run", style="bold")
    for key in sweep_params:
        table.add_column(Text(strip_control(key)))
    # A swept data setting (val_split, train, max_length, ...) can change which rows each
    # arm holds out or how they are tokenized, so the arms' validation losses would not
    # come from the same rows and cannot be ranked against each other. The replay keys
    # are the exception: replay rows are mixed into the training split only, after the
    # split (loader._finalize), so every arm still holds out the same validation rows.
    data_keys = [
        _PARAM_SHORTCUTS.get(key, key) for key in sweep_params
        if _PARAM_SHORTCUTS.get(key, key).startswith("data.")
        and not _PARAM_SHORTCUTS.get(key, key).startswith("data.replay")
    ]
    metric = "final_loss" if data_keys else _ranking_metric(results)
    show_val = any(_finite_loss(res.get("val_loss")) is not None for res in results)
    table.add_column("Final Loss", justify="right", style="green")
    if show_val:
        table.add_column("Val Loss", justify="right", style="green")
    table.add_column("Duration", justify="right")
    table.add_column("Status")

    # Sort finite completed losses first; divergent and failed rows remain visible last.
    sorted_results = sorted(results, key=lambda res: _loss_sort_key(res, metric))

    for idx, res in enumerate(sorted_results):
        diverged = res["status"] == "completed" and _is_diverged_loss(res.get("final_loss"))
        display_status = "diverged" if diverged else res["status"]
        status_style = "green" if display_status == "completed" else "red"
        param_vals = [Text(strip_control(res["params"].get(k, ""))) for k in sweep_params]
        finite_loss = _finite_loss(res.get("final_loss"))
        if diverged:
            loss_str = str(res["final_loss"])
        elif res["status"] == "completed" and finite_loss is not None:
            loss_str = f"{finite_loss:.4f}"
        else:
            loss_str = "-"
        val_loss = _finite_loss(res.get("val_loss"))
        val_str = (
            f"{val_loss:.4f}" if res["status"] == "completed" and val_loss is not None else "-"
        )
        # The star marks a ranked arm, on the column it was ranked by; a completed run
        # with no loss has no rank.
        ranked_first = idx == 0 and _loss_sort_key(res, metric)[0] == 0
        best_marker = " [bold yellow]*[/]" if ranked_first else ""
        if metric == "val_loss":
            loss_cells = [loss_str, f"{val_str}{best_marker}"]
        else:
            loss_cells = [f"{loss_str}{best_marker}"] + ([val_str] if show_val else [])
        table.add_row(
            Text(strip_control(res["name"])),
            *param_vals,
            *loss_cells,
            res.get("duration", "-"),
            f"[{status_style}]{display_status}[/]",
        )

    console.print(table)
    if any(res["status"] == "completed" for res in results):
        if metric == "val_loss":
            reason = "last validation loss (lower is better)."
        elif data_keys and show_val:
            changed = for_terminal(", ".join(data_keys))
            reason = (
                f"final training loss. The sweep changes {changed}, so the runs measured "
                "validation loss on different rows."
            )
        elif show_val:
            reason = (
                "final training loss. Not every ranked run ended with a finite "
                "validation loss."
            )
        else:
            reason = "final training loss (no run recorded a validation loss)."
        console.print(f"Ranked by: {reason}")

    # Best run
    completed = [r for r in sorted_results if _loss_sort_key(r, metric)[0] == 0]
    if completed:
        best = completed[0]
        label = "val loss" if metric == "val_loss" else "loss"
        console.print(
            f"\n[bold green]Best run:[/] {for_terminal(best['name'])} "
            f"({label}: {best[metric]:.4f})",
            emoji=False,
        )
        for key, val in best["params"].items():
            console.print(f"  {for_terminal(key)} = {for_terminal(val)}", emoji=False)
        if best.get("run_id"):
            console.print(f"\n[dim]View details: soup runs show {best['run_id']}[/]")
