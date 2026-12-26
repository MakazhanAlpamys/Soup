"""One fresh-process L2L measurement and the shared MBR campaign evidence contract."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import os
import struct
from importlib import metadata
from pathlib import Path
from typing import Any, BinaryIO, get_args

from rich.console import Console

L2L_FIELDS = ("l2l", "l2l_two_read_experts", "l2l_grouped_expert_routes")
MBR_FIELDS = ("l2l_route_preserving_mbr", "l2l_mbr_group_size", "l2l_mbr_ordered_backward")
ARMS = ("baseline", "ordered", "fused", "fused-prefetch", "decoupled", "decoupled-segmented")
SPEED_ARMS = ("ordered", "fused", "fused-prefetch")
SPEED_ORDER = (*SPEED_ARMS, *reversed(SPEED_ARMS))
SPEED_WINDOWS = ((8, 64), (8, 512))
PILOT_BLOCKS = 5
MAX_BASELINE_K = 8
ARM_CHECKS = ("suspend", "power", "foreign_reads")
EXPECTED_ALLOC_CONF = "expandable_segments:True"
TRACKED_VERSIONS = ("torch", "transformers", "peft", "bitsandbytes", "safetensors", "triton")
PEAK_KEYS = ("peak_allocated", "peak_reserved", "peak_nvml", "peak_ram")
PROJECTION_DIMS = {
    "q_proj": (2048, 3072),
    "kv_a_proj_with_mqa": (2048, 576),
    "kv_b_proj": (512, 4096),
    "o_proj": (2048, 2048),
}
MOONLIGHT_GRAD_SHAPES = {
    f"base_model.model.model.layers.{layer}.self_attn.{proj}.lora_{side}.default.weight": shape
    for layer in range(27)
    for proj, (width, output) in PROJECTION_DIMS.items()
    for side, shape in (("A", [16, width]), ("B", [output, 16]))
}
# Each entry is (candidate, sequence length, ladder, math attention).
BIT_CASES = {
    "fused-short": ("fused", 64, (1, 2, 4, 8), False),
    "fused-math": ("fused", 512, (1, 2, 4, 8), True),
    "fused-prefetch": ("fused-prefetch", 64, (2,), False),
    "decoupled": ("decoupled", 64, (2,), False),
    "decoupled-segmented": ("decoupled-segmented", 64, (2,), False),
}
Row = dict[str, Any]


def arm_runtime(arm: str) -> Row:
    gemm = "native"
    if arm in ("fused", "fused-prefetch"):
        gemm = "lt-fused"
    elif arm == "decoupled-segmented":
        gemm = "segmented"
    return {
        "expert_gemm": gemm,
        "expert_prefetch": arm == "fused-prefetch",
        "fast_row_gather": arm == "fused-prefetch",
    }


def arm_options(arm: str, *, k: int) -> Row:
    if arm == "baseline":
        return {}
    options = {"route_preserving_mbr": True, "mbr_group_size": k}
    if arm in ("decoupled", "decoupled-segmented"):
        return {**options, "mbr_decoupled_subwindow": True}
    return {**options, "mbr_ordered_backward": True}


def schema_problem(arm: str, fields: dict[str, Any]) -> str | None:
    requirements = list(L2L_FIELDS)
    if arm != "baseline":
        requirements.extend(MBR_FIELDS[:2])
    if arm in SPEED_ARMS:
        requirements.append(MBR_FIELDS[2])
    levers = arm_runtime(arm)
    gemm = levers["expert_gemm"]
    if gemm != "native":
        requirements.append("stream_expert_gemm")
    for field in requirements:
        if field not in fields:
            return f"{arm} requires training.{field}, which is absent from this Soup checkout."
    if gemm != "native" and gemm not in get_args(fields["stream_expert_gemm"].annotation):
        return f"{arm} requires training.stream_expert_gemm={gemm!r} in this Soup checkout."
    if arm == "decoupled-segmented":
        return f"{arm} is unavailable: bounded decoupled MBR requires native expert GEMM."
    return None


def runtime_problem(arm: str, step: Any, builder: Any) -> str | None:
    step_fields = inspect.signature(step).parameters
    for name in arm_options(arm, k=2):
        if name not in step_fields:
            if name == "mbr_decoupled_subwindow":
                return (
                    f"{arm} requires L2LStep.run(mbr_decoupled_subwindow=...) "
                    "from bounded decoupled MBR backward (#3461)."
                )
            return f"{arm} requires L2LStep.run({name}=...) in this Soup checkout."
    build_fields = inspect.signature(builder).parameters
    levers = arm_runtime(arm)
    for name in ("two_read_experts", "grouped_expert_routes", "expert_pool", "expert_transfer"):
        if name not in build_fields:
            return f"{arm} requires build_streamed_model({name}=...) in this Soup checkout."
    for name, required in (
        ("expert_gemm", levers["expert_gemm"] != "native"),
        ("expert_prefetch", levers["expert_prefetch"]),
        ("fast_row_gather", levers["fast_row_gather"]),
    ):
        if required and name not in build_fields:
            return f"{arm} requires build_streamed_model({name}=...) in this Soup checkout."
    return None


def require_arms(arms: list[str]) -> None:
    from soup_cli.config.schema import TrainingConfig

    for arm in arms:
        if problem := schema_problem(arm, TrainingConfig.model_fields):
            raise ValueError(problem)
    try:
        # l2l_step is not on main yet, so its first-party status would flip the sort order.
        # isort: off
        from soup_cli.utils.l2l_step import L2LStep
        from soup_cli.utils.layer_stream_runtime import build_streamed_model
        # isort: on
    except ModuleNotFoundError as exc:
        if exc.name == "soup_cli.utils.l2l_step":
            raise ValueError("This Soup checkout does not provide L2LStep.") from exc
        raise
    for arm in arms:
        if problem := runtime_problem(arm, L2LStep.run, build_streamed_model):
            raise ValueError(problem)


def parse_windows(text: str) -> tuple[tuple[int, int], ...]:
    try:
        windows = tuple(tuple(map(int, part.lower().split("x"))) for part in text.split(","))
        if all(len(window) == 2 and min(window) > 0 for window in windows):
            if len(set(windows)) == len(windows):
                return windows
            raise argparse.ArgumentTypeError("--windows requires unique windows.")
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("--windows requires comma-separated positive kxseq pairs.")


def speed_plan(
    *,
    blocks: int = PILOT_BLOCKS,
    start_block: int = 0,
    windows: tuple[tuple[int, int], ...] = SPEED_WINDOWS,
) -> list[Row]:
    runs_per_block = len(windows) * len(SPEED_ORDER)
    return [
        {
            "arm": arm,
            "k": k,
            "seq": seq,
            "block": block,
            "kind": "speed",
            "run": block * runs_per_block + window_index * len(SPEED_ORDER) + offset + 1,
        }
        for block in range(start_block, start_block + blocks)
        for window_index, (k, seq) in enumerate(windows)
        for offset, arm in enumerate(SPEED_ORDER)
    ]


def bits_plan(case: str) -> list[Row]:
    candidate, seq, ladder, math_attention = BIT_CASES[case]
    return [
        {
            "arm": arm,
            "k": k,
            "seq": seq,
            "block": 0,
            "kind": "bits",
            "run": position * 2 + offset + 1,
            "attention": "math" if math_attention else "default",
        }
        for position, k in enumerate(ladder)
        for offset, arm in enumerate(("baseline", candidate))
    ]


def trajectory_plan(*, steps: int, k: int, seq: int) -> list[Row]:
    return [
        {"arm": arm, "k": k, "seq": seq, "block": 0, "kind": "trajectory", "run": run, "step": step}
        for run, arm in enumerate(("baseline", "fused-prefetch"), start=1)
        for step in range(steps)
    ]


def number(value: Any) -> bool:
    if type(value) not in (float, int):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def is_hex(value: Any, length: int = 64) -> bool:
    return isinstance(value, str) and len(value) == length and set(value) <= set("0123456789abcdef")


def read_jsonl(path: Path) -> list[Row]:
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        raise ValueError(f"{path.name}: the last record has no newline")
    rows = [json.loads(line) for line in text.splitlines()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{path.name}: expected JSON objects")
    return rows


def append_jsonl(path: Path, row: Row, *, durable: bool = False) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, allow_nan=False) + "\n")
        if durable:
            file.flush()
            os.fsync(file.fileno())


def read_dataset_shas(path: Path) -> dict[int, str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or not data
        or any(
            not key.isascii() or not key.isdecimal() or key.startswith("0") or not is_hex(value)
            for key, value in data.items()
        )
    ):
        raise ValueError("--dataset-shas must map positive sequence lengths to SHA-256 digests.")
    return {int(key): value for key, value in data.items()}


def campaign_identity(args: argparse.Namespace) -> str:
    paths = {name: os.path.realpath(getattr(args, name)) for name in ("source", "cache", "dataset")}
    recipe = {
        **paths,
        "tokenizer": os.path.realpath(args.tokenizer or args.source),
        "steps": args.steps,
        "dataset_shas": args.dataset_shas,
        "device": args.device,
        "lora_rank": 16,
        "lora_targets": tuple(PROJECTION_DIMS),
    }
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def mbpp_records(rows: list[Row], tokenizer: Any, *, seq: int) -> tuple[list[list[int]], str]:
    if not rows or any(
        not isinstance(row.get("text"), str) or not isinstance(row.get("code"), str) for row in rows
    ):
        raise ValueError("--dataset must contain MBPP JSONL objects with text and code strings.")
    pad = int(tokenizer.eos_token_id or 0)
    input_ids = []
    for row in rows:
        text = f"{row['text'].strip()}\n{row['code'].strip()}"
        ids = list(tokenizer(text, add_special_tokens=True)["input_ids"])[:seq]
        input_ids.append(ids + [pad] * (seq - len(ids)))
    digest = hashlib.sha256(json.dumps({"seq": seq, "ids": input_ids}).encode()).hexdigest()
    return input_ids, digest


def grad_digest(grads: dict[str, list[float]]) -> str:
    encoded = json.dumps(
        {name: [float(v).hex() for v in values] for name, values in sorted(grads.items())}
    )
    return hashlib.sha256(encoded.encode()).hexdigest()


def tensor_file_name(arm: str, k: int, seq: int) -> str:
    return f"{arm}-k{k}-s{seq}.pt"


def contained_tensor(folder: Path, name: str) -> Path | None:
    root = os.path.realpath(folder)
    path = os.path.realpath(folder / name)
    try:
        if os.path.commonpath((root, path)) == root and os.path.isfile(path):
            return Path(path)
    except ValueError:
        pass
    return None


def save_bit_tensors(path: Path | BinaryIO, *, losses: Any, grads: dict[str, Any]) -> None:
    import torch

    torch.save(
        {
            "loss": torch.tensor([float(loss) for loss in losses], dtype=torch.float64),
            "grads": {name: grad.detach().float().cpu() for name, grad in grads.items()},
        },
        path,
    )


def flat_values(tensors: dict[str, Any]) -> dict[str, list[float]]:
    return {
        name: tensor.detach().float().flatten().cpu().tolist() for name, tensor in tensors.items()
    }


def payload_report(payload: Row, *, shapes: dict, k: int, row: Row) -> Row:
    import torch

    grads = payload.get("grads")
    grads = grads if isinstance(grads, dict) else {}
    loss = payload.get("loss")
    missing, extra = set(shapes) - set(grads), set(grads) - set(shapes)
    invalid = sorted(
        name
        for name in set(shapes) & set(grads)
        if not (
            isinstance(grads[name], torch.Tensor)
            and tuple(grads[name].shape) == tuple(shapes[name])
            and grads[name].dtype == torch.float32
            and grads[name].layout == torch.strided
            and bool(torch.isfinite(grads[name]).all())
        )
    )
    reasons = []
    if not shapes:
        reasons.append("no_expected_grads")
    elif missing or extra or invalid:
        reasons.append("invalid_gradient_coverage")
    elif grad_digest(flat_values(grads)) != row.get("grad_sha256"):
        reasons.append("row_gradient_digest_mismatch")
    if not (
        isinstance(loss, torch.Tensor)
        and loss.shape == (k,)
        and loss.dtype == torch.float64
        and loss.layout == torch.strided
        and bool(torch.isfinite(loss).all())
    ):
        reasons.append("invalid_loss_tensor")
    elif not number(row.get("loss")) or sum(loss.tolist()) != row["loss"]:
        reasons.append("row_loss_mismatch")
    return {
        "reasons": reasons,
        "missing": sorted(missing),
        "unexpected": sorted(map(str, extra)),
        "invalid": invalid,
    }


def trajectory_step(optimizer: Any, step: int, losses: Any, params: dict[str, Any]) -> Row:
    optimizer.step()
    loss = sum(float(value) for value in losses)
    if not number(loss):
        raise ValueError(f"Step {step}: non-finite loss.")
    weights = flat_values(params)
    if not weights or any(not all(map(number, values)) for values in weights.values()):
        raise ValueError(f"Step {step}: missing or non-finite trainable weights.")
    return {
        "step": step,
        "loss": loss,
        "loss_hex": struct.pack("<d", loss).hex(),
        "weight_sha256": grad_digest(weights),
    }


def trajectory_payload_ok(row: Row) -> bool:
    loss, loss_hex = row.get("loss"), row.get("loss_hex")
    return (
        number(loss)
        and is_hex(loss_hex, 16)
        and struct.pack("<d", loss).hex() == loss_hex
        and is_hex(row.get("weight_sha256"))
    )


def trajectory_verdict(rows: list[Row], plan: list[Row]) -> Row:
    def refused(reason: str) -> Row:
        return {"verdict": None, "reason": reason, "steps": {}, "first_difference": None}

    keys = ("arm", "step", "k", "seq", "run", "kind")
    if (
        not rows
        or any(type(row.get("step")) is not int for row in rows)
        or (
            [{key: row.get(key) for key in keys} for row in rows]
            != [{key: item[key] for key in keys} for item in plan]
        )
    ):
        return refused("rows do not match the trajectory plan")
    first = rows[0]
    if (
        not isinstance(first.get("campaign_id"), str)
        or not first["campaign_id"]
        or not is_hex(first.get("dataset_sha256"))
        or any(
            any(row.get(key) != first[key] for key in ("campaign_id", "dataset_sha256"))
            for row in rows
        )
    ):
        return refused("trajectory campaign or dataset identity differs or is missing")
    if any(row.get("status") != "ok" or row.get("outcome") != "ok" for row in rows):
        return refused("trajectory includes an unsuccessful row")
    if any(not trajectory_payload_ok(row) for row in rows):
        return refused("trajectory includes an invalid payload")
    by_key = {(row["arm"], row["step"]): row for row in rows}
    steps = {
        step: "equal"
        if all(
            by_key["baseline", step][key] == by_key["fused-prefetch", step][key]
            for key in ("loss_hex", "weight_sha256")
        )
        else "differs"
        for step in range(len(plan) // 2)
    }
    first_difference = next((step for step, verdict in steps.items() if verdict == "differs"), None)
    return {
        "verdict": "equal" if first_difference is None else "differs",
        "steps": steps,
        "first_difference": first_difference,
    }


def check_child(
    item: Row,
    returncode: int,
    stdout: str,
    stderr: str,
    identity: str,
    dataset_sha: str,
) -> tuple[Row, str | None]:
    if returncode:
        return {}, f"child exited {returncode}: {stderr.strip()[-300:]}"
    try:
        child = json.loads(
            next(line for line in reversed(stdout.splitlines()) if line.startswith("{"))
        )
    except (StopIteration, ValueError):
        return {}, "child did not return a JSON row"
    if not isinstance(child, dict):
        return {}, "child did not return a JSON row"
    planned = {key: item[key] for key in ("arm", "k", "seq", "kind")}
    planned["attention"] = item.get("attention", "default")
    planned["mode"] = "normal" if item["kind"] == "speed" else "deterministic"
    if any(child.get(key) != value for key, value in planned.items()) or any(
        type(child[key]) is not int for key in ("k", "seq")
    ):
        return {}, "child row does not match the plan"
    if child.get("campaign_id") != identity:
        return {}, "child row has a different campaign_id"
    if child.get("status") != "ok":
        return child, str(child.get("error") or "child status is not ok")
    if child.get("dataset_sha256") != dataset_sha:
        return {}, "child row has a different dataset_sha256"
    if child.get("levers") != arm_runtime(item["arm"]):
        return {}, "child row has a different lever configuration"
    return child, None


def add_inputs(parser: argparse.ArgumentParser, *, default_steps: int = 4) -> None:
    for name in ("source", "cache", "dataset", "dataset-shas", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--steps", type=int, default=default_steps)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")


def validate_inputs(args: argparse.Namespace, sequences: set[int]) -> None:
    if args.steps < 2:
        raise ValueError("--steps must be at least 2 for one warm-up and one measured step.")
    args.dataset_shas_file = args.dataset_shas
    args.dataset_shas = read_dataset_shas(args.dataset_shas_file)
    if missing := sequences - set(args.dataset_shas):
        raise ValueError(f"--dataset-shas is missing sequence lengths {sorted(missing)}.")
    for name in ("source", "cache", "tokenizer"):
        path = getattr(args, name)
        if path is not None and not path.is_dir():
            raise ValueError(f"--{name} must be a local directory.")
    if not args.dataset.is_file():
        raise ValueError("--dataset must be a local JSONL file.")
    args.identity = campaign_identity(args)


def environment_record(device: str) -> Row:
    import subprocess

    import torch

    def version(name: str) -> str | None:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return None

    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).absolute().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        git_sha = None
    return {
        "versions": {name: version(name) for name in TRACKED_VERSIONS},
        "alloc_conf": os.environ.get("PYTORCH_ALLOC_CONF")
        or os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "git_sha": git_sha,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch_cuda": torch.version.cuda,
    }


def _host_read_bytes() -> int | None:
    try:
        for line in Path("/proc/self/io").read_text(encoding="ascii").splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except (OSError, ValueError):
        pass
    return None


def run_one(args: argparse.Namespace) -> Row:
    import statistics
    import time

    if args.kind != "speed":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    # l2l_step is not on main yet, so its first-party status would flip the sort order.
    # isort: off
    import torch
    from peft import LoraConfig, TaskType
    from transformers import AutoTokenizer

    from soup_cli.utils.l2l_activations import ActivationStore
    from soup_cli.utils.l2l_step import L2LStep, capture_layer_call, label_tokens
    # isort: on
    from soup_cli.utils.layer_shard import read_shard_index
    from soup_cli.utils.layer_stream_runtime import build_streamed_model

    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        raise ValueError("This measurement requires CUDA.")
    if args.kind != "speed":
        torch.use_deterministic_algorithms(True, warn_only=args.kind == "bits")
    if args.attention == "math":
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.source, local_files_only=True)
    tokens, digest = mbpp_records(read_jsonl(args.dataset), tokenizer, seq=args.seq)
    if digest != args.dataset_shas[args.seq]:
        raise ValueError(f"Tokenized dataset SHA-256 differs at sequence length {args.seq}.")

    levers = arm_runtime(args.arm)
    row = {
        "arm": args.arm,
        "k": args.k,
        "seq": args.seq,
        "kind": args.kind,
        "levers": levers,
        "mode": "normal" if args.kind == "speed" else "deterministic",
        "attention": args.attention,
        "campaign_id": args.identity,
        "dataset_sha256": digest,
        "environment": environment_record(args.device),
    }
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    try:
        index = read_shard_index(str(args.cache))
        if index.expert_layout != "per_expert":
            raise ValueError("--cache must be a per-expert shard cache.")
        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            bias="none",
            target_modules=list(PROJECTION_DIMS),
            task_type=TaskType.CAUSAL_LM,
        )
        options = {
            key: value
            for key, value in levers.items()
            if key in inspect.signature(build_streamed_model).parameters
        }
        model, runtime = build_streamed_model(
            model_id=str(args.source),
            shard_dir=str(args.cache),
            index=index,
            lora_config=lora,
            device=args.device,
            dtype="bfloat16" if cuda else "float32",
            buffers=2,
            pin=False,
            seed=0,
            quant="nf4" if cuda else "none",
            double_quant=False,
            tier="ram",
            read_ahead=1,
            two_read_experts=True,
            grouped_expert_routes=True,
            expert_pool=True,
            expert_transfer="packed" if cuda else "sync",
            **options,
        )
        try:
            model.train()
            ids = [
                torch.tensor([tokens[pos % len(tokens)]], device=args.device)
                for pos in range(args.k)
            ]
            stepper = L2LStep(model, runtime, capture_layer_call(model, ids[0]))
            store = ActivationStore(
                n_layers=len(stepper.layers),
                k=args.k,
                chunk_shape=(1, args.seq, int(stepper.causal.config.hidden_size)),
                dtype=torch.bfloat16 if cuda else torch.float32,
                device=args.device,
                pin=cuda,
            )
            params = {
                name: param for name, param in model.named_parameters() if param.requires_grad
            }
            if not params or (
                args.kind in ("bits", "trajectory")
                and {name: list(param.shape) for name, param in params.items()}
                != MOONLIGHT_GRAD_SHAPES
            ):
                raise ValueError("Trainable parameters do not match the Moonlight LoRA manifest.")
            optimizer = None
            if args.kind == "trajectory":
                optimizer = torch.optim.AdamW(list(params.values()), lr=1e-4, betas=(0.9, 0.999))
            times, trajectory = [], []
            for step in range(args.steps):
                for param in params.values():
                    param.grad = None
                if cuda:
                    torch.cuda.synchronize()
                started = time.perf_counter()
                losses = stepper.run(
                    ids,
                    store,
                    n_items=label_tokens(ids),
                    labels=[item.clone() for item in ids],
                    **arm_options(args.arm, k=args.k),
                )
                if cuda:
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - started)
                if optimizer is not None:
                    trajectory.append(trajectory_step(optimizer, step, losses, params))
            loss = sum(float(value) for value in losses)
            if not number(loss):
                raise ValueError("Measured loss is non-finite.")
            row.update(
                status="ok",
                loss=loss,
                step_seconds=statistics.median(times[1:]),
                all_step_seconds=times,
            )
            if args.kind == "bits":
                grads = {
                    name: param.grad for name, param in params.items() if param.grad is not None
                }
                row["grad_sha256"] = grad_digest(flat_values(grads))
                name = tensor_file_name(args.arm, args.k, args.seq)
                tensor_dir = args.out / "tensors"
                tensor_dir.mkdir(exist_ok=True)
                with (tensor_dir / name).open("xb") as file:
                    save_bit_tensors(file, losses=losses, grads=grads)
                row["tensor_file"] = name
            if optimizer is not None:
                row["trajectory"] = trajectory
        finally:
            runtime.close()
    except torch.OutOfMemoryError as exc:
        row.update(status="oom", error=str(exc))
    row["peak_allocated"] = torch.cuda.max_memory_allocated() if cuda else None
    row["peak_reserved"] = torch.cuda.max_memory_reserved() if cuda else None
    if Path("/proc/self/io").is_file():
        row["host_read_bytes"] = _host_read_bytes()
    if os.name == "posix":
        import resource
        import sys

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        row["peak_ram"] = rss if sys.platform == "darwin" else rss * 1024
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--kind", choices=("speed", "bits", "trajectory"), required=True)
    parser.add_argument("--attention", choices=("default", "math"), default="default")
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--seq", type=int, required=True)
    args = parser.parse_args(argv)
    try:
        if args.k < 1 or args.seq < 2 or (args.arm == "baseline" and args.k > MAX_BASELINE_K):
            raise ValueError("Expected --k >= 1, --seq >= 2, and baseline --k <= 8.")
        require_arms([args.arm])
        validate_inputs(args, {args.seq})
        Console(color_system=None).print_json(
            data=run_one(args),
            indent=None,
            highlight=False,
            allow_nan=False,
        )
    except (ValueError, OSError) as exc:
        Console(stderr=True).print(str(exc), markup=False, highlight=False, soft_wrap=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
