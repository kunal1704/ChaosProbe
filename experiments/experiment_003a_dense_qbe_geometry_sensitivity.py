"""Experiment 003A: dense Q-B-E geometry sensitivity audit.

This experiment tests whether representation-level ChaosProbe geometry effects
persist across a dense grid of initial condition (Q), threshold (B), and epsilon
(E) settings. It does not change descriptors, train downstream classifiers,
generate text, or evaluate safety/robustness behavior.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chaosprobe.descriptors import channel_view, compute_descriptors
from chaosprobe.embeddings import get_token_embeddings
from chaosprobe.metrics import anisotropy, mean_cosine_similarity
from chaosprobe.trajectory import generate_skew_tent_trajectory, normalize_to_unit_interval


PROMPT_PATH = Path(__file__).with_name("prompts_001.json")
DEFAULT_OUTPUT_DIR = Path("outputs") / "experiment_003a_dense_qbe_geometry_sensitivity"
CONTROL_BASELINES = ["shuffled_trajectory", "random_trajectory"]
METRICS = ["anisotropy_channel", "mean_cosine_similarity"]
PRIMARY_CHANNELS = [0, 3]
CAVEAT = (
    "This is a dense Q-B-E sensitivity audit of representation-level geometry "
    "only. It does not evaluate downstream LLM performance, generation quality, "
    "robustness to attacks, safety, jailbreak detection, or prompt-injection "
    "detection."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ChaosProbe Experiment 003A.")
    parser.add_argument("--models", nargs="+", default=["gpt2"], choices=["gpt2", "distilgpt2"])
    parser.add_argument("--q-start", type=float, default=0.01)
    parser.add_argument("--q-stop", type=float, default=1.00)
    parser.add_argument("--q-step", type=float, default=0.05)
    parser.add_argument("--b-start", type=float, default=0.01)
    parser.add_argument("--b-stop", type=float, default=0.50)
    parser.add_argument("--b-step", type=float, default=0.05)
    parser.add_argument("--epsilon-start", type=float, default=0.01)
    parser.add_argument("--epsilon-stop", type=float, default=0.50)
    parser.add_argument("--epsilon-step", type=float, default=0.05)
    parser.add_argument("--q-values", nargs="*", type=float, default=None)
    parser.add_argument("--b-values", nargs="*", type=float, default=None)
    parser.add_argument("--epsilon-values", nargs="*", type=float, default=None)
    parser.add_argument("--trajectory-len", type=int, default=1000)
    parser.add_argument(
        "--normalization",
        default="global",
        choices=["global"],
        help="Fixed global min-max normalization over each prompt embedding matrix.",
    )
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--max-configs", type=int, default=0)
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def dense_range(start: float, stop: float, step: float) -> list[float]:
    """Build a rounded positive dense range without floating-point artifacts."""

    if start <= 0 or stop <= 0:
        raise ValueError("range start and stop must be greater than 0")
    if step <= 0:
        raise ValueError("range step must be greater than 0")
    values = []
    current = start
    while current <= stop + 1e-12:
        values.append(round(current, 10))
        current += step
    return values


def resolve_grid_values(
    explicit_values: list[float] | None,
    start: float,
    stop: float,
    step: float,
    name: str,
) -> list[float]:
    """Use explicit grid values when supplied, otherwise build a dense range."""

    values = dense_range(start, stop, step) if explicit_values is None else explicit_values
    if not values:
        raise ValueError(f"{name} grid must contain at least one value")
    rounded = [round(float(value), 10) for value in values]
    if any(value <= 0 or value >= 1 for value in rounded):
        raise ValueError(f"{name} values must satisfy 0 < value < 1")
    return rounded


def build_parameter_grid(
    q_values: list[float],
    b_values: list[float],
    epsilon_values: list[float],
) -> list[dict[str, float]]:
    """Build the Cartesian Q-B-E grid."""

    return [
        {"q": q, "b": b, "epsilon": epsilon}
        for q in q_values
        for b in b_values
        for epsilon in epsilon_values
    ]


def apply_max_configs(
    grid: list[dict[str, float]],
    max_configs: int,
) -> list[dict[str, float]]:
    """Return the full grid or a deterministic prefix for debugging runs."""

    if max_configs < 0:
        raise ValueError("max_configs must be greater than or equal to 0")
    if max_configs == 0:
        return grid
    return grid[:max_configs]


def selected_channels(primary_only: bool) -> list[int]:
    """Return descriptor channels needed for the current runtime mode."""

    return PRIMARY_CHANNELS if primary_only else [0, 1, 2, 3]


def required_metric_keys(primary_only: bool) -> set[tuple[str, int, str]]:
    """Build the method/channel/metric keys required for a complete config."""

    return {
        (method, channel, metric)
        for method in ["chaos", *CONTROL_BASELINES]
        for channel in selected_channels(primary_only)
        for metric in METRICS
    }


def completed_configuration_indices(
    rows: list[dict[str, Any]],
    primary_only: bool,
) -> set[int]:
    """Return configuration indices that have all required aggregate rows."""

    required = required_metric_keys(primary_only)
    grouped: dict[int, set[tuple[str, int, str]]] = {}
    for row in rows:
        index = int(row["configuration_index"])
        key = (row["method"], int(row["channel"]), row["metric"])
        grouped.setdefault(index, set()).add(key)
    return {index for index, keys in grouped.items() if required.issubset(keys)}


def filter_metric_rows_for_run(
    rows: list[dict[str, Any]],
    allowed_config_indices: set[int],
    primary_only: bool,
) -> list[dict[str, Any]]:
    """Keep only rows relevant to the current grid and runtime mode."""

    required = required_metric_keys(primary_only)
    return [
        row for row in rows
        if int(row["configuration_index"]) in allowed_config_indices
        and (row["method"], int(row["channel"]), row["metric"]) in required
    ]


def replace_configuration_rows(
    existing_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    configuration_index: int,
) -> list[dict[str, Any]]:
    """Replace one configuration's checkpoint rows without duplicating data."""

    merged = [
        row for row in existing_rows
        if int(row["configuration_index"]) != int(configuration_index)
    ]
    merged.extend(new_rows)
    return sorted(
        merged,
        key=lambda row: (
            int(row["configuration_index"]),
            row["method"],
            int(row["channel"]),
            row["metric"],
        ),
    )


def load_per_configuration_metrics(path: Path) -> list[dict[str, Any]]:
    """Load checkpointed per-configuration metrics if they exist."""

    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"{path} must contain a list of metric rows")
    return payload


def load_prompts(path: Path = PROMPT_PATH) -> list[dict[str, str]]:
    """Load static neutral prompts."""

    with path.open("r", encoding="utf-8") as handle:
        prompts = json.load(handle)
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("prompts file must contain a non-empty list")
    return prompts


def select_prompts(
    prompts: list[dict[str, str]],
    max_prompts: int,
) -> list[dict[str, str]]:
    """Use all prompts when max_prompts is 0, otherwise a deterministic prefix."""

    if max_prompts < 0:
        raise ValueError("max_prompts must be greater than or equal to 0")
    if max_prompts == 0:
        return prompts
    return prompts[:max_prompts]


def metric_values_for_descriptors(
    normalized: np.ndarray,
    descriptors: np.ndarray,
    primary_only: bool = False,
) -> list[dict[str, float | int | str]]:
    """Compute requested metrics for each descriptor channel for one prompt."""

    rows = []
    for channel in selected_channels(primary_only):
        descriptor_channel = channel_view(descriptors, channel)
        rows.append(
            {
                "channel": int(channel),
                "metric": "anisotropy_channel",
                "value": anisotropy(descriptor_channel),
            }
        )
        rows.append(
            {
                "channel": int(channel),
                "metric": "mean_cosine_similarity",
                "value": mean_cosine_similarity(normalized, descriptor_channel),
            }
        )
    return rows


def aggregate_metric_values(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Aggregate prompt-level metric values for one configuration."""

    grouped: dict[tuple[str, int, str], list[float]] = {}
    for row in rows:
        key = (row["method"], int(row["channel"]), row["metric"])
        grouped.setdefault(key, []).append(float(row["value"]))

    aggregates = []
    for (method, channel, metric), values in sorted(grouped.items()):
        array = np.asarray(values, dtype=np.float64)
        aggregates.append(
            {
                "method": method,
                "channel": int(channel),
                "metric": metric,
                "mean": float(np.mean(array)),
                "std": float(np.std(array)),
                "prompt_count": int(array.size),
            }
        )
    return aggregates


def compute_configuration_metrics(
    normalized_matrices: list[np.ndarray],
    q: float,
    b: float,
    epsilon: float,
    trajectory_len: int,
    seed: int,
    primary_only: bool = False,
) -> list[dict[str, Any]]:
    """Compute method/channel/metric aggregates for one Q-B-E configuration."""

    trajectory = generate_skew_tent_trajectory(q, b, trajectory_len)
    shuffled_trajectory = trajectory.copy()
    shuffle_rng = np.random.default_rng(seed)
    shuffle_rng.shuffle(shuffled_trajectory)
    random_rng = np.random.default_rng(seed)
    random_trajectory = random_rng.uniform(0.0, 1.0, size=trajectory_len).astype(np.float64)

    prompt_metric_rows = []
    for normalized in normalized_matrices:
        descriptors_by_method = {
            "chaos": compute_descriptors(normalized, trajectory, epsilon, b),
            "shuffled_trajectory": compute_descriptors(
                normalized,
                shuffled_trajectory,
                epsilon,
                b,
            ),
            "random_trajectory": compute_descriptors(
                normalized,
                random_trajectory,
                epsilon,
                b,
            ),
        }
        for method, descriptors in descriptors_by_method.items():
            for metric_row in metric_values_for_descriptors(
                normalized,
                descriptors,
                primary_only=primary_only,
            ):
                prompt_metric_rows.append({"method": method, **metric_row})

    return aggregate_metric_values(prompt_metric_rows)


def add_configuration_metadata(
    model: str,
    config_index: int,
    q: float,
    b: float,
    epsilon: float,
    aggregates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach model and parameter metadata to aggregate metric rows."""

    return [
        {
            "model": model,
            "configuration_index": int(config_index),
            "q": float(q),
            "b": float(b),
            "epsilon": float(epsilon),
            **row,
        }
        for row in aggregates
    ]


def compute_delta_rows(
    per_configuration_metrics: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute chaos-minus-control deltas for every configuration and channel."""

    grouped = {
        (
            row["model"],
            row["configuration_index"],
            row["channel"],
            row["metric"],
            row["method"],
        ): row
        for row in per_configuration_metrics
    }
    delta_rows = []
    for row in per_configuration_metrics:
        if row["method"] != "chaos":
            continue
        for control in CONTROL_BASELINES:
            control_row = grouped.get(
                (
                    row["model"],
                    row["configuration_index"],
                    row["channel"],
                    row["metric"],
                    control,
                )
            )
            if control_row is None:
                continue
            delta_rows.append(
                {
                    "model": row["model"],
                    "configuration_index": row["configuration_index"],
                    "q": row["q"],
                    "b": row["b"],
                    "epsilon": row["epsilon"],
                    "channel": row["channel"],
                    "metric": row["metric"],
                    "control_baseline": control,
                    "chaos_mean": row["mean"],
                    "control_mean": control_row["mean"],
                    "delta": float(row["mean"] - control_row["mean"]),
                }
            )
    return delta_rows


def summarize_sensitivity(delta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize delta distributions by model/channel/metric/control."""

    grouped: dict[tuple[str, int, str, str], list[float]] = {}
    for row in delta_rows:
        key = (
            row["model"],
            int(row["channel"]),
            row["metric"],
            row["control_baseline"],
        )
        grouped.setdefault(key, []).append(float(row["delta"]))

    summaries = []
    for (model, channel, metric, control), values in sorted(grouped.items()):
        array = np.asarray(values, dtype=np.float64)
        fraction_negative = float(np.mean(array < 0))
        q25, q75 = np.percentile(array, [25, 75])
        summaries.append(
            {
                "model": model,
                "channel": int(channel),
                "metric": metric,
                "control_baseline": control,
                "total_configurations": int(array.size),
                "fraction_negative_delta": fraction_negative,
                "mean_delta": float(np.mean(array)),
                "std_delta": float(np.std(array)),
                "median_delta": float(np.median(array)),
                "q25_delta": float(q25),
                "q75_delta": float(q75),
                "min_delta": float(np.min(array)),
                "max_delta": float(np.max(array)),
                "robust_effect": bool(fraction_negative >= 0.80),
            }
        )
    return summaries


def select_primary_sensitivity_rows(
    sensitivity_summary: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select rows for the primary sensitivity Markdown table."""

    return [
        row for row in sensitivity_summary
        if row["channel"] in PRIMARY_CHANNELS
        and row["metric"] in METRICS
        and row["control_baseline"] in CONTROL_BASELINES
    ]


def best_worst_configurations(delta_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the most negative and most positive configuration per group."""

    grouped: dict[tuple[str, int, str, str], list[dict[str, Any]]] = {}
    for row in delta_rows:
        key = (
            row["model"],
            int(row["channel"]),
            row["metric"],
            row["control_baseline"],
        )
        grouped.setdefault(key, []).append(row)

    results = []
    for (model, channel, metric, control), rows in sorted(grouped.items()):
        best = min(rows, key=lambda row: row["delta"])
        worst = max(rows, key=lambda row: row["delta"])
        results.append(
            {
                "model": model,
                "channel": int(channel),
                "metric": metric,
                "control_baseline": control,
                "best_configuration": compact_configuration(best),
                "worst_configuration": compact_configuration(worst),
            }
        )
    return results


def compact_configuration(row: dict[str, Any]) -> dict[str, float | int]:
    """Return compact Q-B-E and delta information for best/worst rows."""

    return {
        "configuration_index": int(row["configuration_index"]),
        "q": float(row["q"]),
        "b": float(row["b"]),
        "epsilon": float(row["epsilon"]),
        "delta": float(row["delta"]),
    }


def write_primary_sensitivity_table(
    path: Path,
    sensitivity_summary: list[dict[str, Any]],
    include_model: bool = False,
) -> None:
    """Write the primary sensitivity Markdown table."""

    rows = sorted(
        select_primary_sensitivity_rows(sensitivity_summary),
        key=lambda row: (
            row["model"] if include_model else "",
            row["channel"],
            row["metric"],
            row["control_baseline"],
        ),
    )
    headers = [
        "channel",
        "metric",
        "control_baseline",
        "total_configurations",
        "fraction_negative_delta",
        "mean_delta",
        "median_delta",
        "q25_delta",
        "q75_delta",
        "min_delta",
        "max_delta",
        "robust_effect",
    ]
    alignments = ["---:", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"]
    if include_model:
        headers.insert(0, "model")
        alignments.insert(0, "---")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in rows:
        values = [
            str(row["channel"]),
            row["metric"],
            row["control_baseline"],
            str(row["total_configurations"]),
            format_number(row["fraction_negative_delta"]),
            format_number(row["mean_delta"]),
            format_number(row["median_delta"]),
            format_number(row["q25_delta"]),
            format_number(row["q75_delta"]),
            format_number(row["min_delta"]),
            format_number(row["max_delta"]),
            str(bool(row["robust_effect"])),
        ]
        if include_model:
            values.insert(0, row["model"])
        lines.append("| " + " | ".join(values) + " |")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary_markdown(
    path: Path,
    model: str,
    config: dict[str, Any],
    primary_table: str,
    best_worst: list[dict[str, Any]],
) -> None:
    """Write a model-level Experiment 003A Markdown summary."""

    selected_best_worst = [
        row for row in best_worst
        if row["channel"] in [0, 3]
        and row["metric"] == "anisotropy_channel"
        and row["control_baseline"] in CONTROL_BASELINES
    ]
    lines = [
        "# Experiment 003A Dense Q-B-E Geometry Sensitivity Audit",
        "",
        "## Model",
        f"- {model}",
        "",
        "## Fixed constants",
        f"- trajectory_len: {config['trajectory_len']}",
        f"- normalization: {config['normalization']}",
        f"- primary_only: {config['primary_only']}",
        f"- resume: {config['resume']}",
        "",
        "## Dense Q-B-E grid",
        f"- Q values: {config['q_values']}",
        f"- B values: {config['b_values']}",
        f"- E values: {config['epsilon_values']}",
        f"- total grid configurations: {config['total_grid_configurations']}",
        f"- configurations used: {config['configurations_used']}",
        f"- max_configs: {config['max_configs']}",
        "",
        "## Primary sensitivity table",
        primary_table.strip(),
        "",
        "## Best/worst configurations",
    ]
    for row in selected_best_worst:
        lines.append(
            (
                f"- channel {row['channel']} {row['metric']} vs "
                f"{row['control_baseline']}: best={row['best_configuration']}, "
                f"worst={row['worst_configuration']}"
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation guide",
            "- Negative anisotropy delta means ChaosProbe has lower anisotropy than the control.",
            "- Negative mean cosine similarity delta means ChaosProbe is less similar to original embedding geometry than the control.",
            "- robust_effect means fraction_negative_delta >= 0.80.",
            "",
            "## Caveat",
            CAVEAT,
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_combined_summary(path: Path, model_dirs: list[Path]) -> None:
    """Write a compact combined summary index."""

    lines = [
        "# Experiment 003A Combined Summary",
        "",
        "Model-level outputs were written for:",
    ]
    for model_dir in model_dirs:
        lines.append(f"- {model_dir.name}: `{model_dir / 'summary.md'}`")
    lines.extend(["", "## Caveat", CAVEAT, ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def build_config(
    model: str,
    prompts: list[dict[str, str]],
    max_prompts: int,
    q_values: list[float],
    b_values: list[float],
    epsilon_values: list[float],
    total_grid_configurations: int,
    configurations_used: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Build JSON-serializable model-level configuration."""

    return {
        "experiment_id": "experiment_003a_dense_qbe_geometry_sensitivity",
        "model": model,
        "prompt_count": len(prompts),
        "max_prompts": int(max_prompts),
        "prompt_subset": "all" if max_prompts == 0 else "first_n",
        "primary_only": bool(args.primary_only),
        "resume": bool(args.resume),
        "max_configs": int(args.max_configs),
        "q_values": q_values,
        "b_values": b_values,
        "epsilon_values": epsilon_values,
        "trajectory_len": int(args.trajectory_len),
        "normalization": args.normalization,
        "total_grid_configurations": int(total_grid_configurations),
        "configurations_used": int(configurations_used),
        "total_configurations": int(configurations_used),
        "seed": int(args.seed),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": CAVEAT,
    }


def format_duration(seconds: float) -> str:
    """Format elapsed/remaining seconds for lightweight progress logs."""

    seconds = max(0.0, float(seconds))
    minutes, remaining_seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {remaining_seconds}s"
    if minutes:
        return f"{minutes}m {remaining_seconds}s"
    return f"{remaining_seconds}s"


def run_model(
    model: str,
    prompts: list[dict[str, str]],
    grid: list[dict[str, float]],
    q_values: list[float],
    b_values: list[float],
    epsilon_values: list[float],
    total_grid_configurations: int,
    args: argparse.Namespace,
) -> tuple[Path, list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Experiment 003A for one model."""

    output_dir = args.output_dir / model
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "per_configuration_metrics.json"
    allowed_config_indices = set(range(1, len(grid) + 1))
    print(f"model={model}")

    embeddings = get_token_embeddings(
        [prompt["text"] for prompt in prompts],
        model_name=model,
        layer="input",
        device="cpu",
    )
    normalized_matrices = [
        normalize_to_unit_interval(item["embedding"])
        for item in embeddings["items"]
    ]

    config_payload = build_config(
        model,
        prompts,
        args.max_prompts,
        q_values,
        b_values,
        epsilon_values,
        total_grid_configurations,
        len(grid),
        args,
    )
    write_json(output_dir / "config.json", config_payload)

    per_configuration_metrics: list[dict[str, Any]] = []
    if args.resume:
        existing_rows = load_per_configuration_metrics(metrics_path)
        per_configuration_metrics = filter_metric_rows_for_run(
            existing_rows,
            allowed_config_indices,
            primary_only=args.primary_only,
        )
        print(f"resume=true; loaded {len(per_configuration_metrics)} relevant checkpoint rows")

    completed = completed_configuration_indices(
        per_configuration_metrics,
        primary_only=args.primary_only,
    )
    total = len(grid)
    run_start = time.perf_counter()
    computed_count = 0
    for index, config in enumerate(grid, start=1):
        q = config["q"]
        b = config["b"]
        epsilon = config["epsilon"]
        if index in completed:
            print(f"configuration {index}/{total}: Q={q}, B={b}, E={epsilon} already complete; skipping")
            continue

        aggregates = compute_configuration_metrics(
            normalized_matrices,
            q,
            b,
            epsilon,
            args.trajectory_len,
            args.seed,
            primary_only=args.primary_only,
        )
        new_rows = add_configuration_metadata(model, index, q, b, epsilon, aggregates)
        per_configuration_metrics = replace_configuration_rows(
            per_configuration_metrics,
            new_rows,
            index,
        )
        write_json(metrics_path, per_configuration_metrics)

        computed_count += 1
        elapsed = time.perf_counter() - run_start
        remaining = 0.0
        if computed_count > 0 and index < total:
            remaining = (elapsed / computed_count) * (total - index)
        print(
            (
                f"configuration {index}/{total}: Q={q}, B={b}, E={epsilon}; "
                f"elapsed={format_duration(elapsed)}; "
                f"eta={format_duration(remaining)}"
            )
        )

    delta_rows = compute_delta_rows(per_configuration_metrics)
    sensitivity_summary = summarize_sensitivity(delta_rows)
    best_worst = best_worst_configurations(delta_rows)

    write_json(output_dir / "config.json", config_payload)
    write_json(metrics_path, per_configuration_metrics)
    write_json(output_dir / "sensitivity_summary.json", sensitivity_summary)
    write_json(output_dir / "best_worst_configurations.json", best_worst)
    primary_table_path = output_dir / "primary_sensitivity_table.md"
    write_primary_sensitivity_table(primary_table_path, sensitivity_summary)
    write_summary_markdown(
        output_dir / "summary.md",
        model,
        config_payload,
        primary_table_path.read_text(encoding="utf-8"),
        best_worst,
    )
    return output_dir, sensitivity_summary, best_worst


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def format_number(value: float) -> str:
    return f"{float(value):.4g}"


def main() -> None:
    args = parse_args()
    prompts = select_prompts(load_prompts(), args.max_prompts)
    q_values = resolve_grid_values(args.q_values, args.q_start, args.q_stop, args.q_step, "Q")
    b_values = resolve_grid_values(args.b_values, args.b_start, args.b_stop, args.b_step, "B")
    epsilon_values = resolve_grid_values(
        args.epsilon_values,
        args.epsilon_start,
        args.epsilon_stop,
        args.epsilon_step,
        "epsilon",
    )
    full_grid = build_parameter_grid(q_values, b_values, epsilon_values)
    grid = apply_max_configs(full_grid, args.max_configs)

    combined_summary: list[dict[str, Any]] = []
    combined_best_worst: list[dict[str, Any]] = []
    model_dirs: list[Path] = []
    for model in args.models:
        output_dir, sensitivity_summary, best_worst = run_model(
            model,
            prompts,
            grid,
            q_values,
            b_values,
            epsilon_values,
            len(full_grid),
            args,
        )
        model_dirs.append(output_dir)
        combined_summary.extend(sensitivity_summary)
        combined_best_worst.extend(best_worst)

    write_json(args.output_dir / "combined_sensitivity_summary.json", combined_summary)
    write_json(
        args.output_dir / "combined_best_worst_configurations.json",
        combined_best_worst,
    )
    write_primary_sensitivity_table(
        args.output_dir / "combined_primary_sensitivity_table.md",
        combined_summary,
        include_model=True,
    )
    write_combined_summary(args.output_dir / "combined_summary.md", model_dirs)


if __name__ == "__main__":
    main()
