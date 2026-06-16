"""Experiment 003C: focused TTSS confirmatory validation.

This experiment is intentionally narrow. It tests whether ChaosProbe TTSS
descriptor geometry has lower mean cosine similarity than a random-trajectory
descriptor control across unseen, interleaved Q-B-E settings. It does not add
new descriptors, metrics, controls, models, hidden layers, or downstream tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chaosprobe.descriptors import channel_view, compute_descriptors
from chaosprobe.embeddings import get_token_embeddings
from chaosprobe.metrics import mean_cosine_similarity
from chaosprobe.trajectory import generate_skew_tent_trajectory, normalize_to_unit_interval


PROMPT_PATH = Path(__file__).with_name("prompts_001.json")
DEFAULT_OUTPUT_DIR = Path("outputs") / "experiment_003c_focused_confirmation"
Q_VALUES = [0.06, 0.16, 0.26, 0.36, 0.46, 0.56, 0.66, 0.76, 0.86, 0.96]
B_VALUES = [0.06, 0.16, 0.26, 0.36, 0.46]
EPSILON_VALUES = [0.06, 0.16]
ORIGINAL_003A_GRID_VALUES = {
    0.01,
    0.11,
    0.21,
    0.31,
    0.41,
    0.51,
    0.61,
    0.71,
    0.81,
    0.91,
}
TRAJECTORY_LEN = 1000
NORMALIZATION = "global"
DEVICE = "cpu"
SEED = 42
CHANNEL = 0
METRIC = "mean_cosine_similarity"
CONTROL = "random_trajectory"
DEGENERACY_TOLERANCE = 1e-8
MINIMUM_NONDEGENERATE_CONFIGS = 30
MINIMUM_FRACTION_NEGATIVE = 0.80
MINIMUM_MATCHED_NONDEGENERATE = 30
MINIMUM_SIGN_AGREEMENT = 0.90
MINIMUM_PEARSON = 0.90
CAVEAT = (
    "This experiment confirms or rejects a representation-level TTSS geometry "
    "effect relative to a random-trajectory descriptor control. It does not "
    "establish improved downstream performance, reasoning, generation quality, "
    "robustness, safety, jailbreak detection, or prompt-injection detection."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 003C focused confirmation.")
    parser.add_argument("--models", nargs="+", default=["gpt2", "distilgpt2"], choices=["gpt2", "distilgpt2"])
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--max-configs", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict-checkpoint-validation", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def fixed_grid() -> list[dict[str, float]]:
    """Return the preregistered unseen Q-B-E grid."""

    return [
        {"q": q, "b": b, "epsilon": epsilon}
        for q in Q_VALUES
        for b in B_VALUES
        for epsilon in EPSILON_VALUES
    ]


def apply_max_configs(
    grid: list[dict[str, float]],
    max_configs: int,
) -> list[dict[str, float]]:
    """Return all configurations or a deterministic prefix for smoke tests."""

    if max_configs < 0:
        raise ValueError("max_configs must be greater than or equal to 0")
    if max_configs == 0:
        return grid
    return grid[:max_configs]


def canonical_key(q: float, b: float, epsilon: float) -> tuple[float, float, float]:
    """Canonical Q-B-E checkpoint identity."""

    return (round(float(q), 10), round(float(b), 10), round(float(epsilon), 10))


def row_key(row: dict[str, Any]) -> tuple[float, float, float]:
    """Canonical key for a result row."""

    return canonical_key(row["q"], row["b"], row["epsilon"])


def random_cache_key(b: float, epsilon: float) -> tuple[float, float]:
    """Random-control cache identity, intentionally independent of Q."""

    return (round(float(b), 10), round(float(epsilon), 10))


def load_prompts(path: Path = PROMPT_PATH) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        prompts = json.load(handle)
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("prompts file must contain a non-empty list")
    return prompts


def select_prompts(
    prompts: list[dict[str, str]],
    max_prompts: int,
) -> list[dict[str, str]]:
    if max_prompts < 0:
        raise ValueError("max_prompts must be greater than or equal to 0")
    if max_prompts == 0:
        return prompts
    return prompts[:max_prompts]


def near_zero(value: float, tolerance: float = DEGENERACY_TOLERANCE) -> bool:
    return abs(float(value)) <= tolerance


def near_one(value: float, tolerance: float = DEGENERACY_TOLERANCE) -> bool:
    return abs(float(value) - 1.0) <= tolerance


def boundary_pair(
    chaos_mean: float,
    random_mean: float,
    tolerance: float = DEGENERACY_TOLERANCE,
) -> bool:
    chaos_boundary = near_zero(chaos_mean, tolerance) or near_one(chaos_mean, tolerance)
    random_boundary = near_zero(random_mean, tolerance) or near_one(random_mean, tolerance)
    return chaos_boundary and random_boundary


def mirrored_extreme_pair(
    chaos_mean: float,
    random_mean: float,
    tolerance: float = DEGENERACY_TOLERANCE,
) -> bool:
    return (
        near_zero(chaos_mean, tolerance)
        and near_one(random_mean, tolerance)
    ) or (
        near_one(chaos_mean, tolerance)
        and near_zero(random_mean, tolerance)
    )


def is_degenerate_comparison(
    chaos_mean: float,
    chaos_std: float,
    random_mean: float,
    random_std: float,
    tolerance: float = DEGENERACY_TOLERANCE,
) -> bool:
    """Degeneracy rule for the preregistered TTSS mean-cosine comparison."""

    return bool(
        chaos_std <= tolerance
        or random_std <= tolerance
        or boundary_pair(chaos_mean, random_mean, tolerance)
        or mirrored_extreme_pair(chaos_mean, random_mean, tolerance)
    )


def compute_prompt_metric_values(
    normalized_matrices: list[np.ndarray],
    trajectory: np.ndarray,
    epsilon: float,
    threshold: float,
) -> list[float]:
    """Compute channel-0 mean cosine values for each prompt."""

    values = []
    for normalized in normalized_matrices:
        descriptors = compute_descriptors(normalized, trajectory, epsilon, threshold)
        ttss_channel = channel_view(descriptors, CHANNEL)
        values.append(mean_cosine_similarity(normalized, ttss_channel))
    return values


def aggregate_values(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "std": float(np.std(array)),
    }


def compute_configuration_result(
    model: str,
    config_index: int,
    config: dict[str, float],
    normalized_matrices: list[np.ndarray],
    trajectory_cache: dict[tuple[float, float], np.ndarray],
    random_control_cache: dict[tuple[float, float], dict[str, float]],
    random_trajectory: np.ndarray,
) -> dict[str, Any]:
    """Compute one focused Q-B-E result row."""

    q = config["q"]
    b = config["b"]
    epsilon = config["epsilon"]
    chaos_key = (round(q, 10), round(b, 10))
    if chaos_key not in trajectory_cache:
        trajectory_cache[chaos_key] = generate_skew_tent_trajectory(q, b, TRAJECTORY_LEN)

    random_key = random_cache_key(b, epsilon)
    if random_key not in random_control_cache:
        random_values = compute_prompt_metric_values(
            normalized_matrices,
            random_trajectory,
            epsilon,
            b,
        )
        random_control_cache[random_key] = aggregate_values(random_values)

    chaos_values = compute_prompt_metric_values(
        normalized_matrices,
        trajectory_cache[chaos_key],
        epsilon,
        b,
    )
    chaos_stats = aggregate_values(chaos_values)
    random_stats = random_control_cache[random_key]
    delta = chaos_stats["mean"] - random_stats["mean"]
    degenerate = is_degenerate_comparison(
        chaos_stats["mean"],
        chaos_stats["std"],
        random_stats["mean"],
        random_stats["std"],
    )
    return {
        "model": model,
        "configuration_index": int(config_index),
        "q": float(q),
        "b": float(b),
        "epsilon": float(epsilon),
        "channel": CHANNEL,
        "metric": METRIC,
        "control_baseline": CONTROL,
        "chaos_mean": chaos_stats["mean"],
        "chaos_std": chaos_stats["std"],
        "random_mean": random_stats["mean"],
        "random_std": random_stats["std"],
        "delta": float(delta),
        "degenerate": degenerate,
    }


def serialize_for_duplicate_compare(row: dict[str, Any]) -> str:
    comparable = {
        key: value for key, value in row.items()
        if key != "configuration_index"
    }
    return json.dumps(comparable, sort_keys=True)


def audit_checkpoint_rows(
    rows: list[dict[str, Any]],
    expected_keys: set[tuple[float, float, float]],
    strict: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter, deduplicate, and audit checkpoint rows by canonical Q-B-E key."""

    grouped: dict[tuple[float, float, float], list[dict[str, Any]]] = {}
    extra_keys = set()
    for row in rows:
        key = row_key(row)
        if key in expected_keys:
            grouped.setdefault(key, []).append(row)
        else:
            extra_keys.add(key)

    deduplicated = []
    duplicate_keys = []
    conflicting_keys = []
    for key, key_rows in sorted(grouped.items()):
        unique_payloads = {serialize_for_duplicate_compare(row) for row in key_rows}
        if len(key_rows) > 1:
            duplicate_keys.append(key)
        if len(unique_payloads) > 1:
            conflicting_keys.append(key)
            if strict:
                raise ValueError(f"Conflicting checkpoint duplicate rows for key {key}")
        deduplicated.append(key_rows[-1])

    completed_keys = {row_key(row) for row in deduplicated}
    missing_keys = expected_keys - completed_keys
    audit = {
        "expected_configuration_count": len(expected_keys),
        "completed_configuration_count": len(completed_keys),
        "missing_parameter_keys": keys_to_lists(missing_keys),
        "extra_parameter_keys": keys_to_lists(extra_keys),
        "duplicate_parameter_keys": keys_to_lists(duplicate_keys),
        "conflicting_duplicate_rows": keys_to_lists(conflicting_keys),
    }
    return deduplicated, audit


def keys_to_lists(keys: set[tuple[float, float, float]] | list[tuple[float, float, float]]) -> list[list[float]]:
    return [[float(q), float(b), float(epsilon)] for q, b, epsilon in sorted(keys)]


def replace_result_row(
    rows: list[dict[str, Any]],
    new_row: dict[str, Any],
) -> list[dict[str, Any]]:
    key = row_key(new_row)
    merged = [row for row in rows if row_key(row) != key]
    merged.append(new_row)
    return sorted(merged, key=lambda row: row_key(row))


def load_checkpoint(
    path: Path,
    expected_keys: set[tuple[float, float, float]],
    strict: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        return audit_checkpoint_rows([], expected_keys, strict=False)
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError(f"{path} must contain a list of result rows")
    return audit_checkpoint_rows(rows, expected_keys, strict=strict)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temp_path, path)


def summarize_model_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    nondegenerate = [row for row in rows if not row["degenerate"]]
    deltas = np.asarray([row["delta"] for row in rows], dtype=np.float64)
    nondegenerate_deltas = np.asarray([row["delta"] for row in nondegenerate], dtype=np.float64)
    fraction_negative = fraction_negative_delta(nondegenerate_deltas)
    return {
        "total_configurations": len(rows),
        "nondegenerate_configurations": len(nondegenerate),
        "degenerate_configurations": len(rows) - len(nondegenerate),
        "fraction_degenerate": safe_fraction(len(rows) - len(nondegenerate), len(rows)),
        "fraction_negative_delta_all": fraction_negative_delta(deltas),
        "fraction_negative_delta_nondegenerate": fraction_negative,
        "mean_delta_all": nullable_mean(deltas),
        "mean_delta_nondegenerate": nullable_mean(nondegenerate_deltas),
        "median_delta_all": nullable_median(deltas),
        "median_delta_nondegenerate": nullable_median(nondegenerate_deltas),
        "model_passed": bool(
            len(nondegenerate) >= MINIMUM_NONDEGENERATE_CONFIGS
            and fraction_negative is not None
            and fraction_negative >= MINIMUM_FRACTION_NEGATIVE
        ),
    }


def safe_fraction(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def fraction_negative_delta(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values < 0))


def nullable_mean(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values))


def nullable_median(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.median(values))


def sign_label(value: float, tolerance: float = DEGENERACY_TOLERANCE) -> str:
    if abs(float(value)) <= tolerance:
        return "near_zero"
    if value < 0:
        return "negative"
    return "positive"


def sign_agreement(left: float, right: float, tolerance: float = DEGENERACY_TOLERANCE) -> bool:
    return sign_label(left, tolerance) == sign_label(right, tolerance)


def safe_pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(right) < 2:
        return None
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    value = pearsonr(left, right).statistic
    if not np.isfinite(value):
        return None
    return float(value)


def cross_model_agreement(
    rows_by_model: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute preregistered cross-model agreement for matched Q-B-E rows."""

    if "gpt2" not in rows_by_model or "distilgpt2" not in rows_by_model:
        return {
            "matched_configurations": 0,
            "matched_nondegenerate_configurations": 0,
            "sign_agreement": None,
            "pearson_correlation": None,
            "mean_absolute_delta_difference": None,
        }
    gpt2 = {row_key(row): row for row in rows_by_model["gpt2"]}
    distil = {row_key(row): row for row in rows_by_model["distilgpt2"]}
    matched_keys = sorted(gpt2.keys() & distil.keys())
    nondegenerate_pairs = [
        (gpt2[key], distil[key])
        for key in matched_keys
        if not gpt2[key]["degenerate"] and not distil[key]["degenerate"]
    ]
    left = [pair[0]["delta"] for pair in nondegenerate_pairs]
    right = [pair[1]["delta"] for pair in nondegenerate_pairs]
    agreements = [
        sign_agreement(left_value, right_value)
        for left_value, right_value in zip(left, right)
    ]
    return {
        "matched_configurations": len(matched_keys),
        "matched_nondegenerate_configurations": len(nondegenerate_pairs),
        "sign_agreement": float(np.mean(agreements)) if agreements else None,
        "pearson_correlation": safe_pearson(left, right),
        "mean_absolute_delta_difference": (
            float(np.mean(np.abs(np.asarray(left) - np.asarray(right))))
            if left
            else None
        ),
    }


def evaluate_hypothesis(
    summaries_by_model: dict[str, dict[str, Any]],
    agreement: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate preregistered pass/fail criteria."""

    criteria = []
    for model in ["gpt2", "distilgpt2"]:
        if model not in summaries_by_model:
            continue
        summary = summaries_by_model[model]
        criteria.append(
            criterion_row(
                f"{model}: nondegenerate configurations",
                MINIMUM_NONDEGENERATE_CONFIGS,
                summary["nondegenerate_configurations"],
                summary["nondegenerate_configurations"] >= MINIMUM_NONDEGENERATE_CONFIGS,
            )
        )
        observed_fraction = summary["fraction_negative_delta_nondegenerate"]
        criteria.append(
            criterion_row(
                f"{model}: fraction nondegenerate delta < 0",
                MINIMUM_FRACTION_NEGATIVE,
                observed_fraction,
                observed_fraction is not None and observed_fraction >= MINIMUM_FRACTION_NEGATIVE,
            )
        )
    criteria.append(
        criterion_row(
            "cross-model: matched nondegenerate configurations",
            MINIMUM_MATCHED_NONDEGENERATE,
            agreement["matched_nondegenerate_configurations"],
            agreement["matched_nondegenerate_configurations"] >= MINIMUM_MATCHED_NONDEGENERATE,
        )
    )
    criteria.append(
        criterion_row(
            "cross-model: sign agreement",
            MINIMUM_SIGN_AGREEMENT,
            agreement["sign_agreement"],
            agreement["sign_agreement"] is not None
            and agreement["sign_agreement"] >= MINIMUM_SIGN_AGREEMENT,
        )
    )
    criteria.append(
        criterion_row(
            "cross-model: Pearson correlation",
            MINIMUM_PEARSON,
            agreement["pearson_correlation"],
            agreement["pearson_correlation"] is not None
            and agreement["pearson_correlation"] >= MINIMUM_PEARSON,
        )
    )
    return {
        "criteria": criteria,
        "overall_primary_hypothesis_passed": all(row["passed"] for row in criteria),
    }


def criterion_row(
    criterion: str,
    required_threshold: int | float,
    observed_value: Any,
    passed: bool,
) -> dict[str, Any]:
    return {
        "criterion": criterion,
        "required_threshold": required_threshold,
        "observed_value": observed_value,
        "passed": bool(passed),
    }


def build_config_payload(
    model: str,
    prompts: list[dict[str, str]],
    max_prompts: int,
    max_configs: int,
    configurations_used: int,
    resume: bool,
    strict: bool,
) -> dict[str, Any]:
    return {
        "experiment_id": "experiment_003c_focused_confirmation",
        "model": model,
        "prompt_count": len(prompts),
        "max_prompts": int(max_prompts),
        "prompt_subset": "all" if max_prompts == 0 else "first_n",
        "max_configs": int(max_configs),
        "fixed_grid_configuration_count": len(fixed_grid()),
        "configurations_used": int(configurations_used),
        "q_values": Q_VALUES,
        "b_values": B_VALUES,
        "epsilon_values": EPSILON_VALUES,
        "trajectory_len": TRAJECTORY_LEN,
        "normalization": NORMALIZATION,
        "device": DEVICE,
        "seed": SEED,
        "channel": CHANNEL,
        "metric": METRIC,
        "control_baseline": CONTROL,
        "resume": bool(resume),
        "strict_checkpoint_validation": bool(strict),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "caveat": CAVEAT,
    }


def run_model(
    model: str,
    prompts: list[dict[str, str]],
    grid: list[dict[str, float]],
    args: argparse.Namespace,
) -> tuple[Path, list[dict[str, Any]], dict[str, Any]]:
    output_dir = args.output_dir / model
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "per_configuration_results.json"
    audit_path = output_dir / "checkpoint_audit.json"
    expected_keys = {canonical_key(row["q"], row["b"], row["epsilon"]) for row in grid}

    rows: list[dict[str, Any]] = []
    audit: dict[str, Any]
    if args.resume:
        rows, audit = load_checkpoint(
            results_path,
            expected_keys,
            strict=args.strict_checkpoint_validation,
        )
    else:
        rows, audit = audit_checkpoint_rows([], expected_keys, strict=False)
    atomic_write_json(audit_path, audit)

    completed_keys = {row_key(row) for row in rows}
    print(f"model={model}; completed={len(completed_keys)}/{len(expected_keys)}")

    embeddings = get_token_embeddings(
        [prompt["text"] for prompt in prompts],
        model_name=model,
        layer="input",
        device=DEVICE,
    )
    normalized_matrices = [
        normalize_to_unit_interval(item["embedding"], mode=NORMALIZATION)
        for item in embeddings["items"]
    ]
    rng = np.random.default_rng(SEED)
    random_trajectory = rng.uniform(0.0, 1.0, size=TRAJECTORY_LEN).astype(np.float64)
    trajectory_cache: dict[tuple[float, float], np.ndarray] = {}
    random_control_cache: dict[tuple[float, float], dict[str, float]] = {}

    for index, config in enumerate(grid, start=1):
        key = canonical_key(config["q"], config["b"], config["epsilon"])
        if key in completed_keys:
            print(f"configuration {index}/{len(grid)} key={key} complete; skipping")
            continue
        row = compute_configuration_result(
            model,
            index,
            config,
            normalized_matrices,
            trajectory_cache,
            random_control_cache,
            random_trajectory,
        )
        rows = replace_result_row(rows, row)
        completed_keys.add(key)
        rows, audit = audit_checkpoint_rows(
            rows,
            expected_keys,
            strict=args.strict_checkpoint_validation,
        )
        atomic_write_json(results_path, rows)
        atomic_write_json(audit_path, audit)
        print(f"configuration {index}/{len(grid)} key={key}; delta={row['delta']:.4g}")

    rows, audit = audit_checkpoint_rows(
        rows,
        expected_keys,
        strict=args.strict_checkpoint_validation,
    )
    summary = summarize_model_results(rows)
    config_payload = build_config_payload(
        model,
        prompts,
        args.max_prompts,
        args.max_configs,
        len(grid),
        args.resume,
        args.strict_checkpoint_validation,
    )
    atomic_write_json(output_dir / "config.json", config_payload)
    atomic_write_json(results_path, rows)
    atomic_write_json(audit_path, audit)
    atomic_write_json(output_dir / "degeneracy_summary.json", summary)
    write_model_summary(output_dir / "summary.md", model, config_payload, summary)
    return output_dir, rows, summary


def write_model_summary(
    path: Path,
    model: str,
    config: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    lines = [
        "# Experiment 003C Model Summary",
        "",
        f"- model: {model}",
        f"- configurations used: {config['configurations_used']}",
        f"- prompt count: {config['prompt_count']}",
        f"- nondegenerate configurations: {summary['nondegenerate_configurations']}",
        f"- fraction nondegenerate delta < 0: {format_number(summary['fraction_negative_delta_nondegenerate'])}",
        f"- model passed: {summary['model_passed']}",
        "",
        "## Caveat",
        CAVEAT,
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_combined_summary(
    path: Path,
    summaries_by_model: dict[str, dict[str, Any]],
    agreement: dict[str, Any],
    hypothesis: dict[str, Any],
) -> None:
    lines = [
        "# Experiment 003C Focused Confirmatory Validation",
        "",
        "## Scientific question",
        "Does the ChaosProbe TTSS channel produce lower mean cosine similarity than a random-trajectory descriptor control across unseen, nondegenerate Q-B-E settings in both GPT-2 and DistilGPT2?",
        "",
        "## Confirmatory grid",
        f"- Q values: {Q_VALUES}",
        f"- B values: {B_VALUES}",
        f"- E values: {EPSILON_VALUES}",
        f"- configurations per model: {len(fixed_grid())}",
        "",
        "## Preregistered criteria",
        f"- per model: at least {MINIMUM_NONDEGENERATE_CONFIGS} nondegenerate configurations",
        f"- per model: fraction nondegenerate delta < 0 >= {MINIMUM_FRACTION_NEGATIVE}",
        f"- cross-model: at least {MINIMUM_MATCHED_NONDEGENERATE} matched nondegenerate configurations",
        f"- cross-model: sign agreement >= {MINIMUM_SIGN_AGREEMENT}",
        f"- cross-model: Pearson correlation >= {MINIMUM_PEARSON}",
        "",
        "## GPT-2 result",
        model_result_line(summaries_by_model.get("gpt2")),
        "",
        "## DistilGPT2 result",
        model_result_line(summaries_by_model.get("distilgpt2")),
        "",
        "## Cross-model agreement",
        f"- matched nondegenerate configurations: {agreement['matched_nondegenerate_configurations']}",
        f"- sign agreement: {format_number(agreement['sign_agreement'])}",
        f"- Pearson correlation: {format_number(agreement['pearson_correlation'])}",
        "",
        "## Primary hypothesis decision",
        f"- overall_primary_hypothesis_passed: {hypothesis['overall_primary_hypothesis_passed']}",
        "",
        "## Interpretation",
        "- This file reports only the preregistered TTSS mean-cosine comparison against the random control.",
        "- Negative deltas indicate the favorable direction defined before running the experiment.",
        "",
        "## Caveat",
        CAVEAT,
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def model_result_line(summary: dict[str, Any] | None) -> str:
    if summary is None:
        return "- model was not run"
    return (
        f"- nondegenerate={summary['nondegenerate_configurations']}, "
        f"fraction_negative={format_number(summary['fraction_negative_delta_nondegenerate'])}, "
        f"passed={summary['model_passed']}"
    )


def format_number(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.4g}"


def main() -> None:
    args = parse_args()
    prompts = select_prompts(load_prompts(), args.max_prompts)
    grid = apply_max_configs(fixed_grid(), args.max_configs)

    rows_by_model: dict[str, list[dict[str, Any]]] = {}
    summaries_by_model: dict[str, dict[str, Any]] = {}
    model_dirs = []
    for model in args.models:
        model_dir, rows, summary = run_model(model, prompts, grid, args)
        model_dirs.append(str(model_dir))
        rows_by_model[model] = rows
        summaries_by_model[model] = summary

    combined_results = [
        row for model in args.models for row in rows_by_model.get(model, [])
    ]
    agreement = cross_model_agreement(rows_by_model)
    hypothesis = evaluate_hypothesis(summaries_by_model, agreement)
    combined_payload = {
        "models": args.models,
        "model_output_directories": model_dirs,
        "results": combined_results,
    }
    atomic_write_json(args.output_dir / "combined_results.json", combined_payload)
    atomic_write_json(args.output_dir / "cross_model_agreement.json", agreement)
    atomic_write_json(args.output_dir / "confirmatory_hypothesis_results.json", hypothesis)
    write_combined_summary(
        args.output_dir / "combined_summary.md",
        summaries_by_model,
        agreement,
        hypothesis,
    )


if __name__ == "__main__":
    main()
