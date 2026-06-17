"""Experiment 004A: random-control seed robustness validation.

This final random-baseline confirmation reuses saved Experiment 003C ChaosProbe
TTSS mean-cosine results and recomputes only random-trajectory controls across
ten preregistered seeds. It does not recompute chaotic descriptors or introduce
new metrics, channels, models, or downstream tasks.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import scipy
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chaosprobe.embeddings import get_token_embeddings
from chaosprobe.trajectory import normalize_to_unit_interval
from experiments.experiment_003c_focused_confirmation import (
    CHANNEL,
    CONTROL,
    DEGENERACY_TOLERANCE,
    METRIC,
    NORMALIZATION,
    TRAJECTORY_LEN,
    aggregate_values,
    canonical_key,
    compute_prompt_metric_values,
    fixed_grid,
    is_degenerate_comparison,
    load_prompts,
    select_prompts,
)


DEFAULT_INPUT_DIR = Path("outputs") / "experiment_003c_confirmatory_full_80prompts"
DEFAULT_OUTPUT_DIR = Path("outputs") / "experiment_004a_random_seed_robustness"
SEEDS = [42, 52, 62, 72, 82, 92, 102, 112, 122, 132]
CAVEAT = (
    "This experiment evaluates whether the confirmed TTSS representation-geometry "
    "effect is stable across random-control trajectory seeds. It does not establish "
    "improved downstream performance, reasoning, generation quality, robustness to "
    "attacks, safety, jailbreak detection, or prompt-injection detection."
)
MINIMUM_PASSING_SEEDS = 8
MINIMUM_MEDIAN_FRACTION_NEGATIVE = 0.80
MINIMUM_MATCHED_NONDEGENERATE = 30
MINIMUM_SIGN_AGREEMENT = 0.90
MINIMUM_PEARSON = 0.90
MODEL_NAMES = ["gpt2", "distilgpt2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 004A seed robustness.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="+", default=MODEL_NAMES, choices=MODEL_NAMES)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict-checkpoint-validation", action="store_true")
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--max-seeds", type=int, default=0)
    return parser.parse_args()


def selected_seeds(max_seeds: int) -> list[int]:
    """Return all preregistered seeds or a deterministic smoke-test prefix."""

    if max_seeds < 0:
        raise ValueError("max_seeds must be greater than or equal to 0")
    if max_seeds == 0:
        return SEEDS
    return SEEDS[:max_seeds]


def random_control_key(
    model: str,
    seed: int,
    b: float,
    epsilon: float,
) -> tuple[str, int, float, float]:
    """Checkpoint identity for random-control rows; Q is intentionally absent."""

    return (model, int(seed), round(float(b), 10), round(float(epsilon), 10))


def row_random_control_key(row: dict[str, Any]) -> tuple[str, int, float, float]:
    return random_control_key(row["model"], int(row["seed"]), row["b"], row["epsilon"])


def expected_random_control_keys(
    models: list[str],
    seeds: list[int],
) -> set[tuple[str, int, float, float]]:
    """Return all expected model/seed/B/E random-control checkpoint keys."""

    b_values = sorted({row["b"] for row in fixed_grid()})
    epsilon_values = sorted({row["epsilon"] for row in fixed_grid()})
    return {
        random_control_key(model, seed, b, epsilon)
        for model in models
        for seed in seeds
        for b in b_values
        for epsilon in epsilon_values
    }


def key_to_list(key: tuple[str, int, float, float]) -> list[Any]:
    model, seed, b, epsilon = key
    return [model, int(seed), float(b), float(epsilon)]


def keys_to_lists(keys: set[tuple[str, int, float, float]] | list[tuple[str, int, float, float]]) -> list[list[Any]]:
    return [key_to_list(key) for key in sorted(keys)]


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temp_path, path)


def serialize_for_duplicate_compare(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True)


def audit_random_control_checkpoint(
    rows: list[dict[str, Any]],
    expected_keys: set[tuple[str, int, float, float]],
    strict: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter, deduplicate, and audit random-control checkpoint rows."""

    grouped: dict[tuple[str, int, float, float], list[dict[str, Any]]] = {}
    extra_keys = set()
    for row in rows:
        key = row_random_control_key(row)
        if key in expected_keys:
            grouped.setdefault(key, []).append(row)
        else:
            extra_keys.add(key)

    deduplicated = []
    duplicate_keys = []
    conflicting_keys = []
    for key, key_rows in sorted(grouped.items()):
        payloads = {serialize_for_duplicate_compare(row) for row in key_rows}
        if len(key_rows) > 1:
            duplicate_keys.append(key)
        if len(payloads) > 1:
            conflicting_keys.append(key)
            if strict:
                raise ValueError(f"Conflicting random-control checkpoint rows for key {key}")
        deduplicated.append(key_rows[-1])

    completed_keys = {row_random_control_key(row) for row in deduplicated}
    audit = {
        "expected_random_control_keys": len(expected_keys),
        "completed_random_control_keys": len(completed_keys),
        "missing_keys": keys_to_lists(expected_keys - completed_keys),
        "extra_keys": keys_to_lists(extra_keys),
        "duplicate_keys": keys_to_lists(duplicate_keys),
        "conflicting_duplicate_keys": keys_to_lists(conflicting_keys),
    }
    return deduplicated, audit


def load_random_control_checkpoint(
    path: Path,
    expected_keys: set[tuple[str, int, float, float]],
    strict: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        return audit_random_control_checkpoint([], expected_keys, strict=False)
    payload = load_json(path)
    if not isinstance(payload, list):
        raise ValueError(f"{path} must contain a list of random-control rows")
    return audit_random_control_checkpoint(payload, expected_keys, strict=strict)


def validate_source_model(
    input_dir: Path,
    model: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate one model's completed Experiment 003C source outputs."""

    model_dir = input_dir / model
    config = load_json(model_dir / "config.json")
    audit = load_json(model_dir / "checkpoint_audit.json")
    rows = load_json(model_dir / "per_configuration_results.json")
    expected_grid_keys = {canonical_key(row["q"], row["b"], row["epsilon"]) for row in fixed_grid()}
    row_keys = [canonical_key(row["q"], row["b"], row["epsilon"]) for row in rows]
    errors = []
    if config.get("experiment_id") != "experiment_003c_focused_confirmation":
        errors.append("experiment_id is not experiment_003c_focused_confirmation")
    if int(config.get("prompt_count", -1)) != 80:
        errors.append("prompt_count must be 80")
    if int(config.get("configurations_used", -1)) != 100:
        errors.append("configurations_used must be 100")
    if int(audit.get("expected_configuration_count", -1)) != 100:
        errors.append("checkpoint expected_configuration_count must be 100")
    if int(audit.get("completed_configuration_count", -1)) != 100:
        errors.append("checkpoint completed_configuration_count must be 100")
    for key_name in [
        "missing_parameter_keys",
        "extra_parameter_keys",
        "duplicate_parameter_keys",
        "conflicting_duplicate_rows",
    ]:
        if audit.get(key_name):
            errors.append(f"checkpoint {key_name} must be empty")
    if len(rows) != 100 or len(set(row_keys)) != 100 or set(row_keys) != expected_grid_keys:
        errors.append("per_configuration_results must contain exactly 100 unique fixed-grid Q-B-E rows")
    for row in rows:
        if int(row.get("channel", -1)) != CHANNEL:
            errors.append("all source rows must have channel 0")
            break
        if row.get("metric") != METRIC:
            errors.append("all source rows must use mean_cosine_similarity")
            break
        if row.get("control_baseline") != CONTROL:
            errors.append("all source rows must use random_trajectory control")
            break
    if errors:
        raise ValueError(f"Invalid Experiment 003C source for {model}: " + "; ".join(errors))
    return rows, {
        "model": model,
        "valid": True,
        "prompt_count": config["prompt_count"],
        "configurations_used": config["configurations_used"],
        "checkpoint_completed": audit["completed_configuration_count"],
    }


def validate_source_experiment(
    input_dir: Path,
    models: list[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    source_rows = {}
    validation = []
    for model in models:
        rows, validation_row = validate_source_model(input_dir, model)
        source_rows[model] = rows
        validation.append(validation_row)
    return source_rows, validation


def compute_random_control_row(
    model: str,
    seed: int,
    b: float,
    epsilon: float,
    normalized_matrices: list[np.ndarray],
    random_trajectory: np.ndarray,
    prompt_count: int,
) -> dict[str, Any]:
    values = compute_prompt_metric_values(normalized_matrices, random_trajectory, epsilon, b)
    stats = aggregate_values(values)
    return {
        "model": model,
        "seed": int(seed),
        "b": float(b),
        "epsilon": float(epsilon),
        "random_mean": stats["mean"],
        "random_std": stats["std"],
        "prompt_count": int(prompt_count),
        "normalization": NORMALIZATION,
        "trajectory_len": TRAJECTORY_LEN,
    }


def reconstruct_rows_for_model_seed(
    source_rows: list[dict[str, Any]],
    random_rows_by_key: dict[tuple[str, int, float, float], dict[str, Any]],
    model: str,
    seed: int,
) -> list[dict[str, Any]]:
    reconstructed = []
    for source in sorted(source_rows, key=lambda row: canonical_key(row["q"], row["b"], row["epsilon"])):
        key = random_control_key(model, seed, source["b"], source["epsilon"])
        random_row = random_rows_by_key[key]
        delta = float(source["chaos_mean"] - random_row["random_mean"])
        degenerate = is_degenerate_comparison(
            source["chaos_mean"],
            source["chaos_std"],
            random_row["random_mean"],
            random_row["random_std"],
        )
        reconstructed.append(
            {
                "model": model,
                "seed": int(seed),
                "configuration_index": int(source["configuration_index"]),
                "q": float(source["q"]),
                "b": float(source["b"]),
                "epsilon": float(source["epsilon"]),
                "chaos_mean": float(source["chaos_mean"]),
                "chaos_std": float(source["chaos_std"]),
                "random_mean": float(random_row["random_mean"]),
                "random_std": float(random_row["random_std"]),
                "delta": delta,
                "degenerate": degenerate,
            }
        )
    return reconstructed


def summarize_model_seed(rows: list[dict[str, Any]]) -> dict[str, Any]:
    nondegenerate = [row for row in rows if not row["degenerate"]]
    deltas = np.asarray([row["delta"] for row in nondegenerate], dtype=np.float64)
    fraction_negative = fraction_negative_delta(deltas)
    return {
        "model": rows[0]["model"] if rows else None,
        "seed": int(rows[0]["seed"]) if rows else None,
        "total_configurations": len(rows),
        "nondegenerate_configurations": len(nondegenerate),
        "degenerate_configurations": len(rows) - len(nondegenerate),
        "fraction_degenerate": safe_fraction(len(rows) - len(nondegenerate), len(rows)),
        "fraction_negative_delta_nondegenerate": fraction_negative,
        "mean_delta_nondegenerate": nullable_mean(deltas),
        "median_delta_nondegenerate": nullable_median(deltas),
        "minimum_delta_nondegenerate": nullable_min(deltas),
        "maximum_delta_nondegenerate": nullable_max(deltas),
        "seed_passed": bool(
            len(nondegenerate) >= 30
            and fraction_negative is not None
            and fraction_negative >= 0.80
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


def nullable_min(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.min(values))


def nullable_max(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.max(values))


def sign_label(value: float, tolerance: float = DEGENERACY_TOLERANCE) -> str:
    if abs(float(value)) <= tolerance:
        return "near_zero"
    if value < 0:
        return "negative"
    return "positive"


def sign_agreement(left: float, right: float) -> bool:
    return sign_label(left) == sign_label(right)


def safe_pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(right) < 2:
        return None
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    value = pearsonr(left, right).statistic
    if not np.isfinite(value):
        return None
    return float(value)


def per_seed_cross_model_agreement(
    reconstructed_rows: list[dict[str, Any]],
    per_seed_summaries: list[dict[str, Any]],
    models: list[str],
) -> list[dict[str, Any]]:
    if "gpt2" not in models or "distilgpt2" not in models:
        return []
    summary_lookup = {
        (row["model"], int(row["seed"])): row
        for row in per_seed_summaries
    }
    rows_by_seed_model: dict[tuple[int, str], dict[tuple[float, float, float], dict[str, Any]]] = {}
    for row in reconstructed_rows:
        rows_by_seed_model.setdefault((int(row["seed"]), row["model"]), {})[
            canonical_key(row["q"], row["b"], row["epsilon"])
        ] = row
    results = []
    seeds = sorted({int(row["seed"]) for row in reconstructed_rows})
    for seed in seeds:
        gpt2 = rows_by_seed_model.get((seed, "gpt2"), {})
        distil = rows_by_seed_model.get((seed, "distilgpt2"), {})
        keys = sorted(gpt2.keys() & distil.keys())
        pairs = [
            (gpt2[key], distil[key])
            for key in keys
            if not gpt2[key]["degenerate"] and not distil[key]["degenerate"]
        ]
        left = [pair[0]["delta"] for pair in pairs]
        right = [pair[1]["delta"] for pair in pairs]
        agreements = [sign_agreement(l_value, r_value) for l_value, r_value in zip(left, right)]
        sign_fraction = float(np.mean(agreements)) if agreements else None
        pearson = safe_pearson(left, right)
        gpt2_passed = bool(summary_lookup.get(("gpt2", seed), {}).get("seed_passed", False))
        distil_passed = bool(summary_lookup.get(("distilgpt2", seed), {}).get("seed_passed", False))
        results.append(
            {
                "seed": int(seed),
                "matched_nondegenerate_configurations": len(pairs),
                "sign_agreement": sign_fraction,
                "pearson_correlation": pearson,
                "mean_absolute_delta_difference": (
                    float(np.mean(np.abs(np.asarray(left) - np.asarray(right))))
                    if left
                    else None
                ),
                "both_models_seed_passed": bool(
                    gpt2_passed
                    and distil_passed
                    and len(pairs) >= 30
                    and sign_fraction is not None
                    and sign_fraction >= 0.90
                    and pearson is not None
                    and pearson >= 0.90
                ),
            }
        )
    return results


def aggregate_seed_robustness(
    per_seed_summaries: list[dict[str, Any]],
    cross_seed: list[dict[str, Any]],
    models: list[str],
) -> dict[str, Any]:
    model_aggregates = {}
    for model in models:
        rows = [row for row in per_seed_summaries if row["model"] == model]
        fractions = np.asarray(
            [row["fraction_negative_delta_nondegenerate"] for row in rows if row["fraction_negative_delta_nondegenerate"] is not None],
            dtype=np.float64,
        )
        mean_deltas = np.asarray(
            [row["mean_delta_nondegenerate"] for row in rows if row["mean_delta_nondegenerate"] is not None],
            dtype=np.float64,
        )
        passing = sum(row["seed_passed"] for row in rows)
        all_deltas = np.asarray(
            [
                row["mean_delta_nondegenerate"]
                for row in rows
                if row["mean_delta_nondegenerate"] is not None
            ],
            dtype=np.float64,
        )
        model_aggregates[model] = {
            "passing_seed_count": int(passing),
            "passing_seed_fraction": safe_fraction(int(passing), len(rows)),
            "median_fraction_negative": nullable_median(fractions),
            "minimum_fraction_negative": nullable_min(fractions),
            "maximum_fraction_negative": nullable_max(fractions),
            "mean_fraction_negative": nullable_mean(fractions),
            "std_fraction_negative": float(np.std(fractions)) if fractions.size else None,
            "median_mean_delta": nullable_median(mean_deltas),
            "mean_delta_across_all_seeds_and_configurations": nullable_mean(all_deltas),
        }
    sign_values = np.asarray(
        [row["sign_agreement"] for row in cross_seed if row["sign_agreement"] is not None],
        dtype=np.float64,
    )
    pearson_values = np.asarray(
        [row["pearson_correlation"] for row in cross_seed if row["pearson_correlation"] is not None],
        dtype=np.float64,
    )
    matched_values = np.asarray(
        [row["matched_nondegenerate_configurations"] for row in cross_seed],
        dtype=np.float64,
    )
    cross_model = {
        "seeds_passing_both_models": int(sum(row["both_models_seed_passed"] for row in cross_seed)),
        "median_cross_model_sign_agreement": nullable_median(sign_values),
        "minimum_cross_model_sign_agreement": nullable_min(sign_values),
        "median_cross_model_Pearson": nullable_median(pearson_values),
        "minimum_cross_model_Pearson": nullable_min(pearson_values),
        "median_matched_nondegenerate_configurations": nullable_median(matched_values),
    }
    return {
        "model_aggregates": model_aggregates,
        "cross_model_aggregate": cross_model,
    }


def evaluate_seed_hypothesis(
    aggregate: dict[str, Any],
    models: list[str],
) -> dict[str, Any]:
    criteria = []
    for model in ["gpt2", "distilgpt2"]:
        if model not in models:
            continue
        model_row = aggregate["model_aggregates"][model]
        criteria.extend(
            [
                criterion_row(
                    f"{model}: at least 8 passing seeds",
                    MINIMUM_PASSING_SEEDS,
                    model_row["passing_seed_count"],
                    model_row["passing_seed_count"] >= MINIMUM_PASSING_SEEDS,
                ),
                criterion_row(
                    f"{model}: median fraction negative",
                    MINIMUM_MEDIAN_FRACTION_NEGATIVE,
                    model_row["median_fraction_negative"],
                    model_row["median_fraction_negative"] is not None
                    and model_row["median_fraction_negative"] >= MINIMUM_MEDIAN_FRACTION_NEGATIVE,
                ),
                criterion_row(
                    f"{model}: mean delta across seeds/configurations < 0",
                    "< 0",
                    model_row["mean_delta_across_all_seeds_and_configurations"],
                    model_row["mean_delta_across_all_seeds_and_configurations"] is not None
                    and model_row["mean_delta_across_all_seeds_and_configurations"] < 0,
                ),
            ]
        )
    cross = aggregate["cross_model_aggregate"]
    if "gpt2" in models and "distilgpt2" in models:
        criteria.extend(
            [
                criterion_row(
                    "cross-model: at least 8 seeds pass both models",
                    MINIMUM_PASSING_SEEDS,
                    cross["seeds_passing_both_models"],
                    cross["seeds_passing_both_models"] >= MINIMUM_PASSING_SEEDS,
                ),
                criterion_row(
                    "cross-model: median sign agreement",
                    MINIMUM_SIGN_AGREEMENT,
                    cross["median_cross_model_sign_agreement"],
                    cross["median_cross_model_sign_agreement"] is not None
                    and cross["median_cross_model_sign_agreement"] >= MINIMUM_SIGN_AGREEMENT,
                ),
                criterion_row(
                    "cross-model: median Pearson correlation",
                    MINIMUM_PEARSON,
                    cross["median_cross_model_Pearson"],
                    cross["median_cross_model_Pearson"] is not None
                    and cross["median_cross_model_Pearson"] >= MINIMUM_PEARSON,
                ),
                criterion_row(
                    "cross-model: median matched nondegenerate configurations",
                    MINIMUM_MATCHED_NONDEGENERATE,
                    cross["median_matched_nondegenerate_configurations"],
                    cross["median_matched_nondegenerate_configurations"] is not None
                    and cross["median_matched_nondegenerate_configurations"] >= MINIMUM_MATCHED_NONDEGENERATE,
                ),
            ]
        )
    return {
        "criteria": criteria,
        "overall_seed_robustness_hypothesis_passed": all(row["passed"] for row in criteria),
    }


def criterion_row(criterion: str, required_threshold: Any, observed_value: Any, passed: bool) -> dict[str, Any]:
    return {
        "criterion": criterion,
        "required_threshold": required_threshold,
        "observed_value": observed_value,
        "passed": bool(passed),
    }


def environment_metadata() -> dict[str, Any]:
    metadata = {
        "python_version": sys.version,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "platform": platform.platform(),
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": git_hash(),
    }
    for module_name, key in [
        ("sklearn", "scikit_learn_version"),
        ("torch", "torch_version"),
        ("transformers", "transformers_version"),
    ]:
        try:
            module = __import__(module_name)
            metadata[key] = getattr(module, "__version__", None)
        except Exception:
            metadata[key] = None
    return metadata


def git_hash() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def format_duration(seconds: float) -> str:
    minutes, remaining = divmod(int(max(0.0, seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {remaining}s"
    if minutes:
        return f"{minutes}m {remaining}s"
    return f"{remaining}s"


def progress_message(
    model: str,
    seed_index: int,
    seed_count: int,
    control_index: int,
    control_count: int,
    start: float,
) -> str:
    elapsed = time.perf_counter() - start
    completed = max(1, (seed_index - 1) * control_count + control_index)
    total = seed_count * control_count
    remaining = (elapsed / completed) * max(0, total - completed)
    return (
        f"model={model}; seed={seed_index}/{seed_count}; "
        f"B-E control={control_index}/{control_count}; "
        f"elapsed={format_duration(elapsed)}; eta={format_duration(remaining)}"
    )


def run_model_random_controls(
    model: str,
    seeds: list[int],
    prompts: list[dict[str, str]],
    existing_random_rows: list[dict[str, Any]],
    expected_keys: set[tuple[str, int, float, float]],
    output_dir: Path,
    strict: bool,
) -> list[dict[str, Any]]:
    random_rows, audit = audit_random_control_checkpoint(existing_random_rows, expected_keys, strict=strict)
    random_by_key = {row_random_control_key(row): row for row in random_rows}
    atomic_write_json(output_dir / "checkpoint_audit.json", audit)

    embeddings = get_token_embeddings(
        [prompt["text"] for prompt in prompts],
        model_name=model,
        layer="input",
        device="cpu",
    )
    normalized_matrices = [
        normalize_to_unit_interval(item["embedding"], mode=NORMALIZATION)
        for item in embeddings["items"]
    ]
    control_pairs = sorted({(key[2], key[3]) for key in expected_keys if key[0] == model})
    start = time.perf_counter()
    for seed_index, seed in enumerate(seeds, start=1):
        rng = np.random.default_rng(seed)
        random_trajectory = rng.uniform(0.0, 1.0, size=TRAJECTORY_LEN).astype(np.float64)
        for control_index, (b, epsilon) in enumerate(control_pairs, start=1):
            key = random_control_key(model, seed, b, epsilon)
            if key in random_by_key:
                continue
            row = compute_random_control_row(
                model,
                seed,
                b,
                epsilon,
                normalized_matrices,
                random_trajectory,
                len(prompts),
            )
            random_by_key[key] = row
            random_rows = sorted(random_by_key.values(), key=row_random_control_key)
            random_rows, audit = audit_random_control_checkpoint(random_rows, expected_keys, strict=strict)
            random_by_key = {row_random_control_key(existing): existing for existing in random_rows}
            atomic_write_json(output_dir / "random_control_results.json", random_rows)
            atomic_write_json(output_dir / "checkpoint_audit.json", audit)
            print(progress_message(model, seed_index, len(seeds), control_index, len(control_pairs), start))
    random_rows = sorted(random_by_key.values(), key=row_random_control_key)
    return random_rows


def write_summary(
    path: Path,
    source_validation: list[dict[str, Any]],
    seeds: list[int],
    per_seed_model_summaries: list[dict[str, Any]],
    cross_seed: list[dict[str, Any]],
    aggregate: dict[str, Any],
    hypothesis: dict[str, Any],
) -> None:
    lines = [
        "# Experiment 004A Random-Control Seed Robustness",
        "",
        "## Scientific question",
        "Does the confirmed TTSS mean-cosine effect remain valid across ten independently seeded random-trajectory controls?",
        "",
        "## Source Experiment 003C validation",
        *[f"- {row['model']}: prompt_count={row['prompt_count']}, configurations={row['configurations_used']}, checkpoint_completed={row['checkpoint_completed']}" for row in source_validation],
        "",
        "## Random seeds",
        f"- {seeds}",
        "",
        "## Per-model seed results",
        *[f"- {row['model']} seed {row['seed']}: fraction_negative={format_number(row['fraction_negative_delta_nondegenerate'])}, passed={row['seed_passed']}" for row in per_seed_model_summaries],
        "",
        "## Cross-model seed results",
        *[f"- seed {row['seed']}: sign_agreement={format_number(row['sign_agreement'])}, pearson={format_number(row['pearson_correlation'])}, both_passed={row['both_models_seed_passed']}" for row in cross_seed],
        "",
        "## Aggregate robustness",
        f"- {aggregate}",
        "",
        "## Preregistered criteria",
        *[f"- {row['criterion']}: observed={format_number(row['observed_value'])}, required={row['required_threshold']}, passed={row['passed']}" for row in hypothesis["criteria"]],
        "",
        "## Overall decision",
        f"- overall_seed_robustness_hypothesis_passed: {hypothesis['overall_seed_robustness_hypothesis_passed']}",
        "",
        "## Interpretation",
        "- This analysis evaluates seed stability for the preregistered TTSS mean-cosine random-control comparison only.",
        "",
        "## Caveat",
        CAVEAT,
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def format_number(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, str):
        return value
    return f"{float(value):.4g}"


def run(args: argparse.Namespace) -> dict[str, Any]:
    seeds = selected_seeds(args.max_seeds)
    prompts = select_prompts(load_prompts(), args.max_prompts)
    source_rows_by_model, source_validation = validate_source_experiment(args.input_dir, args.models)
    expected_keys = expected_random_control_keys(args.models, seeds)
    existing_random_rows = []
    random_path = args.output_dir / "random_control_results.json"
    if args.resume and random_path.exists():
        existing_random_rows = load_json(random_path)
    random_rows_all = existing_random_rows
    for model in args.models:
        model_expected = {key for key in expected_keys if key[0] == model}
        model_existing = [row for row in random_rows_all if row["model"] == model]
        model_rows = run_model_random_controls(
            model,
            seeds,
            prompts,
            model_existing,
            model_expected,
            args.output_dir,
            strict=args.strict_checkpoint_validation,
        )
        random_rows_all = [
            row for row in random_rows_all
            if row_random_control_key(row) not in {row_random_control_key(model_row) for model_row in model_rows}
        ] + model_rows
        random_rows_all, audit = audit_random_control_checkpoint(
            random_rows_all,
            expected_keys,
            strict=args.strict_checkpoint_validation,
        )
        audit["source_experiment_validation"] = source_validation
        atomic_write_json(random_path, random_rows_all)
        atomic_write_json(args.output_dir / "checkpoint_audit.json", audit)

    random_by_key = {row_random_control_key(row): row for row in random_rows_all}
    reconstructed = []
    for model in args.models:
        for seed in seeds:
            reconstructed.extend(
                reconstruct_rows_for_model_seed(
                    source_rows_by_model[model],
                    random_by_key,
                    model,
                    seed,
                )
            )
    per_seed_summaries = []
    for model in args.models:
        for seed in seeds:
            rows = [row for row in reconstructed if row["model"] == model and int(row["seed"]) == seed]
            per_seed_summaries.append(summarize_model_seed(rows))
    cross_seed = per_seed_cross_model_agreement(reconstructed, per_seed_summaries, args.models)
    aggregate = aggregate_seed_robustness(per_seed_summaries, cross_seed, args.models)
    hypothesis = evaluate_seed_hypothesis(aggregate, args.models)
    config = {
        "experiment_id": "experiment_004a_random_seed_robustness",
        "input_dir": str(args.input_dir),
        "models": args.models,
        "seeds": seeds,
        "max_prompts": int(args.max_prompts),
        "runtime_prompt_count": len(prompts),
        "source_prompt_count": 80,
        "max_seeds": int(args.max_seeds),
        "normalization": NORMALIZATION,
        "trajectory_len": TRAJECTORY_LEN,
        "channel": CHANNEL,
        "metric": METRIC,
        "control_baseline": CONTROL,
        "resume": bool(args.resume),
        "strict_checkpoint_validation": bool(args.strict_checkpoint_validation),
        "environment": environment_metadata(),
        "caveat": CAVEAT,
    }
    atomic_write_json(args.output_dir / "config.json", config)
    atomic_write_json(args.output_dir / "random_control_results.json", random_rows_all)
    atomic_write_json(args.output_dir / "reconstructed_per_configuration_results.json", reconstructed)
    atomic_write_json(args.output_dir / "per_seed_model_summaries.json", per_seed_summaries)
    atomic_write_json(args.output_dir / "per_seed_cross_model_agreement.json", cross_seed)
    atomic_write_json(args.output_dir / "aggregate_seed_robustness.json", aggregate)
    atomic_write_json(args.output_dir / "seed_robustness_hypothesis_results.json", hypothesis)
    write_summary(
        args.output_dir / "summary.md",
        source_validation,
        seeds,
        per_seed_summaries,
        cross_seed,
        aggregate,
        hypothesis,
    )
    return {
        "source_validation": source_validation,
        "random_control_results": random_rows_all,
        "reconstructed": reconstructed,
        "per_seed_model_summaries": per_seed_summaries,
        "per_seed_cross_model_agreement": cross_seed,
        "aggregate": aggregate,
        "hypothesis": hypothesis,
    }


def main() -> None:
    run(parse_args())


if __name__ == "__main__":
    main()
