"""Experiment 003B: degeneracy audit and Q-B-E regime mapping.

This analysis reads Experiment 003A per-configuration metrics and asks whether
large, small, positive, or negative representation-geometry deltas are stable
parameter regimes or artifacts of degenerate descriptor behavior. It does not
change descriptor definitions, regenerate embeddings, or run downstream tasks.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_INPUT_DIR = Path("outputs") / "experiment_003a_dense_qbe_geometry_sensitivity"
DEFAULT_OUTPUT_DIR = Path("outputs") / "experiment_003b_regime_mapping"
PRIMARY_CHANNELS = [0, 3]
PRIMARY_METRICS = ["anisotropy_channel", "mean_cosine_similarity"]
PRIMARY_CONTROLS = ["shuffled_trajectory", "random_trajectory"]
CAVEAT = (
    "This analysis maps parameter-dependent representation geometry and audits "
    "degenerate configurations. It does not evaluate downstream LLM performance, "
    "generation quality, robustness to attacks, safety, jailbreak detection, or "
    "prompt-injection detection."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Experiment 003B regime mapping.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--models", nargs="+", default=["gpt2", "distilgpt2"])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--delta-zero-tolerance", type=float, default=1e-8)
    parser.add_argument("--extreme-delta-threshold", type=float, default=0.95)
    parser.add_argument("--collapse-std-threshold", type=float, default=1e-8)
    parser.add_argument("--minimum-nondegenerate-configs", type=int, default=20)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def near_zero(value: float, tolerance: float) -> bool:
    """Return True when a scalar is near zero."""

    return abs(float(value)) <= tolerance


def near_one(value: float, tolerance: float) -> bool:
    """Return True when a scalar is near one."""

    return abs(float(value) - 1.0) <= tolerance


def collapsed_std(std: float, threshold: float) -> bool:
    """Return True when prompt-level variance is effectively collapsed."""

    return float(std) <= threshold


def extreme_delta(delta: float, threshold: float) -> bool:
    """Return True when a chaos-control delta is extreme in magnitude."""

    return abs(float(delta)) >= threshold


def mirrored_extreme_pair(chaos_mean: float, control_mean: float, tolerance: float) -> bool:
    """Return True for near 0-vs-1 or 1-vs-0 mean pairs."""

    return (
        near_zero(chaos_mean, tolerance)
        and near_one(control_mean, tolerance)
    ) or (
        near_one(chaos_mean, tolerance)
        and near_zero(control_mean, tolerance)
    )


def boundary_pair(chaos_mean: float, control_mean: float, tolerance: float) -> bool:
    """Return True when both comparison means sit on a 0/1 boundary."""

    chaos_boundary = near_zero(chaos_mean, tolerance) or near_one(chaos_mean, tolerance)
    control_boundary = near_zero(control_mean, tolerance) or near_one(control_mean, tolerance)
    return chaos_boundary and control_boundary


def row_degeneracy_cause(row: dict[str, Any]) -> bool:
    """Return the row-level degeneracy cause, excluding small deltas alone."""

    return bool(
        row["chaos_collapsed_across_prompts"]
        or row["control_collapsed_across_prompts"]
        or row["mirrored_extreme_pair"]
        or row["both_means_boundary_pair"]
    )


def reconstruct_delta_rows(
    metric_rows: list[dict[str, Any]],
    model: str,
    delta_zero_tolerance: float,
    extreme_delta_threshold: float,
    collapse_std_threshold: float,
) -> list[dict[str, Any]]:
    """Reconstruct primary chaos-minus-control rows from 003A aggregate metrics."""

    indexed = {
        (
            int(row["configuration_index"]),
            int(row["channel"]),
            row["metric"],
            row["method"],
        ): row
        for row in metric_rows
        if int(row["channel"]) in PRIMARY_CHANNELS
        and row["metric"] in PRIMARY_METRICS
        and row["method"] in ["chaos", *PRIMARY_CONTROLS]
    }
    diagnostics = []
    for key, chaos_row in sorted(indexed.items()):
        config_index, channel, metric, method = key
        if method != "chaos":
            continue
        for control in PRIMARY_CONTROLS:
            control_row = indexed.get((config_index, channel, metric, control))
            if control_row is None:
                continue
            chaos_mean = float(chaos_row["mean"])
            control_mean = float(control_row["mean"])
            delta = chaos_mean - control_mean
            row = {
                "model": model,
                "configuration_index": int(config_index),
                "q": float(chaos_row["q"]),
                "b": float(chaos_row["b"]),
                "epsilon": float(chaos_row["epsilon"]),
                "channel": int(channel),
                "metric": metric,
                "control_baseline": control,
                "chaos_mean": chaos_mean,
                "control_mean": control_mean,
                "chaos_std": float(chaos_row.get("std", 0.0)),
                "control_std": float(control_row.get("std", 0.0)),
                "delta": float(delta),
                "chaos_near_zero_metric": near_zero(chaos_mean, delta_zero_tolerance),
                "control_near_zero_metric": near_zero(control_mean, delta_zero_tolerance),
                "chaos_near_one_metric": near_one(chaos_mean, delta_zero_tolerance),
                "control_near_one_metric": near_one(control_mean, delta_zero_tolerance),
                "chaos_collapsed_across_prompts": collapsed_std(
                    float(chaos_row.get("std", 0.0)),
                    collapse_std_threshold,
                ),
                "control_collapsed_across_prompts": collapsed_std(
                    float(control_row.get("std", 0.0)),
                    collapse_std_threshold,
                ),
                "extreme_delta": extreme_delta(delta, extreme_delta_threshold),
                "exact_or_near_zero_delta": near_zero(delta, delta_zero_tolerance),
                "mirrored_extreme_pair": mirrored_extreme_pair(
                    chaos_mean,
                    control_mean,
                    delta_zero_tolerance,
                ),
                "both_means_boundary_pair": boundary_pair(
                    chaos_mean,
                    control_mean,
                    delta_zero_tolerance,
                ),
            }
            row["row_degeneracy_cause"] = row_degeneracy_cause(row)
            diagnostics.append(row)

    degenerate_indices = {
        (row["model"], int(row["configuration_index"]))
        for row in diagnostics
        if row["row_degeneracy_cause"]
    }
    for row in diagnostics:
        row["degenerate_configuration"] = (
            row["model"],
            int(row["configuration_index"]),
        ) in degenerate_indices
    return diagnostics


def summarize_degeneracy(
    diagnostics: list[dict[str, Any]],
    minimum_nondegenerate_configs: int,
) -> list[dict[str, Any]]:
    """Compute all-vs-nondegenerate summaries for primary comparisons."""

    grouped: dict[tuple[str, int, str, str], list[dict[str, Any]]] = {}
    for row in diagnostics:
        key = (
            row["model"],
            int(row["channel"]),
            row["metric"],
            row["control_baseline"],
        )
        grouped.setdefault(key, []).append(row)

    summaries = []
    for (model, channel, metric, control), rows in sorted(grouped.items()):
        deltas = np.asarray([row["delta"] for row in rows], dtype=np.float64)
        nondegenerate_rows = [row for row in rows if not row["degenerate_configuration"]]
        nondegenerate_deltas = np.asarray(
            [row["delta"] for row in nondegenerate_rows],
            dtype=np.float64,
        )
        fraction_negative_nondegenerate = fraction_negative(nondegenerate_deltas)
        summaries.append(
            {
                "model": model,
                "channel": int(channel),
                "metric": metric,
                "control_baseline": control,
                "total_configurations": len(rows),
                "degenerate_configurations": int(
                    sum(row["degenerate_configuration"] for row in rows)
                ),
                "nondegenerate_configurations": len(nondegenerate_rows),
                "fraction_degenerate": safe_fraction(
                    sum(row["degenerate_configuration"] for row in rows),
                    len(rows),
                ),
                "fraction_zero_delta": safe_fraction(
                    sum(row["exact_or_near_zero_delta"] for row in rows),
                    len(rows),
                ),
                "fraction_extreme_delta": safe_fraction(
                    sum(row["extreme_delta"] for row in rows),
                    len(rows),
                ),
                "fraction_negative_delta_all": fraction_negative(deltas),
                "fraction_negative_delta_nondegenerate": fraction_negative_nondegenerate,
                "mean_delta_all": nullable_mean(deltas),
                "mean_delta_nondegenerate": nullable_mean(nondegenerate_deltas),
                "median_delta_all": nullable_median(deltas),
                "median_delta_nondegenerate": nullable_median(nondegenerate_deltas),
                "robust_effect_nondegenerate": bool(
                    fraction_negative_nondegenerate is not None
                    and fraction_negative_nondegenerate >= 0.80
                    and len(nondegenerate_rows) >= minimum_nondegenerate_configs
                ),
            }
        )
    return summaries


def safe_fraction(numerator: int | float, denominator: int | float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def nullable_mean(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values))


def nullable_median(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.median(values))


def fraction_negative(values: np.ndarray) -> float | None:
    if values.size == 0:
        return None
    return float(np.mean(values < 0))


def match_cross_model_rows(
    diagnostics: list[dict[str, Any]],
    left_model: str = "gpt2",
    right_model: str = "distilgpt2",
) -> list[dict[str, Any]]:
    """Align two models by Q-B-E and comparison keys."""

    def key(row: dict[str, Any]) -> tuple[float, float, float, int, str, str]:
        return (
            round(float(row["q"]), 10),
            round(float(row["b"]), 10),
            round(float(row["epsilon"]), 10),
            int(row["channel"]),
            row["metric"],
            row["control_baseline"],
        )

    left = {key(row): row for row in diagnostics if row["model"] == left_model}
    right = {key(row): row for row in diagnostics if row["model"] == right_model}
    matched = []
    for row_key in sorted(left.keys() & right.keys()):
        left_row = left[row_key]
        right_row = right[row_key]
        matched.append(
            {
                "q": left_row["q"],
                "b": left_row["b"],
                "epsilon": left_row["epsilon"],
                "channel": left_row["channel"],
                "metric": left_row["metric"],
                "control_baseline": left_row["control_baseline"],
                "gpt2_delta": left_row["delta"],
                "distilgpt2_delta": right_row["delta"],
                "gpt2_degenerate": left_row["degenerate_configuration"],
                "distilgpt2_degenerate": right_row["degenerate_configuration"],
            }
        )
    return matched


def sign_label(value: float, tolerance: float) -> str:
    """Map a signed value into negative, positive, or near-zero."""

    if abs(float(value)) <= tolerance:
        return "near_zero"
    if value < 0:
        return "negative"
    return "positive"


def sign_agreement(left: float, right: float, tolerance: float) -> bool:
    """Return True when two deltas share sign, including near-zero agreement."""

    return sign_label(left, tolerance) == sign_label(right, tolerance)


def safe_pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(right) < 2:
        return None
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    value = pearsonr(left, right).statistic
    if not math.isfinite(value):
        return None
    return float(value)


def safe_spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(right) < 2:
        return None
    if np.std(left) == 0 or np.std(right) == 0:
        return None
    value = spearmanr(left, right).statistic
    if not math.isfinite(value):
        return None
    return float(value)


def agreement_stats(
    rows: list[dict[str, Any]],
    delta_zero_tolerance: float,
) -> dict[str, Any]:
    """Compute cross-model agreement statistics for aligned rows."""

    if not rows:
        return {
            "pearson": None,
            "spearman": None,
            "sign_agreement_fraction": None,
            "mean_absolute_delta_difference": None,
            "count": 0,
        }
    left = [float(row["gpt2_delta"]) for row in rows]
    right = [float(row["distilgpt2_delta"]) for row in rows]
    agreements = [
        sign_agreement(l_value, r_value, delta_zero_tolerance)
        for l_value, r_value in zip(left, right)
    ]
    return {
        "pearson": safe_pearson(left, right),
        "spearman": safe_spearman(left, right),
        "sign_agreement_fraction": float(np.mean(agreements)),
        "mean_absolute_delta_difference": float(
            np.mean(np.abs(np.asarray(left) - np.asarray(right)))
        ),
        "count": len(rows),
    }


def compute_cross_model_agreement(
    matched_rows: list[dict[str, Any]],
    delta_zero_tolerance: float,
) -> list[dict[str, Any]]:
    """Compute cross-model agreement by primary comparison."""

    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for row in matched_rows:
        key = (int(row["channel"]), row["metric"], row["control_baseline"])
        grouped.setdefault(key, []).append(row)

    results = []
    for (channel, metric, control), rows in sorted(grouped.items()):
        nondegenerate = [
            row for row in rows
            if not row["gpt2_degenerate"] and not row["distilgpt2_degenerate"]
        ]
        all_stats = agreement_stats(rows, delta_zero_tolerance)
        nondegenerate_stats = agreement_stats(nondegenerate, delta_zero_tolerance)
        results.append(
            {
                "channel": int(channel),
                "metric": metric,
                "control_baseline": control,
                "pearson_all": all_stats["pearson"],
                "spearman_all": all_stats["spearman"],
                "sign_agreement_fraction_all": all_stats["sign_agreement_fraction"],
                "mean_absolute_delta_difference_all": all_stats[
                    "mean_absolute_delta_difference"
                ],
                "matched_configurations": all_stats["count"],
                "pearson_nondegenerate": nondegenerate_stats["pearson"],
                "spearman_nondegenerate": nondegenerate_stats["spearman"],
                "sign_agreement_fraction_nondegenerate": nondegenerate_stats[
                    "sign_agreement_fraction"
                ],
                "mean_absolute_delta_difference_nondegenerate": nondegenerate_stats[
                    "mean_absolute_delta_difference"
                ],
                "matched_nondegenerate_configurations": nondegenerate_stats["count"],
            }
        )
    return results


def parameter_marginals(diagnostics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate deltas by individual Q, B, and epsilon values."""

    groups: dict[tuple[str, int, str, str, str, float], list[dict[str, Any]]] = {}
    for row in diagnostics:
        for parameter in ["q", "b", "epsilon"]:
            key = (
                row["model"],
                int(row["channel"]),
                row["metric"],
                row["control_baseline"],
                parameter,
                float(row[parameter]),
            )
            groups.setdefault(key, []).append(row)

    rows = []
    for (model, channel, metric, control, parameter, value), items in sorted(groups.items()):
        deltas = np.asarray([row["delta"] for row in items], dtype=np.float64)
        nondegenerate = [row for row in items if not row["degenerate_configuration"]]
        nondegenerate_deltas = np.asarray(
            [row["delta"] for row in nondegenerate],
            dtype=np.float64,
        )
        rows.append(
            {
                "model": model,
                "channel": int(channel),
                "metric": metric,
                "control_baseline": control,
                "parameter": parameter,
                "parameter_value": float(value),
                "configuration_count": len(items),
                "nondegenerate_count": len(nondegenerate),
                "mean_delta": nullable_mean(deltas),
                "median_delta": nullable_median(deltas),
                "fraction_negative_delta": fraction_negative(deltas),
                "mean_delta_nondegenerate": nullable_mean(nondegenerate_deltas),
                "fraction_negative_delta_nondegenerate": fraction_negative(
                    nondegenerate_deltas
                ),
            }
        )
    return rows


def shared_favorable_regimes(
    matched_rows: list[dict[str, Any]],
    delta_zero_tolerance: float,
) -> list[dict[str, Any]]:
    """Find Q-B-E regimes where both models have favorable nondegenerate deltas."""

    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for row in matched_rows:
        key = (int(row["channel"]), row["metric"], row["control_baseline"])
        grouped.setdefault(key, []).append(row)

    results = []
    for (channel, metric, control), rows in sorted(grouped.items()):
        nondegenerate = [
            row for row in rows
            if not row["gpt2_degenerate"] and not row["distilgpt2_degenerate"]
        ]
        favorable = [
            {**row, "average_delta": float((row["gpt2_delta"] + row["distilgpt2_delta"]) / 2)}
            for row in nondegenerate
            if row["gpt2_delta"] < 0 and row["distilgpt2_delta"] < 0
        ]
        unfavorable = [
            row for row in nondegenerate
            if row["gpt2_delta"] > 0 and row["distilgpt2_delta"] > 0
        ]
        near_zero = [
            row for row in nondegenerate
            if abs(row["gpt2_delta"]) <= delta_zero_tolerance
            and abs(row["distilgpt2_delta"]) <= delta_zero_tolerance
        ]
        favorable_sorted = sorted(favorable, key=lambda row: row["average_delta"])
        results.append(
            {
                "channel": int(channel),
                "metric": metric,
                "control_baseline": control,
                "total_shared_matched_configurations": len(rows),
                "shared_nondegenerate_configurations": len(nondegenerate),
                "shared_favorable_configurations": len(favorable_sorted),
                "shared_favorable_fraction": safe_fraction(
                    len(favorable_sorted),
                    len(nondegenerate),
                ),
                "shared_unfavorable_configurations": len(unfavorable),
                "shared_near_zero_configurations": len(near_zero),
                "top_20_shared_favorable_configurations": [
                    compact_shared_configuration(row)
                    for row in favorable_sorted[:20]
                ],
            }
        )
    return results


def compact_shared_configuration(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "q": float(row["q"]),
        "b": float(row["b"]),
        "epsilon": float(row["epsilon"]),
        "gpt2_delta": float(row["gpt2_delta"]),
        "distilgpt2_delta": float(row["distilgpt2_delta"]),
        "average_delta": float(row["average_delta"]),
    }


def heatmap_rows_for_pair(
    diagnostics: list[dict[str, Any]],
    first_parameter: str,
    second_parameter: str,
) -> list[dict[str, Any]]:
    """Aggregate diagnostics into rows suitable for 2D heatmaps."""

    grouped: dict[tuple[float, float], list[dict[str, Any]]] = {}
    for row in diagnostics:
        key = (float(row[first_parameter]), float(row[second_parameter]))
        grouped.setdefault(key, []).append(row)

    heatmap_rows = []
    for (first_value, second_value), rows in sorted(grouped.items()):
        deltas = np.asarray([row["delta"] for row in rows], dtype=np.float64)
        nondegenerate = [row for row in rows if not row["degenerate_configuration"]]
        nondegenerate_deltas = np.asarray(
            [row["delta"] for row in nondegenerate],
            dtype=np.float64,
        )
        heatmap_rows.append(
            {
                first_parameter: float(first_value),
                second_parameter: float(second_value),
                "mean_delta": nullable_mean(deltas),
                "nondegenerate_mean_delta": nullable_mean(nondegenerate_deltas),
                "fraction_negative": fraction_negative(deltas),
                "nondegenerate_fraction_negative": fraction_negative(nondegenerate_deltas),
                "count": len(rows),
                "nondegenerate_count": len(nondegenerate),
            }
        )
    return heatmap_rows


def write_heatmap_csvs(
    diagnostics: list[dict[str, Any]],
    output_dir: Path,
) -> None:
    """Write per-comparison CSVs for later heatmap plotting."""

    heatmap_dir = output_dir / "heatmap_data"
    heatmap_dir.mkdir(parents=True, exist_ok=True)
    groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = {}
    for row in diagnostics:
        key = (
            row["model"],
            int(row["channel"]),
            row["metric"],
            row["control_baseline"],
        )
        groups.setdefault(key, []).append(row)

    for (model, channel, metric, control), rows in sorted(groups.items()):
        metric_label = "anisotropy" if metric == "anisotropy_channel" else "mean_cosine"
        control_label = "random" if control == "random_trajectory" else "shuffled"
        stem = f"{model}_channel{channel}_{metric_label}_{control_label}"
        for first_parameter, second_parameter in [
            ("q", "b"),
            ("q", "epsilon"),
            ("b", "epsilon"),
        ]:
            csv_rows = heatmap_rows_for_pair(rows, first_parameter, second_parameter)
            write_csv(
                heatmap_dir / f"{stem}_{first_parameter}_{second_parameter}.csv",
                csv_rows,
            )


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def format_number(value: Any) -> str:
    if value is None:
        return "NA"
    return f"{float(value):.4g}"


def compact_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def best_region_label(shared_row: dict[str, Any]) -> str:
    top = shared_row["top_20_shared_favorable_configurations"]
    if not top:
        return "None"
    best = top[0]
    return f"Q={best['q']}, B={best['b']}, E={best['epsilon']}"


def write_combined_summary(
    path: Path,
    models: list[str],
    configs_by_model: dict[str, dict[str, Any]],
    degeneracy_summary: list[dict[str, Any]],
    cross_model: list[dict[str, Any]],
    shared: list[dict[str, Any]],
) -> None:
    """Write a Markdown summary for the 003B analysis."""

    degenerate_rows = [
        [
            row["model"],
            row["channel"],
            row["metric"],
            row["control_baseline"],
            format_number(row["fraction_degenerate"]),
            format_number(row["fraction_zero_delta"]),
            format_number(row["fraction_extreme_delta"]),
            format_number(row["fraction_negative_delta_all"]),
            format_number(row["fraction_negative_delta_nondegenerate"]),
            row["robust_effect_nondegenerate"],
        ]
        for row in degeneracy_summary
    ]
    cross_rows = [
        [
            row["channel"],
            row["metric"],
            row["control_baseline"],
            format_number(row["pearson_all"]),
            format_number(row["spearman_all"]),
            format_number(row["sign_agreement_fraction_all"]),
            format_number(row["pearson_nondegenerate"]),
            format_number(row["spearman_nondegenerate"]),
            format_number(row["sign_agreement_fraction_nondegenerate"]),
            row["matched_nondegenerate_configurations"],
        ]
        for row in cross_model
    ]
    shared_rows = [
        [
            row["channel"],
            row["metric"],
            row["control_baseline"],
            row["shared_favorable_configurations"],
            format_number(row["shared_favorable_fraction"]),
            best_region_label(row),
        ]
        for row in shared
    ]
    lines = [
        "# Experiment 003B Degeneracy Audit and Regime Mapping",
        "",
        "## Input",
        f"- models: {models}",
        f"- configurations per model: {configs_per_model(configs_by_model)}",
        f"- primary channels: {PRIMARY_CHANNELS}",
        f"- metrics: {PRIMARY_METRICS}",
        f"- controls: {PRIMARY_CONTROLS}",
        "",
        "## Degeneracy findings",
        compact_table(
            [
                "model",
                "channel",
                "metric",
                "control",
                "fraction_degenerate",
                "fraction_zero_delta",
                "fraction_extreme_delta",
                "fraction_negative_all",
                "fraction_negative_nondegenerate",
                "robust_effect_nondegenerate",
            ],
            degenerate_rows,
        ),
        "",
        "## Cross-model agreement",
        compact_table(
            [
                "channel",
                "metric",
                "control",
                "Pearson all",
                "Spearman all",
                "sign agreement all",
                "Pearson nondegenerate",
                "Spearman nondegenerate",
                "sign agreement nondegenerate",
                "matched nondegenerate count",
            ],
            cross_rows,
        ),
        "",
        "## Shared favorable regimes",
        compact_table(
            [
                "channel",
                "metric",
                "control",
                "shared favorable count",
                "shared favorable fraction",
                "best nondegenerate shared Q-B-E region",
            ],
            shared_rows,
        ),
        "",
        "## Interpretation",
        *interpretation_bullets(degeneracy_summary, cross_model, shared),
        "",
        "## Caveat",
        CAVEAT,
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def write_primary_regime_summary(
    path: Path,
    degeneracy_summary: list[dict[str, Any]],
    shared: list[dict[str, Any]],
) -> None:
    """Write a concise companion summary for quick review."""

    robust = [
        row for row in degeneracy_summary
        if row["robust_effect_nondegenerate"]
    ]
    lines = [
        "# Experiment 003B Primary Regime Summary",
        "",
        f"- robust nondegenerate comparison count: {len(robust)}",
        f"- shared favorable comparison count: {sum(row['shared_favorable_configurations'] > 0 for row in shared)}",
        "- Results are representation-level only.",
        "",
        "## Caveat",
        CAVEAT,
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def configs_per_model(configs_by_model: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        model: config.get("configurations_used", config.get("total_configurations"))
        for model, config in configs_by_model.items()
    }


def interpretation_bullets(
    degeneracy_summary: list[dict[str, Any]],
    cross_model: list[dict[str, Any]],
    shared: list[dict[str, Any]],
) -> list[str]:
    """Generate cautious, data-grounded interpretation bullets."""

    max_degenerate = max(
        (row["fraction_degenerate"] or 0.0 for row in degeneracy_summary),
        default=0.0,
    )
    robust_count = sum(row["robust_effect_nondegenerate"] for row in degeneracy_summary)
    best_agreement = max(
        (
            row["sign_agreement_fraction_nondegenerate"] or 0.0
            for row in cross_model
        ),
        default=0.0,
    )
    shared_count = sum(row["shared_favorable_configurations"] for row in shared)
    channel_reliability = compare_channel_reliability(degeneracy_summary)
    return [
        f"- Maximum degenerate-configuration fraction across primary summaries: {format_number(max_degenerate)}.",
        f"- Robust nondegenerate negative-effect summaries: {robust_count}.",
        f"- Best nondegenerate cross-model sign agreement: {format_number(best_agreement)}.",
        f"- Shared favorable nondegenerate configurations across all primary comparisons: {shared_count}.",
        f"- Channel reliability by robust nondegenerate count: {channel_reliability}.",
    ]


def compare_channel_reliability(degeneracy_summary: list[dict[str, Any]]) -> str:
    counts: dict[int, int] = {}
    for row in degeneracy_summary:
        counts.setdefault(int(row["channel"]), 0)
        counts[int(row["channel"])] += int(row["robust_effect_nondegenerate"])
    if not counts:
        return "insufficient data"
    return ", ".join(f"channel {channel}: {count}" for channel, count in sorted(counts.items()))


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    diagnostics: list[dict[str, Any]] = []
    configs_by_model: dict[str, dict[str, Any]] = {}
    for model in args.models:
        model_dir = args.input_dir / model
        metrics_path = model_dir / "per_configuration_metrics.json"
        config_path = model_dir / "config.json"
        metric_rows = load_json(metrics_path)
        configs_by_model[model] = load_json(config_path) if config_path.exists() else {}
        diagnostics.extend(
            reconstruct_delta_rows(
                metric_rows,
                model,
                delta_zero_tolerance=args.delta_zero_tolerance,
                extreme_delta_threshold=args.extreme_delta_threshold,
                collapse_std_threshold=args.collapse_std_threshold,
            )
        )

    degeneracy = summarize_degeneracy(
        diagnostics,
        minimum_nondegenerate_configs=args.minimum_nondegenerate_configs,
    )
    matched = match_cross_model_rows(diagnostics)
    cross_model = compute_cross_model_agreement(matched, args.delta_zero_tolerance)
    marginals = parameter_marginals(diagnostics)
    shared = shared_favorable_regimes(matched, args.delta_zero_tolerance)

    write_json(args.output_dir / "all_configuration_diagnostics.json", diagnostics)
    write_json(args.output_dir / "degeneracy_summary.json", degeneracy)
    write_json(args.output_dir / "cross_model_agreement.json", cross_model)
    write_json(args.output_dir / "parameter_marginals.json", marginals)
    write_json(args.output_dir / "shared_favorable_regimes.json", shared)
    write_heatmap_csvs(diagnostics, args.output_dir)
    write_primary_regime_summary(
        args.output_dir / "primary_regime_summary.md",
        degeneracy,
        shared,
    )
    write_combined_summary(
        args.output_dir / "combined_analysis_summary.md",
        args.models,
        configs_by_model,
        degeneracy,
        cross_model,
        shared,
    )
    return {
        "diagnostics": diagnostics,
        "degeneracy_summary": degeneracy,
        "cross_model_agreement": cross_model,
        "parameter_marginals": marginals,
        "shared_favorable_regimes": shared,
    }


def main() -> None:
    args = parse_args()
    analyze(args)


if __name__ == "__main__":
    main()
