"""Experiment 005: deterministic chaotic response-surface fingerprinting.

This paper experiment treats deterministic Q-B-E response surfaces as
representation-level fingerprints for frozen input embeddings and evaluates
whether broad model families are reflected in those signatures. Experiment 004A
moved ChaosProbe away from a chaos-vs-random dominance claim; this script also
does not evaluate generation, downstream performance, safety, jailbreaks,
prompt injection, or robustness to attacks.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chaosprobe.descriptors import channel_view, compute_descriptors
from chaosprobe.embeddings import get_token_embeddings
from chaosprobe.metrics import anisotropy, linear_cka, mean_cosine_similarity
from chaosprobe.trajectory import generate_skew_tent_trajectory, normalize_to_unit_interval


PROMPT_PATH = Path(__file__).with_name("prompts_001.json")
DEFAULT_OUTPUT_DIR = Path("outputs") / "experiment_005_response_fingerprinting"
MODEL_FAMILIES = {
    "gpt2": "autoregressive_gpt",
    "distilgpt2": "autoregressive_gpt",
    "bert-base-uncased": "masked_encoder",
    "roberta-base": "masked_encoder",
}
Q_VALUES = [0.06, 0.16, 0.26, 0.36, 0.46, 0.56, 0.66, 0.76, 0.86, 0.96]
B_VALUES = [0.06, 0.16, 0.26, 0.36, 0.46]
EPSILON_VALUES = [0.06, 0.16]
DEFAULT_CHANNELS = [0, 3]
METRICS = [
    "mean_cosine_similarity",
    "linear_cka",
    "anisotropy_channel",
    "effective_rank_channel",
]
TRAJECTORY_LEN = 1000
NORMALIZATION = "global"
BOOTSTRAP_SEED = 12345
CAVEAT = (
    "This experiment evaluates deterministic representation-level response "
    "signatures of frozen input embeddings. It does not establish improved "
    "downstream performance, reasoning, generation quality, robustness to attacks, "
    "safety, jailbreak detection, or prompt-injection detection."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Experiment 005 response fingerprinting.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--models", nargs="+", default=list(MODEL_FAMILIES.keys()), choices=list(MODEL_FAMILIES.keys()))
    parser.add_argument("--max-prompts", type=int, default=0)
    parser.add_argument("--max-configs", type=int, default=0)
    parser.add_argument("--channels", nargs="+", type=int, default=DEFAULT_CHANNELS)
    parser.add_argument("--bootstrap-iterations", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict-checkpoint-validation", action="store_true")
    parser.add_argument("--exclude-special-tokens", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def fixed_grid() -> list[dict[str, float]]:
    """Return the deterministic 100-configuration Q-B-E grid."""

    return [
        {"q": q, "b": b, "epsilon": epsilon}
        for q in Q_VALUES
        for b in B_VALUES
        for epsilon in EPSILON_VALUES
    ]


def apply_limit(items: list[Any], limit: int, name: str) -> list[Any]:
    if limit < 0:
        raise ValueError(f"{name} must be greater than or equal to 0")
    if limit == 0:
        return items
    return items[:limit]


def build_run_signature(
    models: list[str],
    prompt_count: int,
    max_prompts: int,
    grid_configurations: int,
    max_configs: int,
    channels: list[int],
    exclude_special_tokens: bool,
) -> dict[str, Any]:
    """Build the checkpoint-affecting run signature."""

    return {
        "experiment_id": "experiment_005_response_fingerprinting",
        "models": list(models),
        "prompt_count": int(prompt_count),
        "max_prompts": int(max_prompts),
        "grid_configurations": int(grid_configurations),
        "max_configs": int(max_configs),
        "channels": list(channels),
        "metrics": list(METRICS),
        "trajectory_len": int(TRAJECTORY_LEN),
        "normalization": NORMALIZATION,
        "exclude_special_tokens": bool(exclude_special_tokens),
        "Q_VALUES": list(Q_VALUES),
        "B_VALUES": list(B_VALUES),
        "EPSILON_VALUES": list(EPSILON_VALUES),
    }


def validate_run_signature(
    output_dir: Path,
    current_signature: dict[str, Any],
    resume: bool,
) -> None:
    """Prevent accidental mixing of smoke/full checkpoints."""

    config_path = output_dir / "config.json"
    checkpoint_path = output_dir / "per_configuration_checkpoint.json"
    if resume and config_path.exists():
        with config_path.open("r", encoding="utf-8") as handle:
            existing_config = json.load(handle)
        existing_signature = existing_config.get("run_signature", existing_config)
        mismatches = []
        for field, current_value in current_signature.items():
            existing_value = existing_signature.get(field)
            if existing_value != current_value:
                mismatches.append(
                    f"{field}: existing={existing_value!r}, current={current_value!r}"
                )
        if mismatches:
            raise ValueError(
                "Existing output directory has incompatible run signature: "
                + "; ".join(mismatches)
            )
    if not resume and checkpoint_path.exists():
        raise ValueError(
            "per_configuration_checkpoint.json already exists. "
            "Delete the output directory, use a new output directory, or rerun with --resume."
        )


def checkpoint_key(
    model: str,
    q: float,
    b: float,
    epsilon: float,
    channel: int,
) -> tuple[str, float, float, float, int]:
    """Canonical checkpoint identity for one model/config/channel."""

    return (
        model,
        round(float(q), 10),
        round(float(b), 10),
        round(float(epsilon), 10),
        int(channel),
    )


def row_checkpoint_key(row: dict[str, Any]) -> tuple[str, float, float, float, int]:
    return checkpoint_key(row["model"], row["q"], row["b"], row["epsilon"], row["channel"])


def key_to_list(key: tuple[str, float, float, float, int]) -> list[Any]:
    model, q, b, epsilon, channel = key
    return [model, float(q), float(b), float(epsilon), int(channel)]


def keys_to_lists(keys: set[tuple[str, float, float, float, int]] | list[tuple[str, float, float, float, int]]) -> list[list[Any]]:
    return [key_to_list(key) for key in sorted(keys)]


def expected_checkpoint_keys(
    models: list[str],
    grid: list[dict[str, float]],
    channels: list[int],
) -> set[tuple[str, float, float, float, int]]:
    return {
        checkpoint_key(model, config["q"], config["b"], config["epsilon"], channel)
        for model in models
        for config in grid
        for channel in channels
    }


def load_prompts(path: Path = PROMPT_PATH) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        prompts = json.load(handle)
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("prompts file must contain a non-empty list")
    return prompts


def filter_special_tokens(
    embedding: np.ndarray,
    tokens: list[str],
    special_tokens_mask: list[bool] | None,
    exclude_special_tokens: bool,
) -> tuple[np.ndarray, list[str], int]:
    """Remove special-token rows when requested."""

    matrix = np.asarray(embedding, dtype=np.float64)
    if not exclude_special_tokens:
        return matrix, tokens, 0
    if special_tokens_mask is None:
        return matrix, tokens, 0
    if len(special_tokens_mask) != matrix.shape[0]:
        raise ValueError("special_tokens_mask length must match embedding rows")
    keep = np.asarray([not bool(value) for value in special_tokens_mask], dtype=bool)
    if not np.any(keep):
        raise ValueError("all tokens were removed by special-token filtering")
    return matrix[keep], [token for token, keep_token in zip(tokens, keep) if keep_token], int(np.sum(~keep))


def prepare_normalized_matrices(
    embedding_items: list[dict[str, Any]],
    exclude_special_tokens: bool,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    matrices = []
    metadata = []
    for index, item in enumerate(embedding_items):
        filtered_embedding, tokens, removed = filter_special_tokens(
            item["embedding"],
            item["tokens"],
            item.get("special_tokens_mask"),
            exclude_special_tokens,
        )
        normalized = normalize_to_unit_interval(filtered_embedding, mode=NORMALIZATION)
        matrices.append(normalized)
        metadata.append(
            {
                "prompt_index": index,
                "text": item["text"],
                "token_count": int(normalized.shape[0]),
                "removed_special_tokens": removed,
                "tokens": tokens,
            }
        )
    return matrices, metadata


def effective_rank_channel(matrix: np.ndarray) -> tuple[float, bool]:
    """Return normalized effective rank and collapsed flag."""

    values = np.asarray(matrix, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("matrix must be 2D")
    if not np.all(np.isfinite(values)):
        raise ValueError("matrix must contain only finite values")
    if values.size == 0 or np.all(values == 0):
        return 0.0, True
    singular_values = np.linalg.svd(values, compute_uv=False)
    total = float(np.sum(singular_values))
    if total <= 0 or not np.isfinite(total):
        return 0.0, True
    probabilities = singular_values / total
    probabilities = probabilities[probabilities > 0]
    entropy = -float(np.sum(probabilities * np.log(probabilities)))
    rank = float(np.exp(entropy))
    denominator = max(1, min(values.shape))
    normalized_rank = float(np.clip(rank / denominator, 0.0, 1.0))
    return normalized_rank, False


def descriptor_channel_metric_row(
    model: str,
    config: dict[str, float],
    channel: int,
    prompt_index: int,
    normalized: np.ndarray,
    descriptors: np.ndarray,
) -> tuple[dict[str, Any], bool]:
    """Compute all Experiment 005 metrics for one descriptor channel."""

    descriptor_channel = channel_view(descriptors, channel)
    effective_rank, collapsed = effective_rank_channel(descriptor_channel)
    return (
        {
            "model": model,
            "prompt_index": int(prompt_index),
            "q": float(config["q"]),
            "b": float(config["b"]),
            "epsilon": float(config["epsilon"]),
            "channel": int(channel),
            "mean_cosine_similarity": mean_cosine_similarity(normalized, descriptor_channel),
            "linear_cka": linear_cka(normalized, descriptor_channel),
            "anisotropy_channel": anisotropy(descriptor_channel),
            "effective_rank_channel": effective_rank,
            "collapsed": bool(collapsed),
        },
        collapsed,
    )


def prompt_metric_rows_for_channels(
    model: str,
    config: dict[str, float],
    channels: list[int],
    normalized_matrices: list[np.ndarray],
    trajectory: np.ndarray,
) -> dict[int, dict[str, Any]]:
    """Compute prompt metrics for multiple channels with one descriptor call per prompt."""

    channel_results = {
        int(channel): {"prompt_metrics": [], "collapsed_prompt_cases": 0}
        for channel in channels
    }
    for prompt_index, normalized in enumerate(normalized_matrices):
        descriptors = compute_descriptors(normalized, trajectory, config["epsilon"], config["b"])
        for channel in channels:
            row, collapsed = descriptor_channel_metric_row(
                model,
                config,
                int(channel),
                prompt_index,
                normalized,
                descriptors,
            )
            channel_results[int(channel)]["prompt_metrics"].append(row)
            channel_results[int(channel)]["collapsed_prompt_cases"] += int(collapsed)
    return channel_results


def aggregate_prompt_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, float, float, float, int, str], list[float]] = {}
    collapsed: dict[tuple[str, float, float, float, int, str], int] = {}
    prompt_counts: dict[tuple[str, float, float, float, int, str], set[int]] = {}
    for row in rows:
        for metric in METRICS:
            key = (
                row["model"],
                row["q"],
                row["b"],
                row["epsilon"],
                int(row["channel"]),
                metric,
            )
            grouped.setdefault(key, []).append(float(row[metric]))
            collapsed.setdefault(key, 0)
            collapsed[key] += int(row["collapsed"]) if metric == "effective_rank_channel" else 0
            prompt_counts.setdefault(key, set()).add(int(row["prompt_index"]))

    aggregates = []
    for (model, q, b, epsilon, channel, metric), values in sorted(grouped.items()):
        array = np.asarray(values, dtype=np.float64)
        q25, q75 = np.percentile(array, [25, 75])
        aggregates.append(
            {
                "model": model,
                "q": float(q),
                "b": float(b),
                "epsilon": float(epsilon),
                "channel": int(channel),
                "metric": metric,
                "mean": float(np.mean(array)),
                "std": float(np.std(array)),
                "median": float(np.median(array)),
                "iqr": float(q75 - q25),
                "min": float(np.min(array)),
                "max": float(np.max(array)),
                "prompt_count": len(prompt_counts[(model, q, b, epsilon, channel, metric)]),
                "collapsed_prompt_cases": int(collapsed[(model, q, b, epsilon, channel, metric)]),
            }
        )
    return aggregates


def serialize_checkpoint_payload(row: dict[str, Any]) -> str:
    return json.dumps(row, sort_keys=True)


def audit_checkpoint_rows(
    rows: list[dict[str, Any]],
    expected_keys: set[tuple[str, float, float, float, int]],
    strict: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    grouped: dict[tuple[str, float, float, float, int], list[dict[str, Any]]] = {}
    extra = set()
    for row in rows:
        key = row_checkpoint_key(row)
        if key in expected_keys:
            grouped.setdefault(key, []).append(row)
        else:
            extra.add(key)
    deduped = []
    duplicates = []
    conflicts = []
    for key, key_rows in sorted(grouped.items()):
        payloads = {serialize_checkpoint_payload(row) for row in key_rows}
        if len(key_rows) > 1:
            duplicates.append(key)
        if len(payloads) > 1:
            conflicts.append(key)
            if strict:
                raise ValueError(f"Conflicting checkpoint rows for key {key}")
        deduped.append(key_rows[-1])
    completed = {row_checkpoint_key(row) for row in deduped}
    audit = {
        "expected_keys": len(expected_keys),
        "completed_keys": len(completed),
        "missing_keys": keys_to_lists(expected_keys - completed),
        "extra_keys": keys_to_lists(extra),
        "duplicate_keys": keys_to_lists(duplicates),
        "conflicting_duplicate_keys": keys_to_lists(conflicts),
        "run_signature_validation": "current expected key set",
    }
    return deduped, audit


def load_checkpoint(
    path: Path,
    expected_keys: set[tuple[str, float, float, float, int]],
    strict: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not path.exists():
        return audit_checkpoint_rows([], expected_keys, strict=False)
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"{path} must contain a list")
    return audit_checkpoint_rows(payload, expected_keys, strict=strict)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    os.replace(temp_path, path)


def replace_checkpoint_row(rows: list[dict[str, Any]], new_row: dict[str, Any]) -> list[dict[str, Any]]:
    key = row_checkpoint_key(new_row)
    merged = [row for row in rows if row_checkpoint_key(row) != key]
    merged.append(new_row)
    return sorted(merged, key=row_checkpoint_key)


def flatten_checkpoint_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    prompt_rows = []
    for row in rows:
        prompt_rows.extend(row["prompt_metrics"])
    return sorted(
        prompt_rows,
        key=lambda row: (
            row["model"],
            row["q"],
            row["b"],
            row["epsilon"],
            row["channel"],
            row["prompt_index"],
        ),
    )


def signature_dimension_order(
    grid: list[dict[str, float]],
    channels: list[int],
    metrics: list[str] = METRICS,
) -> list[tuple[float, float, float, int, str]]:
    return [
        (config["q"], config["b"], config["epsilon"], channel, metric)
        for config in grid
        for channel in channels
        for metric in metrics
    ]


def build_model_signatures(
    aggregates: list[dict[str, Any]],
    models: list[str],
    grid: list[dict[str, float]],
    channels: list[int],
) -> dict[str, Any]:
    lookup = {
        (
            row["model"],
            row["q"],
            row["b"],
            row["epsilon"],
            int(row["channel"]),
            row["metric"],
        ): row["mean"]
        for row in aggregates
    }
    dimensions = signature_dimension_order(grid, channels)
    combined = {}
    metric_specific = {metric: {} for metric in METRICS}
    channel_specific = {str(channel): {} for channel in channels}
    for model in models:
        values = []
        for q, b, epsilon, channel, metric in dimensions:
            values.append(float(lookup[(model, q, b, epsilon, channel, metric)]))
        combined[model] = values
        for metric in METRICS:
            metric_specific[metric][model] = [
                float(lookup[(model, q, b, epsilon, channel, metric)])
                for q, b, epsilon, channel, dim_metric in dimensions
                if dim_metric == metric
            ]
        for channel in channels:
            channel_specific[str(channel)][model] = [
                float(lookup[(model, q, b, epsilon, dim_channel, metric)])
                for q, b, epsilon, dim_channel, metric in dimensions
                if dim_channel == channel
            ]
    return {
        "combined": combined,
        "metric_specific": metric_specific,
        "channel_specific": channel_specific,
        "dimension_count": len(dimensions),
    }


def zscore_signatures(signatures: dict[str, list[float]]) -> tuple[dict[str, list[float]], int]:
    models = list(signatures)
    matrix = np.asarray([signatures[model] for model in models], dtype=np.float64)
    means = np.mean(matrix, axis=0)
    stds = np.std(matrix, axis=0)
    zero_variance = stds == 0
    z = np.divide(matrix - means, stds, out=np.zeros_like(matrix), where=~zero_variance)
    return {model: z[index].tolist() for index, model in enumerate(models)}, int(np.sum(zero_variance))


def cosine_similarity_vector(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def pairwise_matrices(signatures: dict[str, list[float]]) -> dict[str, Any]:
    z, zero_variance = zscore_signatures(signatures)
    models = list(signatures)
    arrays = {model: np.asarray(z[model], dtype=np.float64) for model in models}
    matrices = {
        "pearson": empty_matrix(models),
        "spearman": empty_matrix(models),
        "cosine": empty_matrix(models),
        "euclidean": empty_matrix(models),
    }
    for left in models:
        for right in models:
            a = arrays[left]
            b = arrays[right]
            matrices["pearson"][left][right] = safe_corr(a, b, "pearson")
            matrices["spearman"][left][right] = safe_corr(a, b, "spearman")
            matrices["cosine"][left][right] = cosine_similarity_vector(a, b)
            matrices["euclidean"][left][right] = float(np.linalg.norm(a - b))
    return {"zero_variance_dimensions": zero_variance, "matrices": matrices}


def empty_matrix(models: list[str]) -> dict[str, dict[str, float]]:
    return {left: {right: 0.0 for right in models} for left in models}


def safe_corr(a: np.ndarray, b: np.ndarray, method: str) -> float:
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    if method == "pearson":
        value = pearsonr(a, b).statistic
    else:
        value = spearmanr(a, b).correlation
    if value is None or not np.isfinite(value):
        return 0.0
    return float(value)


def build_similarity_matrices(signatures: dict[str, Any]) -> dict[str, Any]:
    result = {"combined": pairwise_matrices(signatures["combined"])}
    for metric, metric_signatures in signatures["metric_specific"].items():
        result[f"metric:{metric}"] = pairwise_matrices(metric_signatures)
    for channel, channel_signatures in signatures["channel_specific"].items():
        result[f"channel:{channel}"] = pairwise_matrices(channel_signatures)
    return result


def nearest_neighbor_family_results(
    combined_matrices: dict[str, Any],
    families: dict[str, str],
) -> dict[str, Any]:
    matrices = combined_matrices["matrices"]
    results = {}
    for method in ["pearson", "spearman", "cosine", "euclidean"]:
        rows = []
        for model in matrices[method]:
            candidates = {other: value for other, value in matrices[method][model].items() if other != model}
            if method == "euclidean":
                neighbor = min(candidates, key=candidates.get)
            else:
                neighbor = max(candidates, key=candidates.get)
            rows.append(
                {
                    "model": model,
                    "nearest_neighbor": neighbor,
                    "same_family": families[model] == families[neighbor],
                    "value": candidates[neighbor],
                }
            )
        results[method] = {
            "rows": rows,
            "nearest_neighbor_family_accuracy": float(np.mean([row["same_family"] for row in rows])) if rows else 0.0,
            "mutual_pair_recovery": mutual_pair_recovery(rows),
        }
    return results


def mutual_pair_recovery(rows: list[dict[str, Any]]) -> dict[str, bool]:
    mapping = {row["model"]: row["nearest_neighbor"] for row in rows}
    return {
        "gpt2_distilgpt2": mapping.get("gpt2") == "distilgpt2" and mapping.get("distilgpt2") == "gpt2",
        "bert_roberta": mapping.get("bert-base-uncased") == "roberta-base" and mapping.get("roberta-base") == "bert-base-uncased",
    }


def within_between_similarity(matrix: dict[str, dict[str, float]], families: dict[str, str]) -> tuple[float, float]:
    within = []
    between = []
    models = list(matrix)
    for i, left in enumerate(models):
        for right in models[i + 1:]:
            if families[left] == families[right]:
                within.append(matrix[left][right])
            else:
                between.append(matrix[left][right])
    return float(np.mean(within)) if within else 0.0, float(np.mean(between)) if between else 0.0


def bootstrap_family_stability(
    prompt_rows: list[dict[str, Any]],
    models: list[str],
    grid: list[dict[str, float]],
    channels: list[int],
    iterations: int,
    families: dict[str, str],
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    if iterations < 0:
        raise ValueError("bootstrap_iterations must be greater than or equal to 0")
    prompt_indices = sorted({int(row["prompt_index"]) for row in prompt_rows})
    if not prompt_indices or iterations == 0:
        return bootstrap_summary([])
    rows_by_prompt_index = index_rows_by_prompt_index(prompt_rows)
    rng = np.random.default_rng(seed)
    iteration_rows = []
    for _ in range(iterations):
        sample = rng.choice(prompt_indices, size=len(prompt_indices), replace=True).tolist()
        sampled_rows = sample_rows_by_prompt_index(rows_by_prompt_index, sample)
        aggregates = aggregate_prompt_rows(sampled_rows)
        signatures = build_model_signatures(aggregates, models, grid, channels)
        matrices = build_similarity_matrices(signatures)["combined"]["matrices"]
        pearson_within, pearson_between = within_between_similarity(matrices["pearson"], families)
        spearman_within, spearman_between = within_between_similarity(matrices["spearman"], families)
        pearson_nn = nearest_neighbor_family_results({"matrices": matrices}, families)["pearson"]["mutual_pair_recovery"]
        spearman_nn = nearest_neighbor_family_results({"matrices": matrices}, families)["spearman"]["mutual_pair_recovery"]
        iteration_rows.append(
            {
                "pearson_within_gt_between": pearson_within > pearson_between,
                "spearman_within_gt_between": spearman_within > spearman_between,
                "pearson_gpt_pair": pearson_nn["gpt2_distilgpt2"],
                "pearson_encoder_pair": pearson_nn["bert_roberta"],
                "spearman_gpt_pair": spearman_nn["gpt2_distilgpt2"],
                "spearman_encoder_pair": spearman_nn["bert_roberta"],
            }
        )
    return bootstrap_summary(iteration_rows)


def index_rows_by_prompt_index(prompt_rows: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    """Group prompt-metric rows once so bootstrap draws use direct lookup."""

    rows_by_prompt_index: dict[int, list[dict[str, Any]]] = {}
    for row in prompt_rows:
        rows_by_prompt_index.setdefault(int(row["prompt_index"]), []).append(row)
    return rows_by_prompt_index


def sample_rows_by_prompt_index(
    rows_by_prompt_index: dict[int, list[dict[str, Any]]],
    sampled_prompt_indices: list[int],
) -> list[dict[str, Any]]:
    """Return bootstrap-sampled rows while renumbering prompt indices per draw."""

    sampled_rows = []
    for draw_index, prompt_index in enumerate(sampled_prompt_indices):
        for row in rows_by_prompt_index[int(prompt_index)]:
            sampled = dict(row)
            sampled["prompt_index"] = draw_index
            sampled_rows.append(sampled)
    return sampled_rows


def bootstrap_summary(iteration_rows: list[dict[str, bool]]) -> dict[str, Any]:
    if not iteration_rows:
        return {
            "iterations": 0,
            "fraction_within_family_greater_than_between_family_Pearson": None,
            "fraction_within_family_greater_than_between_family_Spearman": None,
            "fraction_gpt_pair_mutual_nearest_Pearson": None,
            "fraction_encoder_pair_mutual_nearest_Pearson": None,
            "fraction_both_expected_pairs_recovered_Pearson": None,
            "fraction_gpt_pair_mutual_nearest_Spearman": None,
            "fraction_encoder_pair_mutual_nearest_Spearman": None,
            "fraction_both_expected_pairs_recovered_Spearman": None,
        }
    return {
        "iterations": len(iteration_rows),
        "fraction_within_family_greater_than_between_family_Pearson": fraction(row["pearson_within_gt_between"] for row in iteration_rows),
        "fraction_within_family_greater_than_between_family_Spearman": fraction(row["spearman_within_gt_between"] for row in iteration_rows),
        "fraction_gpt_pair_mutual_nearest_Pearson": fraction(row["pearson_gpt_pair"] for row in iteration_rows),
        "fraction_encoder_pair_mutual_nearest_Pearson": fraction(row["pearson_encoder_pair"] for row in iteration_rows),
        "fraction_both_expected_pairs_recovered_Pearson": fraction(row["pearson_gpt_pair"] and row["pearson_encoder_pair"] for row in iteration_rows),
        "fraction_gpt_pair_mutual_nearest_Spearman": fraction(row["spearman_gpt_pair"] for row in iteration_rows),
        "fraction_encoder_pair_mutual_nearest_Spearman": fraction(row["spearman_encoder_pair"] for row in iteration_rows),
        "fraction_both_expected_pairs_recovered_Spearman": fraction(row["spearman_gpt_pair"] and row["spearman_encoder_pair"] for row in iteration_rows),
    }


def fraction(values) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(np.mean(values))


def collapsed_fraction_by_model(prompt_rows: list[dict[str, Any]]) -> dict[str, float]:
    result = {}
    for model in sorted({row["model"] for row in prompt_rows}):
        model_rows = [row for row in prompt_rows if row["model"] == model]
        result[model] = float(np.mean([row["collapsed"] for row in model_rows])) if model_rows else 0.0
    return result


def evaluate_fingerprint_hypothesis(
    nearest: dict[str, Any],
    bootstrap: dict[str, Any],
    collapsed_fractions: dict[str, float],
    zero_variance_dimensions: int,
    combined_signature_length: int,
) -> dict[str, Any]:
    criteria = [
        criterion("combined Pearson nearest-neighbor family accuracy", 0.75, nearest["pearson"]["nearest_neighbor_family_accuracy"], nearest["pearson"]["nearest_neighbor_family_accuracy"] >= 0.75),
        criterion("combined Spearman nearest-neighbor family accuracy", 0.75, nearest["spearman"]["nearest_neighbor_family_accuracy"], nearest["spearman"]["nearest_neighbor_family_accuracy"] >= 0.75),
        criterion("combined Pearson at least one expected mutual pair", True, any(nearest["pearson"]["mutual_pair_recovery"].values()), any(nearest["pearson"]["mutual_pair_recovery"].values())),
        criterion("combined Spearman at least one expected mutual pair", True, any(nearest["spearman"]["mutual_pair_recovery"].values()), any(nearest["spearman"]["mutual_pair_recovery"].values())),
        criterion("bootstrap Pearson within-family > between-family", 0.80, bootstrap["fraction_within_family_greater_than_between_family_Pearson"], value_at_least(bootstrap["fraction_within_family_greater_than_between_family_Pearson"], 0.80)),
        criterion("bootstrap Spearman within-family > between-family", 0.80, bootstrap["fraction_within_family_greater_than_between_family_Spearman"], value_at_least(bootstrap["fraction_within_family_greater_than_between_family_Spearman"], 0.80)),
        criterion("combined zero-variance dimensions < 20%", 0.20, safe_ratio(zero_variance_dimensions, combined_signature_length), safe_ratio(zero_variance_dimensions, combined_signature_length) < 0.20),
    ]
    for model, collapsed in sorted(collapsed_fractions.items()):
        criteria.append(criterion(f"{model} collapsed prompt/config/channel cases < 20%", 0.20, collapsed, collapsed < 0.20))
    return {"criteria": criteria, "overall_fingerprinting_hypothesis_passed": all(row["passed"] for row in criteria)}


def value_at_least(value: float | None, threshold: float) -> bool:
    return value is not None and value >= threshold


def safe_ratio(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 1.0
    return float(numerator) / float(denominator)


def criterion(name: str, required: Any, observed: Any, passed: bool) -> dict[str, Any]:
    return {"criterion": name, "required_threshold": required, "observed_value": observed, "passed": bool(passed)}


def format_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    minutes, remaining_seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {remaining_seconds}s"
    if minutes:
        return f"{minutes}m {remaining_seconds}s"
    return f"{remaining_seconds}s"


def progress_message(
    model_index: int,
    model_count: int,
    model: str,
    config_index: int,
    config_count: int,
    channel_count: int,
    completed_keys: int,
    expected_keys: int,
    start_time: float,
) -> str:
    elapsed = time.perf_counter() - start_time
    remaining = 0.0
    if completed_keys:
        remaining = (elapsed / completed_keys) * max(0, expected_keys - completed_keys)
    return (
        f"model {model_index}/{model_count} {model}; "
        f"configuration {config_index}/{config_count}; "
        f"channels per config={channel_count}; "
        f"completed keys {completed_keys}/{expected_keys}; "
        f"elapsed={format_duration(elapsed)}; eta={format_duration(remaining)}"
    )


def run_model(
    model: str,
    model_index: int,
    model_count: int,
    prompts: list[dict[str, Any]],
    grid: list[dict[str, float]],
    channels: list[int],
    checkpoint_rows: list[dict[str, Any]],
    expected_keys: set[tuple[str, float, float, float, int]],
    output_dir: Path,
    exclude_special_tokens: bool,
    strict: bool,
    start_time: float,
) -> list[dict[str, Any]]:
    completed = {row_checkpoint_key(row) for row in checkpoint_rows}
    texts = [prompt["text"] for prompt in prompts]
    embeddings = get_token_embeddings(texts, model_name=model, layer="input", device="cpu")
    normalized_matrices, _ = prepare_normalized_matrices(embeddings["items"], exclude_special_tokens)
    trajectory_cache: dict[tuple[float, float], np.ndarray] = {}
    for config_index, config in enumerate(grid, start=1):
        trajectory_key = (config["q"], config["b"])
        if trajectory_key not in trajectory_cache:
            trajectory_cache[trajectory_key] = generate_skew_tent_trajectory(config["q"], config["b"], TRAJECTORY_LEN)
        trajectory = trajectory_cache[trajectory_key]
        missing_channels = [
            int(channel) for channel in channels
            if checkpoint_key(model, config["q"], config["b"], config["epsilon"], int(channel)) not in completed
        ]
        if not missing_channels:
            continue
        channel_results = prompt_metric_rows_for_channels(
            model,
            config,
            missing_channels,
            normalized_matrices,
            trajectory,
        )
        for channel in missing_channels:
            key = checkpoint_key(model, config["q"], config["b"], config["epsilon"], channel)
            result = channel_results[int(channel)]
            row = {
                "model": model,
                "q": float(config["q"]),
                "b": float(config["b"]),
                "epsilon": float(config["epsilon"]),
                "channel": int(channel),
                "prompt_metrics": result["prompt_metrics"],
                "collapsed_prompt_cases": int(result["collapsed_prompt_cases"]),
            }
            checkpoint_rows = replace_checkpoint_row(checkpoint_rows, row)
            checkpoint_rows, audit = audit_checkpoint_rows(checkpoint_rows, expected_keys, strict=strict)
            atomic_write_json(output_dir / "per_configuration_checkpoint.json", checkpoint_rows)
            atomic_write_json(output_dir / "checkpoint_audit.json", audit)
            completed.add(key)
            print(
                progress_message(
                    model_index,
                    model_count,
                    model,
                    config_index,
                    len(grid),
                    len(channels),
                    len(completed),
                    len(expected_keys),
                    start_time,
                )
            )
    del embeddings
    gc.collect()
    return checkpoint_rows


def write_summary(
    path: Path,
    models: list[str],
    grid: list[dict[str, float]],
    channels: list[int],
    nearest: dict[str, Any],
    bootstrap: dict[str, Any],
    hypothesis: dict[str, Any],
) -> None:
    lines = [
        "# Experiment 005 Response-Surface Fingerprinting",
        "",
        "## Scientific question",
        "Do transformer models exhibit stable, model-family-specific response signatures when frozen input embeddings are probed across a deterministic neurochaotic Q-B-E parameter surface?",
        "",
        "## Pivot rationale",
        "Experiment 004A showed that chaos-vs-random directional dominance is not seed-robust. Therefore, this experiment evaluates deterministic chaotic response signatures as model fingerprints rather than claiming geometry improvement over random controls.",
        "",
        "## Models and families",
        *[f"- {model}: {MODEL_FAMILIES[model]}" for model in models],
        "",
        "## Q-B-E grid",
        f"- configurations: {len(grid)}",
        "",
        "## Channels and metrics",
        f"- channels: {channels}",
        f"- metrics: {METRICS}",
        "",
        "## Aggregate nearest-neighbor results",
        json.dumps(nearest, indent=2),
        "",
        "## Similarity matrices summary",
        "- See signature_similarity_matrices.json",
        "",
        "## Bootstrap family stability",
        json.dumps(bootstrap, indent=2),
        "",
        "## Preregistered criteria",
        *[f"- {row['criterion']}: observed={row['observed_value']}, required={row['required_threshold']}, passed={row['passed']}" for row in hypothesis["criteria"]],
        "",
        "## Overall decision",
        f"- overall_fingerprinting_hypothesis_passed: {hypothesis['overall_fingerprinting_hypothesis_passed']}",
        "",
        "## Interpretation",
        "- This experiment evaluates deterministic response signatures, not geometry improvement over random controls.",
        "",
        "## Caveat",
        CAVEAT,
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    prompts = apply_limit(load_prompts(), args.max_prompts, "max_prompts")
    grid = apply_limit(fixed_grid(), args.max_configs, "max_configs")
    channels = sorted(set(args.channels))
    for channel in channels:
        if channel not in DEFAULT_CHANNELS:
            raise ValueError("Experiment 005 supports only channels 0 and 3")

    families = {model: MODEL_FAMILIES[model] for model in args.models}
    expected_keys = expected_checkpoint_keys(args.models, grid, channels)
    run_signature = build_run_signature(
        args.models,
        len(prompts),
        args.max_prompts,
        len(grid),
        args.max_configs,
        channels,
        bool(args.exclude_special_tokens),
    )
    validate_run_signature(args.output_dir, run_signature, args.resume)
    if args.resume:
        checkpoint_rows, audit = load_checkpoint(args.output_dir / "per_configuration_checkpoint.json", expected_keys, args.strict_checkpoint_validation)
    else:
        checkpoint_rows, audit = audit_checkpoint_rows([], expected_keys, strict=False)
    atomic_write_json(args.output_dir / "checkpoint_audit.json", audit)

    config = {
        "experiment_id": "experiment_005_response_fingerprinting",
        "models": args.models,
        "families": families,
        "prompt_count": len(prompts),
        "max_prompts": args.max_prompts,
        "grid_configurations": len(grid),
        "max_configs": args.max_configs,
        "channels": channels,
        "metrics": METRICS,
        "trajectory_len": TRAJECTORY_LEN,
        "normalization": NORMALIZATION,
        "exclude_special_tokens": bool(args.exclude_special_tokens),
        "bootstrap_iterations": args.bootstrap_iterations,
        "run_signature": run_signature,
        "Q_VALUES": list(Q_VALUES),
        "B_VALUES": list(B_VALUES),
        "EPSILON_VALUES": list(EPSILON_VALUES),
        "caveat": CAVEAT,
    }
    atomic_write_json(args.output_dir / "config.json", config)

    start_time = time.perf_counter()
    for model_index, model in enumerate(args.models, start=1):
        checkpoint_rows = run_model(
            model,
            model_index,
            len(args.models),
            prompts,
            grid,
            channels,
            checkpoint_rows,
            expected_keys,
            args.output_dir,
            args.exclude_special_tokens,
            args.strict_checkpoint_validation,
            start_time,
        )

    checkpoint_rows, audit = audit_checkpoint_rows(checkpoint_rows, expected_keys, strict=args.strict_checkpoint_validation)
    prompt_rows = flatten_checkpoint_rows(checkpoint_rows)
    aggregates = aggregate_prompt_rows(prompt_rows)
    signatures = build_model_signatures(aggregates, args.models, grid, channels)
    similarity = build_similarity_matrices(signatures)
    nearest = nearest_neighbor_family_results(similarity["combined"], families)
    bootstrap = bootstrap_family_stability(prompt_rows, args.models, grid, channels, args.bootstrap_iterations, families)
    collapsed_fractions = collapsed_fraction_by_model(prompt_rows)
    zero_variance = similarity["combined"]["zero_variance_dimensions"]
    hypothesis = evaluate_fingerprint_hypothesis(nearest, bootstrap, collapsed_fractions, zero_variance, signatures["dimension_count"])

    atomic_write_json(args.output_dir / "checkpoint_audit.json", audit)
    atomic_write_json(args.output_dir / "per_configuration_checkpoint.json", checkpoint_rows)
    atomic_write_json(args.output_dir / "per_prompt_response_metrics.json", prompt_rows)
    atomic_write_json(args.output_dir / "aggregate_response_surfaces.json", aggregates)
    atomic_write_json(args.output_dir / "model_signatures.json", signatures)
    atomic_write_json(args.output_dir / "signature_similarity_matrices.json", similarity)
    atomic_write_json(args.output_dir / "nearest_neighbor_fingerprint_results.json", nearest)
    atomic_write_json(args.output_dir / "bootstrap_family_stability.json", bootstrap)
    atomic_write_json(args.output_dir / "fingerprint_hypothesis_results.json", hypothesis)
    write_summary(args.output_dir / "summary.md", args.models, grid, channels, nearest, bootstrap, hypothesis)


if __name__ == "__main__":
    main()
