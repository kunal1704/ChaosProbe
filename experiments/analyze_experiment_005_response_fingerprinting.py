"""Generate paper-ready Experiment 005 reporting artifacts.

This script is intentionally reporting-only for the paper branch. It reads
existing Experiment 005 outputs, writes compact tables/text, and renders figures
without rerunning embedding extraction or changing any result. The generated
materials report representation-level fingerprinting, not downstream,
generation, safety, jailbreak, prompt-injection, or robustness claims.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_INPUT_DIR = Path("outputs/experiment_005_response_fingerprinting_full_v1")
DEFAULT_OUTPUT_DIR = Path("outputs/experiment_005_response_fingerprinting_analysis")
MODEL_ORDER = ["gpt2", "distilgpt2", "bert-base-uncased", "roberta-base"]
SIMILARITY_METHODS = ["pearson", "spearman", "cosine", "euclidean"]
REQUIRED_INPUT_FILES = [
    "config.json",
    "checkpoint_audit.json",
    "aggregate_response_surfaces.json",
    "model_signatures.json",
    "signature_similarity_matrices.json",
    "nearest_neighbor_fingerprint_results.json",
    "bootstrap_family_stability.json",
    "fingerprint_hypothesis_results.json",
    "summary.md",
]
RESULTS_CAVEAT = (
    "These are representation-level findings on frozen input embeddings only; "
    "they do not imply downstream task, generation, safety, jailbreak, "
    "prompt-injection, or robustness improvements."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_inputs(input_dir: Path) -> dict[str, Any]:
    """Load all required Experiment 005 output files or fail clearly."""

    missing = [name for name in REQUIRED_INPUT_FILES if not (input_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing required Experiment 005 files in {input_dir}: {', '.join(missing)}"
        )
    return {
        "config": read_json(input_dir / "config.json"),
        "checkpoint_audit": read_json(input_dir / "checkpoint_audit.json"),
        "aggregate_response_surfaces": read_json(input_dir / "aggregate_response_surfaces.json"),
        "model_signatures": read_json(input_dir / "model_signatures.json"),
        "signature_similarity_matrices": read_json(input_dir / "signature_similarity_matrices.json"),
        "nearest_neighbor_fingerprint_results": read_json(input_dir / "nearest_neighbor_fingerprint_results.json"),
        "bootstrap_family_stability": read_json(input_dir / "bootstrap_family_stability.json"),
        "fingerprint_hypothesis_results": read_json(input_dir / "fingerprint_hypothesis_results.json"),
        "source_summary": (input_dir / "summary.md").read_text(encoding="utf-8"),
    }


def format_value(value: Any) -> str:
    if isinstance(value, bool):
        return "True" if value else "False"
    if value is None:
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4g}"
    if isinstance(value, list):
        return ", ".join(format_value(item) for item in value)
    return str(value)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    rendered = ["| " + " | ".join(headers) + " |"]
    rendered.append("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        rendered.append("| " + " | ".join(format_value(value) for value in row) + " |")
    return "\n".join(rendered) + "\n"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def hypothesis_criteria_rows(hypothesis: dict[str, Any]) -> list[list[Any]]:
    return [
        [
            row["criterion"],
            row["required_threshold"],
            row["observed_value"],
            row["passed"],
        ]
        for row in hypothesis["criteria"]
    ]


def nearest_neighbor_rows(nearest: dict[str, Any]) -> list[list[Any]]:
    rows = []
    for method in SIMILARITY_METHODS:
        for row in nearest[method]["rows"]:
            rows.append(
                [
                    method,
                    row["model"],
                    row["nearest_neighbor"],
                    row["same_family"],
                    row["value"],
                ]
            )
    return rows


def bootstrap_rows(bootstrap: dict[str, Any]) -> list[list[Any]]:
    labels = {
        "iterations": "Bootstrap iterations",
        "fraction_within_family_greater_than_between_family_Pearson": "Pearson within-family > between-family",
        "fraction_within_family_greater_than_between_family_Spearman": "Spearman within-family > between-family",
        "fraction_gpt_pair_mutual_nearest_Pearson": "Pearson GPT pair mutual nearest",
        "fraction_encoder_pair_mutual_nearest_Pearson": "Pearson encoder pair mutual nearest",
        "fraction_both_expected_pairs_recovered_Pearson": "Pearson both expected pairs recovered",
        "fraction_gpt_pair_mutual_nearest_Spearman": "Spearman GPT pair mutual nearest",
        "fraction_encoder_pair_mutual_nearest_Spearman": "Spearman encoder pair mutual nearest",
        "fraction_both_expected_pairs_recovered_Spearman": "Spearman both expected pairs recovered",
    }
    return [[labels.get(key, key), value] for key, value in bootstrap.items()]


def write_similarity_matrix_csv(
    path: Path,
    matrix: dict[str, dict[str, float]],
    models: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", *models])
        for model in models:
            writer.writerow([model, *[matrix[model][other] for other in models]])


def matrix_mean_pairs(
    matrix: dict[str, dict[str, float]],
    families: dict[str, str],
) -> tuple[float, float]:
    within = []
    between = []
    models = list(matrix)
    for index, left in enumerate(models):
        for right in models[index + 1 :]:
            if families[left] == families[right]:
                within.append(float(matrix[left][right]))
            else:
                between.append(float(matrix[left][right]))
    return (
        float(np.mean(within)) if within else 0.0,
        float(np.mean(between)) if between else 0.0,
    )


def similarity_scope_summary_rows(
    similarity: dict[str, Any],
    prefix: str,
    families: dict[str, str],
) -> list[list[Any]]:
    rows = []
    for scope, payload in sorted(similarity.items()):
        if not scope.startswith(prefix):
            continue
        label = scope.split(":", 1)[1]
        zero_variance = payload.get("zero_variance_dimensions", 0)
        for method in SIMILARITY_METHODS:
            matrix = payload["matrices"][method]
            within, between = matrix_mean_pairs(matrix, families)
            rows.append([label, method, zero_variance, within, between])
    return rows


def key_results_rows(data: dict[str, Any]) -> list[list[Any]]:
    config = data["config"]
    audit = data["checkpoint_audit"]
    hypothesis = data["fingerprint_hypothesis_results"]
    return [
        ["models", len(config["models"])],
        ["prompts", config["prompt_count"]],
        ["Q-B-E configurations", config["grid_configurations"]],
        ["channels", config["channels"]],
        ["metrics", config["metrics"]],
        ["expected checkpoint keys", audit["expected_keys"]],
        ["completed checkpoint keys", audit["completed_keys"]],
        ["overall hypothesis passed", hypothesis["overall_fingerprinting_hypothesis_passed"]],
    ]


def collapsed_fractions(hypothesis: dict[str, Any]) -> dict[str, float]:
    result = {}
    suffix = " collapsed prompt/config/channel cases < 20%"
    for row in hypothesis["criteria"]:
        criterion = row["criterion"]
        if criterion.endswith(suffix):
            result[criterion[: -len(suffix)]] = float(row["observed_value"])
    return result


def zero_variance_fraction(hypothesis: dict[str, Any]) -> float:
    for row in hypothesis["criteria"]:
        if row["criterion"] == "combined zero-variance dimensions < 20%":
            return float(row["observed_value"])
    return 0.0


def parameter_response_rows(aggregates: list[dict[str, Any]]) -> list[list[Any]]:
    grouped: dict[tuple[str, str], list[float]] = {}
    for row in aggregates:
        grouped.setdefault((row["model"], row["metric"]), []).append(float(row["mean"]))
    rows = []
    for (model, metric), values in sorted(grouped.items()):
        array = np.asarray(values, dtype=np.float64)
        rows.append([model, metric, float(np.mean(array)), float(np.min(array)), float(np.max(array))])
    return rows


def write_parameter_response_summary(path: Path, aggregates: list[dict[str, Any]]) -> None:
    rows = parameter_response_rows(aggregates)
    text = (
        "# Experiment 005 Parameter Response Summary\n\n"
        "Means summarize aggregate response-surface values across Q-B-E configurations and channels. "
        "This table is descriptive and does not introduce new experimental conditions.\n\n"
        + markdown_table(["Model", "Metric", "Mean", "Min", "Max"], rows)
    )
    write_text(path, text)


def write_results_text(path: Path, data: dict[str, Any]) -> None:
    nearest = data["nearest_neighbor_fingerprint_results"]
    bootstrap = data["bootstrap_family_stability"]
    hypothesis = data["fingerprint_hypothesis_results"]
    pearson_accuracy = nearest["pearson"]["nearest_neighbor_family_accuracy"]
    spearman_accuracy = nearest["spearman"]["nearest_neighbor_family_accuracy"]
    euclidean_accuracy = nearest["euclidean"]["nearest_neighbor_family_accuracy"]
    text = f"""# Experiment 005 Results Text

Experiment 005 evaluated deterministic Q-B-E response signatures for representation-level model-family fingerprinting using frozen input embeddings. Across four models and 80 neutral prompts, the preregistered fingerprinting hypothesis passed: `{hypothesis['overall_fingerprinting_hypothesis_passed']}`.

Pearson and Spearman nearest-neighbor analyses both recovered the expected GPT-2/DistilGPT2 and BERT/RoBERTa family pairs, with nearest-neighbor family accuracies of {format_value(pearson_accuracy)} and {format_value(spearman_accuracy)}, respectively. The bootstrap analysis indicated that within-family similarity exceeded between-family similarity in {format_value(bootstrap['fraction_within_family_greater_than_between_family_Pearson'])} of Pearson resamples and {format_value(bootstrap['fraction_within_family_greater_than_between_family_Spearman'])} of Spearman resamples, stable across {bootstrap['iterations']} bootstrap resamples.

The Euclidean result was weaker: nearest-neighbor family accuracy was {format_value(euclidean_accuracy)}, and RoBERTa's Euclidean nearest neighbor was not BERT. Additionally, BERT/RoBERTa Pearson and Spearman similarity values may be negative, but they remain the nearest within-family relation relative to cross-family alternatives. Therefore, the appropriate claim is relative family recovery, not uniformly positive same-family similarity.

{RESULTS_CAVEAT} Experiment 005 should not be framed as evidence that ChaosProbe beats random controls, because random-control dominance was previously rejected by Experiment 004A.
"""
    write_text(path, text)


def write_limitations_text(path: Path) -> None:
    text = """# Experiment 005 Limitations Text

Experiment 005 analyzes input embeddings only. It does not evaluate hidden states, generated tokens, downstream tasks, or behavioral model performance.

The experiment includes four small/base models and two broad model families: GPT-style autoregressive models and BERT/RoBERTa-style masked encoders. The prompt set contains 80 neutral prompts and does not test broader domain, language, or task diversity.

No generation evaluation, downstream task evaluation, safety evaluation, robustness evaluation, jailbreak detection, or prompt-injection detection is performed. Random-control dominance was previously rejected by Experiment 004A, so Experiment 005 should not be framed as a chaos-vs-random dominance result.

Euclidean nearest-neighbor behavior is weaker than Pearson and Spearman: Euclidean family accuracy is lower, and RoBERTa's Euclidean nearest neighbor is not BERT in the current full run.
"""
    write_text(path, text)


def save_figure(fig: plt.Figure, figure_dir: Path, stem: str) -> tuple[str, str]:
    figure_dir.mkdir(parents=True, exist_ok=True)
    png = figure_dir / f"{stem}.png"
    pdf = figure_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png.name, pdf.name


def plot_heatmap(
    matrix: dict[str, dict[str, float]],
    models: list[str],
    figure_dir: Path,
    stem: str,
) -> tuple[str, str]:
    values = np.asarray([[matrix[left][right] for right in models] for left in models], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(5.4, 4.6))
    image = ax.imshow(values, cmap="coolwarm", vmin=float(np.min(values)), vmax=float(np.max(values)))
    ax.set_xticks(range(len(models)), labels=models, rotation=35, ha="right", fontsize=8)
    ax.set_yticks(range(len(models)), labels=models, fontsize=8)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)
    ax.tick_params(length=0)
    fig.tight_layout()
    return save_figure(fig, figure_dir, stem)


def plot_nearest_neighbor_bar(nearest: dict[str, Any], figure_dir: Path) -> tuple[str, str]:
    labels = ["Pearson", "Spearman", "Cosine", "Euclidean"]
    values = [nearest[method]["nearest_neighbor_family_accuracy"] for method in SIMILARITY_METHODS]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    ax.bar(labels, values, color="#4C78A8")
    ax.axhline(0.75, color="#333333", linestyle="--", linewidth=1)
    ax.set_ylabel("Nearest-neighbor family accuracy", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", labelrotation=25, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return save_figure(fig, figure_dir, "nearest_neighbor_family_recovery_bar")


def plot_bootstrap_stability_bar(bootstrap: dict[str, Any], figure_dir: Path) -> tuple[str, str]:
    labels = [
        "Pearson\nwithin > between",
        "Spearman\nwithin > between",
        "Pearson\nboth pairs",
        "Spearman\nboth pairs",
    ]
    values = [
        bootstrap["fraction_within_family_greater_than_between_family_Pearson"],
        bootstrap["fraction_within_family_greater_than_between_family_Spearman"],
        bootstrap["fraction_both_expected_pairs_recovered_Pearson"],
        bootstrap["fraction_both_expected_pairs_recovered_Spearman"],
    ]
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.bar(labels, values, color="#59A14F")
    ax.axhline(0.80, color="#333333", linestyle="--", linewidth=1)
    ax.set_ylabel("Observed fraction", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return save_figure(fig, figure_dir, "bootstrap_stability_bar")


def plot_zero_variance_and_collapse_summary(
    hypothesis: dict[str, Any],
    figure_dir: Path,
) -> tuple[str, str]:
    collapse = collapsed_fractions(hypothesis)
    labels = ["Zero-var dims", *collapse.keys()]
    values = [zero_variance_fraction(hypothesis), *collapse.values()]
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.bar(labels, values, color="#F28E2B")
    ax.axhline(0.20, color="#333333", linestyle="--", linewidth=1)
    ax.set_ylabel("Fraction", fontsize=9)
    ax.set_ylim(0, max(0.25, max(values) * 1.2 if values else 0.25))
    ax.tick_params(axis="x", labelrotation=35, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    return save_figure(fig, figure_dir, "zero_variance_and_collapse_summary")


def q_response_series(
    aggregates: list[dict[str, Any]],
    metric: str,
    models: list[str],
) -> dict[str, tuple[list[float], list[float]]]:
    grouped: dict[tuple[str, float], list[float]] = {}
    for row in aggregates:
        if row["metric"] != metric:
            continue
        grouped.setdefault((row["model"], float(row["q"])), []).append(float(row["mean"]))
    series = {}
    for model in models:
        q_values = sorted(q for row_model, q in grouped if row_model == model)
        means = [float(np.mean(grouped[(model, q)])) for q in q_values]
        series[model] = (q_values, means)
    return series


def plot_parameter_response_curve(
    aggregates: list[dict[str, Any]],
    metric: str,
    models: list[str],
    figure_dir: Path,
) -> tuple[str, str] | None:
    series = q_response_series(aggregates, metric, models)
    if not any(values for values, _ in series.values()):
        return None
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    for model, (q_values, means) in series.items():
        if q_values:
            ax.plot(q_values, means, marker="o", linewidth=1.5, markersize=3, label=model)
    ax.set_xlabel("Q", fontsize=9)
    ax.set_ylabel(f"Mean {metric}", fontsize=9)
    ax.tick_params(axis="both", labelsize=8)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return save_figure(fig, figure_dir, f"optional_parameter_response_{metric}")


def generate_figures(data: dict[str, Any], output_dir: Path) -> list[dict[str, str]]:
    figure_dir = output_dir / "figures"
    config = data["config"]
    models = [model for model in MODEL_ORDER if model in config["models"]]
    similarity = data["signature_similarity_matrices"]["combined"]["matrices"]
    nearest = data["nearest_neighbor_fingerprint_results"]
    bootstrap = data["bootstrap_family_stability"]
    hypothesis = data["fingerprint_hypothesis_results"]
    aggregates = data["aggregate_response_surfaces"]
    manifest = []

    figure_specs = [
        (
            "combined_pearson_similarity_heatmap",
            plot_heatmap(similarity["pearson"], models, figure_dir, "combined_pearson_similarity_heatmap"),
            "Combined Pearson similarity matrix across deterministic Q-B-E response signatures.",
            "Combined Pearson response-signature similarity across four frozen input-embedding models.",
            "Main paper",
        ),
        (
            "combined_spearman_similarity_heatmap",
            plot_heatmap(similarity["spearman"], models, figure_dir, "combined_spearman_similarity_heatmap"),
            "Combined Spearman similarity matrix across deterministic Q-B-E response signatures.",
            "Combined Spearman response-signature similarity across four frozen input-embedding models.",
            "Appendix",
        ),
        (
            "nearest_neighbor_family_recovery_bar",
            plot_nearest_neighbor_bar(nearest, figure_dir),
            "Nearest-neighbor family recovery accuracy for each similarity/distance method.",
            "Nearest-neighbor family recovery for deterministic Q-B-E response signatures.",
            "Main paper",
        ),
        (
            "bootstrap_stability_bar",
            plot_bootstrap_stability_bar(bootstrap, figure_dir),
            "Bootstrap stability fractions for within-family and expected-pair recovery criteria.",
            "Bootstrap stability of family-recovery criteria across prompt resamples.",
            "Main paper",
        ),
        (
            "zero_variance_and_collapse_summary",
            plot_zero_variance_and_collapse_summary(hypothesis, figure_dir),
            "Zero-variance dimension fraction and model-level collapsed-case fractions.",
            "Diagnostic summary of zero-variance dimensions and collapsed descriptor-channel cases.",
            "Appendix",
        ),
    ]
    for stem, (png, pdf), description, caption, placement in figure_specs:
        manifest.append(
            {
                "stem": stem,
                "png": png,
                "pdf": pdf,
                "description": description,
                "caption": caption,
                "placement": placement,
            }
        )

    for metric in ["mean_cosine_similarity", "linear_cka"]:
        generated = plot_parameter_response_curve(aggregates, metric, models, figure_dir)
        if generated is None:
            manifest.append(
                {
                    "stem": f"optional_parameter_response_{metric}",
                    "png": "not generated",
                    "pdf": "not generated",
                    "description": "Parameter response curve was skipped because no usable aggregate rows were available.",
                    "caption": "Not applicable.",
                    "placement": "Skipped",
                }
            )
        else:
            png, pdf = generated
            manifest.append(
                {
                    "stem": f"optional_parameter_response_{metric}",
                    "png": png,
                    "pdf": pdf,
                    "description": f"Mean {metric} response over Q, averaged across B, epsilon, and channels.",
                    "caption": f"Mean {metric} response over Q for each model.",
                    "placement": "Appendix",
                }
            )
    return manifest


def write_figure_manifest(path: Path, manifest: list[dict[str, str]]) -> None:
    rows = [
        [
            row["png"],
            row["pdf"],
            row["description"],
            row["caption"],
            row["placement"],
        ]
        for row in manifest
    ]
    text = "# Experiment 005 Figure Manifest\n\n" + markdown_table(
        ["PNG", "PDF", "What it shows", "Suggested caption", "Placement"],
        rows,
    )
    write_text(path, text)


def write_all_outputs(data: dict[str, Any], output_dir: Path) -> list[dict[str, str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    config = data["config"]
    models = [model for model in MODEL_ORDER if model in config["models"]]
    families = dict(config["families"])
    similarity = data["signature_similarity_matrices"]

    write_text(
        output_dir / "experiment_005_key_results_table.md",
        "# Experiment 005 Key Results\n\n"
        + markdown_table(["Item", "Value"], key_results_rows(data)),
    )
    write_text(
        output_dir / "experiment_005_hypothesis_criteria_table.md",
        "# Experiment 005 Hypothesis Criteria\n\n"
        + markdown_table(
            ["Criterion", "Required", "Observed", "Passed"],
            hypothesis_criteria_rows(data["fingerprint_hypothesis_results"]),
        ),
    )
    write_text(
        output_dir / "experiment_005_nearest_neighbor_table.md",
        "# Experiment 005 Nearest-Neighbor Family Recovery\n\n"
        + markdown_table(
            ["Similarity/distance method", "Model", "Nearest neighbor", "Same family", "Value"],
            nearest_neighbor_rows(data["nearest_neighbor_fingerprint_results"]),
        ),
    )
    write_text(
        output_dir / "experiment_005_bootstrap_stability_table.md",
        "# Experiment 005 Bootstrap Stability\n\n"
        + markdown_table(["Bootstrap criterion", "Observed fraction"], bootstrap_rows(data["bootstrap_family_stability"])),
    )
    for method in SIMILARITY_METHODS:
        write_similarity_matrix_csv(
            output_dir / f"experiment_005_similarity_matrix_{method}.csv",
            similarity["combined"]["matrices"][method],
            models,
        )
    write_text(
        output_dir / "experiment_005_metric_specific_similarity_summary.md",
        "# Experiment 005 Metric-Specific Similarity Summary\n\n"
        + markdown_table(
            ["Metric", "Method", "Zero-variance dimensions", "Mean within-family", "Mean between-family"],
            similarity_scope_summary_rows(similarity, "metric:", families),
        ),
    )
    write_text(
        output_dir / "experiment_005_channel_specific_similarity_summary.md",
        "# Experiment 005 Channel-Specific Similarity Summary\n\n"
        + markdown_table(
            ["Channel", "Method", "Zero-variance dimensions", "Mean within-family", "Mean between-family"],
            similarity_scope_summary_rows(similarity, "channel:", families),
        ),
    )
    write_parameter_response_summary(
        output_dir / "experiment_005_parameter_response_summary.md",
        data["aggregate_response_surfaces"],
    )
    write_results_text(output_dir / "experiment_005_results_text.md", data)
    write_limitations_text(output_dir / "experiment_005_limitations_text.md")
    manifest = generate_figures(data, output_dir)
    write_figure_manifest(output_dir / "experiment_005_figure_manifest.md", manifest)
    return manifest


def main() -> None:
    args = parse_args()
    data = load_inputs(args.input_dir)
    manifest = write_all_outputs(data, args.output_dir)
    print(f"Wrote Experiment 005 analysis outputs to {args.output_dir}")
    print(f"Generated {len([row for row in manifest if row['png'] != 'not generated'])} figure groups")


if __name__ == "__main__":
    main()
