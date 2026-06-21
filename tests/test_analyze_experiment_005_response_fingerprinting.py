import csv
import json

import pytest

from experiments.analyze_experiment_005_response_fingerprinting import (
    REQUIRED_INPUT_FILES,
    bootstrap_rows,
    hypothesis_criteria_rows,
    load_inputs,
    nearest_neighbor_rows,
    write_figure_manifest,
    write_results_text,
    write_similarity_matrix_csv,
)


def test_hypothesis_criteria_table_generation():
    rows = hypothesis_criteria_rows(synthetic_data()["fingerprint_hypothesis_results"])

    assert rows == [["criterion a", 0.75, 1.0, True]]


def test_nearest_neighbor_table_flattening():
    rows = nearest_neighbor_rows(synthetic_data()["nearest_neighbor_fingerprint_results"])

    assert len(rows) == 8
    assert rows[0] == ["pearson", "gpt2", "distilgpt2", True, 0.9]
    assert rows[-1] == ["euclidean", "distilgpt2", "bert-base-uncased", False, 1.5]


def test_bootstrap_table_generation():
    rows = bootstrap_rows(synthetic_data()["bootstrap_family_stability"])

    assert ["Bootstrap iterations", 5] in rows
    assert ["Pearson within-family > between-family", 1.0] in rows


def test_similarity_matrix_csv_writing(tmp_path):
    matrix = synthetic_data()["signature_similarity_matrices"]["combined"]["matrices"]["pearson"]
    path = tmp_path / "matrix.csv"

    write_similarity_matrix_csv(path, matrix, ["gpt2", "distilgpt2"])

    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["model", "gpt2", "distilgpt2"]
    assert rows[1] == ["gpt2", "1.0", "0.9"]


def test_figure_manifest_generation(tmp_path):
    manifest = [
        {
            "png": "figure.png",
            "pdf": "figure.pdf",
            "description": "A test figure.",
            "caption": "Suggested caption.",
            "placement": "Main paper",
        }
    ]
    path = tmp_path / "manifest.md"

    write_figure_manifest(path, manifest)

    text = path.read_text(encoding="utf-8")
    assert "figure.png" in text
    assert "Suggested caption." in text
    assert "Main paper" in text


def test_results_text_contains_downstream_and_safety_caveats(tmp_path):
    path = tmp_path / "results.md"

    write_results_text(path, synthetic_data())

    text = path.read_text(encoding="utf-8")
    assert "do not imply downstream task" in text
    assert "safety" in text
    assert "jailbreak" in text
    assert "prompt-injection" in text


def test_results_text_mentions_euclidean_limitation_when_weaker(tmp_path):
    path = tmp_path / "results.md"

    write_results_text(path, synthetic_data())

    text = path.read_text(encoding="utf-8")
    assert "Euclidean result was weaker" in text
    assert "RoBERTa's Euclidean nearest neighbor was not BERT" in text


def test_script_fails_clearly_if_required_files_are_missing(tmp_path):
    for name in REQUIRED_INPUT_FILES:
        if name == "config.json":
            continue
        (tmp_path / name).write_text("{}", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="config.json"):
        load_inputs(tmp_path)


def test_load_inputs_reads_required_fixture_files(tmp_path):
    write_synthetic_fixture(tmp_path)

    loaded = load_inputs(tmp_path)

    assert loaded["config"]["prompt_count"] == 80
    assert loaded["checkpoint_audit"]["completed_keys"] == 800
    assert loaded["source_summary"] == "summary"


def synthetic_data():
    nearest = {
        "pearson": {
            "rows": [
                {"model": "gpt2", "nearest_neighbor": "distilgpt2", "same_family": True, "value": 0.9},
                {"model": "distilgpt2", "nearest_neighbor": "gpt2", "same_family": True, "value": 0.9},
            ],
            "nearest_neighbor_family_accuracy": 1.0,
        },
        "spearman": {
            "rows": [
                {"model": "gpt2", "nearest_neighbor": "distilgpt2", "same_family": True, "value": 0.8},
                {"model": "distilgpt2", "nearest_neighbor": "gpt2", "same_family": True, "value": 0.8},
            ],
            "nearest_neighbor_family_accuracy": 1.0,
        },
        "cosine": {
            "rows": [
                {"model": "gpt2", "nearest_neighbor": "distilgpt2", "same_family": True, "value": 0.7},
                {"model": "distilgpt2", "nearest_neighbor": "gpt2", "same_family": True, "value": 0.7},
            ],
            "nearest_neighbor_family_accuracy": 1.0,
        },
        "euclidean": {
            "rows": [
                {"model": "gpt2", "nearest_neighbor": "distilgpt2", "same_family": True, "value": 1.0},
                {"model": "distilgpt2", "nearest_neighbor": "bert-base-uncased", "same_family": False, "value": 1.5},
            ],
            "nearest_neighbor_family_accuracy": 0.5,
        },
    }
    bootstrap = {
        "iterations": 5,
        "fraction_within_family_greater_than_between_family_Pearson": 1.0,
        "fraction_within_family_greater_than_between_family_Spearman": 0.8,
        "fraction_gpt_pair_mutual_nearest_Pearson": 1.0,
        "fraction_encoder_pair_mutual_nearest_Pearson": 1.0,
        "fraction_both_expected_pairs_recovered_Pearson": 1.0,
        "fraction_gpt_pair_mutual_nearest_Spearman": 1.0,
        "fraction_encoder_pair_mutual_nearest_Spearman": 0.8,
        "fraction_both_expected_pairs_recovered_Spearman": 0.8,
    }
    matrix = {
        "gpt2": {"gpt2": 1.0, "distilgpt2": 0.9},
        "distilgpt2": {"gpt2": 0.9, "distilgpt2": 1.0},
    }
    return {
        "config": {
            "models": ["gpt2", "distilgpt2"],
            "families": {"gpt2": "gpt", "distilgpt2": "gpt"},
            "prompt_count": 80,
            "grid_configurations": 100,
            "channels": [0, 3],
            "metrics": ["mean_cosine_similarity", "linear_cka"],
        },
        "checkpoint_audit": {"expected_keys": 800, "completed_keys": 800},
        "aggregate_response_surfaces": [],
        "model_signatures": {},
        "signature_similarity_matrices": {
            "combined": {
                "zero_variance_dimensions": 0,
                "matrices": {
                    "pearson": matrix,
                    "spearman": matrix,
                    "cosine": matrix,
                    "euclidean": matrix,
                },
            }
        },
        "nearest_neighbor_fingerprint_results": nearest,
        "bootstrap_family_stability": bootstrap,
        "fingerprint_hypothesis_results": {
            "criteria": [
                {
                    "criterion": "criterion a",
                    "required_threshold": 0.75,
                    "observed_value": 1.0,
                    "passed": True,
                }
            ],
            "overall_fingerprinting_hypothesis_passed": True,
        },
        "source_summary": "summary",
    }


def write_synthetic_fixture(path):
    data = synthetic_data()
    for name in REQUIRED_INPUT_FILES:
        if name == "summary.md":
            (path / name).write_text(data["source_summary"], encoding="utf-8")
            continue
        key = name.removesuffix(".json")
        (path / name).write_text(json.dumps(data[key]), encoding="utf-8")
