import json

import numpy as np
import pytest

import experiments.experiment_005_response_fingerprinting as exp005
from experiments.experiment_005_response_fingerprinting import (
    DEFAULT_CHANNELS,
    METRICS,
    aggregate_prompt_rows,
    audit_checkpoint_rows,
    bootstrap_summary,
    build_model_signatures,
    build_run_signature,
    checkpoint_key,
    effective_rank_channel,
    evaluate_fingerprint_hypothesis,
    filter_special_tokens,
    fixed_grid,
    index_rows_by_prompt_index,
    mutual_pair_recovery,
    nearest_neighbor_family_results,
    prompt_metric_rows_for_channels,
    sample_rows_by_prompt_index,
    signature_dimension_order,
    validate_run_signature,
    within_between_similarity,
    zscore_signatures,
)


def test_fixed_grid_has_100_configurations():
    grid = fixed_grid()

    assert len(grid) == 100
    assert len({(row["q"], row["b"], row["epsilon"]) for row in grid}) == 100


def test_signature_length_is_800_for_full_primary_design():
    dimensions = signature_dimension_order(fixed_grid(), DEFAULT_CHANNELS, METRICS)

    assert len(dimensions) == 800


def test_zscoring_handles_zero_variance_dimensions():
    zscored, zero_variance = zscore_signatures(
        {
            "a": [1.0, 2.0, 5.0],
            "b": [1.0, 4.0, 5.0],
            "c": [1.0, 6.0, 5.0],
        }
    )

    assert zero_variance == 2
    assert [values[0] for values in zscored.values()] == [0.0, 0.0, 0.0]
    assert [values[2] for values in zscored.values()] == [0.0, 0.0, 0.0]


def test_effective_rank_returns_finite_value_in_unit_interval():
    rank, collapsed = effective_rank_channel(np.eye(3))

    assert 0.0 <= rank <= 1.0
    assert np.isfinite(rank)
    assert collapsed is False


def test_collapsed_all_zero_matrix_returns_zero_rank():
    rank, collapsed = effective_rank_channel(np.zeros((3, 3)))

    assert rank == 0.0
    assert collapsed is True


def test_checkpoint_key_includes_model_q_b_epsilon_and_channel():
    key = checkpoint_key("gpt2", 0.060000000001, 0.16, 0.26, 3)

    assert key == ("gpt2", 0.06, 0.16, 0.26, 3)


def test_resume_fails_if_existing_config_has_different_prompt_count(tmp_path):
    current = example_run_signature()
    existing = dict(current)
    existing["prompt_count"] = current["prompt_count"] + 1
    write_existing_config(tmp_path, existing)

    with pytest.raises(ValueError, match="prompt_count"):
        validate_run_signature(tmp_path, current, resume=True)


def test_resume_fails_if_existing_config_has_different_model_list(tmp_path):
    current = example_run_signature()
    existing = dict(current)
    existing["models"] = ["gpt2"]
    write_existing_config(tmp_path, existing)

    with pytest.raises(ValueError, match="models"):
        validate_run_signature(tmp_path, current, resume=True)


def test_resume_fails_if_existing_config_has_different_channels(tmp_path):
    current = example_run_signature()
    existing = dict(current)
    existing["channels"] = [0]
    write_existing_config(tmp_path, existing)

    with pytest.raises(ValueError, match="channels"):
        validate_run_signature(tmp_path, current, resume=True)


def test_resume_fails_if_existing_config_has_different_exclude_special_tokens(tmp_path):
    current = example_run_signature()
    existing = dict(current)
    existing["exclude_special_tokens"] = not current["exclude_special_tokens"]
    write_existing_config(tmp_path, existing)

    with pytest.raises(ValueError, match="exclude_special_tokens"):
        validate_run_signature(tmp_path, current, resume=True)


def test_no_resume_fails_if_checkpoint_file_already_exists(tmp_path):
    current = example_run_signature()
    (tmp_path / "per_configuration_checkpoint.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="per_configuration_checkpoint.json already exists"):
        validate_run_signature(tmp_path, current, resume=False)


def test_checkpoint_resume_works_across_reordered_rows():
    expected = {
        checkpoint_key("gpt2", 0.06, 0.16, 0.06, 0),
        checkpoint_key("gpt2", 0.16, 0.16, 0.06, 0),
    }
    rows = [
        checkpoint_row(q=0.16),
        checkpoint_row(q=0.06),
    ]

    deduped, audit = audit_checkpoint_rows(rows, expected, strict=True)

    assert len(deduped) == 2
    assert audit["completed_keys"] == 2


def test_conflicting_duplicate_checkpoint_rows_raise_in_strict_mode():
    expected = {checkpoint_key("gpt2", 0.06, 0.16, 0.06, 0)}
    first = checkpoint_row(mean_cosine=0.1)
    second = checkpoint_row(mean_cosine=0.2)

    with pytest.raises(ValueError, match="Conflicting checkpoint rows"):
        audit_checkpoint_rows([first, second], expected, strict=True)


def test_nearest_neighbor_family_accuracy_and_mutual_pair_recovery():
    matrices = {
        "matrices": {
            "pearson": {
                "gpt2": {"gpt2": 1.0, "distilgpt2": 0.9, "bert-base-uncased": 0.1, "roberta-base": 0.2},
                "distilgpt2": {"gpt2": 0.9, "distilgpt2": 1.0, "bert-base-uncased": 0.2, "roberta-base": 0.1},
                "bert-base-uncased": {"gpt2": 0.1, "distilgpt2": 0.2, "bert-base-uncased": 1.0, "roberta-base": 0.8},
                "roberta-base": {"gpt2": 0.2, "distilgpt2": 0.1, "bert-base-uncased": 0.8, "roberta-base": 1.0},
            },
            "spearman": {},
            "cosine": {},
            "euclidean": {},
        }
    }
    matrices["matrices"]["spearman"] = matrices["matrices"]["pearson"]
    matrices["matrices"]["cosine"] = matrices["matrices"]["pearson"]
    matrices["matrices"]["euclidean"] = {
        left: {right: 0.0 if left == right else 1.0 - value for right, value in row.items()}
        for left, row in matrices["matrices"]["pearson"].items()
    }
    families = {
        "gpt2": "autoregressive_gpt",
        "distilgpt2": "autoregressive_gpt",
        "bert-base-uncased": "masked_encoder",
        "roberta-base": "masked_encoder",
    }

    results = nearest_neighbor_family_results(matrices, families)

    assert results["pearson"]["nearest_neighbor_family_accuracy"] == 1.0
    assert results["pearson"]["mutual_pair_recovery"]["gpt2_distilgpt2"] is True
    assert results["pearson"]["mutual_pair_recovery"]["bert_roberta"] is True


def test_mutual_pair_recovery_handles_expected_pairs():
    rows = [
        {"model": "gpt2", "nearest_neighbor": "distilgpt2"},
        {"model": "distilgpt2", "nearest_neighbor": "gpt2"},
        {"model": "bert-base-uncased", "nearest_neighbor": "roberta-base"},
        {"model": "roberta-base", "nearest_neighbor": "bert-base-uncased"},
    ]

    recovered = mutual_pair_recovery(rows)

    assert recovered == {"gpt2_distilgpt2": True, "bert_roberta": True}


def test_within_family_versus_between_family_computation():
    matrix = {
        "a": {"a": 1.0, "b": 0.9, "c": 0.1},
        "b": {"a": 0.9, "b": 1.0, "c": 0.2},
        "c": {"a": 0.1, "b": 0.2, "c": 1.0},
    }
    families = {"a": "x", "b": "x", "c": "y"}

    within, between = within_between_similarity(matrix, families)

    assert within == 0.9
    assert between == pytest.approx(0.15)


def test_bootstrap_aggregation_from_synthetic_rows():
    summary = bootstrap_summary(
        [
            {
                "pearson_within_gt_between": True,
                "spearman_within_gt_between": False,
                "pearson_gpt_pair": True,
                "pearson_encoder_pair": True,
                "spearman_gpt_pair": False,
                "spearman_encoder_pair": True,
            },
            {
                "pearson_within_gt_between": False,
                "spearman_within_gt_between": True,
                "pearson_gpt_pair": True,
                "pearson_encoder_pair": False,
                "spearman_gpt_pair": True,
                "spearman_encoder_pair": True,
            },
        ]
    )

    assert summary["fraction_within_family_greater_than_between_family_Pearson"] == 0.5
    assert summary["fraction_both_expected_pairs_recovered_Pearson"] == 0.5


def test_bootstrap_prompt_index_lookup_matches_naive_sampling():
    rows = [
        prompt_row(prompt_index=0, value=0.1),
        prompt_row(prompt_index=1, value=0.2),
    ]
    sample = [1, 0, 1]
    indexed = index_rows_by_prompt_index(rows)

    optimized = sample_rows_by_prompt_index(indexed, sample)
    naive = []
    for draw_index, prompt_index in enumerate(sample):
        for row in rows:
            if row["prompt_index"] == prompt_index:
                sampled = dict(row)
                sampled["prompt_index"] = draw_index
                naive.append(sampled)

    assert optimized == naive


def test_fingerprint_hypothesis_requires_every_criterion_to_pass():
    nearest = {
        "pearson": {
            "nearest_neighbor_family_accuracy": 0.75,
            "mutual_pair_recovery": {"gpt2_distilgpt2": True, "bert_roberta": False},
        },
        "spearman": {
            "nearest_neighbor_family_accuracy": 0.75,
            "mutual_pair_recovery": {"gpt2_distilgpt2": False, "bert_roberta": True},
        },
    }
    bootstrap = {
        "fraction_within_family_greater_than_between_family_Pearson": 0.8,
        "fraction_within_family_greater_than_between_family_Spearman": 0.8,
    }

    result = evaluate_fingerprint_hypothesis(
        nearest,
        bootstrap,
        {"gpt2": 0.0, "distilgpt2": 0.0},
        zero_variance_dimensions=0,
        combined_signature_length=800,
    )
    assert result["overall_fingerprinting_hypothesis_passed"] is True

    result = evaluate_fingerprint_hypothesis(
        nearest,
        bootstrap,
        {"gpt2": 0.25, "distilgpt2": 0.0},
        zero_variance_dimensions=0,
        combined_signature_length=800,
    )
    assert result["overall_fingerprinting_hypothesis_passed"] is False


def test_special_token_filtering_removes_special_and_preserves_normal_tokens():
    embedding = np.asarray([[1.0], [2.0], [3.0]])
    tokens = ["[CLS]", "hello", "[SEP]"]
    mask = [True, False, True]

    filtered, kept_tokens, removed = filter_special_tokens(embedding, tokens, mask, True)

    assert filtered.tolist() == [[2.0]]
    assert kept_tokens == ["hello"]
    assert removed == 2


def test_special_token_filtering_fails_if_all_tokens_removed():
    embedding = np.asarray([[1.0], [2.0]])

    with pytest.raises(ValueError, match="all tokens were removed"):
        filter_special_tokens(embedding, ["[CLS]", "[SEP]"], [True, True], True)


def test_build_model_signatures_uses_expected_values():
    grid = fixed_grid()[:1]
    aggregates = []
    for model in ["a", "b"]:
        for channel in [0, 3]:
            for metric in METRICS:
                aggregates.append(
                    {
                        "model": model,
                        "q": grid[0]["q"],
                        "b": grid[0]["b"],
                        "epsilon": grid[0]["epsilon"],
                        "channel": channel,
                        "metric": metric,
                        "mean": 1.0 if model == "a" else 2.0,
                    }
                )

    signatures = build_model_signatures(aggregates, ["a", "b"], grid, [0, 3])

    assert signatures["dimension_count"] == 8
    assert signatures["combined"]["a"] == [1.0] * 8


def test_aggregate_prompt_rows_summarizes_metrics():
    rows = [
        prompt_row(prompt_index=0, value=0.1),
        prompt_row(prompt_index=1, value=0.3),
    ]

    aggregates = aggregate_prompt_rows(rows)
    cosine = [row for row in aggregates if row["metric"] == "mean_cosine_similarity"][0]

    assert cosine["mean"] == pytest.approx(0.2)
    assert cosine["prompt_count"] == 2


def test_descriptor_channel_helper_computes_descriptors_once_per_prompt(monkeypatch):
    calls = {"count": 0}

    def fake_compute_descriptors(values, trajectory, epsilon, threshold):
        calls["count"] += 1
        return np.stack(
            [
                values,
                values + 0.1,
                values + 0.2,
                values + 0.3,
            ],
            axis=2,
        )

    monkeypatch.setattr(exp005, "compute_descriptors", fake_compute_descriptors)
    matrices = [
        np.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64),
        np.asarray([[0.2, 0.3], [0.4, 0.5]], dtype=np.float64),
    ]

    result = prompt_metric_rows_for_channels(
        "gpt2",
        {"q": 0.06, "b": 0.16, "epsilon": 0.06},
        [0, 3],
        matrices,
        np.linspace(0.0, 1.0, 10),
    )

    assert calls["count"] == len(matrices)
    assert sorted(result) == [0, 3]
    assert len(result[0]["prompt_metrics"]) == len(matrices)
    assert len(result[3]["prompt_metrics"]) == len(matrices)


def example_run_signature():
    return build_run_signature(
        ["gpt2", "distilgpt2"],
        prompt_count=4,
        max_prompts=4,
        grid_configurations=3,
        max_configs=3,
        channels=[0, 3],
        exclude_special_tokens=True,
    )


def write_existing_config(path, run_signature):
    (path / "config.json").write_text(
        json.dumps({"run_signature": run_signature}),
        encoding="utf-8",
    )


def checkpoint_row(q=0.06, mean_cosine=0.1):
    return {
        "model": "gpt2",
        "q": q,
        "b": 0.16,
        "epsilon": 0.06,
        "channel": 0,
        "prompt_metrics": [prompt_row(value=mean_cosine)],
        "collapsed_prompt_cases": 0,
    }


def prompt_row(prompt_index=0, value=0.1):
    return {
        "model": "gpt2",
        "prompt_index": prompt_index,
        "q": 0.06,
        "b": 0.16,
        "epsilon": 0.06,
        "channel": 0,
        "mean_cosine_similarity": value,
        "linear_cka": value,
        "anisotropy_channel": value,
        "effective_rank_channel": value,
        "collapsed": False,
    }
