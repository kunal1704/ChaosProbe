import numpy as np
import pytest

from experiments.experiment_005_response_fingerprinting import (
    DEFAULT_CHANNELS,
    METRICS,
    aggregate_prompt_rows,
    audit_checkpoint_rows,
    bootstrap_summary,
    build_model_signatures,
    checkpoint_key,
    effective_rank_channel,
    evaluate_fingerprint_hypothesis,
    filter_special_tokens,
    fixed_grid,
    mutual_pair_recovery,
    nearest_neighbor_family_results,
    signature_dimension_order,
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
