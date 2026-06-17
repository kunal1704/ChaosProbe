import json

import numpy as np
import pytest

from experiments.experiment_004a_random_seed_robustness import (
    SEEDS,
    aggregate_seed_robustness,
    audit_random_control_checkpoint,
    evaluate_seed_hypothesis,
    expected_random_control_keys,
    per_seed_cross_model_agreement,
    random_control_key,
    reconstruct_rows_for_model_seed,
    selected_seeds,
    summarize_model_seed,
    validate_source_model,
)


def test_fixed_seed_list_contains_ten_unique_seeds():
    assert SEEDS == [42, 52, 62, 72, 82, 92, 102, 112, 122, 132]
    assert len(SEEDS) == 10
    assert len(set(SEEDS)) == 10


def test_experiment_003c_source_validation(tmp_path):
    write_source_model(tmp_path, "gpt2")

    rows, validation = validate_source_model(tmp_path, "gpt2")

    assert len(rows) == 100
    assert validation["valid"] is True
    assert validation["prompt_count"] == 80


def test_source_validation_fails_for_bad_prompt_count(tmp_path):
    write_source_model(tmp_path, "gpt2", prompt_count=4)

    with pytest.raises(ValueError, match="prompt_count must be 80"):
        validate_source_model(tmp_path, "gpt2")


def test_random_control_cache_key_includes_seed_b_epsilon_not_q():
    assert random_control_key("gpt2", 42, 0.06, 0.16) == ("gpt2", 42, 0.06, 0.16)
    assert random_control_key("gpt2", 42, 0.06, 0.16) != random_control_key("gpt2", 52, 0.06, 0.16)
    assert random_control_key("gpt2", 42, 0.06, 0.16) != random_control_key("gpt2", 42, 0.16, 0.16)


def test_expected_random_control_keys_count_per_model():
    keys = expected_random_control_keys(["gpt2"], SEEDS)

    assert len(keys) == 100


def test_qbe_reconstruction_uses_correct_b_e_random_control():
    source_rows = [
        source_row(q=0.06, b=0.06, epsilon=0.06, chaos_mean=0.4),
        source_row(q=0.16, b=0.06, epsilon=0.06, chaos_mean=0.5),
    ]
    random_rows = {
        random_control_key("gpt2", 42, 0.06, 0.06): random_row(random_mean=0.6)
    }

    reconstructed = reconstruct_rows_for_model_seed(source_rows, random_rows, "gpt2", 42)

    assert reconstructed[0]["delta"] == pytest.approx(-0.2)
    assert reconstructed[1]["delta"] == pytest.approx(-0.1)


def test_checkpoint_resume_works_across_reordered_rows():
    expected = {
        random_control_key("gpt2", 42, 0.06, 0.06),
        random_control_key("gpt2", 42, 0.06, 0.16),
    }
    rows = [
        random_row(epsilon=0.16),
        random_row(epsilon=0.06),
    ]

    deduped, audit = audit_random_control_checkpoint(rows, expected, strict=True)

    assert len(deduped) == 2
    assert audit["completed_random_control_keys"] == 2


def test_conflicting_duplicate_checkpoint_rows_raise_in_strict_mode():
    expected = {random_control_key("gpt2", 42, 0.06, 0.06)}
    first = random_row(random_mean=0.5)
    second = random_row(random_mean=0.6)

    with pytest.raises(ValueError, match="Conflicting random-control checkpoint"):
        audit_random_control_checkpoint([first, second], expected, strict=True)


def test_unrelated_checkpoint_rows_are_not_reused():
    expected = {random_control_key("gpt2", 42, 0.06, 0.06)}
    rows = [random_row(), random_row(model="distilgpt2")]

    deduped, audit = audit_random_control_checkpoint(rows, expected, strict=True)

    assert len(deduped) == 1
    assert audit["extra_keys"] == [["distilgpt2", 42, 0.06, 0.06]]


def test_per_seed_model_summary_and_seed_passed_threshold():
    rows = [
        reconstructed_row(delta=-0.1, q=0.01),
        reconstructed_row(delta=-0.2, q=0.02),
        reconstructed_row(delta=0.1, q=0.03),
    ]

    summary = summarize_model_seed(rows)

    assert summary["nondegenerate_configurations"] == 3
    assert summary["fraction_negative_delta_nondegenerate"] == pytest.approx(2 / 3)
    assert summary["seed_passed"] is False

    passing_rows = [reconstructed_row(delta=-0.1, q=index / 100) for index in range(30)]
    summary = summarize_model_seed(passing_rows)
    assert summary["seed_passed"] is True


def test_per_seed_cross_model_agreement():
    rows = [
        reconstructed_row(model="gpt2", seed=42, delta=-0.1, q=0.01),
        reconstructed_row(model="gpt2", seed=42, delta=0.2, q=0.02),
        reconstructed_row(model="distilgpt2", seed=42, delta=-0.2, q=0.01),
        reconstructed_row(model="distilgpt2", seed=42, delta=0.4, q=0.02),
    ]
    summaries = [
        {"model": "gpt2", "seed": 42, "seed_passed": True},
        {"model": "distilgpt2", "seed": 42, "seed_passed": True},
    ]

    agreement = per_seed_cross_model_agreement(rows, summaries, ["gpt2", "distilgpt2"])[0]

    assert agreement["matched_nondegenerate_configurations"] == 2
    assert agreement["sign_agreement"] == 1.0
    assert agreement["pearson_correlation"] == pytest.approx(1.0)


def test_eight_of_ten_and_median_and_negative_mean_criteria():
    summaries = []
    for seed in SEEDS:
        summaries.append(
            {
                "model": "gpt2",
                "seed": seed,
                "seed_passed": seed != 132,
                "fraction_negative_delta_nondegenerate": 0.9,
                "mean_delta_nondegenerate": -0.1,
            }
        )
    aggregate = aggregate_seed_robustness(summaries, [], ["gpt2"])
    hypothesis = evaluate_seed_hypothesis(aggregate, ["gpt2"])

    assert aggregate["model_aggregates"]["gpt2"]["passing_seed_count"] == 9
    assert aggregate["model_aggregates"]["gpt2"]["median_fraction_negative"] == 0.9
    assert aggregate["model_aggregates"]["gpt2"]["mean_delta_across_all_seeds_and_configurations"] < 0
    assert hypothesis["overall_seed_robustness_hypothesis_passed"] is True


def test_every_preregistered_criterion_must_pass_for_overall_hypothesis():
    summaries = []
    for seed in SEEDS:
        summaries.append(
            {
                "model": "gpt2",
                "seed": seed,
                "seed_passed": True,
                "fraction_negative_delta_nondegenerate": 0.9,
                "mean_delta_nondegenerate": -0.1,
            }
        )
        summaries.append(
            {
                "model": "distilgpt2",
                "seed": seed,
                "seed_passed": True,
                "fraction_negative_delta_nondegenerate": 0.9,
                "mean_delta_nondegenerate": -0.1,
            }
        )
    cross_seed = [
        {
            "seed": seed,
            "both_models_seed_passed": True,
            "sign_agreement": 0.95,
            "pearson_correlation": 0.95,
            "matched_nondegenerate_configurations": 30,
        }
        for seed in SEEDS
    ]

    aggregate = aggregate_seed_robustness(summaries, cross_seed, ["gpt2", "distilgpt2"])
    hypothesis = evaluate_seed_hypothesis(aggregate, ["gpt2", "distilgpt2"])
    assert hypothesis["overall_seed_robustness_hypothesis_passed"] is True

    for row in cross_seed[:6]:
        row["pearson_correlation"] = 0.1
    aggregate = aggregate_seed_robustness(summaries, cross_seed, ["gpt2", "distilgpt2"])
    hypothesis = evaluate_seed_hypothesis(aggregate, ["gpt2", "distilgpt2"])
    assert hypothesis["overall_seed_robustness_hypothesis_passed"] is False


def test_selected_seeds_uses_prefix_for_smoke_runs():
    assert selected_seeds(0) == SEEDS
    assert selected_seeds(2) == [42, 52]


def write_source_model(base, model: str, prompt_count: int = 80):
    model_dir = base / model
    model_dir.mkdir(parents=True)
    config = {
        "experiment_id": "experiment_003c_focused_confirmation",
        "prompt_count": prompt_count,
        "configurations_used": 100,
    }
    audit = {
        "expected_configuration_count": 100,
        "completed_configuration_count": 100,
        "missing_parameter_keys": [],
        "extra_parameter_keys": [],
        "duplicate_parameter_keys": [],
        "conflicting_duplicate_rows": [],
    }
    q_values = [0.06, 0.16, 0.26, 0.36, 0.46, 0.56, 0.66, 0.76, 0.86, 0.96]
    b_values = [0.06, 0.16, 0.26, 0.36, 0.46]
    epsilon_values = [0.06, 0.16]
    rows = []
    index = 1
    for q in q_values:
        for b in b_values:
            for epsilon in epsilon_values:
                rows.append(source_row(q=q, b=b, epsilon=epsilon, config_index=index))
                index += 1
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (model_dir / "checkpoint_audit.json").write_text(json.dumps(audit), encoding="utf-8")
    (model_dir / "per_configuration_results.json").write_text(json.dumps(rows), encoding="utf-8")


def source_row(
    q=0.06,
    b=0.06,
    epsilon=0.06,
    chaos_mean=0.4,
    chaos_std=0.1,
    config_index=1,
):
    return {
        "configuration_index": config_index,
        "q": q,
        "b": b,
        "epsilon": epsilon,
        "channel": 0,
        "metric": "mean_cosine_similarity",
        "control_baseline": "random_trajectory",
        "chaos_mean": chaos_mean,
        "chaos_std": chaos_std,
    }


def random_row(
    model="gpt2",
    seed=42,
    b=0.06,
    epsilon=0.06,
    random_mean=0.5,
    random_std=0.1,
):
    return {
        "model": model,
        "seed": seed,
        "b": b,
        "epsilon": epsilon,
        "random_mean": random_mean,
        "random_std": random_std,
        "prompt_count": 80,
        "normalization": "global",
        "trajectory_len": 1000,
    }


def reconstructed_row(
    model="gpt2",
    seed=42,
    q=0.06,
    b=0.06,
    epsilon=0.06,
    delta=-0.1,
    degenerate=False,
):
    return {
        "model": model,
        "seed": seed,
        "configuration_index": 1,
        "q": q,
        "b": b,
        "epsilon": epsilon,
        "chaos_mean": 0.4,
        "chaos_std": 0.1,
        "random_mean": 0.4 - delta,
        "random_std": 0.1,
        "delta": delta,
        "degenerate": degenerate,
    }
