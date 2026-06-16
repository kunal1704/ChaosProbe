import pytest

from experiments.analyze_experiment_003b_regime_mapping import (
    agreement_stats,
    boundary_pair,
    collapsed_std,
    compute_cross_model_agreement,
    extreme_delta,
    heatmap_rows_for_pair,
    match_cross_model_rows,
    mirrored_extreme_pair,
    near_one,
    near_zero,
    parameter_marginals,
    reconstruct_delta_rows,
    shared_favorable_regimes,
    sign_agreement,
    summarize_degeneracy,
)


def test_configuration_matching_across_models_by_qbe_and_comparison_keys():
    rows = [
        diagnostic_row("gpt2", q=0.1, delta=-0.2),
        diagnostic_row("distilgpt2", q=0.1, delta=-0.3),
        diagnostic_row("distilgpt2", q=0.2, delta=-0.4),
    ]

    matched = match_cross_model_rows(rows)

    assert len(matched) == 1
    assert matched[0]["q"] == 0.1
    assert matched[0]["gpt2_delta"] == -0.2
    assert matched[0]["distilgpt2_delta"] == -0.3


def test_near_zero_metric_detection():
    assert near_zero(1e-9, 1e-8)
    assert not near_zero(1e-5, 1e-8)


def test_near_one_metric_detection():
    assert near_one(1.0 - 1e-9, 1e-8)
    assert not near_one(0.99, 1e-8)


def test_collapsed_std_detection():
    assert collapsed_std(1e-9, 1e-8)
    assert not collapsed_std(1e-4, 1e-8)


def test_extreme_delta_detection():
    assert extreme_delta(-0.96, 0.95)
    assert not extreme_delta(0.5, 0.95)


def test_mirrored_extreme_pair_detection():
    assert mirrored_extreme_pair(0.0, 1.0, 1e-8)
    assert mirrored_extreme_pair(1.0, 0.0, 1e-8)
    assert not mirrored_extreme_pair(0.0, 0.0, 1e-8)


def test_boundary_pair_detection():
    assert boundary_pair(0.0, 0.0, 1e-8)
    assert boundary_pair(1.0, 0.0, 1e-8)
    assert not boundary_pair(0.5, 0.0, 1e-8)


def test_reconstruct_delta_rows_marks_degenerate_configuration():
    metric_rows = [
        metric_row("chaos", mean=0.0, std=0.0),
        metric_row("shuffled_trajectory", mean=1.0, std=0.0),
        metric_row("random_trajectory", mean=0.2, std=0.1),
    ]

    diagnostics = reconstruct_delta_rows(
        metric_rows,
        "gpt2",
        delta_zero_tolerance=1e-8,
        extreme_delta_threshold=0.95,
        collapse_std_threshold=1e-8,
    )

    shuffled = [
        row for row in diagnostics
        if row["control_baseline"] == "shuffled_trajectory"
    ][0]
    assert shuffled["mirrored_extreme_pair"] is True
    assert shuffled["degenerate_configuration"] is True


def test_all_vs_nondegenerate_summary_calculations():
    rows = [
        diagnostic_row("gpt2", delta=-1.0, degenerate=True),
        diagnostic_row("gpt2", delta=-0.5, degenerate=False),
        diagnostic_row("gpt2", delta=0.25, degenerate=False),
    ]

    summary = summarize_degeneracy(rows, minimum_nondegenerate_configs=1)[0]

    assert summary["total_configurations"] == 3
    assert summary["degenerate_configurations"] == 1
    assert summary["nondegenerate_configurations"] == 2
    assert summary["fraction_negative_delta_all"] == pytest.approx(2 / 3)
    assert summary["fraction_negative_delta_nondegenerate"] == pytest.approx(0.5)


def test_robust_effect_nondegenerate_threshold_logic():
    rows = [
        diagnostic_row("gpt2", delta=-0.1, config_index=1, degenerate=False),
        diagnostic_row("gpt2", delta=-0.2, config_index=2, degenerate=False),
        diagnostic_row("gpt2", delta=-0.3, config_index=3, degenerate=False),
        diagnostic_row("gpt2", delta=0.1, config_index=4, degenerate=False),
    ]

    summary = summarize_degeneracy(rows, minimum_nondegenerate_configs=4)[0]

    assert summary["fraction_negative_delta_nondegenerate"] == 0.75
    assert summary["robust_effect_nondegenerate"] is False

    summary = summarize_degeneracy(rows[:3], minimum_nondegenerate_configs=3)[0]
    assert summary["fraction_negative_delta_nondegenerate"] == 1.0
    assert summary["robust_effect_nondegenerate"] is True


def test_pearson_spearman_helper_behavior_on_toy_aligned_rows():
    rows = [
        {"gpt2_delta": -1.0, "distilgpt2_delta": -2.0},
        {"gpt2_delta": 0.0, "distilgpt2_delta": 0.0},
        {"gpt2_delta": 1.0, "distilgpt2_delta": 2.0},
    ]

    stats = agreement_stats(rows, delta_zero_tolerance=1e-8)

    assert stats["pearson"] == pytest.approx(1.0)
    assert stats["spearman"] == pytest.approx(1.0)
    assert stats["sign_agreement_fraction"] == 1.0


def test_cross_model_agreement_groups_primary_comparisons():
    matched = [
        matched_row(delta_a=-1.0, delta_b=-2.0),
        matched_row(delta_a=1.0, delta_b=2.0, q=0.2),
    ]

    agreement = compute_cross_model_agreement(matched, delta_zero_tolerance=1e-8)

    assert agreement[0]["matched_configurations"] == 2
    assert agreement[0]["sign_agreement_fraction_all"] == 1.0


def test_sign_agreement_handles_positive_negative_and_near_zero_values():
    assert sign_agreement(-0.1, -0.2, 1e-8)
    assert sign_agreement(0.1, 0.2, 1e-8)
    assert sign_agreement(1e-9, -1e-9, 1e-8)
    assert not sign_agreement(-0.1, 0.2, 1e-8)


def test_shared_favorable_configuration_selection():
    matched = [
        matched_row(delta_a=-0.5, delta_b=-0.25, q=0.1),
        matched_row(delta_a=0.5, delta_b=0.25, q=0.2),
        matched_row(delta_a=-0.5, delta_b=-0.25, q=0.3, degenerate=True),
    ]

    shared = shared_favorable_regimes(matched, delta_zero_tolerance=1e-8)[0]

    assert shared["shared_nondegenerate_configurations"] == 2
    assert shared["shared_favorable_configurations"] == 1
    assert shared["top_20_shared_favorable_configurations"][0]["q"] == 0.1


def test_parameter_marginal_aggregation():
    rows = [
        diagnostic_row("gpt2", q=0.1, delta=-1.0, degenerate=False),
        diagnostic_row("gpt2", q=0.1, delta=0.5, degenerate=True, config_index=2),
        diagnostic_row("gpt2", q=0.2, delta=-0.5, degenerate=False, config_index=3),
    ]

    marginals = parameter_marginals(rows)
    q01 = [
        row for row in marginals
        if row["parameter"] == "q" and row["parameter_value"] == 0.1
    ][0]

    assert q01["configuration_count"] == 2
    assert q01["nondegenerate_count"] == 1
    assert q01["mean_delta"] == pytest.approx(-0.25)
    assert q01["mean_delta_nondegenerate"] == -1.0


def test_heatmap_csv_row_aggregation():
    rows = [
        diagnostic_row("gpt2", q=0.1, b=0.1, delta=-1.0, degenerate=False),
        diagnostic_row("gpt2", q=0.1, b=0.1, delta=0.5, degenerate=True, config_index=2),
        diagnostic_row("gpt2", q=0.2, b=0.1, delta=-0.5, degenerate=False, config_index=3),
    ]

    heatmap = heatmap_rows_for_pair(rows, "q", "b")
    q01 = [row for row in heatmap if row["q"] == 0.1 and row["b"] == 0.1][0]

    assert q01["count"] == 2
    assert q01["nondegenerate_count"] == 1
    assert q01["mean_delta"] == pytest.approx(-0.25)
    assert q01["nondegenerate_mean_delta"] == -1.0


def metric_row(
    method: str,
    mean: float,
    std: float,
    channel: int = 0,
    metric: str = "anisotropy_channel",
) -> dict:
    return {
        "configuration_index": 1,
        "q": 0.1,
        "b": 0.2,
        "epsilon": 0.3,
        "method": method,
        "channel": channel,
        "metric": metric,
        "mean": mean,
        "std": std,
    }


def diagnostic_row(
    model: str,
    q: float = 0.1,
    b: float = 0.2,
    epsilon: float = 0.3,
    delta: float = -0.1,
    channel: int = 0,
    metric: str = "anisotropy_channel",
    control: str = "random_trajectory",
    config_index: int = 1,
    degenerate: bool = False,
) -> dict:
    return {
        "model": model,
        "configuration_index": config_index,
        "q": q,
        "b": b,
        "epsilon": epsilon,
        "channel": channel,
        "metric": metric,
        "control_baseline": control,
        "chaos_mean": 0.1,
        "control_mean": 0.2,
        "chaos_std": 0.1,
        "control_std": 0.1,
        "delta": delta,
        "chaos_near_zero_metric": False,
        "control_near_zero_metric": False,
        "chaos_near_one_metric": False,
        "control_near_one_metric": False,
        "chaos_collapsed_across_prompts": False,
        "control_collapsed_across_prompts": False,
        "extreme_delta": abs(delta) >= 0.95,
        "exact_or_near_zero_delta": abs(delta) <= 1e-8,
        "mirrored_extreme_pair": False,
        "both_means_boundary_pair": False,
        "row_degeneracy_cause": degenerate,
        "degenerate_configuration": degenerate,
    }


def matched_row(
    delta_a: float,
    delta_b: float,
    q: float = 0.1,
    degenerate: bool = False,
) -> dict:
    return {
        "q": q,
        "b": 0.2,
        "epsilon": 0.3,
        "channel": 0,
        "metric": "anisotropy_channel",
        "control_baseline": "random_trajectory",
        "gpt2_delta": delta_a,
        "distilgpt2_delta": delta_b,
        "gpt2_degenerate": degenerate,
        "distilgpt2_degenerate": degenerate,
    }
