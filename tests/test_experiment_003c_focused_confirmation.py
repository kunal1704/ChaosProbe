import numpy as np
import pytest

from experiments.experiment_003c_focused_confirmation import (
    B_VALUES,
    ORIGINAL_003A_GRID_VALUES,
    Q_VALUES,
    audit_checkpoint_rows,
    boundary_pair,
    canonical_key,
    cross_model_agreement,
    evaluate_hypothesis,
    fixed_grid,
    fraction_negative_delta,
    is_degenerate_comparison,
    mirrored_extreme_pair,
    random_cache_key,
    replace_result_row,
    safe_pearson,
    sign_agreement,
    summarize_model_results,
)


def test_fixed_grid_has_100_unique_configurations():
    grid = fixed_grid()
    keys = {canonical_key(row["q"], row["b"], row["epsilon"]) for row in grid}

    assert len(grid) == 100
    assert len(keys) == 100


def test_q_and_b_values_are_interleaved_from_original_003a_grid():
    assert not set(Q_VALUES) & ORIGINAL_003A_GRID_VALUES
    assert not set(B_VALUES) & ORIGINAL_003A_GRID_VALUES


def test_canonical_qbe_checkpoint_keys_round_values():
    key = canonical_key(0.06000000000001, 0.16000000000001, 0.26000000000001)

    assert key == (0.06, 0.16, 0.26)


def test_reordered_grids_resume_by_key_not_index():
    expected = {canonical_key(0.06, 0.06, 0.06), canonical_key(0.16, 0.06, 0.06)}
    rows = [
        result_row(q=0.16, config_index=1),
        result_row(q=0.06, config_index=2),
    ]

    deduped, audit = audit_checkpoint_rows(rows, expected, strict=True)

    assert {canonical_key(row["q"], row["b"], row["epsilon"]) for row in deduped} == expected
    assert audit["completed_configuration_count"] == 2


def test_unrelated_checkpoint_rows_are_not_reused():
    expected = {canonical_key(0.06, 0.06, 0.06)}
    rows = [result_row(q=0.06), result_row(q=0.96)]

    deduped, audit = audit_checkpoint_rows(rows, expected, strict=True)

    assert len(deduped) == 1
    assert audit["extra_parameter_keys"] == [[0.96, 0.06, 0.06]]


def test_exact_duplicates_are_deduplicated():
    expected = {canonical_key(0.06, 0.06, 0.06)}
    row = result_row(q=0.06)

    deduped, audit = audit_checkpoint_rows([row, dict(row)], expected, strict=True)

    assert len(deduped) == 1
    assert audit["duplicate_parameter_keys"] == [[0.06, 0.06, 0.06]]
    assert audit["conflicting_duplicate_rows"] == []


def test_conflicting_duplicate_rows_raise_in_strict_mode():
    expected = {canonical_key(0.06, 0.06, 0.06)}
    first = result_row(q=0.06, delta=-0.1)
    second = result_row(q=0.06, delta=0.1)

    with pytest.raises(ValueError, match="Conflicting checkpoint duplicate"):
        audit_checkpoint_rows([first, second], expected, strict=True)


def test_replace_result_row_does_not_duplicate_key():
    old = result_row(q=0.06, delta=-0.1)
    new = result_row(q=0.06, delta=-0.2)

    rows = replace_result_row([old], new)

    assert len(rows) == 1
    assert rows[0]["delta"] == -0.2


def test_random_control_caching_uses_b_e_and_not_q():
    assert random_cache_key(0.06, 0.16) == random_cache_key(0.06, 0.16)
    assert random_cache_key(0.06, 0.16) == (0.06, 0.16)
    assert canonical_key(0.06, 0.06, 0.16) != canonical_key(0.16, 0.06, 0.16)
    assert random_cache_key(0.06, 0.16) == random_cache_key(0.06, 0.16)


def test_comparison_level_degeneracy_detection():
    assert is_degenerate_comparison(0.5, 0.0, 0.4, 0.1)
    assert is_degenerate_comparison(0.0, 0.1, 1.0, 0.1)
    assert is_degenerate_comparison(0.0, 0.1, 0.0, 0.1)
    assert not is_degenerate_comparison(0.5, 0.1, 0.4, 0.1)
    assert mirrored_extreme_pair(0.0, 1.0)
    assert boundary_pair(1.0, 0.0)


def test_nondegenerate_fraction_negative_calculation():
    rows = [
        result_row(delta=-0.1, degenerate=False),
        result_row(q=0.16, delta=-0.2, degenerate=False),
        result_row(q=0.26, delta=0.1, degenerate=True),
    ]

    summary = summarize_model_results(rows)

    assert summary["nondegenerate_configurations"] == 2
    assert summary["fraction_negative_delta_nondegenerate"] == 1.0
    assert fraction_negative_delta(np.asarray([-1.0, 1.0])) == 0.5


def test_pearson_correlation_calculation():
    assert safe_pearson([-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0]) == pytest.approx(1.0)
    assert safe_pearson([1.0], [1.0]) is None


def test_sign_agreement_calculation():
    assert sign_agreement(-0.1, -0.2)
    assert sign_agreement(0.1, 0.2)
    assert sign_agreement(1e-9, -1e-9)
    assert not sign_agreement(-0.1, 0.2)


def test_every_preregistered_threshold_must_pass_for_overall_hypothesis():
    good_summary = {
        "nondegenerate_configurations": 30,
        "fraction_negative_delta_nondegenerate": 0.8,
    }
    agreement = {
        "matched_nondegenerate_configurations": 30,
        "sign_agreement": 0.9,
        "pearson_correlation": 0.9,
    }

    result = evaluate_hypothesis(
        {"gpt2": good_summary, "distilgpt2": good_summary},
        agreement,
    )
    assert result["overall_primary_hypothesis_passed"] is True

    bad_agreement = dict(agreement)
    bad_agreement["pearson_correlation"] = 0.89
    result = evaluate_hypothesis(
        {"gpt2": good_summary, "distilgpt2": good_summary},
        bad_agreement,
    )
    assert result["overall_primary_hypothesis_passed"] is False


def test_cross_model_agreement_uses_matched_nondegenerate_rows():
    gpt2 = [
        result_row(q=0.06, delta=-0.1, degenerate=False),
        result_row(q=0.16, delta=0.2, degenerate=False),
        result_row(q=0.26, delta=-0.5, degenerate=True),
    ]
    distil = [
        result_row(q=0.06, delta=-0.2, degenerate=False, model="distilgpt2"),
        result_row(q=0.16, delta=0.4, degenerate=False, model="distilgpt2"),
        result_row(q=0.26, delta=-0.6, degenerate=False, model="distilgpt2"),
    ]

    agreement = cross_model_agreement({"gpt2": gpt2, "distilgpt2": distil})

    assert agreement["matched_configurations"] == 3
    assert agreement["matched_nondegenerate_configurations"] == 2
    assert agreement["sign_agreement"] == 1.0
    assert agreement["pearson_correlation"] == pytest.approx(1.0)


def result_row(
    q: float = 0.06,
    b: float = 0.06,
    epsilon: float = 0.06,
    delta: float = -0.1,
    degenerate: bool = False,
    config_index: int = 1,
    model: str = "gpt2",
) -> dict:
    return {
        "model": model,
        "configuration_index": config_index,
        "q": q,
        "b": b,
        "epsilon": epsilon,
        "channel": 0,
        "metric": "mean_cosine_similarity",
        "control_baseline": "random_trajectory",
        "chaos_mean": 0.2 + delta,
        "chaos_std": 0.1,
        "random_mean": 0.2,
        "random_std": 0.1,
        "delta": delta,
        "degenerate": degenerate,
    }
