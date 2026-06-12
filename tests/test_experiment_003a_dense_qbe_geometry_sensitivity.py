from experiments.experiment_003a_dense_qbe_geometry_sensitivity import (
    aggregate_metric_values,
    best_worst_configurations,
    build_parameter_grid,
    compute_delta_rows,
    dense_range,
    resolve_grid_values,
    select_primary_sensitivity_rows,
    summarize_sensitivity,
    write_primary_sensitivity_table,
)


def test_dense_range_constructs_expected_toy_values():
    assert dense_range(0.01, 0.12, 0.05) == [0.01, 0.06, 0.11]


def test_default_q_and_b_grids_do_not_include_zero():
    q_values = resolve_grid_values(None, 0.01, 1.00, 0.05, "Q")
    b_values = resolve_grid_values(None, 0.01, 0.50, 0.05, "B")

    assert 0.0 not in q_values
    assert 0.0 not in b_values
    assert q_values[0] == 0.01
    assert b_values[0] == 0.01


def test_parameter_grid_returns_expected_count_for_toy_values():
    grid = build_parameter_grid([0.01, 0.06], [0.01, 0.06, 0.11], [0.01])

    assert len(grid) == 6
    assert grid[0] == {"q": 0.01, "b": 0.01, "epsilon": 0.01}


def test_delta_computation_returns_chaos_minus_control():
    rows = [
        base_metric_row("chaos", mean=0.2),
        base_metric_row("shuffled_trajectory", mean=0.5),
        base_metric_row("random_trajectory", mean=0.4),
    ]

    deltas = compute_delta_rows(rows)

    assert deltas[0]["delta"] == -0.3
    assert deltas[1]["delta"] == -0.2


def test_sensitivity_summary_fraction_negative_and_robust_effect():
    rows = [delta_row(delta) for delta in [-1.0, -0.5, -0.25, -0.1, 0.2]]

    summary = summarize_sensitivity(rows)

    assert summary[0]["fraction_negative_delta"] == 0.8
    assert summary[0]["robust_effect"] is True


def test_robust_effect_false_below_threshold():
    rows = [delta_row(delta) for delta in [-1.0, -0.5, 0.25, 0.5, 0.2]]

    summary = summarize_sensitivity(rows)

    assert summary[0]["fraction_negative_delta"] == 0.4
    assert summary[0]["robust_effect"] is False


def test_primary_sensitivity_rows_include_only_channels_0_and_3():
    rows = [summary_row(channel=0), summary_row(channel=1), summary_row(channel=3)]

    primary = select_primary_sensitivity_rows(rows)

    assert [row["channel"] for row in primary] == [0, 3]


def test_combined_table_includes_model_column(tmp_path):
    output_path = tmp_path / "combined.md"

    write_primary_sensitivity_table(output_path, [summary_row(channel=0)], include_model=True)

    table = output_path.read_text(encoding="utf-8")
    assert "| model | channel | metric | control_baseline |" in table
    assert "gpt2" in table


def test_per_model_table_does_not_include_model_column(tmp_path):
    output_path = tmp_path / "model.md"

    write_primary_sensitivity_table(output_path, [summary_row(channel=0)], include_model=False)

    table = output_path.read_text(encoding="utf-8")
    assert "| channel | metric | control_baseline |" in table
    assert "| model |" not in table


def test_metric_aggregation_works_on_toy_rows():
    rows = [
        {"method": "chaos", "channel": 0, "metric": "anisotropy_channel", "value": 1.0},
        {"method": "chaos", "channel": 0, "metric": "anisotropy_channel", "value": 3.0},
    ]

    aggregate = aggregate_metric_values(rows)

    assert aggregate[0]["mean"] == 2.0
    assert aggregate[0]["prompt_count"] == 2


def test_best_worst_configuration_selection():
    rows = [delta_row(-1.0, index=1), delta_row(0.5, index=2), delta_row(-0.25, index=3)]

    best_worst = best_worst_configurations(rows)

    assert best_worst[0]["best_configuration"]["configuration_index"] == 1
    assert best_worst[0]["worst_configuration"]["configuration_index"] == 2


def base_metric_row(method: str, mean: float) -> dict:
    return {
        "model": "gpt2",
        "configuration_index": 1,
        "q": 0.01,
        "b": 0.01,
        "epsilon": 0.01,
        "method": method,
        "channel": 0,
        "metric": "anisotropy_channel",
        "mean": mean,
        "std": 0.0,
        "prompt_count": 2,
    }


def delta_row(delta: float, index: int = 1) -> dict:
    return {
        "model": "gpt2",
        "configuration_index": index,
        "q": 0.01 * index,
        "b": 0.01,
        "epsilon": 0.01,
        "channel": 0,
        "metric": "anisotropy_channel",
        "control_baseline": "shuffled_trajectory",
        "chaos_mean": 0.0,
        "control_mean": 0.0,
        "delta": delta,
    }


def summary_row(channel: int) -> dict:
    return {
        "model": "gpt2",
        "channel": channel,
        "metric": "anisotropy_channel",
        "control_baseline": "shuffled_trajectory",
        "total_configurations": 5,
        "fraction_negative_delta": 0.8,
        "mean_delta": -0.1,
        "std_delta": 0.01,
        "median_delta": -0.1,
        "q25_delta": -0.2,
        "q75_delta": -0.05,
        "min_delta": -0.3,
        "max_delta": 0.1,
        "robust_effect": True,
    }
