"""Current weekly data and plotting contracts for a GCS-like demand panel.

The archived eight-revision FAR evaluator and GCS sweep CLI have no live
implementation here. This suite does not claim coverage of revision weighting,
zero-forecast exclusion, seed aggregation, sweep command and manifest handling,
or the evaluator's negative clipping and raw forecast audit trail.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import pytest

from modeling_module.data_loader.indexed_temporal_data_module import (
    IndexedTemporalDataModule,
    validate_weekly_forecast_calendar,
)
from modeling_module.utils.plot_utils import plot_from_rows


@pytest.fixture
def demand_panel() -> pl.DataFrame:
    # A real 53-week ISO year; B has observed zero demand at the cutoff.
    weeks = [202046, 202047, 202048, 202049, 202050, 202051, 202052, 202053]
    return pl.DataFrame(
        {
            "oper_part_no": ["A"] * 8 + ["B"] * 8,
            "demand_dt": weeks * 2,
            "demand_qty": [10.0] * 8 + [20.0] * 7 + [0.0],
        }
    )


def _split(panel: pl.DataFrame) -> IndexedTemporalDataModule:
    return IndexedTemporalDataModule(
        panel,
        lookback=3,
        horizon=2,
        train_end_week=202053,
        forecast_origin=202101,
        validation_origin=202052,
    )


def test_weekly_holdout_preserves_observed_zero_and_excludes_holdout_from_train(
    demand_panel: pl.DataFrame,
) -> None:
    split = _split(demand_panel)
    train = split.get_train_loader(shuffle=False, drop_last=False).dataset
    validation = split.get_val_loader().dataset

    assert {train.window_metadata(i).y_end_week for i in range(len(train))} == {
        202050, 202051,
    }
    assert [
        (window.part_id, window.x_end_week, window.y_start_week, window.y_end_week)
        for window in (validation.window_metadata(i) for i in range(len(validation)))
    ] == [
        ("A", 202051, 202052, 202053),
        ("B", 202051, 202052, 202053),
    ]
    _, actual, part_id = validation[1]
    assert part_id == "B"
    assert actual.tolist() == [20.0, 0.0]


def test_missing_week_is_not_imputed_as_observed_zero(demand_panel: pl.DataFrame) -> None:
    missing_week = demand_panel.filter(
        ~((pl.col("oper_part_no") == "B") & (pl.col("demand_dt") == 202052))
    )

    with pytest.raises(ValueError, match="not continuous weekly data between 202051 and 202053"):
        _split(missing_week)


@pytest.mark.parametrize(
    ("invalid_value", "message"),
    [(None, "contains nulls"), (float("nan"), "finite"), (float("inf"), "finite"), (-1.0, "non-negative")],
)
def test_invalid_demand_is_not_accepted_as_actual(
    demand_panel: pl.DataFrame, invalid_value: float | None, message: str,
) -> None:
    invalid_panel = demand_panel.with_columns(
        pl.when((pl.col("oper_part_no") == "B") & (pl.col("demand_dt") == 202053))
        .then(pl.lit(invalid_value))
        .otherwise(pl.col("demand_qty"))
        .alias("demand_qty")
    )

    with pytest.raises(ValueError, match=message):
        _split(invalid_panel)


def test_duplicate_part_week_is_rejected(demand_panel: pl.DataFrame) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _split(pl.concat([demand_panel, demand_panel.head(1)]))


def test_training_source_cannot_contain_future_actuals(demand_panel: pl.DataFrame) -> None:
    future_actual = demand_panel.head(1).with_columns(pl.lit(202101, dtype=pl.Int64).alias("demand_dt"))

    with pytest.raises(ValueError, match="source_max=202101, train_end_week=202053"):
        _split(pl.concat([demand_panel, future_actual]))


@pytest.mark.parametrize(
    ("cutoff", "origin", "validation", "message"),
    [
        (202553, 202601, 202552, "Invalid weekly period key: 202553"),
        (202053, 202102, 202052, "expected 202101, got 202102"),
        (202101, 202102, 202052, "validation_end=202053, train_end_week=202101"),
    ],
)
def test_weekly_calendar_rejects_invalid_or_misaligned_periods(
    cutoff: int, origin: int, validation: int, message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_weekly_forecast_calendar(
            train_end_week=cutoff,
            forecast_origin=origin,
            validation_origin=validation,
            horizon=2,
        )


def test_point_only_result_renders_without_quantile_fields(tmp_path: Path) -> None:
    # Rendering evidence requires no GUI session on a local or CI runner.
    backend = plt.get_backend()
    plt.switch_backend("Agg")
    try:
        before = plt.get_fignums()
        plot_from_rows(
            [
                {
                    "part_id": "A",
                    "sample_idx": 0,
                    "model": "patchtst_base",
                    "horizon": 2,
                    "plan_dt": 202053,
                    "hist": [8.0, 10.0],
                    "y_true": [10.0, 11.0],
                    "y_pred_point": [9.0, 12.0],
                }
            ],
            out_dir=str(tmp_path),
            show=False,
        )

        image = plt.imread(tmp_path / "plot_A_idx0_H2.png")
        assert image.shape[0] > 0 and image.shape[1] > 0
        assert plt.get_fignums() == before
    finally:
        plt.switch_backend(backend)
