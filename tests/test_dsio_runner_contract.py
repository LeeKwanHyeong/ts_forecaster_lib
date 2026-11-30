"""DSIO model selection and weekly data contracts without the retired runner."""

from __future__ import annotations

import polars as pl
import pytest

from modeling_module.data_loader.indexed_temporal_data_module import (
    IndexedTemporalDataModule,
)
from modeling_module.data_loader.temporal import add_period
from modeling_module.models.registry import (
    PRODUCTION_REFIT_ARTIFACT_KEYS,
    expand_training_targets,
    get_model_spec,
)
from tools.dsio_v100_h26_contract import (
    FORECAST_ORIGIN,
    HORIZON,
    LOOKBACK,
    MODEL_SPECS,
    TRAIN_END_WEEK,
    VALIDATION_ORIGIN,
)


def test_dsio_endogenous_refit_inventory_matches_library_registry():
    model_keys = [spec.model_key for spec in MODEL_SPECS]
    base_families = ["patchtst", "patchmixer", "nhits", "timemixer"]

    assert expand_training_targets(base_families) == model_keys
    for key in model_keys:
        assert expand_training_targets([key]) == [key]
        assert key in PRODUCTION_REFIT_ARTIFACT_KEYS
        spec = get_model_spec(key)
        assert spec.trainable and not spec.deprecated
        expected_policy = "optional_legacy" if spec.family == "patchtst" else "none"
        assert spec.exogenous_policy == expected_policy


@pytest.mark.parametrize(
    ("family", "key", "includes_future_input"),
    [
        ("exotst", "exotst_base", True),
        ("timexer", "timexer_base", False),
    ],
)
def test_dsio_exogenous_models_have_distinct_input_contracts(
    family, key, includes_future_input
):
    assert expand_training_targets([family]) == [key]
    spec = get_model_spec(key)
    assert spec.exogenous_policy == "required"
    assert "past_cont" in spec.exogenous_inputs
    assert ("future_cont" in spec.exogenous_inputs) is includes_future_input


@pytest.fixture
def weekly_data():
    weeks = [add_period(TRAIN_END_WEEK, offset, "weekly") for offset in range(-111, 1)]
    return pl.DataFrame(
        {
            "oper_part_no": ["fixture-part"] * len(weeks),
            "demand_dt": weeks,
            "demand_qty": [float(i) for i in range(len(weeks))],
        }
    )


def _weekly_module(frame, mode):
    return IndexedTemporalDataModule(
        frame,
        lookback=LOOKBACK,
        horizon=HORIZON,
        train_end_week=TRAIN_END_WEEK,
        forecast_origin=FORECAST_ORIGIN,
        validation_origin=VALIDATION_ORIGIN,
        training_mode=mode,
    )


def test_dsio_h26_qualification_and_production_refit_use_distinct_cutoffs(weekly_data):
    qualification = _weekly_module(weekly_data, "qualification")
    refit = _weekly_module(weekly_data, "production_refit")

    assert qualification.summary["train_target_max_week"] == add_period(
        VALIDATION_ORIGIN, -1, "weekly"
    )
    assert qualification.val_dataset is not None
    window = qualification.val_dataset.window_metadata(0)
    assert (window.y_start_week, window.y_end_week) == (
        VALIDATION_ORIGIN,
        TRAIN_END_WEEK,
    )
    assert refit.summary["train_target_max_week"] == TRAIN_END_WEEK
    assert refit.summary["train_windows"] == (
        qualification.summary["train_windows"] + HORIZON
    )
    assert refit.val_dataset is None

    x, y, part_ids = next(
        iter(refit.get_train_loader(batch_size=1, shuffle=False, drop_last=False))
    )
    assert x.shape == (1, LOOKBACK, 1)
    assert y.shape == (1, HORIZON)
    assert list(part_ids) == ["fixture-part"]


def test_dsio_h26_rejects_training_rows_from_the_first_forecast_week(weekly_data):
    future_row = weekly_data.tail(1).with_columns(
        pl.lit(FORECAST_ORIGIN, dtype=pl.Int64).alias("demand_dt")
    )
    with pytest.raises(ValueError, match="upper bound"):
        _weekly_module(pl.concat([weekly_data, future_row]), "production_refit")
