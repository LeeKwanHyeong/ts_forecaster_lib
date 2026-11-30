"""Weekly PatchTST inference using V2's supported checkpoint API.

This does not exercise the archived architecture sweep CLI or the historical
before/after loss-comparison worker, including cache/source hash validation,
clean-worktree enforcement, and pretrain/fine-tune comparison artifacts.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from polars.testing import assert_frame_equal

from modeling_module import (
    DataRequest,
    ExogenousConfig,
    ForecastRequest,
    ForecastRuntimeConfig,
    forecast,
)
from modeling_module.models.PatchTST.common.configs import AttentionConfig, PatchTSTConfig
from modeling_module.models.model_builder import build_patchTST_exogenous
from modeling_module.utils.checkpoint import save_model


@pytest.fixture
def weekly_request(tmp_path: Path) -> ForecastRequest:
    config = PatchTSTConfig(
        lookback=8,
        horizon=2,
        patch_len=4,
        stride=2,
        d_model=16,
        d_ff=32,
        n_layers=1,
        dropout=0.0,
        future_exo_dim=1,
        future_exo_fusion_dropout=0.0,
        past_exo_cont_dim=1,
        past_exo_cat_dim=0,
        use_exogenous_mode=True,
        use_revin=False,
        attn=AttentionConfig(n_heads=4, d_model=16, attn_dropout=0.0, proj_dropout=0.0),
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = build_patchTST_exogenous(config)
    checkpoint = tmp_path / "weekly-point.pt"
    save_model(
        model,
        config,
        str(checkpoint),
        extra_meta={"model_key": "patchtst_exogenous", "family_key": "patchtst"},
    )

    weeks = [202046, 202047, 202048, 202049, 202050, 202051, 202052, 202053, 202101, 202102]
    panel = pl.DataFrame(
        {
            "unique_id": ["A"] * len(weeks),
            "date": weeks,
            "y": [float(i) for i in range(len(weeks))],
            "promotion_plan": [0.25] * 8 + [0.5, 0.75],
        }
    )
    return ForecastRequest(
        checkpoint_path=checkpoint,
        expected_model_key="patchtst_exogenous",
        data=DataRequest(
            df=panel,
            lookback=8,
            horizon=2,
            freq="weekly",
            exogenous=ExogenousConfig(
                use_exogenous_mode=True,
                use_past_exogenous=True,
                use_future_exogenous=True,
                past_exo_cont_cols=["promotion_plan"],
                future_exo_cont_cols=["promotion_plan"],
            ),
        ),
        series_ids=["A"],
        forecast_origin=date(2021, 1, 4),
        runtime=ForecastRuntimeConfig(device="cpu", batch_size=1, pin_memory=False),
    )


def test_weekly_patchtst_resolves_iso_anchor_and_does_not_read_future_actuals(
    weekly_request: ForecastRequest,
) -> None:
    before = forecast(weekly_request)
    assert before.forecast_origin == 202101
    assert before.predictions.select("series_id", "forecast_origin", "horizon_step").rows() == [
        ("A", 202101, 0),
        ("A", 202101, 1),
    ]
    assert np.isfinite(before.predictions["point"].to_numpy()).all()
    assert before.predictions.select("q10", "q50", "q90").null_count().row(0) == (2, 2, 2)

    panel = weekly_request.data.df
    assert panel is not None
    poisoned = panel.with_columns(
        pl.when(pl.col("date") >= 202101)
        .then(pl.col("y") + 100_000.0)
        .otherwise(pl.col("y"))
        .alias("y")
    )
    after = forecast(
        replace(weekly_request, forecast_origin=202101, data=replace(weekly_request.data, df=poisoned))
    )

    assert_frame_equal(before.predictions, after.predictions)


def test_weekly_patchtst_uses_known_future_inputs_on_the_forecast_horizon(
    weekly_request: ForecastRequest,
) -> None:
    panel = weekly_request.data.df
    assert panel is not None
    revised_plan = panel.with_columns(
        pl.when(pl.col("date") >= 202101)
        .then(pl.col("promotion_plan") + 8.0)
        .otherwise(pl.col("promotion_plan"))
        .alias("promotion_plan")
    )

    baseline = forecast(weekly_request).predictions
    revised = forecast(
        replace(weekly_request, data=replace(weekly_request.data, df=revised_plan))
    ).predictions

    assert_frame_equal(baseline.drop("point"), revised.drop("point"))
    assert not np.allclose(baseline["point"].to_numpy(), revised["point"].to_numpy())


def test_weekly_patchtst_rejects_an_incorrect_model_key(weekly_request: ForecastRequest) -> None:
    with pytest.raises(ValueError, match="Checkpoint model key mismatch"):
        forecast(replace(weekly_request, expected_model_key="patchtst_base"))


def test_weekly_forecast_rejects_fractional_iso_week(weekly_request: ForecastRequest) -> None:
    with pytest.raises(TypeError, match="Unsupported temporal value type"):
        forecast(replace(weekly_request, forecast_origin=202101.5))
