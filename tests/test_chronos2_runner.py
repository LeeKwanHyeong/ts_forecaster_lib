"""폐기된 zero-shot CLI 대신 Chronos2 주차·관측값 계약을 직접 검증한다."""

from datetime import date

import pytest
import torch

from modeling_module.data_loader.temporal import normalize_period_key
from modeling_module.models.Chronos2.training import (
    Chronos2TrainableConfig,
    Chronos2TrainingBatch,
    ForecastWindow,
    SeriesKey,
)
from modeling_module.utils.metrics import mae


def test_forecast_calendar_uses_iso_week_53_and_exactly_27_weeks():
    origin = normalize_period_key(date(2021, 1, 1), "weekly")
    window = ForecastWindow(SeriesKey(("A",)), origin)
    history, holdout = window.context_weeks(52), window.target_weeks(27)

    assert len(history) == len(set(history)) == 52
    assert len(holdout) == len(set(holdout)) == 27
    assert history[-1] == 202052
    assert holdout[:2] == (202053, 202101)
    assert holdout[-1] == 202126
    assert set(history).isdisjoint(holdout)


def test_invalid_iso_week_or_window_size_cannot_create_forecast_weeks():
    key = SeriesKey(("A",))
    with pytest.raises(ValueError, match="Invalid weekly period key"):
        ForecastWindow(key, 202153)
    window = ForecastWindow(key, 202053)
    with pytest.raises(ValueError, match="horizon"):
        window.target_weeks(0)
    with pytest.raises(ValueError, match="context"):
        window.context_weeks(True)


def test_missing_holdout_target_differs_from_observed_zero():
    cfg = Chronos2TrainableConfig()
    actual = torch.ones((1, cfg.horizon))
    actual[0, :2] = torch.tensor([0.0, float("nan")])
    batch = Chronos2TrainingBatch(torch.ones((1, cfg.context_length)), actual)
    prepared = batch.native_inputs(cfg, "cpu")

    values, observed = prepared["future_target"], prepared["future_target_mask"]
    assert observed[0, :2].tolist() == [True, False]
    assert observed.sum().item() == 26
    assert values[0, 0].item() == 0.0
    assert torch.isnan(values[0, 1])
    point = torch.ones_like(values)
    assert mae(point[observed].numpy(), values[observed].numpy()) == pytest.approx(1 / 26)


def test_completely_missing_holdout_cannot_be_treated_as_all_zero():
    cfg = Chronos2TrainableConfig()
    history = torch.ones((1, cfg.context_length))
    zeros = torch.zeros((1, cfg.horizon))
    with pytest.raises(ValueError, match="실제 관측값"):
        Chronos2TrainingBatch(history, torch.full_like(zeros, torch.nan)).native_inputs(cfg, "cpu")
    prepared = Chronos2TrainingBatch(history, zeros).native_inputs(cfg, "cpu")
    assert prepared["future_target_mask"].all()
