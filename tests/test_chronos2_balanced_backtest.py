"""Chronos2에 전달할 52주 이력과 27주 평가 실적의 시간 분리 회귀 테스트.

폐기된 균형 표본 CLI의 유형별 할당, 재표집, 지표 집계, 감사 파일은 검증하지 않는다.
"""

import polars as pl
import pytest
import torch

from modeling_module.data_loader.indexed_temporal_data_module import IndexedTemporalDataModule
from modeling_module.data_loader.temporal import add_period
from modeling_module.models.Chronos2 import Chronos2Config
from modeling_module.models.Chronos2.contracts import prepare_inputs
from modeling_module.models.Chronos2.training import ForecastWindow, SeriesKey


CONFIG = Chronos2Config()
ORIGIN = 202053
END = add_period(ORIGIN, CONFIG.horizon - 1, "weekly")


def _weekly_frame() -> pl.DataFrame:
    offsets = range(-CONFIG.context_length - CONFIG.horizon - 1, CONFIG.horizon)
    rows = [
        (part, add_period(ORIGIN, offset, "weekly"), float(start + offset))
        for part, start in (("A", 100), ("B", 200))
        for offset in offsets
    ]
    return pl.DataFrame(
        rows,
        schema={"oper_part_no": pl.String, "demand_dt": pl.Int64, "demand_qty": pl.Float64},
        orient="row",
    )


def _loader(frame: pl.DataFrame) -> IndexedTemporalDataModule:
    return IndexedTemporalDataModule(
        frame,
        lookback=CONFIG.context_length,
        horizon=CONFIG.horizon,
        train_end_week=END,
        forecast_origin=add_period(END, 1, "weekly"),
        validation_origin=ORIGIN,
    )


def test_changed_holdout_values_cannot_change_training_or_chronos2_inputs():
    original = _weekly_frame()
    changed = original.with_columns(
        pl.when(pl.col("demand_dt") >= ORIGIN)
        .then(pl.lit(99_999.0))
        .otherwise(pl.col("demand_qty"))
        .alias("demand_qty")
    ).reverse()
    before, after = (_loader(frame) for frame in (original, changed))
    before.setup()
    after.setup()
    assert len(before.train_dataset) == len(after.train_dataset) == 4
    for first, second in zip(before.train_dataset, after.train_dataset, strict=True):
        torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
        torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
        assert first[2] == second[2]
    assert len(before.val_dataset) == len(after.val_dataset) == 2
    for index, (first, second) in enumerate(zip(before.val_dataset, after.val_dataset, strict=True)):
        history, holdout, part = first
        assert part == second[2]
        window = ForecastWindow(SeriesKey((part,)), ORIGIN)
        metadata = before.val_dataset.window_metadata(index)
        assert (metadata.x_start_week, metadata.x_end_week) == (
            window.context_weeks(CONFIG.context_length)[0], 202052,
        )
        assert (metadata.y_start_week, metadata.y_end_week) == (
            ORIGIN, window.target_weeks(CONFIG.horizon)[-1],
        )
        prepared, _ = prepare_inputs(history.unsqueeze(0), CONFIG)
        prepared_after, _ = prepare_inputs(second[0].unsqueeze(0), CONFIG)
        assert prepared.shape == (1, 52)
        start = {"A": 100, "B": 200}[part]
        torch.testing.assert_close(prepared[0], torch.arange(start - 52, start, dtype=torch.float32))
        torch.testing.assert_close(prepared, prepared_after, rtol=0, atol=0)
        assert holdout.shape == (27,)
        torch.testing.assert_close(holdout, torch.arange(start, start + 27, dtype=torch.float32))
        assert torch.all(second[1] == 99_999)


def test_missing_holdout_week_is_rejected_instead_of_filled_with_zero():
    frame = _weekly_frame().filter(
        ~((pl.col("oper_part_no") == "A") & (pl.col("demand_dt") == ORIGIN))
    )
    with pytest.raises(ValueError, match="not continuous weekly data"):
        _loader(frame)


@pytest.mark.parametrize(
    "bad, message",
    [(None, "contains nulls"), (float("nan"), "only finite"),
     (float("inf"), "only finite"), (-1.0, "non-negative")],
)
def test_invalid_holdout_values_do_not_pass_the_strict_temporal_loader(bad, message):
    frame = _weekly_frame().with_columns(
        pl.when((pl.col("oper_part_no") == "A") & (pl.col("demand_dt") == ORIGIN))
        .then(pl.lit(bad))
        .otherwise(pl.col("demand_qty"))
        .alias("demand_qty")
    )
    with pytest.raises(ValueError, match=message):
        _loader(frame)
