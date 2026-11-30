"""CPU acceptance checks for the model notebook pilots' public APIs."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
from polars.testing import assert_frame_equal

from modeling_module import (
    ArchitectureConfig,
    ArtifactConfig,
    DataRequest,
    ExogenousConfig,
    ForecastRequest,
    ForecastRuntimeConfig,
    NHITSArchitectureConfig,
    PatchTSTArchitectureConfig,
    RuntimeConfig,
    SSLConfig,
    TrainerConfig,
    TrainRequest,
    forecast,
    train,
)
from modeling_module.data_loader.indexed_temporal_data_module import (
    IndexedTemporalDataModule,
)
from modeling_module.data_loader.indexed_temporal_exogenous_data_module import (
    IndexedTemporalExogenousDataModule,
)
from modeling_module.data_loader.temporal import add_period


LOOKBACK = 8
# Match the pilots' supported smoke horizon; this does not test arbitrary horizons.
HORIZON = 4
SERIES_IDS = ("B", "A")
WEEKS = tuple(add_period(202440, i, "weekly") for i in range(26))
VALIDATION_ORIGIN = WEEKS[-2 * HORIZON]
EVALUATION_ORIGIN = WEEKS[-HORIZON]
CUTOFF = WEEKS[-HORIZON - 1]

NHITS = "nhits_base"
PATCHTST_EXOGENOUS = "patchtst_exogenous"


@dataclass(frozen=True)
class PilotData:
    history: pl.DataFrame
    evaluation: pl.DataFrame


@pytest.fixture(scope="module")
def pilot_data() -> PilotData:
    # A calendar-like feature is available ahead of time and does not use y.
    frame = pl.DataFrame(
        [
            {
                "unique_id": series_id,
                "date": week,
                "y": 8.0 + 2 * series_idx + 0.2 * i + (i % 5 == 0),
                "exo_history": float(i % 3),
                "exo_known": float((i + series_idx) % 4) / 3,
            }
            for series_idx, series_id in enumerate(sorted(SERIES_IDS))
            for i, week in enumerate(WEEKS)
        ]
    )
    return PilotData(
        history=frame.filter(pl.col("date") < EVALUATION_ORIGIN),
        evaluation=frame.filter(pl.col("date") >= EVALUATION_ORIGIN),
    )


@contextmanager
def _isolated_training(path: Path):
    # The trainer's profiler uses a relative output path; keep it in pytest temp.
    previous_threads = torch.get_num_threads()
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
        patch.chdir(path)
        torch.set_num_threads(1)
        torch.manual_seed(42)
        try:
            yield
        finally:
            torch.set_num_threads(previous_threads)


def _trained_checkpoint(
    *,
    tmp_path: Path,
    model: str,
    data: IndexedTemporalDataModule | IndexedTemporalExogenousDataModule,
    architecture: ArchitectureConfig,
    exogenous: bool = False,
) -> Path:
    summary = data.summary
    assert summary["source_max_week"] == CUTOFF < EVALUATION_ORIGIN
    assert summary["train_target_max_week"] == WEEKS[-2 * HORIZON - 1]
    assert summary["train_windows"] > 0
    assert summary["validation_windows"] == len(SERIES_IDS)

    train_loader = data.get_train_loader(batch_size=8, shuffle=False, drop_last=False)
    val_loader = data.get_val_loader(batch_size=len(SERIES_IDS))
    assert [
        (window.y_start_week, window.y_end_week)
        for window in map(
            val_loader.dataset.window_metadata, range(len(val_loader.dataset)),
        )
    ] == [(VALIDATION_ORIGIN, CUTOFF)] * len(SERIES_IDS)

    with _isolated_training(tmp_path):
        result = train(
            TrainRequest(
                train_loader=train_loader,
                val_loader=val_loader,
                models=[model],
                freq="weekly",
                lookback=LOOKBACK,
                horizon=HORIZON,
                trainer=TrainerConfig(
                    epochs=1,
                    lr=1e-3,
                    use_intermittent=False,
                    val_use_weights=False,
                    random_seed=42,
                ),
                ssl=SSLConfig(mode="sl_only"),
                runtime=RuntimeConfig(device="cpu"),
                artifacts=ArtifactConfig(
                    save_dir=str(tmp_path / "checkpoints"),
                    auto_save_dir=False,
                ),
                architecture=architecture,
                use_exogenous_mode=exogenous,
                use_past_exogenous=exogenous,
                use_future_exogenous=exogenous,
            )
        )

    assert list(result.requested_models) == [model]
    assert set(result.ckpt_paths) == {model}
    assert result.primary_ckpt_path
    checkpoint = Path(result.primary_ckpt_path)
    assert checkpoint.is_file()
    assert checkpoint == Path(result.ckpt_paths[model])
    assert result.manifest_path and Path(result.manifest_path).is_file()
    return checkpoint


def _forecast_rows(
    checkpoint: Path,
    model: str,
    frame: pl.DataFrame,
    *,
    exogenous: ExogenousConfig | None = None,
) -> pl.DataFrame:
    result = forecast(
        ForecastRequest(
            checkpoint_path=checkpoint,
            expected_model_key=model,
            data=DataRequest(
                df=frame,
                freq="weekly",
                lookback=LOOKBACK,
                horizon=HORIZON,
                exogenous=exogenous,
            ),
            series_ids=SERIES_IDS,
            forecast_origin=EVALUATION_ORIGIN,
            runtime=ForecastRuntimeConfig(
                device="cpu", batch_size=len(SERIES_IDS), num_workers=0, pin_memory=False,
            ),
        )
    )
    assert result.model_key == model
    assert result.forecast_origin == EVALUATION_ORIGIN
    rows = result.predictions
    assert rows.columns == [
        "series_id", "model_key", "forecast_origin", "horizon_step",
        "point", "q10", "q50", "q90",
    ]
    assert rows.select("series_id", "horizon_step").rows() == [
        (series_id, step) for series_id in SERIES_IDS for step in range(HORIZON)
    ]
    assert rows["model_key"].to_list() == [model] * rows.height
    assert rows["forecast_origin"].to_list() == [EVALUATION_ORIGIN] * rows.height
    assert np.isfinite(rows["point"].to_numpy()).all()
    assert rows.select("q10", "q50", "q90").null_count().row(0) == (rows.height,) * 3
    return rows


def test_nhits_temporal_training_checkpoint_and_held_out_forecast(
    tmp_path: Path, pilot_data: PilotData,
) -> None:
    history = pilot_data.history.select("unique_id", "date", "y")
    data = IndexedTemporalDataModule(
        history,
        lookback=LOOKBACK,
        horizon=HORIZON,
        train_end_week=CUTOFF,
        forecast_origin=EVALUATION_ORIGIN,
        validation_origin=VALIDATION_ORIGIN,
        part_col="unique_id",
        date_col="date",
        qty_col="y",
    )
    checkpoint = _trained_checkpoint(
        tmp_path=tmp_path,
        model=NHITS,
        data=data,
        architecture=ArchitectureConfig(
            nhits=NHITSArchitectureConfig(
                stack_types=("identity",),
                n_blocks=(1,),
                n_layers=(2,),
                n_theta_hidden=((8, 8),),
                n_pool_kernel_size=(1,),
                n_freq_downsample=(1,),
                activation="Softplus",
                dropout_prob_theta=0.0,
            ),
        ),
    )

    predictions = _forecast_rows(checkpoint, NHITS, history)
    # Deliberately large future target values must not change anchored inference.
    future_sentinels = pilot_data.evaluation.select("unique_id", "date", "y").with_columns(
        (pl.col("y") + 100_000.0).alias("y"),
    )
    assert_frame_equal(
        predictions,
        _forecast_rows(checkpoint, NHITS, pl.concat([history, future_sentinels])),
    )


@pytest.fixture(scope="module")
def exogenous_config() -> ExogenousConfig:
    return ExogenousConfig(
        use_exogenous_mode=True,
        use_past_exogenous=True,
        use_future_exogenous=True,
        past_exo_cont_cols=["exo_history"],
        future_exo_cont_cols=["exo_known"],
    )


@pytest.fixture(scope="module")
def exogenous_checkpoint(
    tmp_path_factory: pytest.TempPathFactory,
    pilot_data: PilotData,
    exogenous_config: ExogenousConfig,
) -> Path:
    data = IndexedTemporalExogenousDataModule(
        pilot_data.history,
        lookback=LOOKBACK,
        horizon=HORIZON,
        train_end_week=CUTOFF,
        forecast_origin=EVALUATION_ORIGIN,
        validation_origin=VALIDATION_ORIGIN,
        past_exo_cont_cols=exogenous_config.past_exo_cont_cols,
        future_exo_cont_cols=exogenous_config.future_exo_cont_cols,
        part_col="unique_id",
        date_col="date",
        qty_col="y",
    )
    return _trained_checkpoint(
        tmp_path=tmp_path_factory.mktemp(PATCHTST_EXOGENOUS),
        model=PATCHTST_EXOGENOUS,
        data=data,
        architecture=ArchitectureConfig(
            patchtst=PatchTSTArchitectureConfig(
                patch_len=2,
                stride=1,
                d_model=16,
                n_layers=1,
                d_ff=16,
                dropout=0.0,
                use_revin=False,
                future_exo_fusion_dropout=0.0,
            ),
        ),
        exogenous=True,
    )


@pytest.fixture
def exogenous_inference_frame(pilot_data: PilotData) -> pl.DataFrame:
    future_without_targets = pilot_data.evaluation.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("y"),
        pl.lit(None, dtype=pl.Float64).alias("exo_history"),
    )
    return pl.concat([pilot_data.history, future_without_targets])


def test_patchtst_forecasts_with_future_covariate_but_without_future_targets(
    exogenous_checkpoint: Path,
    exogenous_inference_frame: pl.DataFrame,
    exogenous_config: ExogenousConfig,
) -> None:
    frame = exogenous_inference_frame
    future = frame.filter(pl.col("date") >= EVALUATION_ORIGIN)
    assert future.height == len(SERIES_IDS) * HORIZON
    assert future["y"].null_count() == future.height
    assert future["exo_known"].null_count() == 0

    original = _forecast_rows(
        exogenous_checkpoint, PATCHTST_EXOGENOUS, frame, exogenous=exogenous_config,
    )
    changed_future = frame.with_columns(
        pl.when(pl.col("date") >= EVALUATION_ORIGIN)
        .then(pl.col("exo_known") + 2.0)
        .otherwise(pl.col("exo_known"))
        .alias("exo_known"),
    )
    changed = _forecast_rows(
        exogenous_checkpoint, PATCHTST_EXOGENOUS, changed_future, exogenous=exogenous_config,
    )

    assert_frame_equal(original.drop("point"), changed.drop("point"))
    assert np.max(np.abs(original["point"].to_numpy() - changed["point"].to_numpy())) > 1e-6


def test_patchtst_rejects_missing_required_future_feature(
    exogenous_checkpoint: Path,
    exogenous_inference_frame: pl.DataFrame,
    exogenous_config: ExogenousConfig,
) -> None:
    with pytest.raises((ValueError, RuntimeError), match="future exogenous|exo_known"):
        _forecast_rows(
            exogenous_checkpoint,
            PATCHTST_EXOGENOUS,
            exogenous_inference_frame.drop("exo_known"),
            exogenous=exogenous_config,
        )
