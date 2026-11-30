"""MORA's comparison-input contract, using in-memory windows only.

Real-cohort parquet selection, ISO-week conversion, manifest replay, and
paired scoring belonged to the retired runner and are not tested here.
"""

from dataclasses import replace

import numpy as np
import pytest

from modeling_module.forecast_adapters.contracts import ForecastFitData, ForecastQuery


@pytest.fixture
def fit_data():
    history = np.arange(4 * 52, dtype=float).reshape(4, 52, 1)
    target = np.arange(4 * 27, dtype=float).reshape(4, 27, 1)
    # A zero is a demand observation, including in an otherwise nonzero window.
    history[2, -1, 0] = 0
    target[2, 5, 0] = 0
    prediction = np.repeat(history[:, -2:-1, :], target.shape[1], axis=1)
    query = ForecastQuery(
        history, prediction, np.array([52, 52, 131, 210]), ("demand",),
        ("part_a", "part_b", "part_a", "part_c"), "fixed_backbone",
    )
    return ForecastFitData(query, target, "blocked_oof", "a" * 64)


def test_selecting_windows_keeps_dates_series_quantities_and_provenance_aligned(fit_data):
    indices = [2, 0, 1]
    selected = fit_data.take(indices)
    assert selected.query.series_ids == ("part_a", "part_a", "part_b")
    np.testing.assert_array_equal(selected.query.origins, [131, 52, 52])
    np.testing.assert_array_equal(selected.query.history, fit_data.query.history[indices])
    np.testing.assert_array_equal(selected.query.backbone_prediction, fit_data.query.backbone_prediction[indices])
    np.testing.assert_array_equal(selected.target, fit_data.target[indices])
    assert selected.query.history[0, -1, 0] == selected.target[0, 5, 0] == 0
    assert selected.query.signature == fit_data.query.signature
    assert selected.backbone_provenance == "blocked_oof"
    assert selected.oof_manifest_sha256 == fit_data.oof_manifest_sha256


@pytest.mark.parametrize(
    ("indices", "error", "message"),
    [
        ([-1, 0], ValueError, "범위"),
        ([0, 4], ValueError, "범위"),
        ([0, 0], ValueError, "중복"),
        ([0.0, 1.0], TypeError, "정수"),
        ([[0, 1]], TypeError, "1차원"),
    ],
)
def test_invalid_window_selection_is_rejected(fit_data, indices, error, message):
    with pytest.raises(error, match=message):
        fit_data.take(indices)


@pytest.mark.parametrize("field", ["backbone_prediction", "target"])
@pytest.mark.parametrize("missing", [np.nan, np.inf])
def test_incomplete_window_is_not_silently_imputed(fit_data, field, missing):
    owner = fit_data if field == "target" else fit_data.query
    values = getattr(owner, field).copy()
    values[2, 5, 0] = missing
    with pytest.raises(ValueError, match="결측"):
        replace(owner, **{field: values})


def test_fit_target_is_copied_separately_from_baseline(fit_data):
    quantity = fit_data.target.copy()
    copied = replace(fit_data, target=quantity)
    quantity[:] = -1
    np.testing.assert_array_equal(copied.target, fit_data.target)
    assert copied.target[2, 5, 0] == 0
    assert copied.query.backbone_prediction[2, 5, 0] == copied.query.history[2, -2, 0] > 0
    with pytest.raises(ValueError, match="read-only"):
        copied.target[2, 5, 0] = 42
