"""Private TPP runtime boundary used by the public event API."""

from modeling_module.models.registry import get_event_model_spec, list_event_model_keys
from modeling_module.models.TPP.contracts import (
    EVENT_CONTRACT_ID,
    EventDurationDistribution,
    EventHistory,
    EventModelConfig,
    NextEventLoss,
    NextEventPrediction,
    _is_real_numeric,
)
from modeling_module.models.TPP.heads import NextEventModel
from modeling_module.models.TPP.rollout import (
    EVENT_PATH_CONTRACT_ID,
    EventPathForecast,
    ForecastEvent,
    SeriesEventPaths,
    rollout_event_paths,
)

__all__ = [
    "EVENT_CONTRACT_ID",
    "EVENT_PATH_CONTRACT_ID",
    "EventDurationDistribution",
    "EventHistory",
    "EventModelConfig",
    "EventPathForecast",
    "ForecastEvent",
    "NextEventLoss",
    "NextEventModel",
    "NextEventPrediction",
    "SeriesEventPaths",
    "_is_real_numeric",
    "get_event_model_spec",
    "list_event_model_keys",
    "rollout_event_paths",
]
