from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch

from modeling_module.training import engine
from modeling_module.training.adapters import DefaultAdapter
from modeling_module.training.config import TrainingConfig
from modeling_module.training.model_losses.loss_module import MAE


@pytest.fixture
def one_batch():
    model = torch.nn.Linear(1, 1)
    cfg = TrainingConfig(device="cpu", use_amp=False, loss=MAE())
    cfg.profile_warmup = 0
    cfg.profile_steps = 1
    trainer = engine.CommonTrainer(cfg, DefaultAdapter(), device="cpu", logger=lambda _: None)
    trainer.opt = torch.optim.SGD(model.parameters(), lr=0.01)
    trainer.scaler = torch.amp.GradScaler("cuda", enabled=False)
    return trainer, model, [(torch.ones(2, 1, 1), torch.ones(2, 1, 1))]


@pytest.mark.parametrize(("train", "profile_enabled"), [(True, False), (False, True)])
def test_inactive_profiler_does_not_create_any_directory(
    tmp_path, monkeypatch, one_batch, train, profile_enabled
):
    monkeypatch.chdir(tmp_path)
    trainer, model, loader = one_batch
    trainer.cfg.profile = profile_enabled
    trainer.cfg.profile_dir = "explicit-profiler-dir"

    assert torch.isfinite(torch.tensor(trainer._run_epoch(model, loader, train=train)))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("configured_path", [None, "diagnostics/torch"])
def test_active_profiler_uses_configured_or_portable_default_directory(
    tmp_path, monkeypatch, one_batch, configured_path
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TSF_TRACE_STACK", "0")
    trainer, model, loader = one_batch
    trainer.cfg.profile = True
    trainer.cfg.profile_dir = configured_path
    expected = tmp_path / (configured_path or "tb_prof") / "plugins" / "profile"
    trace_handler = MagicMock()
    trace_factory = MagicMock(return_value=trace_handler)
    profiler = MagicMock()
    monkeypatch.setattr(torch.profiler, "tensorboard_trace_handler", trace_factory)
    monkeypatch.setattr(engine, "profile", profiler)

    assert torch.isfinite(torch.tensor(trainer._run_epoch(model, loader, train=True)))
    trace_path, = trace_factory.call_args.args
    assert Path(trace_path).resolve() == expected
    assert expected.is_dir()
    assert profiler.call_args.kwargs["on_trace_ready"] is trace_handler
