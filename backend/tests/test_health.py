"""Smoke tests for FastAPI backend endpoints and schemas."""

from __future__ import annotations

from backend.main import app, health_check, list_presets
from backend.schemas import HealthResponse, SamplePreset


def test_registered_routes() -> None:
    paths = {route.path for route in app.routes}
    assert "/health" in paths
    assert "/api/presets" in paths


def test_health_handler() -> None:
    payload = health_check()
    assert isinstance(payload, HealthResponse)
    assert payload.status == "ok"
    assert isinstance(payload.cuda_available, bool)
    assert len(payload.device) > 0


def test_presets_handler() -> None:
    presets = list_presets()
    assert isinstance(presets, list)
    assert len(presets) >= 2
    assert all(isinstance(item, SamplePreset) for item in presets)
