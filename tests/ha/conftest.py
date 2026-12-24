"""Fixtures for the Home-Assistant-backed tests."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest

from custom_components.load_need_predictor.const import DOMAIN
from custom_components.load_need_predictor.forecast_source import WattcastFetch


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(enable_custom_integrations):
    """Load the custom integration in every HA test."""
    yield


@pytest.fixture(autouse=True)
def no_deprecated_core_use(caplog):
    """Core announces what it will remove only in the log. Here that fails the test."""
    yield
    announced = [
        message
        for phase in ("setup", "call")
        for record in caplog.get_records(phase)
        if DOMAIN in (message := record.getMessage())
        and ("will stop working" in message or "deprecated" in message)
    ]
    assert not announced, announced


@pytest.fixture(autouse=True)
def no_wattcast_network():
    """Safety net: no test ever reaches wattcast.eu.

    Any price-forecast subentry set up by a test (including the reload after a
    config flow) would otherwise try a real HTTP fetch. The default outcome is a
    plain failure, so the coordinator falls back to the local model; tests that
    exercise the Wattcast path patch the same name with their own mock (the
    inner patch wins). ``forecast_source.async_fetch_wattcast`` itself is left
    alone — its own tests drive it through ``aioclient_mock``.
    """
    with patch(
        "custom_components.load_need_predictor.forecast_coordinator.async_fetch_wattcast",
        new=AsyncMock(return_value=WattcastFetch(None, "network disabled in tests")),
    ) as mock:
        yield mock
