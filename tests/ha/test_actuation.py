"""Pushing the target into the scheduler — including resilience when it's absent."""

from __future__ import annotations

import pytest
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from pytest_homeassistant_custom_component.common import async_mock_service

from custom_components.load_need_predictor.actuation import async_push_target


async def test_push_sets_value_when_target_present(hass: HomeAssistant) -> None:
    hass.states.async_set("number.lvv_target", "0")
    calls = async_mock_service(hass, "number", "set_value")

    assert await async_push_target(hass, "number.lvv_target", 150) is True
    assert len(calls) == 1
    assert calls[0].data["entity_id"] == "number.lvv_target"
    assert calls[0].data["value"] == 150


@pytest.mark.parametrize(
    ("readback", "accepted"), [("150.0", True), ("120", False), ("unavailable", False)]
)
async def test_minute_target_must_confirm_value(hass: HomeAssistant, readback, accepted):
    attrs = {"unit_of_measurement": "min"}
    hass.states.async_set("number.lvv_target", "120", attrs)

    async def _apply(call):
        hass.states.async_set(call.data["entity_id"], readback, attrs)

    hass.services.async_register("number", "set_value", _apply)
    assert await async_push_target(hass, "number.lvv_target", 150) is accepted


async def test_push_skipped_when_target_missing(hass: HomeAssistant) -> None:
    # Scheduler not installed → entity absent → no raise, returns False.
    calls = async_mock_service(hass, "number", "set_value")
    assert await async_push_target(hass, "number.lvv_target", 150) is False
    assert len(calls) == 0


@pytest.mark.parametrize(
    ("state", "attrs"),
    [
        ("unavailable", {}),
        ("unknown", {}),
        ("0", {"restored": True}),
        ("3", {"unit_of_measurement": "kWh"}),
        ("2", {"unit_of_measurement": "h"}),
    ],
)
async def test_never_send_minutes_to_incompatible_targets(hass, state, attrs):
    hass.states.async_set("number.lvv_target", state, attrs)
    calls = async_mock_service(hass, "number", "set_value")
    assert not await async_push_target(hass, "number.lvv_target", 150)
    assert not calls


async def test_push_noop_without_entity_or_value(hass: HomeAssistant) -> None:
    assert await async_push_target(hass, None, 150) is False
    hass.states.async_set("number.lvv_target", "0")
    assert await async_push_target(hass, "number.lvv_target", None) is False


async def test_push_handles_service_error(hass: HomeAssistant) -> None:
    hass.states.async_set("number.lvv_target", "0")

    async def _boom(call):
        raise HomeAssistantError("boom")

    hass.services.async_register("number", "set_value", _boom)
    # The service raises, but the push swallows it and reports failure.
    assert await async_push_target(hass, "number.lvv_target", 150) is False
