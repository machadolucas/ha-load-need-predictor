"""Config-flow tests: the hub flow and the per-load subentry wizard."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.config_entries import SOURCE_USER, ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.data_entry_flow import FlowResultType, InvalidData
from homeassistant.helpers import entity_registry as er
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.load_need_predictor.const import (
    DOMAIN,
    SUBENTRY_TYPE_LOAD,
    SUBENTRY_TYPE_PRICE_FORECAST,
)
from custom_components.load_need_predictor.statistics_source import is_running_total


async def test_hub_user_flow_creates_entry(hass: HomeAssistant) -> None:
    result = await hass.config_entries.flow.async_init(DOMAIN, context={"source": SOURCE_USER})
    assert result["type"] == FlowResultType.FORM

    result = await hass.config_entries.flow.async_configure(
        result["flow_id"],
        {"name": "Predictor", "predict_time": "14:00:00", "capture_time": "23:55:00"},
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["data"]["predict_time"] == "14:00:00"
    assert result["data"]["capture_time"] == "23:55:00"


async def test_hub_reconfigure(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(domain=DOMAIN, data={"name": "Predictor", "predict_time": "14:00:00"})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    result = await entry.start_reconfigure_flow(hass)
    assert result["type"] == FlowResultType.FORM
    reload = AsyncMock(wraps=hass.config_entries.async_reload)
    with patch.object(hass.config_entries, "async_reload", new=reload):
        result = await hass.config_entries.flow.async_configure(
            result["flow_id"], {"name": "Hot water", "predict_time": "15:30:00"}
        )
        await hass.async_block_till_done()
    assert result["type"] == FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    assert entry.data["predict_time"] == "15:30:00"
    # Once: the update listener reloads; the flow itself must not reload too.
    assert reload.await_count == 1
    assert entry.title == "Hot water"  # the hub's name field renames the entry


async def test_add_load_subentry(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(domain=DOMAIN, data={"name": "Predictor"})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    result = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_LOAD), context={"source": SOURCE_USER}
    )
    assert result["type"] == FlowResultType.FORM

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "LVV",
            "delivered_energy_entity": "sensor.lvv_energy",
            "rated_power_kw": 3.0,
            "controlled_switch_entity": "switch.lvv",
            "heating_active_entity": "binary_sensor.led",
            "tank_volume_l": 300,
            "tank_setpoint_c": 75,
            "tank_cold_in_c": 12,
            "tank_boost_soc_pct": 20,
        },
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["title"] == "LVV"
    await hass.async_block_till_done()
    assert len(entry.subentries) == 1
    subentry = next(iter(entry.subentries.values()))
    assert subentry.data["heating_active_entity"] == "binary_sensor.led"
    assert subentry.data["tank_volume_l"] == 300
    assert subentry.data["tank_setpoint_c"] == 75
    assert subentry.data["tank_cold_in_c"] == 12
    assert subentry.data["tank_boost_soc_pct"] == 20


async def _start_load_flow(hass: HomeAssistant):
    entry = MockConfigEntry(domain=DOMAIN, data={"name": "Predictor"})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    result = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_LOAD), context={"source": SOURCE_USER}
    )
    return entry, result


@pytest.mark.parametrize(
    ("band", "valid"),
    [
        ({"min_minutes": 40, "max_minutes": 40}, False),  # 45 > 40 → no step fits
        ({"min_minutes": 200, "max_minutes": 100}, False),  # min > max
        ({"min_minutes": 50, "max_minutes": 55}, False),  # same 15-min bucket
        ({"min_minutes": 45, "max_minutes": 45}, True),  # exactly one step
        ({"min_minutes": 40, "max_minutes": 240}, True),
    ],
)
async def test_load_subentry_rejects_empty_runtime_band(hass: HomeAssistant, band, valid) -> None:
    entry, result = await _start_load_flow(hass)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {"name": "LVV", "delivered_energy_entity": "sensor.e", **band}
    )
    if valid:
        assert result["type"] == FlowResultType.CREATE_ENTRY
        await hass.async_block_till_done()
    else:
        assert result["type"] == FlowResultType.FORM
        assert result["errors"] == {"max_minutes": "invalid_runtime_band"}


async def test_load_subentry_heating_detector_needs_switch(hass: HomeAssistant) -> None:
    # Without the contactor the tank can never anchor → reject up front.
    entry, result = await _start_load_flow(hass)
    user_input = {
        "name": "LVV",
        "delivered_energy_entity": "sensor.e",
        "heating_active_entity": "binary_sensor.led",
    }
    result = await hass.config_entries.subentries.async_configure(result["flow_id"], user_input)
    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {"heating_active_entity": "heating_needs_switch"}

    # Fixing it on the re-shown form succeeds.
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {**user_input, "controlled_switch_entity": "switch.lvv"}
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    await hass.async_block_till_done()


@pytest.mark.parametrize(
    ("field", "unit", "error"),
    [
        ("delivered_energy_entity", "kWh", "energy_not_total"),
        ("delivered_runtime_entity", "h", "runtime_not_total"),
    ],
)
async def test_load_meters_need_a_running_total(hass: HomeAssistant, field, unit, error) -> None:
    """A rolling "last 24 h" sensor was accepted once, and learning stopped unnoticed."""
    _, result = await _start_load_flow(hass)
    good = {"unit_of_measurement": unit, "state_class": "total_increasing"}
    hass.states.async_set("sensor.rolling", "4", {**good, "state_class": "measurement"})
    hass.states.async_set("sensor.meter", "4", good)
    data = {"name": "LVV", "delivered_energy_entity": "sensor.unknown_yet"}
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {**data, field: "sensor.rolling"}
    )
    assert result["type"] == FlowResultType.FORM
    assert result["errors"] == {field: error}
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {**data, field: "sensor.meter"}
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY


async def test_load_meter_type_is_read_from_the_registry_while_offline(hass: HomeAssistant) -> None:
    registry = er.async_get(hass)
    rolling = registry.async_get_or_create(
        "sensor", "test", "rolling", capabilities={"state_class": "measurement"}
    )
    hass.states.async_set(rolling.entity_id, "unavailable")
    assert is_running_total(hass, rolling.entity_id) is False
    registry.async_update_entity(rolling.entity_id, capabilities={"state_class": "total"})
    assert is_running_total(hass, rolling.entity_id) is True
    assert is_running_total(hass, "sensor.never_seen") is None


def test_load_error_strings_exist() -> None:
    import json
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[2] / "custom_components" / DOMAIN
    for name in ("strings.json", "translations/en.json"):
        errors = json.loads((root / name).read_text())["config_subentries"]["load"]["error"]
        assert {"invalid_runtime_band", "heating_needs_switch"} <= set(errors)


async def test_load_observation_defaults_do_not_select_household_sources(hass):
    entry, result = await _start_load_flow(hass)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {"name": "LVV", "delivered_energy_entity": "sensor.e"}
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["data"]["shower_target_temp_c"] == 40
    for key in (
        "shower_motion_entity",
        "shower_humidity_entity",
        "shower_ventilation_entity",
        "cold_appliance_entities",
    ):
        assert key not in result["data"]
    await hass.async_block_till_done()


async def test_load_observation_source_fields(hass):
    entry, result = await _start_load_flow(hass)
    sources = {
        "shower_motion_entity": "binary_sensor.shower_motion",
        "shower_humidity_entity": "sensor.bathroom_humidity",
        "shower_ventilation_entity": "input_boolean.shower_boost",
        "cold_appliance_entities": ["binary_sensor.dishwasher", "sensor.washer_run_state"],
        "shower_target_temp_c": 38,
    }
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {"name": "LVV", "delivered_energy_entity": "sensor.e", **sources}
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    for key, value in sources.items():
        assert result["data"][key] == value
    await hass.async_block_till_done()


@pytest.mark.parametrize("target", [29, 46])
async def test_load_shower_temperature_rejected(hass, target):
    entry, result = await _start_load_flow(hass)
    with pytest.raises(InvalidData):
        await hass.config_entries.subentries.async_configure(
            result["flow_id"],
            {
                "name": "LVV",
                "delivered_energy_entity": "sensor.e",
                "shower_target_temp_c": target,
            },
        )


async def test_add_price_forecast_subentry(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(domain=DOMAIN, data={"name": "Predictor"})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    result = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_PRICE_FORECAST), context={"source": SOURCE_USER}
    )
    assert result["type"] == FlowResultType.FORM

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "LVV forecast",
            "price_entity": "sensor.electricity_price",
            "wind_entity": "sensor.wind",
            "weather_entity": "weather.home",
            "temp_history_entity": "sensor.temp",
        },
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    assert result["title"] == "LVV forecast"


async def _start_forecast_flow(hass: HomeAssistant):
    entry = MockConfigEntry(domain=DOMAIN, data={"name": "Predictor"})
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    result = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_PRICE_FORECAST), context={"source": SOURCE_USER}
    )
    assert result["type"] == FlowResultType.FORM
    return entry, result


async def test_price_forecast_subentry_minimal_uses_wattcast_defaults(
    hass: HomeAssistant,
) -> None:
    # Wind/weather/temperature only feed the local fallback now → optional.
    entry, result = await _start_forecast_flow(hass)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"], {"name": "LVV", "price_entity": "sensor.electricity_price"}
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    data = result["data"]
    assert data["use_wattcast"] is True
    assert data["wattcast_zone"] == "FI"
    assert data["vat_pct"] == 25.5
    assert data["forecast_days"] == 7
    for key in ("wind_entity", "weather_entity", "temp_history_entity", "price_series_entity"):
        assert key not in data
    await hass.async_block_till_done()  # the reload after adding the subentry


async def test_price_forecast_subentry_all_new_fields(hass: HomeAssistant) -> None:
    entry, result = await _start_forecast_flow(hass)
    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "LVV",
            "price_entity": "sensor.electricity_price",
            "price_series_entity": "sensor.nordpool_fi_day_ahead",
            "use_wattcast": False,
            "wattcast_zone": "EE",
            "vat_pct": 24,
            "forecast_days": 9,  # the new maximum
        },
    )
    assert result["type"] == FlowResultType.CREATE_ENTRY
    data = result["data"]
    assert data["price_series_entity"] == "sensor.nordpool_fi_day_ahead"
    assert data["use_wattcast"] is False  # a False toggle survives _clean()
    assert data["wattcast_zone"] == "EE"
    assert data["vat_pct"] == 24
    assert data["forecast_days"] == 9
    await hass.async_block_till_done()


@pytest.mark.parametrize(
    "bad",
    [{"forecast_days": 10}, {"wattcast_zone": "SE3"}, {"vat_pct": 60}],
)
async def test_price_forecast_subentry_rejects_out_of_range(hass: HomeAssistant, bad) -> None:
    entry, result = await _start_forecast_flow(hass)
    with pytest.raises(InvalidData):
        await hass.config_entries.subentries.async_configure(
            result["flow_id"], {"name": "LVV", "price_entity": "sensor.p", **bad}
        )


async def test_price_forecast_reconfigure_keeps_new_fields(hass: HomeAssistant) -> None:
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"name": "Predictor"},
        subentries_data=[
            ConfigSubentryData(
                subentry_type=SUBENTRY_TYPE_PRICE_FORECAST,
                title="LVV",
                unique_id=None,
                # A pre-v0.10 subentry: none of the Wattcast keys.
                data={
                    "name": "LVV",
                    "price_entity": "sensor.p",
                    "wind_entity": "sensor.wind",
                    "weather_entity": "weather.home",
                    "temp_history_entity": "sensor.temp",
                    "forecast_days": 3,
                },
            )
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    sid = next(iter(entry.subentries))

    result = await entry.start_subentry_reconfigure_flow(hass, sid)
    assert result["type"] == FlowResultType.FORM
    # The form offers Wattcast on by default for an old subentry.
    schema = {str(k): k for k in result["data_schema"].schema}
    assert schema["use_wattcast"].default() is True
    assert schema["forecast_days"].default() == 3

    result = await hass.config_entries.subentries.async_configure(
        result["flow_id"],
        {
            "name": "LVV",
            "price_entity": "sensor.p",
            "price_series_entity": "sensor.nordpool",
            "use_wattcast": True,
            "wattcast_zone": "FI",
            "vat_pct": 25.5,
            "forecast_days": 7,
        },
    )
    assert result["type"] == FlowResultType.ABORT
    assert result["reason"] == "reconfigure_successful"
    await hass.async_block_till_done()
    data = entry.subentries[sid].data
    assert data["price_series_entity"] == "sensor.nordpool"
    assert data["forecast_days"] == 7
    # Clearing the optional local-fallback inputs drops them.
    assert "wind_entity" not in data
