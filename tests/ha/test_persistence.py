"""Persistence: serialization round-trip and Store reload."""

from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.helpers.storage import Store
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_mock_service

from custom_components.load_need_predictor.const import DOMAIN, STORAGE_VERSION, SUBENTRY_TYPE_LOAD
from custom_components.load_need_predictor.persistence import (
    model_from_dict,
    model_to_dict,
    tank_from_dict,
    tank_to_dict,
)
from custom_components.load_need_predictor.predictor import ModelState
from custom_components.load_need_predictor.tank_model import TankState

_LOAD_DATA = {
    "name": "LVV",
    "target_number_entity": "number.lvv_target",
    "delivered_energy_entity": "sensor.lvv_energy",
    "rated_power_kw": 3.0,
    "person_entities": ["person.a", "person.b"],
}


def test_model_dict_round_trip():
    state = ModelState(e_base=3.3, e_draw_per_person=2.1, gain=1.15, sample_count=7)
    restored = model_from_dict(model_to_dict(state))
    assert restored == state


def test_model_from_dict_defaults_on_missing():
    # An empty/partial payload falls back to seeds (forward-compatible).
    assert model_from_dict(None) == ModelState()
    assert model_from_dict({"gain": 1.3}).gain == 1.3
    assert model_from_dict({"gain": 1.3}).e_base == ModelState().e_base


def test_tank_dict_round_trip():
    state = TankState(
        deficit_kwh=5.5,
        hot_fraction=0.3,
        standby_w=90.0,
        calibrated=True,
        energy_baseline_kwh=7610.0,
        water_baseline_l=412350.0,
        cycle_liters=42.0,
        last_anchor_iso="2026-07-16T10:00:00+00:00",
    )
    assert tank_from_dict(tank_to_dict(state)) == state


def test_tank_v2_dict_round_trip():
    # The v2 fields include two tuples (JSON lists on disk) and a nullable float.
    state = TankState(
        deficit_kwh=5.5,
        hot_fraction=0.25,
        hot_fraction_profile=(0.2, 0.21, 0.22, 0.27),
        hysteresis_kwh=0.9,
        residual_ratio=0.2,
        cycle_unclamped_kwh=-0.4,
        cycle_gross_kwh=3.2,
        cycle_relax_kwh=0.3,
        cycle_hot_liters_by_bucket=(1.0, 2.0, 3.0, 4.0),
        led_kwh_since_counter=0.25,
    )
    restored = tank_from_dict(tank_to_dict(state))
    assert restored == state
    # Tuples survive as tuples, not lists (the model indexes/zips them).
    assert isinstance(restored.hot_fraction_profile, tuple)
    assert isinstance(restored.cycle_hot_liters_by_bucket, tuple)


def test_tank_from_dict_pre_v2_payload_defaults():
    # A pre-v2 stored shape has none of the v2 keys: the profile loads empty
    # ("flat at hot_fraction") and cycle_unclamped_kwh stays None ("start the
    # learning ledger from the clamped deficit"), which is the migration path.
    pre_v2 = {
        "deficit_kwh": 6.0,
        "hot_fraction": 0.3,
        "standby_w": 88.0,
        "calibrated": True,
        "cycle_liters": 42.0,
        "version": "v1",
    }
    state = tank_from_dict(pre_v2)
    defaults = TankState(deficit_kwh=0.0)
    assert state.deficit_kwh == 6.0
    assert state.hot_fraction == 0.3
    assert state.hot_fraction_profile == ()
    assert state.cycle_unclamped_kwh is None
    assert state.hysteresis_kwh == defaults.hysteresis_kwh
    assert state.residual_ratio == defaults.residual_ratio
    assert state.cycle_gross_kwh == 0.0
    assert state.cycle_relax_kwh == 0.0
    assert state.cycle_hot_liters_by_bucket == defaults.cycle_hot_liters_by_bucket
    assert state.led_kwh_since_counter == 0.0


def test_tank_counter_timing_and_sources_round_trip():
    # The step stamps / cadence floor / source entity ids survive a save+load.
    state = TankState(
        deficit_kwh=5.5,
        water_changed_iso="2026-07-16T10:00:00+00:00",
        water_cadence_min=9.5,
        energy_source="sensor.lvv_energy",
        water_source="sensor.water",
    )
    assert tank_from_dict(tank_to_dict(state)) == state


def test_tank_from_dict_without_counter_timing_keys_defaults_to_unknown():
    # A payload saved before these fields existed loads them as "unknown" — which
    # the tracker treats as "adopt the configured entity" (no re-baseline) and the
    # model as "one-tick spans" (the old behaviour).
    state = tank_from_dict({"deficit_kwh": 3.0, "energy_baseline_kwh": 100.0})
    assert state.energy_source == ""
    assert state.water_source == ""
    assert state.water_changed_iso == ""
    assert state.water_cadence_min == 0.0
    assert state.energy_baseline_kwh == 100.0


def test_tank_v014_fields_round_trip():
    # Cold-weather standby, the cut-off bookkeeping and the observed meter
    # outage survive a save+load — including the genuinely nullable ones.
    state = TankState(
        deficit_kwh=2.0,
        standby_w_per_k=1.75,
        last_ambient_c=-4.5,
        last_ambient_iso="2026-10-28T03:40:00+00:00",
        cycle_cold_kh=180.0,
        heating_prev=True,
        cutoff_pending_iso="2026-10-28T03:45:35+00:00",
        last_cutoff_iso="2026-10-28T02:17:40+00:00",
        cycle_display_lift_kwh=1.3,
        cycle_cutoff_mark_kwh=-1.8,
        water_missing_since_iso="2026-10-28T03:00:00+00:00",
    )
    assert tank_from_dict(tank_to_dict(state)) == state
    unknown = TankState(
        deficit_kwh=2.0, last_ambient_c=None, heating_prev=None, cycle_cutoff_mark_kwh=None
    )
    assert tank_from_dict(tank_to_dict(unknown)) == unknown


def test_tank_from_dict_without_v014_keys_keeps_the_old_behaviour():
    # A v0.13 payload: no cold slope, nothing pending, no lift, meter not missing.
    state = tank_from_dict({"deficit_kwh": 3.0, "standby_w": 114.0})
    assert state.standby_w == 114.0
    assert state.standby_w_per_k == 0.0
    assert state.last_ambient_c is None
    assert state.cycle_cold_kh == 0.0
    assert state.heating_prev is None
    assert state.cutoff_pending_iso == ""
    assert state.cycle_display_lift_kwh == 0.0
    assert state.water_missing_since_iso == ""


@pytest.mark.parametrize("deferred", [None, 0.0, 0.2])
def test_deferred_water_fallback_round_trip(deferred):
    state = TankState(deficit_kwh=2.0, deferred_water_fallback_kwh=deferred)
    assert tank_from_dict(tank_to_dict(state)) == state
    assert tank_from_dict({"deficit_kwh": 2.0}).deferred_water_fallback_kwh is None


def test_tank_from_dict_none_and_defaults():
    # Missing/empty → None (nothing stored); a partial payload keeps the rest at
    # its dataclass default, and the nullable baselines stay None.
    assert tank_from_dict(None) is None
    assert tank_from_dict({}) is None
    partial = tank_from_dict({"deficit_kwh": 4.0, "calibrated": True})
    assert partial.deficit_kwh == 4.0
    assert partial.calibrated is True
    assert partial.hot_fraction == TankState(deficit_kwh=0.0).hot_fraction
    assert partial.energy_baseline_kwh is None


async def _setup(hass: HomeAssistant):
    hass.states.async_set("person.a", "home")
    hass.states.async_set("person.b", "home")
    hass.states.async_set("number.lvv_target", "0")
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"name": "Predictor"},
        subentries_data=[
            ConfigSubentryData(
                subentry_type=SUBENTRY_TYPE_LOAD, title="LVV", unique_id=None, data=_LOAD_DATA
            )
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry


async def test_learned_state_survives_reload(hass: HomeAssistant) -> None:
    entry = await _setup(hass)
    coordinator = entry.runtime_data.load
    sid = next(iter(coordinator.load_configs()))

    async_mock_service(hass, "number", "set_value")
    await coordinator.async_predict_and_push()
    with patch(
        "custom_components.load_need_predictor.coordinator.async_daily_delivered_kwh",
        new=AsyncMock(return_value=6.9),
    ):
        await coordinator.async_capture_and_log()
    learned_gain = coordinator.models[sid].gain
    assert coordinator.models[sid].sample_count == 1

    # Flush immediately (bypass the 10s debounce) and reload the entry.
    await coordinator._store.async_save_now(coordinator._runtime_snapshot())
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    reloaded = entry.runtime_data.load
    assert reloaded.models[sid].sample_count == 1
    assert reloaded.models[sid].gain == learned_gain
    assert reloaded.training[sid][-1]["actual_kwh"] == 6.9


async def test_load_runtime_reads_existing_store(hass: HomeAssistant) -> None:
    entry = await _setup(hass)
    coordinator = entry.runtime_data.load
    sid = next(iter(coordinator.load_configs()))

    # Pre-seed the Store with a learned model, then re-load runtime.
    store: Store[dict] = Store(hass, STORAGE_VERSION, f"{DOMAIN}.{entry.entry_id}")
    await store.async_save(
        {
            sid: {
                "model": {"e_base": 3.5, "gain": 1.2, "sample_count": 42},
                "training": [{"date": "2026-06-15", "actual_kwh": 7.0}],
                "eval": [10.0, 20.0],
            }
        }
    )
    coordinator.models.clear()
    await coordinator.async_load_runtime()

    assert coordinator.models[sid].gain == 1.2
    assert coordinator.models[sid].sample_count == 42
    assert coordinator.training[sid][-1]["actual_kwh"] == 7.0
    assert coordinator.eval_errors[sid] == [10.0, 20.0]


async def test_tank_state_survives_reload(hass: HomeAssistant) -> None:
    entry = await _setup(hass)
    coordinator = entry.runtime_data.load
    sid = next(iter(coordinator.load_configs()))

    # The tank state is owned by the load coordinator; the snapshot includes it.
    coordinator.tanks[sid] = TankState(
        deficit_kwh=7.0, hot_fraction=0.28, standby_w=85.0, calibrated=True
    )
    await coordinator._store.async_save_now(coordinator._runtime_snapshot())
    assert await hass.config_entries.async_reload(entry.entry_id)
    await hass.async_block_till_done()

    reloaded = entry.runtime_data.load
    assert sid in reloaded.tanks
    assert reloaded.tanks[sid].deficit_kwh == 7.0
    assert reloaded.tanks[sid].calibrated is True


async def test_load_runtime_without_tank_key(hass: HomeAssistant) -> None:
    # A legacy payload (pre-tank) has no "tank" key → loads fine, no tank state.
    entry = await _setup(hass)
    coordinator = entry.runtime_data.load
    sid = next(iter(coordinator.load_configs()))

    store: Store[dict] = Store(hass, STORAGE_VERSION, f"{DOMAIN}.{entry.entry_id}")
    await store.async_save({sid: {"model": {"gain": 1.1}, "training": [], "eval": []}})
    coordinator.tanks.clear()
    await coordinator.async_load_runtime()

    assert sid not in coordinator.tanks
    assert coordinator.models[sid].gain == 1.1


async def test_feedback_save_verifies_disk_even_if_store_swallows_failure(hass, hass_storage):
    import pytest
    from homeassistant.helpers.storage import Store
    from homeassistant.util import json as json_util

    from custom_components.load_need_predictor.persistence import PredictorStore

    store = PredictorStore(hass, "feedback-test")
    payload = {
        "load": {"tank_observations": {"events": [{"id": "shower", "feedback": "comfortable"}]}}
    }
    await store.async_save_feedback(payload, "load", "shower", "comfortable")
    payload["load"]["tank_observations"]["events"][0]["feedback"] = "not_warm_enough"
    with patch.object(
        Store, "_async_write_data", side_effect=json_util.SerializationError("disk failed")
    ):
        with pytest.raises(ValueError, match="verified in storage"):
            await store.async_save_feedback(payload, "load", "shower", "not_warm_enough")
