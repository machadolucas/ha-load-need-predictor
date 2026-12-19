"""The daily loop: predict→push→log and capture→calibrate."""

from __future__ import annotations

from datetime import timedelta
from unittest.mock import AsyncMock, patch

from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_mock_service

from custom_components.load_need_predictor.const import DOMAIN, SUBENTRY_TYPE_LOAD
from custom_components.load_need_predictor.jobs import PredictorJobs, _parse_time

_STATS = "custom_components.load_need_predictor.coordinator.async_daily_delivered_kwh"

_LOAD_DATA = {
    "name": "LVV",
    "target_number_entity": "number.lvv_target",
    "delivered_energy_entity": "sensor.lvv_energy",
    "rated_power_kw": 3.0,
    "person_entities": ["person.a", "person.b"],
    "min_minutes": 40,
    "max_minutes": 240,
}


async def _setup(hass: HomeAssistant, *, with_target: bool = True):
    from pytest_homeassistant_custom_component.common import MockConfigEntry

    hass.states.async_set("person.a", "home")
    hass.states.async_set("person.b", "home")
    if with_target:
        hass.states.async_set("number.lvv_target", "0")
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"name": "Predictor", "predict_time": "14:00:00", "capture_time": "23:55:00"},
        subentries_data=[
            ConfigSubentryData(
                subentry_type=SUBENTRY_TYPE_LOAD, title="LVV", unique_id=None, data=_LOAD_DATA
            )
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry, entry.runtime_data.load


def test_parse_time():
    assert _parse_time("14:00:00") == (14, 0, 0)
    assert _parse_time("23:55") == (23, 55, 0)
    assert _parse_time("9") == (9, 0, 0)


async def test_predict_pushes_target_and_logs(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    calls = async_mock_service(hass, "number", "set_value")

    await coordinator.async_predict_and_push()
    await hass.async_block_till_done()

    sid = next(iter(coordinator.load_configs()))
    assert len(calls) == 1
    assert calls[0].data["value"] == 150  # 2 people → 7.4 kWh → 150 min
    row = coordinator.training[sid][-1]
    assert row["predicted_minutes"] == 150
    assert row["actual_kwh"] is None  # not captured yet
    assert coordinator.data[sid].last_push_ok is True


async def test_capture_logs_actual_and_calibrates(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    async_mock_service(hass, "number", "set_value")
    await coordinator.async_predict_and_push()

    with patch(_STATS, new=AsyncMock(return_value=6.9)):
        await coordinator.async_capture_and_log()
    await hass.async_block_till_done()

    sid = next(iter(coordinator.load_configs()))
    row = coordinator.training[sid][-1]
    assert row["actual_kwh"] == 6.9
    assert row["actual_minutes"] == 138  # 6.9 / 3 * 60
    assert row["abs_error_minutes"] == 12  # |150 - 138|
    assert row["data_quality"] is True
    # The model learned one observation; the gain nudged toward 6.9/7.4 < 1.
    assert coordinator.models[sid].sample_count == 1
    assert coordinator.models[sid].gain < 1.0
    # Sensors reflect the captured actual.
    assert coordinator.data[sid].last_delivered_kwh == 6.9
    assert coordinator.data[sid].prediction_error_minutes == 12
    assert coordinator.data[sid].rolling_mae_minutes == 12.0


async def test_capture_ignores_invalid_delivery(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    async_mock_service(hass, "number", "set_value")
    await coordinator.async_predict_and_push()

    with patch(_STATS, new=AsyncMock(return_value=0.05)):  # meter-reset / outlier
        await coordinator.async_capture_and_log()

    sid = next(iter(coordinator.load_configs()))
    row = coordinator.training[sid][-1]
    assert row["data_quality"] is False
    assert coordinator.models[sid].sample_count == 0  # not learned from
    assert coordinator.data[sid].rolling_mae_minutes is None  # nothing in the ring


async def test_capture_retries_missing_data_but_learns_only_once(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    async_mock_service(hass, "number", "set_value")
    await coordinator.async_predict_and_push()
    sid = next(iter(coordinator.load_configs()))
    with patch(_STATS, new=AsyncMock(side_effect=[None, 6.9, 12.0])) as read:
        await coordinator.async_capture_and_log()
        await coordinator.async_capture_and_log()
        row = dict(coordinator.training[sid][-1])
        assert row["actual_kwh"] == 6.9
        # A reload or a second local firing must not count this date again.
        await hass.config_entries.async_reload(entry.entry_id)
        coordinator = entry.runtime_data.load
        await coordinator.async_capture_and_log()
    assert coordinator.training[sid][-1] == row
    assert coordinator.models[sid].sample_count == 1
    assert coordinator.eval_errors[sid] == [12]
    assert read.await_count == 2


async def test_nonfinite_context_does_not_reach_store(hass: HomeAssistant) -> None:
    import json

    _, coordinator = await _setup(hass)
    hass.states.async_set("sensor.outdoor", "NaN")
    assert coordinator._state_float("sensor.outdoor") is None
    json.dumps(coordinator._runtime_snapshot(), allow_nan=False)


async def test_capture_without_prediction_records_actual_only(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    with patch(_STATS, new=AsyncMock(return_value=6.0)):
        await coordinator.async_capture_and_log()

    sid = next(iter(coordinator.load_configs()))
    row = coordinator.training[sid][-1]
    assert row["actual_kwh"] == 6.0
    assert row.get("predicted_minutes") is None
    assert coordinator.models[sid].sample_count == 0  # no prediction → no calibration
    assert coordinator.data[sid].last_delivered_kwh == 6.0


async def test_predict_resilient_without_scheduler(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass, with_target=False)  # no number.lvv_target
    calls = async_mock_service(hass, "number", "set_value")

    await coordinator.async_predict_and_push()

    sid = next(iter(coordinator.load_configs()))
    assert len(calls) == 0  # nothing pushed
    assert coordinator.data[sid].last_push_ok is False
    # …but the prediction is still computed, logged and published.
    assert coordinator.training[sid][-1]["predicted_minutes"] == 150
    assert coordinator.data[sid].predicted_minutes == 150


async def test_jobs_register_and_cancel_listeners(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    jobs = PredictorJobs(hass, entry)
    jobs.async_start()
    assert len(jobs._unsubs) == 2
    jobs.async_shutdown()
    assert jobs._unsubs == []


async def test_job_handlers_delegate_to_coordinator(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    jobs = PredictorJobs(hass, entry)
    with (
        patch.object(coordinator, "async_predict_and_push", new=AsyncMock()) as predict,
        patch.object(coordinator, "async_capture_and_log", new=AsyncMock()) as capture,
    ):
        await jobs._handle_predict(None)
        await jobs._handle_capture(None)
    predict.assert_awaited_once()
    capture.assert_awaited_once()


async def test_capture_reads_trailing_24h_window(hass: HomeAssistant) -> None:
    """The capture window is [now − 24 h, now], not the calendar day.

    Regression: a calendar-day read at 23:55 missed the not-yet-compiled
    23:00–24:00 hour, and the next day's read was a different day.
    """
    entry, coordinator = await _setup(hass)
    stats = AsyncMock(return_value=6.9)
    with patch(_STATS, new=stats):
        await coordinator.async_capture_and_log()
    _hass, _entity, start, end = stats.call_args.args
    assert end - start == timedelta(hours=24)
    sid = next(iter(coordinator.load_configs()))
    assert coordinator.training[sid][-1]["date"] == dt_util.as_local(end).date().isoformat()


async def test_one_load_failure_does_not_block_others(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    calls = async_mock_service(hass, "number", "set_value")
    sid = next(iter(coordinator.load_configs()))
    with (
        patch.object(coordinator, "async_build_snapshot", side_effect=RuntimeError("db")),
        patch.object(coordinator, "async_persist") as persist,
    ):
        ok = await coordinator.async_predict_and_push()
        await coordinator.async_capture_and_log()
    assert ok is False  # the failed load counts as a failed push
    assert len(calls) == 0
    assert persist.call_count == 2  # persist still runs after each job
    # The failing load kept its previous result; the coordinator stays healthy.
    assert coordinator.last_update_success is True
    assert coordinator.data[sid].predicted_minutes == 150


async def test_recorder_failure_keeps_sensors_available(hass: HomeAssistant) -> None:
    entry, coordinator = await _setup(hass)
    sid = next(iter(coordinator.load_configs()))
    with patch.object(coordinator, "_result_for", side_effect=RuntimeError("db")):
        await coordinator.async_refresh()
    assert coordinator.last_update_success is True
    assert coordinator.data[sid].predicted_minutes == 150  # previous result kept


async def test_job_steps_are_isolated(hass: HomeAssistant) -> None:
    """A load failure never skips the price-forecast step (and vice versa)."""
    entry, coordinator = await _setup(hass)
    forecast = entry.runtime_data.forecast
    jobs = PredictorJobs(hass, entry)
    boom = AsyncMock(side_effect=RuntimeError("boom"))
    with (
        patch.object(coordinator, "async_predict_and_push", new=boom),
        patch.object(coordinator, "async_capture_and_log", new=boom),
        patch.object(forecast, "async_build_forecast", new=AsyncMock()) as build,
        patch.object(forecast, "async_evaluate", new=AsyncMock()) as evaluate,
    ):
        await jobs._handle_predict(None)
        await jobs._handle_capture(None)
    build.assert_awaited_once()
    evaluate.assert_awaited_once()

    with (
        patch.object(coordinator, "async_predict_and_push", new=AsyncMock()) as predict,
        patch.object(forecast, "async_build_forecast", new=boom),
    ):
        await jobs._handle_predict(None)  # must not raise
    predict.assert_awaited_once()


async def test_job_recovery_respects_manual_target(hass, freezer):
    from homeassistant.util import dt as dt_util

    freezer.move_to("2026-01-03T14:00:00Z")
    entry, load = await _setup(hass)
    sid = next(iter(load.load_configs()))
    jobs = PredictorJobs(hass, entry)
    calls = async_mock_service(hass, "number", "set_value")
    with patch(
        "custom_components.load_need_predictor.coordinator.async_push_target", return_value=False
    ):
        await jobs._handle_predict(dt_util.now())
    assert load.jobs[sid]["retry_at"]
    hass.states.async_set("number.lvv_target", "90")
    freezer.tick(timedelta(minutes=6))
    await jobs._recover(dt_util.utcnow())
    assert not calls and "retry_at" not in load.jobs[sid]


async def test_retry_after_reload_and_deduplicate_job(hass, freezer):
    from homeassistant.util import dt as dt_util

    freezer.move_to("2026-01-03T14:00:00Z")
    entry, load = await _setup(hass)
    sid = next(iter(load.load_configs()))
    jobs = PredictorJobs(hass, entry)
    calls = async_mock_service(hass, "number", "set_value")
    with patch(
        "custom_components.load_need_predictor.coordinator.async_push_target", return_value=False
    ):
        await jobs._handle_predict(dt_util.now())
    await hass.config_entries.async_reload(entry.entry_id)
    jobs = PredictorJobs(hass, entry)
    freezer.tick(timedelta(minutes=6))
    await jobs._recover(dt_util.utcnow())
    await jobs._handle_predict(dt_util.now())
    assert len(calls) == 1
    assert "retry_at" not in entry.runtime_data.load.jobs[sid]


async def test_invalid_load_sections_do_not_discard_history(hass):
    entry, load = await _setup(hass)
    sid = next(iter(load.load_configs()))
    with patch.object(
        load._store,
        "async_load",
        return_value={
            sid: {
                "model": {"gain": "NaN"},
                "training": [{"date": "2026-01-01", "actual_kwh": 4.0}, None],
                "tank": {"deficit_kwh": "bad"},
                "eval": [3.0, None],
                "tank_observations": {"events": 1},
            },
            "old": 42,
        },
    ):
        await load.async_load_runtime()
    assert load.models[sid].gain == 1.0 and sid not in load.tanks
    assert load.eval_errors[sid] == [3.0]
    assert len(load.training[sid]) == 1


async def test_runtime_counter_instead_of_energy(hass):
    from dataclasses import replace

    _, load = await _setup(hass)
    sid, cfg = next(iter(load.load_configs().items()))
    cfg = replace(cfg, delivered_runtime_entity="sensor.runtime")
    hass.states.async_set("sensor.runtime", "50", {"unit_of_measurement": "h"})
    with (
        patch.object(load, "load_configs", return_value={sid: cfg}),
        patch(
            "custom_components.load_need_predictor.statistics_source.async_statistic_change",
            new=AsyncMock(return_value=2.0),
        ),
    ):
        await load.async_capture_and_log()
    assert load.training[sid][-1]["actual_minutes"] == 120


async def test_forward_prediction_immutable_and_matures_next_day(hass, freezer):
    from homeassistant.util import dt as dt_util

    freezer.move_to("2026-03-28T14:00:00Z")
    entry, load = await _setup(hass)
    sid = next(iter(load.load_configs()))
    async_mock_service(hass, "number", "set_value")
    await load.async_predict_and_push(scheduled=True)
    first = dict(load.training[sid][0])
    hass.states.async_set("person.b", "not_home")
    await load.async_predict_and_push()
    assert load.training[sid][0]["predicted_kwh"] == first["predicted_kwh"]
    assert load.training[sid][0]["replan"]["predicted_kwh"] != first["predicted_kwh"]
    with patch(_STATS, new=AsyncMock(return_value=6)) as read:
        await load.async_capture_and_log(scheduled_at=dt_util.now())
        assert not read.await_count
        freezer.tick(timedelta(days=1))
        await load.async_predict_and_push(scheduled=True)
        freezer.tick(timedelta(hours=2))
        await load.async_capture_and_log(scheduled_at=dt_util.now())
        await load.async_capture_and_log(scheduled_at=dt_util.now())
    assert read.await_count == 1 and load.models[sid].sample_count == 1
    assert load.training[sid][0]["actual_kwh"] == 6
    assert load.training[sid][1]["actual_kwh"] is None


async def test_forward_tank_balance_and_quality(hass, freezer):
    from dataclasses import replace

    from custom_components.load_need_predictor.tank_model import initial_state

    freezer.move_to("2026-02-01T14:00:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = next(iter(load.load_configs().items()))
    cfg = replace(cfg, heating_active_entity="binary_sensor.element")
    with patch.object(load, "load_configs", return_value={sid: cfg}):
        for day, (counter, deficit, generation) in enumerate(
            [(100, 16, "a"), (121, 3, "a"), (121, 11, "a"), (127, 12, "b"), (133, 11, "b")]
        ):
            now = dt_util.utcnow().isoformat()
            load.tanks[sid] = replace(
                initial_state(22),
                last_tick_iso=now,
                last_anchor_iso=now,
                energy_baseline_kwh=counter,
                deficit_kwh=deficit,
                calibrated=True,
            )
            load.validation[sid] = {
                "valid": True,
                "generation": generation,
                "latest": {"at": now, "candidate_24h": 8.0},
            }
            await load.async_predict_and_push(scheduled=True)
            freezer.tick(timedelta(hours=2))
            if day:
                with patch(_STATS, return_value=[None, 21, 0, 6, 9][day]):
                    await load.async_capture_and_log()
            freezer.tick(timedelta(hours=22))
        rows = load.training[sid]
        assert rows[0]["demand_kwh"] == 8 and rows[1]["demand_kwh"] == 8
        assert rows[0]["candidates"]["hourly"] == 8
        assert rows[2]["excluded"] == rows[3]["excluded"] == "untrusted_balance"
        assert load.models[sid].sample_count == 2


async def test_forward_capture_across_dst(hass, freezer):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    zone = ZoneInfo("Europe/Helsinki")
    with patch.object(dt_util, "DEFAULT_TIME_ZONE", zone):
        for month, day, hours in [(3, 28, 23), (10, 24, 25)]:
            now = datetime(2026, month, day, 14, tzinfo=zone)
            freezer.move_to(now)
            _, load = await _setup(hass, with_target=False)
            await load.async_predict_and_push(scheduled=True)
            freezer.move_to(now + timedelta(days=1))
            await load.async_predict_and_push(scheduled=True)
            freezer.tick(timedelta(hours=1))
            with patch(_STATS, return_value=7) as read:
                await load.async_capture_and_log()
            start, end = read.call_args.args[-2:]
            assert end - start == timedelta(hours=hours)
