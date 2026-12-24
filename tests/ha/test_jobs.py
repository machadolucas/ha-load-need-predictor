"""The daily loop: predict→push→log and capture→calibrate."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import async_mock_service

from custom_components.load_need_predictor.const import DOMAIN, SUBENTRY_TYPE_LOAD
from custom_components.load_need_predictor.forward import overdue_since
from custom_components.load_need_predictor.jobs import PredictorJobs, _parse_time

_STATS = "custom_components.load_need_predictor.coordinator.async_daily_delivered_kwh"
_RUNTIME = "custom_components.load_need_predictor.coordinator.async_runtime_energy"
_LEVEL = "custom_components.load_need_predictor.coordinator.async_recorded_level"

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
            # "b": the tracker restarted within the third day. Both ends of that day
            # were still trusted readings, so it counts like any other.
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
        assert rows[2]["demand_kwh"] == 7 and "excluded" not in rows[2]
        # The recorder says 9 kWh, the tracker's own counter 6: believe neither.
        assert rows[3]["excluded"] == "untrusted_balance"
        assert load.models[sid].sample_count == 3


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


# ── days without a reading are filled in later ───────────────────────────────


async def test_rolling_runtime_sensor_falls_back_to_the_energy_meter(hass):
    """A "runtime in the last 24 h" sensor has no running total to read."""
    _, load = await _setup(hass)
    cfg = replace(
        next(iter(load.load_configs().values())), delivered_runtime_entity="sensor.last_24h"
    )
    start, end = dt_util.utcnow() - timedelta(days=1), dt_util.utcnow()
    with patch(_RUNTIME, return_value=None), patch(_STATS, return_value=6.5) as meter:
        assert await load._delivery(cfg, start, end) == 6.5
        meter.assert_awaited_once_with(hass, "sensor.lvv_energy", start, end)
    with patch(_RUNTIME, return_value=7.0), patch(_STATS) as meter:
        assert await load._delivery(cfg, start, end) == 7.0
        meter.assert_not_called()


def _track_tank(load):
    """The mocked load with its tank tracked, as ``load_configs`` returns it."""
    sid, cfg = next(iter(load.load_configs().items()))
    return sid, replace(cfg, heating_active_entity="binary_sensor.element")


async def test_missed_days_are_learned_afterwards(hass, freezer):
    """A real stall: five days without a reading, restarts and guests included."""
    saved = json.loads((Path(__file__).parents[1] / "fixtures/missed_days.json").read_text())
    freezer.move_to("2026-01-19T22:30:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = _track_tank(load)
    load.training[sid] = saved["training"]
    load.models[sid] = replace(
        load.model_for(sid), gain=saved["gain"], sample_count=saved["sample_count"]
    )

    async def delivered(_hass, _entity, start, _end):
        return saved["delivered"][start.replace(microsecond=0).isoformat()]

    async def charge(_hass, _entity, when):
        return saved["charge"][when.isoformat()]

    with (
        patch.object(load, "load_configs", return_value={sid: cfg}),
        patch(_STATS, side_effect=delivered) as read,
        patch(_LEVEL, side_effect=charge),
    ):
        await load.async_capture_and_log()
        await load.async_capture_and_log()
    rows = {row["date"]: row for row in load.training[sid]}
    for date, demand in saved["expected_demand"].items():
        assert rows[date]["demand_kwh"] == pytest.approx(demand, abs=0.001), date
        assert rows[date]["data_quality"] and rows[date]["clean_cycle"], date
    assert rows["2026-01-19"]["actual_kwh"] is None  # that day is not over yet
    assert read.await_count == 4  # each day is read, and learned from, once
    # Three ordinary days count. The guest day is scored but teaches nothing.
    assert load.models[sid].sample_count == 132
    assert load.models[sid].gain == pytest.approx(1.1974, abs=0.0001)
    assert rows["2026-01-17"]["abs_error_minutes"] is not None


async def test_guest_days_do_not_teach_the_everyday_forecast(hass):
    _, load = await _setup(hass)
    sid, cfg = next(iter(load.load_configs().items()))
    before = load.model_for(sid)
    row = {"data_quality": True, "clean_cycle": True, "predicted_kwh": 14.0, "gain": 1.0}
    load.learn(sid, cfg, {**row, "guests": 2.0}, 9.0)
    assert load.models[sid] == before
    load.learn(sid, cfg, {**row, "guests": 0.0}, 9.0)
    assert load.models[sid].gain < before.gain


def _forward_rows(start: datetime, days: int, **changes) -> list[dict]:
    """``days`` scheduled predictions in a row, each with a trusted tank reading."""
    rows = []
    for day in range(days):
        at = start + timedelta(days=day)
        rows.append(
            {
                "date": at.date().isoformat(),
                "people_home": 2,
                "guests": 0.0,
                "predicted_kwh": 7.4,
                "predicted_minutes": 150,
                "gain": 1.0,
                "actual_kwh": None,
                "forward": True,
                "issued_at": at.isoformat(),
                "rated_kw": 3.0,
                "tracked": True,
                "boundary": {
                    "at": at.isoformat(),
                    "counter": 100.0 + 7 * day,
                    "deficit": 4.0,
                    "generation": "a",
                },
                **changes,
            }
        )
    return rows


async def _capture(load, sid, cfg, *, delivered=7.0, level=None):
    with (
        patch.object(load, "load_configs", return_value={sid: cfg}),
        patch(_STATS, return_value=delivered),
        patch(_LEVEL, return_value=level) as recorded,
    ):
        await load.async_capture_and_log()
    return recorded


async def test_day_with_an_unknown_end_is_refused(hass, freezer):
    """The tracker had no trusted tank reading when one day ended and the next began.

    The recorded charge is no way out: it is the same ledger the tracker did not trust.
    """
    freezer.move_to("2026-01-13T21:59:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = _track_tank(load)
    rows = load.training[sid] = _forward_rows(datetime(2026, 1, 10, 12, tzinfo=dt_util.UTC), 4)
    rows[1]["boundary"] = None
    recorded = await _capture(load, sid, cfg, level=75.0)
    recorded.assert_not_called()
    assert [row.get("excluded") for row in rows[:3]] == ["untrusted_balance"] * 2 + [None]
    assert load.models[sid].sample_count == 1


@pytest.mark.parametrize("tank", [True, False])
@pytest.mark.parametrize(
    "next_prediction",
    [
        {"forward": None},  # made up for after the outage, so not a scheduled one
        {"issued_at": "2026-01-11T18:05:00+00:00"},
    ],
)
async def test_outage_at_the_end_of_a_day(hass, freezer, tank, next_prediction):
    """The recorder fills an outage with the last value: such a day reads far too low."""
    freezer.move_to("2026-01-11T21:59:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = _track_tank(load) if tank else next(iter(load.load_configs().items()))
    rows = load.training[sid] = _forward_rows(
        datetime(2026, 1, 10, 12, tzinfo=dt_util.UTC), 2, tracked=tank
    )
    rows[1].update(next_prediction)
    await _capture(load, sid, cfg, delivered=2.0, level=80.0)
    assert rows[0]["actual_kwh"] is None and rows[0]["excluded"] == "missing_boundary"
    assert load.model_for(sid).sample_count == 0


async def test_open_days_expire_and_early_dropouts_come_back(hass, freezer):
    freezer.move_to("2026-03-01T21:59:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = _track_tank(load)

    def days(month, day, hour=12, minute=0, **changes):
        start = datetime(2026, month, day, hour, minute, tzinfo=dt_util.UTC)
        return _forward_rows(start, 2, **changes)

    old = days(1, 10)
    # v0.18.0 gave up on a day after a week; the meter still has it.
    recent = days(2, 10, excluded="changed_or_expired_window")
    # Only whole hours are left of a day this old, so 14:30 can't be read in full.
    part_hour = days(2, 15, 12, 30)
    other_heater = days(2, 20, rated_kw=2.0)
    load.training[sid] = [*old, *recent, *part_hour, *other_heater]
    await _capture(load, sid, cfg)
    assert old[0]["excluded"] == "expired" and old[0]["actual_kwh"] is None
    assert recent[0]["demand_kwh"] == 7 and "excluded" not in recent[0]
    assert part_hour[0]["excluded"] == "expired"
    assert other_heater[0]["excluded"] == "changed_config"
    assert load.models[sid].sample_count == 1


async def test_old_day_without_switch_history_is_not_trusted(hass, freezer):
    """Without a tank, only the switch history shows that a day ran as asked."""
    freezer.move_to("2026-02-01T21:59:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = next(iter(load.load_configs().items()))
    cfg = replace(cfg, controlled_switch_entity="switch.lvv")
    rows = load.training[sid] = _forward_rows(
        datetime(2026, 1, 20, 12, tzinfo=dt_util.UTC), 2, tracked=False
    )
    await _capture(load, sid, cfg)
    assert rows[0]["actual_kwh"] == 7.0 and rows[0]["clean_cycle"] is False
    assert load.model_for(sid).sample_count == 0


async def test_open_evening_row_needs_both_tank_readings(hass, freezer):
    """A row from v0.17 left open by an upgrade: the end is read back, or refused."""
    freezer.move_to("2026-01-12T21:59:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = _track_tank(load)

    def evening_rows(noted_at="2026-01-10T21:59:00+00:00"):
        done = {
            "date": "2026-01-10",
            "actual_kwh": 6.0,
            "tank_deficit_end_kwh": 5.0,
            "tank_deficit_end_at": noted_at,
        }
        missed = {
            "date": "2026-01-11",
            "guests": 0.0,
            "predicted_kwh": 7.4,
            "gain": 1.0,
            "actual_kwh": None,
            "capture_window_start": "2026-01-10T21:55:00+00:00",
            "capture_window_end": "2026-01-11T21:55:00+00:00",
        }
        forward = _forward_rows(datetime(2026, 1, 12, 12, tzinfo=dt_util.UTC), 1)
        load.training[sid] = [done, missed, *forward]
        return missed

    row = evening_rows()
    await _capture(load, sid, cfg, level=100.0)  # a full tank is a reading too
    assert row["demand_kwh"] == 2.0 and load.models[sid].sample_count == 1
    row = evening_rows()
    await _capture(load, sid, cfg, level=None)
    assert row["excluded"] == "untrusted_balance"
    row = evening_rows(noted_at="2026-01-10T18:00:00+00:00")
    await _capture(load, sid, cfg, level=80.0)
    assert row["excluded"] == "untrusted_balance"
    assert load.models[sid].sample_count == 1


async def test_a_hole_in_the_statistics_does_not_hold_up_later_days(hass, freezer):
    freezer.move_to("2026-01-13T21:59:00Z")
    _, load = await _setup(hass, with_target=False)
    sid, cfg = _track_tank(load)
    rows = _forward_rows(datetime(2026, 1, 10, 12, tzinfo=dt_util.UTC), 5)
    tomorrow = rows.pop()
    load.training[sid] = rows

    async def delivered(_hass, _entity, start, _end):
        return None if start.day == 11 else 7.0

    with (
        patch.object(load, "load_configs", return_value={sid: cfg}),
        patch(_STATS, side_effect=delivered) as read,
    ):
        await load.async_capture_and_log()
        assert [row["actual_kwh"] for row in rows] == [7.0, None, 7.0, None]
        # The newest finished day is in, so there is no reason to retry all night …
        assert load.jobs[sid]["capture"] == dt_util.now().date().isoformat()
        # … but the next nightly run gives the gap another chance.
        freezer.tick(timedelta(days=1))
        rows.append(tomorrow)
        await load.async_capture_and_log()
    assert [call.args[2].day for call in read.await_args_list] == [10, 11, 12, 11, 13]


def test_overdue_reading():
    first = datetime(2026, 1, 10, 12, tzinfo=dt_util.UTC)
    rows = _forward_rows(first, 5)
    now = datetime(2026, 1, 14, 15, tzinfo=dt_util.UTC)
    tried = now - timedelta(minutes=20)
    # Nothing read since the 10th, and the job did try.
    assert overdue_since(rows, now, tried) == first
    # Home Assistant was off: the days are waiting, but nobody has tried yet.
    assert overdue_since(rows, now, now - timedelta(days=6)) is None
    assert overdue_since(rows, now, None) is None
    # A gap before the last reading is no reason to alert, and the day that
    # ended this afternoon is read tonight.
    rows[2]["actual_kwh"] = 7.0
    assert overdue_since(rows, now, tried) is None
    # A day that can't be judged is not waiting for a reading.
    rows[2]["actual_kwh"] = None
    for row in rows[:4]:
        row["excluded"] = "changed_config"
    assert overdue_since(rows, now, tried) is None
    assert overdue_since([], now, tried) is None


def test_capture_right_after_the_prediction_is_not_overdue():
    """Then each day waits a little over 24 hours for its reading, every day."""
    first = datetime(2026, 1, 10, 12, tzinfo=dt_util.UTC)
    rows = _forward_rows(first, 3)
    captured = first + timedelta(days=1, minutes=3)
    assert overdue_since(rows, captured + timedelta(hours=23, minutes=58), captured) is None
