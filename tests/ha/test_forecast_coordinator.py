"""Price-forecast coordinator, local-fallback path: build → publish slots, evaluate.

These run with ``use_wattcast: False`` (the Wattcast path lives in
``test_wattcast.py``), so the published series is the local ridge model shaped
into 15-min slots.
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from unittest.mock import AsyncMock, patch

from homeassistant.config_entries import ConfigSubentryData
from homeassistant.core import HomeAssistant, SupportsResponse
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import issue_registry as ir
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.load_need_predictor.const import (
    DOMAIN,
    SUBENTRY_TYPE_PRICE_FORECAST,
)
from custom_components.load_need_predictor.forecast_source import WattcastFetch
from custom_components.load_need_predictor.spot_forecast import parse_wattcast

_MOD = "custom_components.load_need_predictor.forecast_coordinator"


async def _setup(hass: HomeAssistant, forecast_days: int = 2, *, use_wattcast: bool = False):
    base = dt_util.start_of_local_day() + timedelta(days=1)  # local midnight tomorrow
    # Wind series: hourly 2.0 GW covering the next ~3 local days.
    data = [
        [int(dt_util.as_utc(base + timedelta(hours=h)).timestamp() * 1000), 2.0] for h in range(72)
    ]
    hass.states.async_set("sensor.wind", "2000", {"series": [{"data": data}]})

    async def _forecast(call):
        return {
            "weather.home": {
                "forecast": [
                    {
                        "datetime": dt_util.as_utc(base).isoformat(),
                        "temperature": -5,
                        "templow": -5,
                    },
                    {
                        "datetime": dt_util.as_utc(base + timedelta(days=1)).isoformat(),
                        "temperature": 0,
                        "templow": 0,
                    },
                    {
                        "datetime": dt_util.as_utc(base + timedelta(days=2)).isoformat(),
                        "temperature": 3,
                        "templow": 3,
                    },
                ]
            }
        }

    hass.services.async_register(
        "weather", "get_forecasts", _forecast, supports_response=SupportsResponse.ONLY
    )
    hass.states.async_set("sensor.price", "0.1", {"state_class": "measurement"})
    hass.states.async_set("sensor.temp", "5", {"state_class": "measurement"})

    entry = MockConfigEntry(
        domain=DOMAIN,
        data={"name": "P", "predict_time": "14:00:00", "capture_time": "23:55:00"},
        subentries_data=[
            ConfigSubentryData(
                subentry_type=SUBENTRY_TYPE_PRICE_FORECAST,
                title="LVV",
                unique_id=None,
                data={
                    "name": "LVV",
                    "price_entity": "sensor.price",
                    "wind_entity": "sensor.wind",
                    "weather_entity": "weather.home",
                    "temp_history_entity": "sensor.temp",
                    "forecast_days": forecast_days,
                    "use_wattcast": use_wattcast,
                },
            )
        ],
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()
    return entry, entry.runtime_data.forecast


async def test_forecast_builds_on_setup(hass: HomeAssistant, no_wattcast_network) -> None:
    # No explicit build call: setup itself should populate the forecast (so the
    # sensor isn't blank until the next predict time / after a restart).
    entry, fc = await _setup(hass)
    sid = next(iter(fc.forecast_configs()))
    assert fc.slots.get(sid)  # non-empty
    assert fc.data[sid].status == "ok"
    no_wattcast_network.assert_not_awaited()  # use_wattcast: False never fetches


async def test_local_forecast_refreshes_hourly_without_wattcast(
    hass: HomeAssistant, freezer, no_wattcast_network
) -> None:
    freezer.move_to("2026-09-24T11:00:00+00:00")
    _, fc = await _setup(hass)
    sid = next(iter(fc.forecast_configs()))
    day = dt_util.start_of_local_day().date() + timedelta(days=1)
    original = fc.local_daily[sid][day]
    with patch(
        f"{_MOD}.async_daily_temp_forecast", new=AsyncMock(return_value={day: 10})
    ) as weather:
        freezer.tick(timedelta(minutes=55))
        await fc.async_tick()
        weather.assert_not_awaited()

        freezer.tick(timedelta(minutes=5))
        await fc.async_tick()
        weather.assert_awaited_once()

    assert fc.local_daily[sid][day] != original
    assert fc.data[sid].slots[0]["buy"] == fc.local_daily[sid][day]
    no_wattcast_network.assert_not_awaited()


async def test_local_forecast_refreshes_at_midnight_before_next_hour(
    hass: HomeAssistant, freezer
) -> None:
    freezer.move_to("2026-09-24T12:00:00+00:00")
    midnight = dt_util.start_of_local_day() + timedelta(days=1)
    freezer.move_to(midnight - timedelta(minutes=5))
    _, fc = await _setup(hass)
    sid = next(iter(fc.forecast_configs()))
    new_day = midnight.date() + timedelta(days=2)
    assert new_day not in fc.local_daily[sid]

    with patch(
        f"{_MOD}.async_daily_temp_forecast", new=AsyncMock(return_value={new_day: 10})
    ) as weather:
        freezer.move_to(midnight)
        await fc.async_tick()

    weather.assert_awaited_once()
    assert new_day in fc.local_daily[sid]
    offered_days = {dt_util.parse_datetime(slot["start"]).date() for slot in fc.data[sid].slots}
    assert new_day in offered_days
    assert midnight.date() in offered_days  # briefly reuse dates absent from this partial response


async def test_local_forecast_survives_brief_weather_outage_then_expires(
    hass: HomeAssistant, freezer, no_wattcast_network
) -> None:
    freezer.move_to("2026-09-24T11:00:00+00:00")
    _, fc = await _setup(hass, use_wattcast=True)
    sid = next(iter(fc.forecast_configs()))
    forecast = fc.data[sid].slots
    assert forecast

    with patch(f"{_MOD}.async_daily_temp_forecast", new=AsyncMock(return_value={})) as weather:
        freezer.tick(timedelta(hours=1))
        await fc.async_tick()
        assert fc.data[sid].slots == forecast
        weather.assert_awaited_once()

        freezer.tick(timedelta(hours=2))
        await fc.async_tick()
        assert weather.await_count == 2

    assert fc.data[sid].status == "no_data"
    assert no_wattcast_network.await_count == 3  # setup plus the ordinary due retries


async def test_build_reads_weather_once_when_wattcast_fetch_is_due(
    hass: HomeAssistant, freezer, no_wattcast_network
) -> None:
    freezer.move_to("2026-09-24T11:00:00+00:00")
    _, fc = await _setup(hass, use_wattcast=True)
    sid = next(iter(fc.forecast_configs()))
    day = dt_util.start_of_local_day().date() + timedelta(days=1)
    freezer.tick(timedelta(hours=1))
    now = dt_util.utcnow()
    series = parse_wattcast(
        {"madeAt": now.timestamp(), "forecast": [{"ts": now.timestamp(), "p50": 50}]}
    )
    assert series is not None
    no_wattcast_network.return_value = WattcastFetch(series)

    with patch(
        f"{_MOD}.async_daily_temp_forecast", new=AsyncMock(return_value={day: 10})
    ) as weather:
        await fc.async_build_forecast()

    weather.assert_awaited_once()
    assert fc.wattcast[sid] == series
    assert no_wattcast_network.await_count == 2


async def test_unchanged_response_checks_existing_failure_for_repair(
    hass: HomeAssistant, freezer, no_wattcast_network
) -> None:
    freezer.move_to("2026-09-24T11:00:00+00:00")
    now = dt_util.utcnow()
    series = parse_wattcast(
        {"madeAt": now.timestamp(), "forecast": [{"ts": now.timestamp(), "p50": 50}]}
    )
    assert series is not None
    no_wattcast_network.return_value = WattcastFetch(series)
    _, fc = await _setup(hass, use_wattcast=True)
    sid = next(iter(fc.forecast_configs()))
    issue_id = f"wattcast_unreachable_{sid}"

    freezer.move_to(fc.fetch[sid].next_fetch)
    no_wattcast_network.return_value = WattcastFetch(None, "timeout")
    await fc.async_tick()
    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is None

    no_wattcast_network.return_value = WattcastFetch(series)
    freezer.tick(timedelta(hours=6))
    await fc.async_tick()

    assert ir.async_get(hass).async_get_issue(DOMAIN, issue_id) is not None
    assert fc.fetch[sid].last_error == "timeout"
    assert fc.wattcast[sid] is series


async def test_flush_drains_build_and_rejects_late_work(hass: HomeAssistant) -> None:
    _, fc = await _setup(hass)
    refit_started, release_refit, flush_started = (
        asyncio.Event(),
        asyncio.Event(),
        asyncio.Event(),
    )

    async def refit(*args):
        refit_started.set()
        await release_refit.wait()

    async def flush():
        flush_started.set()
        await fc.async_flush()

    with (
        patch.object(fc, "_refit_local", new=AsyncMock(side_effect=refit)) as fit,
        patch.object(fc, "_rebuild", wraps=fc._rebuild) as rebuild,
        patch.object(fc._store, "async_save_now", new=AsyncMock()),
        patch.object(fc, "async_persist", wraps=fc.async_persist) as persist,
    ):
        build_task = asyncio.create_task(fc.async_build_forecast())
        await refit_started.wait()
        flush_task = asyncio.create_task(flush())
        await flush_started.wait()
        waited_for_build = not flush_task.done()
        release_refit.set()
        await asyncio.gather(build_task, flush_task)

        await fc.async_tick(force_rebuild=True)
        await fc.async_build_forecast()
        await fc.async_evaluate()

    assert waited_for_build
    fit.assert_awaited_once()
    rebuild.assert_called_once()
    persist.assert_called_once()


async def test_build_produces_scheduler_shaped_slots(hass: HomeAssistant) -> None:
    entry, fc = await _setup(hass, forecast_days=2)
    with patch(f"{_MOD}.async_fit_rows", new=AsyncMock(return_value=[])):  # no history → seed
        await fc.async_build_forecast()
    sid = next(iter(fc.forecast_configs()))
    slots = fc.slots[sid]
    # Today counts as day 0, so the horizon ends at local midnight after day 2.
    # Today has no temperature forecast (the mock starts tomorrow), so the local
    # model covers tomorrow + the day after, in 15-min slots (DST-safe count).
    tomorrow = dt_util.start_of_local_day() + timedelta(days=1)
    end = dt_util.start_of_local_day() + timedelta(days=3)
    expected = int((dt_util.as_utc(end) - dt_util.as_utc(tomorrow)).total_seconds() // 900)
    assert len(slots) == expected
    first = slots[0]
    assert set(first) == {"start", "end", "buy", "src"}  # no p10/p90 for local
    assert {s["src"] for s in slots} == {"local"}
    start = dt_util.parse_datetime(first["start"])
    assert start.tzinfo is not None  # tz-aware, as the scheduler requires
    assert first["buy"] > 0
    # The first forecastable slot is tomorrow's local midnight; the last ends at
    # the horizon.
    assert start == tomorrow
    assert dt_util.parse_datetime(first["end"]) - start == timedelta(minutes=15)
    assert dt_util.parse_datetime(slots[-1]["end"]) == end
    assert fc.data[sid].source == "local"
    assert fc.data[sid].known_until is None  # no real-price series configured


async def test_build_uses_fitted_model_when_history_present(hass: HomeAssistant) -> None:
    entry, fc = await _setup(hass)
    grid = [(float(t), 2.0, 0.10) for t in range(-20, 21, 2)]  # ≥ MIN_FIT_ROWS, varied temp
    with patch(f"{_MOD}.async_fit_rows", new=AsyncMock(return_value=grid)):
        await fc.async_build_forecast()
    sid = next(iter(fc.forecast_configs()))
    assert fc.models[sid] is not None
    assert fc.models[sid].n == len(grid)
    assert fc.data[sid].model_samples == len(grid)


async def test_sensor_publishes_data_today(hass: HomeAssistant) -> None:
    entry, fc = await _setup(hass)
    with patch(f"{_MOD}.async_fit_rows", new=AsyncMock(return_value=[])):
        await fc.async_build_forecast()
    await hass.async_block_till_done()
    sid = next(iter(fc.forecast_configs()))
    reg = er.async_get(hass)
    eid = reg.async_get_entity_id("sensor", DOMAIN, f"{sid}_price_forecast")
    assert eid is not None
    state = hass.states.get(eid)
    data_today = state.attributes["data_today"]
    assert isinstance(data_today, list) and data_today
    assert {"start", "end", "buy", "src"} <= set(data_today[0])
    assert state.attributes["status"] == "ok"
    assert state.attributes["source"] == "local"


async def test_evaluate_reconciles_past_forecast(hass: HomeAssistant) -> None:
    entry, fc = await _setup(hass)
    sid = next(iter(fc.forecast_configs()))
    yesterday = dt_util.start_of_local_day() - timedelta(days=1)
    fc.log[sid] = [
        {
            "date": yesterday.date().isoformat(),
            "bucket_ms": int(yesterday.timestamp() * 1000),
            "predicted": 0.10,
            "actual": None,
            "abs_error": None,
        }
    ]
    with patch(f"{_MOD}.async_daily_price_mean", new=AsyncMock(return_value=0.13)):
        await fc.async_evaluate()
    row = fc.log[sid][0]
    assert row["actual"] == 0.13
    assert row["abs_error"] == 0.03  # |0.10 - 0.13|
    assert fc.data[sid].forecast_samples == 1
    assert fc.data[sid].last_actual == 0.13
    assert fc.data[sid].forecast_mae == 0.03


async def test_evaluate_skips_unrealised_future_day(hass: HomeAssistant) -> None:
    entry, fc = await _setup(hass)
    sid = next(iter(fc.forecast_configs()))
    tomorrow = dt_util.start_of_local_day() + timedelta(days=1)
    fc.log[sid] = [
        {
            "date": tomorrow.date().isoformat(),
            "bucket_ms": int(tomorrow.timestamp() * 1000),
            "predicted": 0.10,
            "actual": None,
            "abs_error": None,
        }
    ]
    with patch(f"{_MOD}.async_daily_price_mean", new=AsyncMock(return_value=0.13)) as mean:
        await fc.async_evaluate()
    mean.assert_not_awaited()  # the day hasn't finished yet
    assert fc.log[sid][0]["actual"] is None


async def test_same_day_reload_reuses_fit_manual_refresh_does_not(hass, freezer):
    entry, fc = await _setup(hass)
    history = [(float(t), 2.0, 0.10) for t in range(-20, 21, 2)]
    base = dt_util.start_of_local_day() - timedelta(days=5)
    hours = [(base + timedelta(hours=h), 0.05 + h % 24 / 1000) for h in range(120)]
    with (
        patch(f"{_MOD}.async_fit_rows", return_value=history) as read,
        patch(f"{_MOD}.async_hourly_price_rows", return_value=hours) as hourly,
    ):
        await fc.async_build_forecast()
        await hass.config_entries.async_reload(entry.entry_id)
        await hass.async_block_till_done()
        restored = entry.runtime_data.forecast
        assert restored.work["cache_hits"] == 1
        assert read.await_count == hourly.await_count == 1
        await restored.async_build_forecast(fetch=True)
        assert read.await_count == hourly.await_count == 2
        freezer.tick(timedelta(days=1))
        await restored.async_build_forecast()
        assert read.await_count == 3
