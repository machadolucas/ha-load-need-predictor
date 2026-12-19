"""Reading the forecast inputs: wind series, temp forecast, LTS fit rows."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

from homeassistant.core import HomeAssistant, SupportsResponse
from homeassistant.util import dt as dt_util

from custom_components.load_need_predictor import forecast_source as fs

_GET_INSTANCE = "homeassistant.components.recorder.get_instance"


async def test_wind_series_parsed_to_gw(hass: HomeAssistant) -> None:
    t0 = 1781629200000  # epoch ms
    hass.states.async_set(
        "sensor.wind",
        "2138",
        {"series": [{"name": "wind", "data": [[t0, 2.1], [t0 + 3600000, 3.0]]}]},
    )
    series = await fs.async_wind_series_gw(hass, "sensor.wind")
    assert len(series) == 2
    assert series[0][1] == 2.1  # already GW
    assert series[0][0] == datetime.fromtimestamp(t0 / 1000, tz=UTC)


async def test_wind_series_missing_or_malformed(hass: HomeAssistant) -> None:
    assert await fs.async_wind_series_gw(hass, "sensor.absent") == []
    hass.states.async_set("sensor.wind", "x", {})  # no series attr
    assert await fs.async_wind_series_gw(hass, "sensor.wind") == []
    hass.states.async_set("sensor.wind2", "x", {"series": [{"data": [["bad"], [1]]}]})
    assert await fs.async_wind_series_gw(hass, "sensor.wind2") == []


async def test_wind_canonical_forecast_parsed_and_normalised_to_gw(hass: HomeAssistant) -> None:
    hass.states.async_set(
        "sensor.wind",
        "2138",
        {
            "forecast": [
                {
                    "start": "2026-06-18T00:00:00+00:00",
                    "end": "2026-06-18T01:00:00+00:00",
                    "value": 2100.0,
                },
                {
                    "start": "2026-06-18T01:00:00+00:00",
                    "end": "2026-06-18T02:00:00+00:00",
                    "value": 3000.0,
                },
            ],
            "unit": "MW",
            "source": "wind_forecast_fi",
        },
    )
    series = await fs.async_wind_series_gw(hass, "sensor.wind")
    assert len(series) == 2
    assert series[0] == (datetime(2026, 6, 18, tzinfo=UTC), 2.1)
    assert series[1] == (datetime(2026, 6, 18, 1, tzinfo=UTC), 3.0)


async def test_wind_canonical_forecast_skips_malformed_entries(hass: HomeAssistant) -> None:
    hass.states.async_set(
        "sensor.wind",
        "2138",
        {
            "forecast": [
                {"start": "2026-06-18T00:00:00+00:00", "value": 2100.0},  # good
                {"end": "2026-06-18T02:00:00+00:00", "value": 3000.0},  # missing start
                {"start": "not-a-date", "value": 3000.0},  # unparseable date
                {"start": "2026-06-18T03:00:00+00:00", "value": "not-a-number"},  # bad value
                {"start": "2026-06-18T04:00:00+00:00", "value": "nan"},
                "not-a-dict",  # wrong shape entirely
            ],
        },
    )
    series = await fs.async_wind_series_gw(hass, "sensor.wind")
    assert series == [(datetime(2026, 6, 18, tzinfo=UTC), 2.1)]


async def test_wind_canonical_forecast_wins_over_legacy_series(hass: HomeAssistant) -> None:
    t0 = 1781629200000  # epoch ms
    hass.states.async_set(
        "sensor.wind",
        "2138",
        {
            "forecast": [{"start": "2026-06-18T00:00:00+00:00", "value": 2100.0}],
            "series": [{"name": "wind", "data": [[t0, 9.9]]}],
        },
    )
    series = await fs.async_wind_series_gw(hass, "sensor.wind")
    assert series == [(datetime(2026, 6, 18, tzinfo=UTC), 2.1)]


async def test_wind_empty_canonical_forecast_falls_back_to_legacy_series(
    hass: HomeAssistant,
) -> None:
    t0 = 1781629200000  # epoch ms
    hass.states.async_set(
        "sensor.wind",
        "2138",
        {
            "forecast": [],  # present but empty → fall back
            "series": [{"name": "wind", "data": [[t0, 2.1]]}],
        },
    )
    series = await fs.async_wind_series_gw(hass, "sensor.wind")
    assert series == [(datetime.fromtimestamp(t0 / 1000, tz=UTC), 2.1)]


async def test_daily_wind_means_gw(hass: HomeAssistant) -> None:
    base = dt_util.start_of_local_day() + timedelta(days=1)  # local midnight tomorrow
    series = [
        (dt_util.as_utc(base + timedelta(hours=2)), 2.0),
        (dt_util.as_utc(base + timedelta(hours=4)), 4.0),
        (dt_util.as_utc(base + timedelta(days=1, hours=2)), 1.0),
    ]
    means = fs.daily_wind_means_gw(series)
    assert means[base.date()] == 3.0  # (2+4)/2
    assert means[(base + timedelta(days=1)).date()] == 1.0


async def test_daily_temp_forecast(hass: HomeAssistant) -> None:
    async def _forecast(call):
        return {
            "weather.home": {
                "forecast": [
                    {"datetime": "2026-06-18T00:00:00+00:00", "temperature": 5, "templow": -5},
                    {"datetime": "2026-06-19T00:00:00+00:00", "temperature": 10},
                    {"datetime": "2026-06-20T00:00:00+00:00", "temperature": "nan"},
                    {"datetime": "2026-06-21T00:00:00+00:00", "temperature": 5, "templow": "inf"},
                ]
            }
        }

    hass.services.async_register(
        "weather", "get_forecasts", _forecast, supports_response=SupportsResponse.ONLY
    )
    out = await fs.async_daily_temp_forecast(hass, "weather.home")
    # Derive the expected local-date keys (the test harness tz isn't Helsinki).
    d1 = dt_util.as_local(dt_util.parse_datetime("2026-06-18T00:00:00+00:00")).date()
    d2 = dt_util.as_local(dt_util.parse_datetime("2026-06-19T00:00:00+00:00")).date()
    assert out[d1] == 0.0  # (5 + -5)/2
    assert out[d2] == 10.0  # no templow → high only
    assert len(out) == 2


async def test_daily_temp_forecast_handles_missing_entity(hass: HomeAssistant) -> None:
    # No such service registered → call raises → graceful empty dict.
    assert await fs.async_daily_temp_forecast(hass, "weather.absent") == {}


async def test_fit_rows_aligns_and_normalises_wind(hass: HomeAssistant) -> None:
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(
        return_value={
            "sensor.price": [
                {"start": 1000, "mean": 0.10},
                {"start": 2000, "mean": 0.20},
                {"start": 3000, "mean": 0.30},  # no temp/wind that day → dropped
                {"start": 4000, "mean": "nan"},
            ],
            "sensor.temp": [
                {"start": 1000, "mean": -10.0},
                {"start": 2000, "mean": 5.0},
                {"start": 4000, "mean": 6.0},
            ],
            "sensor.wind": [
                {"start": 1000, "mean": 2000.0},
                {"start": 2000, "mean": 3000.0},
                {"start": 4000, "mean": 4000.0},
            ],
        }
    )
    with patch(_GET_INSTANCE, return_value=instance):
        rows = await fs.async_fit_rows(hass, "sensor.price", "sensor.temp", "sensor.wind", days=365)
    # The current partial day is excluded, even when the daily job runs before midnight.
    args = instance.async_add_executor_job.await_args.args
    assert args[3] == dt_util.start_of_local_day()
    assert args[2] == args[3] - timedelta(days=365)
    # Wind MW → GW (÷1000); only the two aligned days with finite readings survive.
    assert sorted(rows) == [(-10.0, 2.0, 0.10), (5.0, 3.0, 0.20)]


async def test_fit_rows_empty_without_recorder(hass: HomeAssistant) -> None:
    rows = await fs.async_fit_rows(hass, "sensor.price", "sensor.temp", "sensor.wind", days=365)
    assert rows == []


async def test_daily_price_mean_returns_exact_day_bucket(hass: HomeAssistant) -> None:
    # The recorder's ``start`` is epoch *seconds* (a float) — not ms.
    day_start = dt_util.start_of_local_day()
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(
        return_value={"sensor.price": [{"start": day_start.timestamp(), "mean": 0.12}]}
    )
    with patch(_GET_INSTANCE, return_value=instance):
        result = await fs.async_daily_price_mean(hass, "sensor.price", day_start)
    assert result == 0.12
    # Only that local day is queried: [day_start, next local midnight).
    args = instance.async_add_executor_job.await_args.args
    assert args[2] == day_start
    assert args[3] == day_start + timedelta(days=1)


async def test_daily_price_mean_missing_day_is_none(hass: HomeAssistant) -> None:
    # A later day's bucket must never stand in for a missing target day.
    day_start = dt_util.start_of_local_day() - timedelta(days=3)
    later = (day_start + timedelta(days=1)).timestamp()
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(
        return_value={"sensor.price": [{"start": later, "mean": 0.2}]}
    )
    with patch(_GET_INSTANCE, return_value=instance):
        result = await fs.async_daily_price_mean(hass, "sensor.price", day_start)
    assert result is None


async def test_daily_price_mean_none_when_empty(hass: HomeAssistant) -> None:
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(return_value={})
    with patch(_GET_INSTANCE, return_value=instance):
        result = await fs.async_daily_price_mean(hass, "sensor.price", dt_util.start_of_local_day())
    assert result is None


async def test_hourly_rows_read_epoch_seconds(hass: HomeAssistant) -> None:
    when = datetime(2026, 9, 24, 10, tzinfo=UTC)
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(
        return_value={
            "sensor.price": [
                {"start": when.timestamp(), "mean": 0.1},
                {"start": when + timedelta(hours=1), "mean": 0.2},  # datetime tolerated
                {"start": when.timestamp(), "mean": None},
                {"start": when + timedelta(hours=2), "mean": "inf"},
            ]
        }
    )
    with patch(_GET_INSTANCE, return_value=instance):
        rows = await fs.async_hourly_price_rows(hass, "sensor.price", when)
    assert rows == [(when, 0.1), (when + timedelta(hours=1), 0.2)]


async def test_recorder_errors_degrade_instead_of_raising(hass: HomeAssistant) -> None:
    # A DB hiccup must not abort the forecast build: empty/None, logged.
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(side_effect=RuntimeError("database is locked"))
    day = dt_util.start_of_local_day()
    with patch(_GET_INSTANCE, return_value=instance):
        assert await fs.async_fit_rows(hass, "sensor.price", "sensor.t", "sensor.w", 30) == []
        assert await fs.async_hourly_price_rows(hass, "sensor.price", day) == []
        assert await fs.async_daily_price_mean(hass, "sensor.price", day) is None


async def test_statistics_request_celsius(hass: HomeAssistant) -> None:
    # A °F temperature sensor's history is converted by the recorder.
    instance = MagicMock()
    instance.async_add_executor_job = AsyncMock(return_value={})
    with patch(_GET_INSTANCE, return_value=instance):
        await fs.async_fit_rows(hass, "sensor.price", "sensor.t", "sensor.w", 30)
    units = instance.async_add_executor_job.await_args.args[6]
    assert units == {"temperature": "°C"}


async def test_daily_temp_forecast_converts_fahrenheit(hass: HomeAssistant) -> None:
    hass.states.async_set("weather.us", "sunny", {"temperature_unit": "°F"})

    async def _forecast(call):
        return {
            "weather.us": {
                "forecast": [
                    {"datetime": "2026-06-18T12:00:00+00:00", "temperature": 41, "templow": 23},
                    {"datetime": "2026-06-19T12:00:00+00:00", "temperature": 212},
                ]
            }
        }

    hass.services.async_register(
        "weather", "get_forecasts", _forecast, supports_response=SupportsResponse.ONLY
    )
    out = await fs.async_daily_temp_forecast(hass, "weather.us")
    d1 = dt_util.as_local(dt_util.parse_datetime("2026-06-18T12:00:00+00:00")).date()
    d2 = dt_util.as_local(dt_util.parse_datetime("2026-06-19T12:00:00+00:00")).date()
    assert out[d1] == 0.0  # mean 32 °F
    assert out[d2] == 100.0


def test_wind_partial_day_blends_uncovered_hours(hass: HomeAssistant) -> None:
    from custom_components.load_need_predictor.forecast_source import (
        daily_wind_coverage_gw,
    )

    day = dt_util.start_of_local_day()
    start = dt_util.as_utc(day)
    duplicate = [
        (start, start + timedelta(hours=1), 4.0),
        (start, start + timedelta(hours=1), 6.0),
    ]
    coverage = daily_wind_coverage_gw(duplicate)
    assert coverage[day.date()] == (6.0, 1, 24)


async def test_stale_wind_is_not_used_for_the_local_model(hass: HomeAssistant) -> None:
    hass.states.async_set(
        "sensor.wind",
        "2138",
        {"stale": True, "forecast": [{"start": "2026-06-18T00:00:00+00:00", "value": 2100}]},
    )
    assert await fs.async_wind_series_gw(hass, "sensor.wind") == []
