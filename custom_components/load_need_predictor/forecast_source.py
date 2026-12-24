"""Read the inputs for the price forecast from Home Assistant.

Three sources, all reaching ~72 h (unlike Nord Pool's day-ahead horizon):

- **Future wind** — the expected wind entity is a ``wind_forecast_fi`` sensor
  carrying its canonical hourly series in ``attributes.forecast`` as
  ``[{"start": <ISO8601 tz-aware>, "end": ..., "value": <MW>}, ...]``. The
  legacy ``finland_wind_forecast_average_fmi`` REST sensor's
  ``attributes.series[0].data`` as ``[epoch_ms, GW]`` pairs is kept as a
  fallback for entities that haven't migrated yet.
- **Future temperature** — a daily forecast via the ``weather.get_forecasts``
  service (``temperature``/``templow`` per day).
- **History for fitting** — daily-mean long-term statistics for the price, the
  temperature and the wind sensors.

Plus the primary source, the **Wattcast** spot forecast (``wattcast.eu``, free,
no key): one HTTP GET per hour at most, parsed by the pure ``spot_forecast``
module. The fetch never raises — failures come back as a :class:`WattcastFetch`
with the error (and any ``Retry-After``) so the coordinator can back off and
keep serving its cache.

Unit note: the wind sensor's *state / LTS is in MW* (~2138) — both the new and
legacy sensors keep MW there — while the *forecast series is normalised to
GW* here so the model sees one consistent scale.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from math import isfinite
from typing import Any, cast

import aiohttp
from homeassistant.const import UnitOfTemperature
from homeassistant.core import HomeAssistant, State
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import TemperatureConverter

from .const import WATTCAST_HOURS, WATTCAST_TIMEOUT_S, WATTCAST_URL
from .spot_forecast import WattcastSeries, parse_wattcast

_LOGGER = logging.getLogger(__name__)

# The wind series is GW; the wind state/LTS is MW. Divide MW by this to get GW.
_MW_PER_GW = 1000.0


def _finite_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except TypeError, ValueError, OverflowError:
        return None
    return number if isfinite(number) else None


def _parse_canonical_forecast_gw(forecast: list) -> list[tuple[datetime, datetime, float]]:
    """Parse canonical wind intervals as UTC and GW."""
    out: list[tuple[datetime, datetime, float]] = []
    for entry in forecast:
        try:
            when = dt_util.parse_datetime(entry["start"])
            raw_end = entry.get("end")
            end = dt_util.parse_datetime(raw_end) if raw_end is not None else None
            value = _finite_float(entry["value"])
        except AttributeError, TypeError, ValueError, KeyError:
            continue
        if when is None or value is None or (raw_end is not None and end is None):
            continue
        start = dt_util.as_utc(when)
        end = dt_util.as_utc(end) if end is not None else start + timedelta(hours=1)
        if end > start:
            out.append((start, end, value / _MW_PER_GW))
    return out


def _parse_legacy_series_gw(attributes: Mapping) -> list[tuple[datetime, float]]:
    """Parse the legacy REST sensor's ``series[0].data`` [epoch_ms, GW] pairs."""
    series = attributes.get("series")
    if not isinstance(series, list) or not series:
        return []
    data = series[0].get("data") if isinstance(series[0], dict) else None
    if not isinstance(data, list):
        return []
    out: list[tuple[datetime, float]] = []
    for point in data:
        try:
            when = datetime.fromtimestamp(point[0] / 1000, tz=UTC)
            value = _finite_float(point[1])
        except TypeError, ValueError, IndexError, KeyError, OverflowError, OSError:
            continue
        if value is not None:
            out.append((when, value))
    return out


async def async_wind_intervals_gw(
    hass: HomeAssistant, entity_id: str
) -> list[tuple[datetime, datetime, float]]:
    """Canonical wind intervals, or one-hour intervals from the legacy series."""
    state = hass.states.get(entity_id)
    if state is None or state.state in ("unknown", "unavailable"):
        return []
    if str(state.attributes.get("stale", False)).strip().casefold() == "true":
        return []
    forecast = state.attributes.get("forecast")
    if isinstance(forecast, list) and (parsed := _parse_canonical_forecast_gw(forecast)):
        return parsed
    return [
        (when, when + timedelta(hours=1), value)
        for when, value in _parse_legacy_series_gw(state.attributes)
    ]


async def async_wind_series_gw(hass: HomeAssistant, entity_id: str) -> list[tuple[datetime, float]]:
    """Future wind production as the existing (UTC start, GW) pairs."""
    return [(start, value) for start, _, value in await async_wind_intervals_gw(hass, entity_id)]


def daily_wind_means_gw(series: list[tuple[datetime, float]]) -> dict[date, float]:
    """Mean wind (GW) per *local* calendar day from an hourly series."""
    buckets: dict[date, list[float]] = {}
    for when, value in series:
        buckets.setdefault(dt_util.as_local(when).date(), []).append(value)
    return {day: sum(vals) / len(vals) for day, vals in buckets.items()}


def daily_wind_coverage_gw(
    series: list[tuple[datetime, datetime, float]],
) -> dict[date, tuple[float, float, float]]:
    """Per date: GW-hours over covered intervals, covered hours, delivery hours."""
    unique = {dt_util.as_utc(start): (dt_util.as_utc(end), value) for start, end, value in series}
    starts = sorted(unique)
    by_day: dict[date, tuple[float, float, float]] = {}
    hour = timedelta(hours=1)
    for i, start in enumerate(starts):
        end, value = unique[start]
        if i + 1 < len(starts):
            end = min(end, starts[i + 1])
        while start < end:
            local = dt_util.as_local(start)
            midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
            next_day = dt_util.as_utc(midnight + timedelta(days=1))
            right = min(end, next_day)
            span = (right - start) / hour
            length = (next_day - dt_util.as_utc(midnight)) / hour
            energy, covered, _ = by_day.get(local.date(), (0.0, 0.0, length))
            by_day[local.date()] = (energy + span * value, covered + span, length)
            start = right
    return by_day


async def async_daily_temp_forecast(hass: HomeAssistant, weather_entity: str) -> dict[date, float]:
    """Daily mean temperature (°C) forecast keyed by local date.

    Uses ``weather.get_forecasts`` (the supported replacement for the deprecated
    ``forecast`` attribute). Mean = (high + low)/2 when a low is present.
    HA returns the forecast in the weather entity's *display* unit
    (``temperature_unit``), so a °F entity is converted back to the model's °C.
    """
    try:
        response = await hass.services.async_call(
            "weather",
            "get_forecasts",
            {"entity_id": weather_entity, "type": "daily"},
            blocking=True,
            return_response=True,
        )
    except Exception as err:  # noqa: BLE001 - a broken weather entity → no local forecast
        _LOGGER.warning("Could not read temperature forecast from %s: %s", weather_entity, err)
        return {}
    state = hass.states.get(weather_entity)
    unit = state.attributes.get("temperature_unit") if state is not None else None
    convert = unit in TemperatureConverter.VALID_UNITS and unit != UnitOfTemperature.CELSIUS
    answer = cast(dict[str, Any], response or {})
    forecasts = answer.get(weather_entity, {}).get("forecast", [])
    out: dict[date, float] = {}
    for entry in forecasts:
        try:
            when = dt_util.parse_datetime(entry.get("datetime", ""))
            temp = _finite_float(entry.get("temperature"))
            low_raw = entry.get("templow")
            low = _finite_float(low_raw)
        except AttributeError, TypeError, ValueError:
            continue
        if when is None or temp is None or (low_raw is not None and low is None):
            continue
        mean = temp / 2 + low / 2 if low is not None else temp
        if convert:
            mean = TemperatureConverter.convert(mean, unit, UnitOfTemperature.CELSIUS)
        if isfinite(mean):
            out[dt_util.as_local(when).date()] = mean
    return out


def _row_start_s(row: Mapping) -> float:
    """A statistics row's start as epoch **seconds** (the recorder returns a
    float timestamp; tolerate a datetime from older/mocked recorders)."""
    start = row["start"]
    return start.timestamp() if isinstance(start, datetime) else float(start)


# Temperature statistics are converted to °C by the recorder whatever the
# sensor's unit; price (no unit class) and wind (MW, power) are unaffected.
_STAT_UNITS = {"temperature": UnitOfTemperature.CELSIUS}


async def _statistics(
    hass: HomeAssistant,
    entity_ids: set[str],
    start: datetime,
    end: datetime | None,
    period: str,
) -> dict[str, list]:
    """``statistics_during_period`` means, or ``{}`` — never raises.

    A recorder hiccup (DB locked, migration, …) must not abort the forecast
    build: the callers degrade to the seed model / no shape / no score.
    """
    try:
        from homeassistant.components.recorder import get_instance
        from homeassistant.components.recorder.statistics import (
            statistics_during_period,
        )
    except ImportError:
        return {}
    try:
        instance = get_instance(hass)
    except KeyError:
        _LOGGER.debug("Recorder not available; no price statistics")
        return {}
    try:
        return await instance.async_add_executor_job(
            statistics_during_period,
            hass,
            start,
            end,
            entity_ids,
            period,
            _STAT_UNITS,
            {"mean"},
        )
    except Exception as err:  # noqa: BLE001 - any recorder hiccup → no statistics
        _LOGGER.warning("Reading %s statistics for %s failed: %s", period, entity_ids, err)
        return {}


async def _daily_means(
    hass: HomeAssistant,
    entity_ids: list[str],
    start: datetime,
    end: datetime | None = None,
) -> dict[str, dict[int, float]]:
    """Daily-mean statistics → ``{entity: {bucket start epoch seconds: mean}}``."""
    stats = await _statistics(hass, set(entity_ids), start, end, "day")
    result: dict[str, dict[int, float]] = {}
    for entity_id, series in stats.items():
        per_day: dict[int, float] = {}
        for row in series:
            mean = _finite_float(row.get("mean"))
            try:
                if mean is not None:
                    per_day[int(_row_start_s(row))] = mean
            except KeyError, TypeError, ValueError, OverflowError:
                continue
        result[entity_id] = per_day
    return result


async def async_fit_rows(
    hass: HomeAssistant,
    price_entity: str,
    temp_entity: str,
    wind_entity: str,
    days: int,
) -> list[tuple[float, float, float]]:
    """Aligned daily ``(temp °C, wind GW, price €/kWh)`` rows from LTS for fitting."""
    end = dt_util.start_of_local_day()
    start = end - timedelta(days=days)
    stats = await _daily_means(hass, [price_entity, temp_entity, wind_entity], start, end)
    price = stats.get(price_entity, {})
    temp = stats.get(temp_entity, {})
    wind = stats.get(wind_entity, {})
    rows: list[tuple[float, float, float]] = []
    for bucket, price_mean in price.items():
        if bucket in temp and bucket in wind:
            rows.append((temp[bucket], wind[bucket] / _MW_PER_GW, price_mean))
    return rows


async def async_daily_price_mean(
    hass: HomeAssistant, price_entity: str, day_start: datetime
) -> float | None:
    """Mean realised price (€/kWh) for the local day at ``day_start`` (for evaluation).

    Only that day's bucket counts: a missing day returns None rather than a
    neighbouring day's mean (which would be stored as the actual for good).
    """
    # Wall-clock +1 day, so a 23/25-hour DST day is queried whole.
    day_end = dt_util.as_local(day_start) + timedelta(days=1)
    stats = await _daily_means(hass, [price_entity], day_start, day_end)
    return stats.get(price_entity, {}).get(int(day_start.timestamp()))


# ── Hourly statistics (intraday shape + hourly evaluation) ──────────────────


async def async_hourly_price_rows(
    hass: HomeAssistant, price_entity: str, start: datetime, end: datetime | None = None
) -> list[tuple[datetime, float]]:
    """Hourly-mean realised price rows ``(local hour start, €/kWh)`` from LTS."""
    stats = await _statistics(hass, {price_entity}, start, end, "hour")
    rows: list[tuple[datetime, float]] = []
    for row in stats.get(price_entity, []):
        mean = _finite_float(row.get("mean"))
        if mean is None:
            continue
        try:
            when = datetime.fromtimestamp(_row_start_s(row), tz=UTC)
            rows.append((dt_util.as_local(when), mean))
        except KeyError, TypeError, ValueError, OverflowError, OSError:
            continue
    return rows


# ── Wattcast ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class WattcastFetch:
    """Outcome of one fetch: a parsed series, or why there isn't one."""

    series: WattcastSeries | None
    error: str | None = None
    retry_after_s: int | None = None  # from a 429's Retry-After header


async def async_fetch_wattcast(hass: HomeAssistant, zone: str) -> WattcastFetch:
    """GET the 15-min forecast for ``zone``. Never raises."""
    session = async_get_clientsession(hass)
    params = {"zone": zone, "resolution": "15min", "hours": str(WATTCAST_HOURS)}
    try:
        async with session.get(
            WATTCAST_URL,
            params=params,
            timeout=aiohttp.ClientTimeout(total=WATTCAST_TIMEOUT_S),
            headers={"Accept": "application/json"},
        ) as resp:
            if resp.status == 429:
                retry = resp.headers.get("Retry-After")
                return WattcastFetch(
                    None,
                    "rate limited (HTTP 429)",
                    int(retry) if retry and retry.isdigit() else None,
                )
            if resp.status != 200:
                return WattcastFetch(None, f"HTTP {resp.status}")
            payload = await resp.json(content_type=None)
    except TimeoutError:
        return WattcastFetch(None, "timeout")
    except (aiohttp.ClientError, ValueError) as err:
        return WattcastFetch(None, f"{type(err).__name__}: {err}")
    series = parse_wattcast(payload)
    if series is None:
        return WattcastFetch(None, "unparseable response")
    return WattcastFetch(series)


# ── Real price series (Nord Pool-shaped slot lists) ─────────────────────────

_SERIES_ATTRS = ("data_yesterday", "data_today", "data_tomorrow")


def real_price_slots(state: State | None) -> list[tuple[datetime, datetime, float]]:
    """``(start UTC, end UTC, buy €/kWh)`` from a slot-list price entity's attrs."""
    if state is None:
        return []
    out: list[tuple[datetime, datetime, float]] = []
    for attr in _SERIES_ATTRS:
        items = state.attributes.get(attr)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, Mapping):
                continue
            try:
                start = dt_util.parse_datetime(str(item["start"]))
                raw_end = item.get("end")
                end = dt_util.parse_datetime(str(raw_end)) if raw_end is not None else None
                buy = _finite_float(item["buy"])
            except TypeError, ValueError, KeyError:
                continue
            if start is None or start.tzinfo is None or buy is None:
                continue
            if raw_end is not None and (end is None or end.tzinfo is None or end <= start):
                continue
            start = dt_util.as_utc(start)
            end = dt_util.as_utc(end) if end is not None else start + timedelta(minutes=15)
            out.append((start, end, buy))
    out.sort(key=lambda row: row[0])
    return out


def retail_pairs(
    real: list[tuple[datetime, datetime, float]], series: WattcastSeries | None
) -> list[tuple[int, float, float]]:
    """``(start ms, spot €/MWh, buy €/kWh)`` where a real buy meets a settled spot."""
    if series is None or not real:
        return []
    spot = {int(p.start.timestamp() * 1000): p.eur_mwh for p in series.known}
    step_ms = series.slot_minutes * 60_000
    pairs: list[tuple[int, float, float]] = []
    for start, _end, buy in real:
        ms = int(start.timestamp() * 1000)
        # An hourly Wattcast series covers four real quarters.
        value = spot.get(ms)
        if value is None and step_ms > 900_000:
            value = spot.get(ms - ms % step_ms)
        if value is not None:
            pairs.append((ms, value, buy))
    return pairs


def current_pair(
    state: State | None, series: WattcastSeries | None, now: datetime
) -> tuple[int, float, float] | None:
    """Fallback pair: the buy-price sensor's current value vs the spot now."""
    if state is None or series is None:
        return None
    buy = _finite_float(state.state)
    if buy is None:
        return None
    step = timedelta(minutes=series.slot_minutes)
    for point in series.known:
        if point.start <= now < point.start + step:
            ms = int(point.start.timestamp() * 1000)
            return (ms, point.eur_mwh, buy)
    return None
