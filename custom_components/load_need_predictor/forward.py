"""Freeze scheduled forecasts and align their outcomes to the same local day."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import NamedTuple

from homeassistant.util import dt as dt_util

from .evaluation import candidates, eligible
from .predictor import energy_balance_demand, is_valid_delivery, kwh_to_minutes
from .recovery import instant
from .restore import number
from .statistics_source import async_commanded_minutes, to_minute

# How long a day without a reading stays open. The meter's hourly statistics
# never expire, but the calibration follows recent days: older ones would skew it.
RECOVERY = timedelta(days=30)
# States and five-minute statistics are purged after days (Home Assistant's
# default is ten). Whatever needs them must be done within this time.
DETAILED_HISTORY = timedelta(days=7)
# A finished day is normally read within ten hours. Past this it needs attention.
# More than a day, so that a capture right after the prediction is never late.
READING_OVERDUE = timedelta(hours=26)
# A reading belongs to one end of a day only if it was taken right there.
BOUNDARY_TOL = timedelta(minutes=2)
# The same for the evening snapshots of v0.17 and older. A capture-time change,
# a lock wait or recorder lag larger than this breaks the pairing.
ENERGY_BALANCE_TOL = timedelta(minutes=15)
# v0.18.0 dropped days after a week, under one reason shared with real config
# changes. Those days get another look; every other reason is final.
_REOPENED = "changed_or_expired_window"


class Day(NamedTuple):
    """One finished day and the tank readings noted at its two ends (``None``: none)."""

    start: datetime
    end: datetime
    first: dict | None
    last: dict | None


def boundary(tank, validation, now):
    """Use one tick for both counters, never a current reading with yesterday's ledger."""
    at = instant(tank.last_tick_iso) if tank else None
    if (
        at
        and validation.get("valid")
        and tank.energy_baseline_kwh is not None
        and abs(dt_util.as_utc(now) - at) <= BOUNDARY_TOL
    ):
        return {
            "at": at.isoformat(),
            "counter": tank.energy_baseline_kwh,
            "deficit": tank.deficit_kwh,
            "generation": validation.get("generation"),
        }
    return None


def freeze(row, rows, cfg, now, snapshot, latest):
    row.update(
        forward=True,
        issued_at=dt_util.as_utc(now).isoformat(),
        rated_kw=cfg.rated_power_kw,
        boundary=snapshot,
        tracked=cfg.tank_tracking_enabled,
    )
    if snapshot and latest.get("at") == snapshot["at"] and number(latest.get("candidate_24h")):
        row["profile_kwh"] = latest["candidate_24h"]
    history = [r for r in rows if r["date"] < row["date"] and eligible(r)]
    row["candidates"] = candidates(row, history)


def _noted(point, when):
    """A stored boundary, if it was taken at this end of the day."""
    at = instant(point.get("at")) if isinstance(point, dict) else None
    if (
        at is None
        or abs(when - at) > BOUNDARY_TOL
        or not all(number(point.get(key)) for key in ("counter", "deficit"))
    ):
        return None
    return {"counter": point["counter"], "deficit": point["deficit"]}


def _forward_day(row, following) -> Day | None:
    """From one scheduled prediction to the next, exactly one local day later.

    The next prediction is what shows that Home Assistant was running when the
    day ended. Without it neither the meter nor the tank can be trusted there:
    the recorder fills an outage with the last value it saw.
    """
    start = instant(row.get("issued_at"))
    end = instant(following.get("issued_at")) if following.get("forward") else None
    if start is None or end is None:
        return None
    expected = dt_util.as_utc(dt_util.as_local(start) + timedelta(days=1))
    if abs(end - expected) > BOUNDARY_TOL:
        return None
    return Day(
        start, end, _noted(row.get("boundary"), start), _noted(following.get("boundary"), end)
    )


def _evening_day(row, previous) -> Day | None:
    """A day from v0.17 or older, which ran from one evening capture to the next.

    Only an upgrade leaves one of these open, so this can go in a later release.
    The previous capture noted the tank at its start. Nothing noted its end.
    """
    start, end = instant(row.get("capture_window_start")), instant(row.get("capture_window_end"))
    if start is None or end is None:
        return None
    noted = instant(previous.get("tank_deficit_end_at"))
    first = None
    if (
        noted is not None
        and abs(start - noted) <= ENERGY_BALANCE_TOL
        and number(previous.get("tank_deficit_end_kwh"))
    ):
        first = {"deficit": previous["tank_deficit_end_kwh"]}
    return Day(start, end, first, None)


def _is_open(row) -> bool:
    return row.get("actual_kwh") is None and row.get("excluded") in (None, _REOPENED)


def _readable(day, until) -> bool:
    """Whether the recorder can still tell the day's energy in full.

    Beyond the detailed history only whole hours are left, so a day that starts
    at 14:30 would read up to an hour short.
    """
    whole_hours = all(to_minute(when).minute == 0 for when in (day.start, day.end))
    return until - day.end <= (RECOVERY if whole_hours else DETAILED_HISTORY)


def overdue_since(rows, now, attempted_at) -> datetime | None:
    """When the readings stopped, once a finished day has failed for too long.

    Only days after the last reading matter: an older gap is a hole in the
    statistics, not a fault to fix. And only a day the job has tried counts:
    right after a long power cut days are waiting, but nothing is wrong yet.
    """
    waiting = None
    for index in range(len(rows) - 2, -1, -1):
        if rows[index].get("actual_kwh") is not None:
            break
        if rows[index].get("forward") and _is_open(rows[index]):
            waiting = _forward_day(rows[index], rows[index + 1]) or waiting
    if (
        waiting is None
        or attempted_at is None
        or attempted_at <= waiting.end
        or now - waiting.end < READING_OVERDUE
    ):
        return None
    return waiting.start


def _tank_demand(cfg, row, day, actual, limit):
    """Heat drawn over the day: delivered plus how much emptier the tank got.

    Only the two ends matter. A restart or a sensor dropping out in between is
    irrelevant as long as the tracker trusted both readings (``boundary`` notes
    no others) and its counter agrees with the recorder. ``None`` when the day
    can't be trusted.
    """
    if day.first is None or day.last is None:
        return None
    delivered = actual
    if "counter" in day.first and "counter" in day.last:
        delivered = day.last["counter"] - day.first["counter"]
        if abs(actual - delivered) > max(0.5, cfg.rated_power_kw / 4):
            return None
    if not 0 <= delivered <= limit:
        return None
    row["meter_delta_kwh"] = round(delivered, 4)
    return energy_balance_demand(delivered, day.last["deficit"], day.first["deficit"])


async def _ran_as_asked(load, sid, cfg, row, day, until):
    """Without a tank, the meter equals demand only if the load ran its full ask."""
    commanded = None
    if cfg.controlled_switch_entity:
        commanded = await async_commanded_minutes(
            load.hass, cfg.controlled_switch_entity, day.start, day.end
        )
        if commanded is None and until - day.end > DETAILED_HISTORY:
            return False
    return load._cycle_is_clean(sid, cfg, row, commanded)


async def capture_forward(load, sid, cfg, rows, until):
    """Score every finished day that has no reading yet, oldest first.

    The order matters: the calibration weighs the latest lesson most. Returns
    False while the newest finished day has no reading, so that the job tries
    again soon. An older gap waits for the next nightly run.
    """
    complete = True
    for index, row in enumerate(rows):
        if not _is_open(row):
            continue
        if row.get("forward"):
            if index + 1 == len(rows):
                break  # today's prediction: its day isn't over
            day = _forward_day(row, rows[index + 1])
            if day is None:
                row["excluded"] = "missing_boundary"
                continue
            if day.end > until:
                continue
            if (
                row.get("rated_kw") != cfg.rated_power_kw
                or row.get("tracked") != cfg.tank_tracking_enabled
            ):
                row["excluded"] = "changed_config"
                continue
            if not _readable(day, until):
                row["excluded"] = "expired"
                continue
        else:
            day = _evening_day(row, rows[index - 1] if index else {})
            if day is None or day.end > until or not _readable(day, until):
                continue
            if day.first is not None and cfg.tank_tracking_enabled:
                deficit = await load.recorded_deficit(sid, cfg, day.end)
                if deficit is not None:
                    day = day._replace(last={"deficit": deficit})
        actual = await load._delivery(cfg, day.start, day.end)
        complete = actual is not None
        if actual is None:
            continue
        limit = cfg.rated_power_kw * ((day.end - day.start).total_seconds() / 3600 + 0.25)
        if cfg.tank_tracking_enabled:
            balance = _tank_demand(cfg, row, day, actual, limit)
            clean = balance is not None
            demand = balance if clean else actual
        else:
            clean = await _ran_as_asked(load, sid, cfg, row, day, until)
            demand = actual
        valid = 0 <= actual <= limit and is_valid_delivery(demand)
        row.pop("excluded", None)
        row.update(
            capture_window_start=day.start.isoformat(),
            capture_window_end=day.end.isoformat(),
            actual_kwh=round(actual, 4),
            actual_minutes=round(kwh_to_minutes(actual, cfg.rated_power_kw)),
            data_quality=valid,
            clean_cycle=clean,
        )
        if valid and clean:
            row["demand_kwh"] = round(demand, 4)
            load.learn(sid, cfg, row, demand)
        else:
            row["excluded"] = "untrusted_balance" if not clean else "implausible_delivery_or_demand"
    return complete
