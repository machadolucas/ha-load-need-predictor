"""Freeze scheduled forecasts and align their outcomes to the same local day."""

from __future__ import annotations

from datetime import timedelta

from homeassistant.util import dt as dt_util

from .evaluation import candidates, eligible
from .predictor import energy_balance_demand, is_valid_delivery, kwh_to_minutes
from .recovery import instant
from .restore import number
from .statistics_source import async_commanded_minutes


def boundary(tank, validation, now):
    """Use one tick for both counters, never a current reading with yesterday's ledger."""
    at = instant(tank.last_tick_iso) if tank else None
    if (
        at
        and validation.get("valid")
        and tank.energy_baseline_kwh is not None
        and abs(dt_util.as_utc(now) - at) <= timedelta(minutes=2)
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


async def capture_forward(load, sid, cfg, rows, until):
    """Mature consecutive forecasts once. Retry missing recorder data for up to a week."""
    complete = True
    for row, following in zip(rows, rows[1:], strict=False):
        if not row.get("forward") or row.get("actual_kwh") is not None or row.get("excluded"):
            continue
        start = instant(row.get("issued_at"))
        end = instant(following.get("issued_at"))
        if not start or not end or not following.get("forward"):
            row["excluded"] = "missing_boundary"
            continue
        if end > until:
            continue
        expected = dt_util.as_utc(dt_util.as_local(start) + timedelta(days=1))
        if (
            abs(end - expected) > timedelta(minutes=2)
            or row.get("rated_kw") != cfg.rated_power_kw
            or row.get("tracked") != cfg.tank_tracking_enabled
            or until - end > timedelta(days=7)
        ):
            row["excluded"] = "changed_or_expired_window"
            continue
        actual = await load._delivery(cfg, start, end)
        if actual is None:
            complete = False
            continue
        clean = False
        demand = actual
        hours = (end - start).total_seconds() / 3600
        limit = cfg.rated_power_kw * (hours + 0.25)
        if cfg.tank_tracking_enabled:
            first, last = row.get("boundary"), following.get("boundary")
            if (
                isinstance(first, dict)
                and isinstance(last, dict)
                and first.get("generation") is not None
                and first["generation"] == last.get("generation")
                and all(
                    number(point.get(key))
                    for point in (first, last)
                    for key in ("counter", "deficit")
                )
                and all(
                    (at := instant(point.get("at"))) and abs(when - at) <= timedelta(minutes=2)
                    for point, when in ((first, start), (last, end))
                )
            ):
                measured = last["counter"] - first["counter"]
                clean = 0 <= measured <= limit and abs(actual - measured) <= max(
                    0.5, cfg.rated_power_kw / 4
                )
                if clean:
                    demand = energy_balance_demand(measured, last["deficit"], first["deficit"])
                    row["meter_delta_kwh"] = round(measured, 4)
        else:
            commanded = None
            if cfg.controlled_switch_entity:
                commanded = await async_commanded_minutes(
                    load.hass, cfg.controlled_switch_entity, start, end
                )
            clean = load._cycle_is_clean(sid, cfg, row, commanded)
        valid = 0 <= actual <= limit and is_valid_delivery(demand)
        row.update(
            capture_window_start=start.isoformat(),
            capture_window_end=end.isoformat(),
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
