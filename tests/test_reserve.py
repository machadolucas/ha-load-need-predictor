"""Exercise the forecast without loading Home Assistant."""

from __future__ import annotations

import importlib
import sys
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from zoneinfo import ZoneInfo

import pytest

_PACKAGE = "lnp_reserve_tests"
package = ModuleType(_PACKAGE)
package.__path__ = [str(Path(__file__).parents[1] / "custom_components" / "load_need_predictor")]
sys.modules[_PACKAGE] = package
reserve = importlib.import_module(f"{_PACKAGE}.reserve")

_NOW = datetime(2026, 1, 10, 15, 20, tzinfo=ZoneInfo("Europe/Helsinki"))
_CAPACITY = 300 * 63 * (4.186 / 3600)


def _forecast(state=None, **changes):
    args = {
        "local_now": _NOW,
        "target_entity": "number.heater_target",
        "capacity_kwh": _CAPACITY,
        "charge_pct": 60,
        "cold_in_c": 12,
        "last_anchor": _NOW - timedelta(hours=12),
        "uncertainty_kwh": 0.1,
        "standby_kw": 0.1,
        "fallback_draw_kw": 0.2,
        "away_draw_kw": 0.0,
        "away": False,
        "rated_kw": 3,
    }
    args.update(changes)
    return reserve.build_reserve_forecast(
        state or reserve.ReserveState(), reserve.ReservePolicy(), **args
    )


def _requirement(forecast, reason):
    return next(row for row in forecast["requirements"] if row["reason"] == reason)


def test_contract_and_recovery_only_include_losses_once():
    forecast = _forecast()
    assert forecast["version"] == 1
    assert forecast["ready_pct"] == 62
    assert forecast["shower_kwh"] == pytest.approx(2.93, abs=0.005)
    assert not forecast["urgent"]
    assert not forecast["critical"]
    assert forecast["losses"][-1]["kwh"] == pytest.approx(36 * 0.3)
    assert datetime.fromisoformat(forecast["losses"][-1]["by"]) == _NOW + timedelta(hours=36)
    recovery = _requirement(forecast, "recovery")
    assert datetime.fromisoformat(recovery["by"]) == _NOW + timedelta(hours=2)
    assert recovery["kwh"] == pytest.approx(0.07 * _CAPACITY + 0.6, abs=0.0001)
    kwh = [item["kwh"] for item in forecast["requirements"]]
    assert kwh == sorted(kwh)


def test_urgent_recovery_persists_deadline_through_restart_and_has_hysteresis():
    state = reserve.ReserveState()
    urgent = _forecast(state, charge_pct=34)
    initial = _requirement(urgent, "recovery")
    due = datetime.fromisoformat(initial["by"])
    assert urgent["urgent"] and urgent["critical"]
    assert due > _NOW + timedelta(hours=2)
    restored = reserve.ReserveState.from_dict(asdict(state))
    warming = _forecast(restored, charge_pct=64, local_now=_NOW + timedelta(minutes=5))
    assert warming["urgent"] and not warming["critical"]
    assert _requirement(warming, "recovery")["by"] == initial["by"]
    recovered = _forecast(restored, charge_pct=67, local_now=_NOW + timedelta(minutes=10))
    assert not recovered["urgent"]
    assert all(row["reason"] != "recovery" for row in recovered["requirements"])


def test_stale_anchor_calibration_and_margin_expire_after_trip():
    anchor = _NOW - timedelta(hours=49)
    forecast = _forecast(last_anchor=anchor, charge_pct=80)
    assert forecast["quality"] == "degraded"
    assert forecast["ready_pct"] == 67
    calibration = _requirement(forecast, "calibration")
    due = datetime.fromisoformat(calibration["by"]).astimezone(_NOW.tzinfo)
    assert due.hour == 7 and due.date() > _NOW.date()
    after = _forecast(last_anchor=anchor, local_now=due + timedelta(minutes=1), charge_pct=80)
    assert datetime.fromisoformat(_requirement(after, "calibration")["by"]) == due + timedelta(
        days=1
    )
    trip = _forecast(last_anchor=_NOW, charge_pct=100)
    assert trip["quality"] == "normal"
    assert trip["ready_pct"] == 62
    assert all(row["reason"] != "calibration" for row in trip["requirements"])


def test_urgent_recovery_takes_precedence_over_a_nearer_calibration_deadline():
    now = _NOW.replace(hour=6)
    forecast = _forecast(charge_pct=30, local_now=now, last_anchor=now - timedelta(hours=49))
    assert forecast["urgent"] and forecast["critical"]
    recovery = _requirement(forecast, "recovery")
    assert datetime.fromisoformat(recovery["by"]) > now.replace(hour=7, minute=0)
    assert all(row["reason"] != "calibration" for row in forecast["requirements"])


def test_away_resets_recovery_and_prepares_for_known_occupancy():
    state = reserve.ReserveState()
    _forecast(state, charge_pct=30)
    away = _forecast(state, away=True, charge_pct=30)
    assert away["away"] and away["critical"]
    assert not away["urgent"]
    assert away["requirements"] == []
    assert away["losses"][-1]["kwh"] == 3.6
    visit = _NOW + timedelta(hours=7, minutes=5)
    returning = _forecast(state, away=True, occupied_at=visit, charge_pct=30)
    first = returning["requirements"][0]
    assert datetime.fromisoformat(first["by"]) == visit
    assert first["kwh"] == pytest.approx(0.32 * _CAPACITY + 0.1 * (7 + 5 / 60), abs=0.0001)


def test_hourly_meter_profile_is_used_with_adequate_recent_coverage():
    state = reserve.ReserveState()
    for minutes in range(60 * 5):
        state.observe(
            _NOW - timedelta(days=minutes // 60) + timedelta(minutes=minutes % 60 - 19), 60, 1 / 60
        )
    forecast = _forecast(state, charge_pct=90)
    first_hour = next(row for row in forecast["losses"] if row["kwh"] > 0)
    assert first_hour["kwh"] == pytest.approx(1.1 * 40 / 60, abs=0.0001)
    stale = _forecast(state, local_now=_NOW + timedelta(days=100), charge_pct=90)
    first_stale_hour = next(row for row in stale["losses"] if row["kwh"] > 0)
    assert first_stale_hour["kwh"] == pytest.approx(0.3 * 40 / 60, abs=0.0001)
