"""Exercise the forecast without loading Home Assistant."""

from __future__ import annotations

import importlib
import sys
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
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


def _forecast(state=None, preferences=None, **changes):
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
    }
    args.update(changes)
    return reserve.build_reserve_forecast(
        state or reserve.ReserveState(), preferences or reserve.ReservePreferences(), **args
    )


def test_forecast_contract_and_loss_horizon():
    forecast = _forecast()
    assert set(forecast) == {
        "version",
        "generated_at",
        "target_entity",
        "capacity_kwh",
        "charge_pct",
        "floor_pct",
        "showers",
        "shower_kwh",
        "quality",
        "anchor_age_hours",
        "away",
        "occupied_at",
        "losses",
    }
    assert forecast["version"] == 2
    assert forecast["charge_pct"] == 60
    assert forecast["showers"] == 2
    assert forecast["floor_pct"] == 35
    assert forecast["shower_kwh"] == pytest.approx(2.93, abs=0.005)
    assert forecast["occupied_at"] is None
    assert forecast["losses"][0] == {"by": forecast["generated_at"], "kwh": 0.0}
    assert forecast["losses"][-1]["kwh"] == pytest.approx(72 * 0.3)
    assert datetime.fromisoformat(forecast["losses"][-1]["by"]) == _NOW + timedelta(hours=72)


def test_custom_shower_preferences_and_quality():
    settings = reserve.ReservePreferences(floor_pct=42, showers=3, shower_liters=60)
    anchor = _NOW - timedelta(days=8)
    forecast = _forecast(preferences=settings, last_anchor=anchor, cold_in_c=10)
    assert forecast["floor_pct"] == 42
    assert forecast["showers"] == 3
    assert forecast["shower_kwh"] == pytest.approx(60 * 30 * 4.186 / 3600, abs=0.001)
    assert forecast["anchor_age_hours"] == 8 * 24
    assert forecast["quality"] == "normal"
    assert _forecast(uncertainty_kwh=3.0)["quality"] == "degraded"
    assert _forecast(sources_available=False)["quality"] == "degraded"


def test_restore_meter_profile_from_v1_with_obsolete_recovery_fields():
    state = reserve.ReserveState(water_entity="sensor.water")
    state.observe(_NOW, 60, 0.4)
    stored = {**asdict(state), "recovery_by": "obsolete", "urgent": True}
    assert asdict(reserve.ReserveState.from_dict(stored)) == asdict(state)


def test_away_loss_rate_changes_at_known_occupancy():
    away = _forecast(away=True, charge_pct=30)
    assert away["away"]
    assert away["losses"][-1]["kwh"] == 7.2
    assert away["occupied_at"] is None
    visit = _NOW + timedelta(hours=7, minutes=5)
    returning = _forecast(away=True, occupied_at=visit, charge_pct=30)
    assert datetime.fromisoformat(returning["occupied_at"]) == visit
    return_loss = next(row for row in returning["losses"] if row["by"] == returning["occupied_at"])
    assert return_loss["kwh"] == pytest.approx(0.1 * (7 + 5 / 60), abs=0.0001)
    assert returning["losses"][-1]["kwh"] == pytest.approx(
        return_loss["kwh"] + 0.3 * (72 - 7 - 5 / 60), abs=0.0001
    )


def test_loss_horizon_uses_elapsed_hours_across_a_daylight_saving_transition():
    now = datetime(2026, 3, 28, 17, tzinfo=_NOW.tzinfo)
    forecast = _forecast(local_now=now)
    instants = [datetime.fromisoformat(row["by"]) for row in forecast["losses"]]
    assert instants == [now.astimezone(UTC) + timedelta(hours=h) for h in range(73)]
    assert forecast["losses"][-1]["kwh"] == pytest.approx(72 * 0.3)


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
