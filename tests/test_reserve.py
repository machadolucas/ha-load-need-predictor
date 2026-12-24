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
        "guest_showers",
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


def test_guests_who_stay_add_their_showers():
    assert _forecast()["guest_showers"] == 0
    stay = _forecast(guests_staying=True)
    assert (stay["showers"], stay["guest_showers"]) == (4, 2)
    off = _forecast(
        guests_staying=True, preferences=reserve.ReservePreferences(showers=3, guest_showers=0)
    )
    assert (off["showers"], off["guest_showers"]) == (3, 0)


def test_the_stay_in_progress_comes_before_the_next_one():
    def pair(start, end):
        return [(_NOW + timedelta(hours=h)).isoformat() for h in (start, end)]

    state = reserve.ReserveState(guest_stays=[pair(-30, -2), pair(50, 90), pair(-1, 20)])
    assert state.guest_stay(_NOW)[0] == _NOW - timedelta(hours=1)
    later = _NOW + timedelta(hours=20)
    assert state.guest_stay(later)[0] == _NOW + timedelta(hours=50)
    assert state.guest_stay(_NOW + timedelta(hours=90)) is None

    restored = reserve.ReserveState.from_dict(asdict(state))
    assert restored.guest_stays == state.guest_stays


@pytest.mark.parametrize("stays", [None, "x", [["2026-12-30"]], [["a", "b"]], [[1, 2]]])
def test_unreadable_saved_stays_leave_the_rest_alone(stays):
    state = reserve.ReserveState(water_entity="sensor.water")
    state.observe(_NOW, 60, 0.4)
    restored = reserve.ReserveState.from_dict({**asdict(state), "guest_stays": stays})
    assert restored.guest_stays == []
    assert restored.profile == state.profile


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


def test_shadow_blends_without_changing_live_forecast():
    state = reserve.ReserveState()
    state.observe(_NOW, 60, 0.2)
    before = _forecast(state)
    rates, coverage = reserve.calibrated_profile(state, _NOW, 8.4, 0.1)
    assert sum(rates) == pytest.approx(6)
    assert rates[15] > rates[16] and 0 < coverage < 1
    assert _forecast(state) == before
    new = _forecast(state, shadow_rates=rates)
    assert new["losses"][-1]["kwh"] == pytest.approx(25.2)
    assert _forecast(state, shadow_rates=rates, away=True)["losses"][-1]["kwh"] == 7.2


def test_forward_shadow_compares_matching_horizons():
    metrics = importlib.import_module(f"{_PACKAGE}.evaluation")
    saved = {}
    for step in range(13):
        now = _NOW + timedelta(hours=step * 6)
        forecast = _forecast(local_now=now)
        metrics.track_losses(saved, now, forecast, forecast, 100 + step * 1.8, 4, 0)
    assert saved["scores"]["72"][0] == pytest.approx([0.0, 0.0])
    assert len(saved["scores"]["6"]) == 12
    assert all(len(q["pending"]) <= 5 for q in saved["origins"])


def test_evidence_threshold_and_no_legacy_promotion():
    ev = importlib.import_module(f"{_PACKAGE}.evaluation")
    rows = [
        dict(
            date=str(i),
            forward=True,
            data_quality=True,
            clean_cycle=True,
            predicted_kwh=7,
            demand_kwh=6,
            candidates={"current": 7, "trial": 6},
        )
        for i in range(30)
    ]
    assert not ev.backtest(rows[:-1])["trial"]["ready_for_review"]
    assert ev.backtest(rows)["trial"]["ready_for_review"]
    assert not ev.backtest(rows, forward_only=False)["trial"]["ready_for_review"]
    rows[-1]["clean_cycle"] = False
    assert ev.backtest(rows)["trial"]["candidate"]["n"] == 29
    assert ev.restore_validation({"origins": [None], "scores": {"6": [[1, 2], ["bad"]]}})[
        "scores"
    ] == {"6": [[1, 2]]}
