"""Unit tests for the pure tank state-of-charge model (no Home Assistant).

Loaded standalone via ``importlib`` so these run without importing the HA-bound
package. Mirrors the loader in ``test_predictor.py``.
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import sys
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

_PATH = (
    pathlib.Path(__file__).resolve().parents[1]
    / "custom_components"
    / "load_need_predictor"
    / "tank_model.py"
)
_spec = importlib.util.spec_from_file_location("lnp_tank_model", _PATH)
tank = importlib.util.module_from_spec(_spec)
sys.modules["lnp_tank_model"] = tank
_spec.loader.exec_module(tank)

TankParams = tank.TankParams
TankState = tank.TankState
TickInputs = tank.TickInputs

PARAMS = TankParams(volume_l=300.0, setpoint_c=75.0, cold_in_c=12.0)
CAP = tank.capacity_kwh(300.0, 75.0, 12.0)
K = tank.KWH_PER_LITER_KELVIN

# All tick timestamps hang off one base instant so multi-tick sequences read as
# "+n minutes" instead of hand-written ISO strings.
_T0 = datetime.fromisoformat("2026-07-16T10:00:00+03:00")


def _iso(minutes: float = 0.0) -> str:
    return (_T0 + timedelta(minutes=minutes)).isoformat()


def _state(deficit_kwh: float = 10.0, **over) -> TankState:
    return TankState(deficit_kwh=deficit_kwh, **over)


def _inputs(**over) -> TickInputs:
    base = dict(
        now_iso="2026-07-16T10:00:00+03:00",
        elapsed_s=60.0,
        energy_counter_kwh=None,
        water_counter_l=None,
        contactor_on=None,
        heating_on=None,
        contactor_on_for_s=None,
        heating_off_for_s=None,
        people_home=1,
        e_base=3.0,
        e_draw_per_person=2.2,
        empty_house_factor=0.4,
        rated_power_kw=None,
        local_hour=None,
    )
    base.update(over)
    return TickInputs(**base)


# ── capacity_kwh ──────────────────────────────────────────────────────────────


def test_capacity_matches_heat_time_crosscheck():
    # 300 L, 75 °C setpoint, 12 °C inlet → ~22 kWh (the user's 7–8 h × 3 kW check).
    assert tank.capacity_kwh(300.0, 75.0, 12.0) == pytest.approx(22.0, abs=0.05)
    assert tank.capacity_kwh(300.0, 75.0, 12.0) == pytest.approx(300 * (4.186 / 3600) * 63)


def test_capacity_lower_setpoint():
    # 75 / 22 → ΔT 53 K ≈ 18.49 kWh.
    assert tank.capacity_kwh(300.0, 75.0, 22.0) == pytest.approx(18.49, abs=0.02)


def test_capacity_delta_t_floored():
    # Inverted config (cold ≥ setpoint) → ΔT floored at 1 K, never zero/negative.
    assert tank.capacity_kwh(300.0, 20.0, 25.0) == pytest.approx(300 * K * 1.0)


# ── soc ───────────────────────────────────────────────────────────────────────


def test_soc_clamps_and_midpoint():
    assert tank.soc(0.0, 22.0) == 1.0
    assert tank.soc(22.0, 22.0) == 0.0
    assert tank.soc(11.0, 22.0) == pytest.approx(0.5)
    assert tank.soc(30.0, 22.0) == 0.0  # over-empty clamps to 0
    assert tank.soc(-5.0, 22.0) == 1.0  # over-full clamps to 1


def test_soc_nonpositive_capacity_guard():
    assert tank.soc(5.0, 0.0) == 0.0
    assert tank.soc(5.0, -1.0) == 0.0


# ── initial_state ─────────────────────────────────────────────────────────────


def test_initial_state_half_full_uncalibrated():
    st = tank.initial_state(CAP)
    assert st.deficit_kwh == pytest.approx(0.5 * CAP)
    assert tank.soc(st.deficit_kwh, CAP) == pytest.approx(0.5)
    assert st.calibrated is False
    assert st.hot_fraction == tank.SEED_HOT_FRACTION
    assert st.standby_w == tank.SEED_STANDBY_W
    assert st.boost_armed is True
    assert st.version == "v2"


def test_initial_state_v2_seeds():
    st = tank.initial_state(CAP)
    # No profile yet ⇒ profile_of() falls back to the flat seeded hot fraction.
    assert st.hot_fraction_profile == ()
    assert st.hysteresis_kwh == tank.SEED_HYSTERESIS_KWH
    assert st.residual_ratio == tank.SEED_RESIDUAL_RATIO
    # None (not 0.0) means "the learning ledger starts at the deficit".
    assert st.cycle_unclamped_kwh is None
    assert st.cycle_relax_kwh == 0.0
    assert st.cycle_gross_kwh == 0.0
    assert st.cycle_hot_liters_by_bucket == (0.0,) * tank.N_DAYPARTS
    assert st.led_kwh_since_counter == 0.0


# ── counter_delta ─────────────────────────────────────────────────────────────


def test_counter_delta_normal():
    assert tank.counter_delta(100.0, 150.0) == (50.0, 150.0)


def test_counter_delta_none_reading_keeps_baseline():
    assert tank.counter_delta(100.0, None) == (0.0, 100.0)


def test_counter_delta_none_baseline_adopts_reading():
    assert tank.counter_delta(None, 100.0) == (0.0, 100.0)


def test_counter_delta_reset_rebaselines():
    # A *large* decrease (counter reset / meter swap) → no delta, re-baseline.
    assert tank.counter_delta(150.0, 100.0) == (0.0, 100.0)


def test_counter_delta_small_rollback_keeps_baseline():
    # Restore-after-restart: powercalc re-published an older value 0.5 kWh back.
    # Below the tolerance ⇒ keep the baseline, so nothing is lost or doubled.
    assert tank.counter_delta(7961.55, 7961.05) == (0.0, 7961.55)
    # Catching back up to the old baseline still yields no delta…
    assert tank.counter_delta(7961.55, 7961.55) == (0.0, 7961.55)
    # …and only genuine progress past it counts.
    assert tank.counter_delta(7961.55, 7962.05) == (pytest.approx(0.5), 7962.05)


def test_counter_delta_rollback_tolerance_boundary():
    # Exactly at the tolerance is a reset (strict <), just below it a rollback.
    assert tank.counter_delta(100.0, 99.0) == (0.0, 99.0)
    assert tank.counter_delta(100.0, 99.01) == (0.0, 100.0)
    # …and the tolerance is overridable (the water meter uses litres).
    assert tank.counter_delta(100.0, 95.0, rollback_tol=10.0) == (0.0, 100.0)


def test_counter_delta_gap_recovery_is_lossless():
    # A big cumulative jump across a restart gap is the honest delta.
    assert tank.counter_delta(1000.0, 1042.0) == (42.0, 1042.0)


# ── water_delta ───────────────────────────────────────────────────────────────


def test_water_delta_normal():
    assert tank.water_delta(1000.0, 1010.0, 10.0) == (10.0, 1010.0)


def test_water_delta_negative_is_misread():
    assert tank.water_delta(1000.0, 990.0, 10.0) == (None, 990.0)


def test_water_delta_too_fast_over_short_span():
    # 100 L in 2 min ⇒ 50 L/min > 30 L/min cap → misread, re-baseline.
    assert tank.water_delta(1000.0, 1100.0, 2.0) == (None, 1100.0)


def test_water_delta_same_delta_over_long_restart_span_passes():
    # The identical 100 L delta accumulated over an 8 h gap is plausible → passes.
    assert tank.water_delta(1000.0, 1100.0, 480.0) == (100.0, 1100.0)


def test_water_delta_none_reading_keeps_baseline():
    assert tank.water_delta(1000.0, None, 10.0) == (None, 1000.0)


def test_water_delta_none_baseline_adopts_reading():
    assert tank.water_delta(None, 1000.0, 10.0) == (None, 1000.0)


# ── hot_attributable_liters ───────────────────────────────────────────────────


def test_hot_attributable_shower_rate_passes():
    # 40 L over 10 min = 4 L/min ≤ 8 L/min cap → untouched.
    assert tank.hot_attributable_liters(40.0, 10.0) == 40.0


def test_hot_attributable_garden_hose_rate_caps():
    # 200 L over 10 min → capped at 8 × 10 = 80 L (excess is cold-only).
    assert tank.hot_attributable_liters(200.0, 10.0) == 80.0


def test_hot_attributable_span_floored():
    # Zero span still allows a 1-minute window of hot flow.
    assert tank.hot_attributable_liters(5.0, 0.0) == 5.0
    assert tank.hot_attributable_liters(20.0, 0.0) == 8.0


# ── draw_kwh_from_liters ──────────────────────────────────────────────────────


def test_draw_kwh_from_liters():
    # 100 L × 0.25 hot × 63 K × c.
    assert tank.draw_kwh_from_liters(100.0, 0.25, 75.0, 12.0) == pytest.approx(
        100.0 * 0.25 * 63.0 * K
    )


def test_draw_kwh_from_liters_delta_t_floored():
    assert tank.draw_kwh_from_liters(100.0, 0.25, 20.0, 25.0) == pytest.approx(
        100.0 * 0.25 * 1.0 * K
    )


# ── fallback_draw_kwh ─────────────────────────────────────────────────────────


def test_fallback_draw_people_none_assumes_one():
    # people None → 1 present: 1×(3.0 + 2.2) − 1.68 standby = 3.52 kWh/day.
    assert tank.fallback_draw_kwh(3.0, 2.2, 0.4, None, 70.0, 1440.0) == pytest.approx(3.52)


def test_fallback_draw_empty_house_uses_factor():
    # Nobody home → base scaled by 0.4 (10 high enough to survive the standby sub).
    daily = 0.4 * 10.0 - 70.0 * 24.0 / 1000.0
    assert tank.fallback_draw_kwh(10.0, 2.2, 0.4, 0, 70.0, 1440.0) == pytest.approx(daily)


def test_fallback_draw_floored_at_zero():
    # Empty house at the seeds → 0.4×3.0 − 1.68 < 0 → floored to 0.
    assert tank.fallback_draw_kwh(3.0, 2.2, 0.4, 0, 70.0, 1440.0) == 0.0


def test_fallback_draw_prorated_to_elapsed():
    full = tank.fallback_draw_kwh(3.0, 2.2, 0.4, 1, 70.0, 1440.0)
    hour = tank.fallback_draw_kwh(3.0, 2.2, 0.4, 1, 70.0, 60.0)
    assert hour == pytest.approx(full / 24.0)


# ── standby_kwh ───────────────────────────────────────────────────────────────


def test_standby_kwh():
    assert tank.standby_kwh(70.0, 1440.0) == pytest.approx(1.68)
    assert tank.standby_kwh(70.0, 60.0) == pytest.approx(0.07)


# ── daypart_bucket / profile_of ───────────────────────────────────────────────


def test_daypart_bucket_boundaries():
    # DAYPART_BOUNDS = night [0,6), morning [6,11), day [11,17), evening [17,24).
    assert [tank.daypart_bucket(h) for h in (0, 5)] == [0, 0]
    assert [tank.daypart_bucket(h) for h in (6, 10)] == [1, 1]
    assert [tank.daypart_bucket(h) for h in (11, 16)] == [2, 2]
    assert [tank.daypart_bucket(h) for h in (17, 23)] == [3, 3]


def test_daypart_bucket_wraps_out_of_range_hours():
    assert tank.daypart_bucket(24) == 0  # 00:00
    assert tank.daypart_bucket(30) == 1  # 06:00
    assert tank.daypart_bucket(-1) == 3  # 23:00


def test_profile_of_empty_profile_is_flat_hot_fraction():
    st = _state(hot_fraction=0.31)
    assert tank.profile_of(st) == (0.31,) * tank.N_DAYPARTS


def test_profile_of_returns_stored_profile():
    profile = (0.2, 0.15, 0.18, 0.3)
    assert tank.profile_of(_state(hot_fraction_profile=profile)) == profile


def test_profile_of_wrong_length_falls_back_to_flat():
    st = _state(hot_fraction=0.22, hot_fraction_profile=(0.4, 0.4))
    assert tank.profile_of(st) == (0.22,) * tank.N_DAYPARTS


# ── post_trip_relax_kwh ───────────────────────────────────────────────────────


def test_post_trip_relax_first_hour():
    # τ = 45 min: over the first hour the tank has given up 1 − e^(−60/45) of the
    # hysteresis band.
    assert tank.post_trip_relax_kwh(0.8, 0.0, 1.0) == pytest.approx(
        0.8 * (1.0 - math.exp(-60.0 / 45.0))
    )


def test_post_trip_relax_sums_to_hysteresis_over_long_interval():
    assert tank.post_trip_relax_kwh(0.8, 0.0, 24.0) == pytest.approx(0.8, abs=1e-6)


def test_post_trip_relax_is_additive_across_ticks():
    # Summing per-tick increments must equal one long interval (telescoping).
    total = sum(tank.post_trip_relax_kwh(0.8, t / 60.0, (t + 1) / 60.0) for t in range(60))
    assert total == pytest.approx(tank.post_trip_relax_kwh(0.8, 0.0, 1.0))


def test_post_trip_relax_zero_for_nonpositive_interval():
    assert tank.post_trip_relax_kwh(0.8, 1.0, 1.0) == 0.0
    assert tank.post_trip_relax_kwh(0.8, 2.0, 1.0) == 0.0


def test_post_trip_relax_negative_start_floored():
    assert tank.post_trip_relax_kwh(0.8, -1.0, 1.0) == pytest.approx(
        tank.post_trip_relax_kwh(0.8, 0.0, 1.0)
    )


# ── display_deficit_kwh / uncertainty_kwh (the saturation curve) ─────────────


def test_display_deficit_identity_above_sigma():
    assert tank.display_deficit_kwh(1.0, 0.5) == 1.0
    assert tank.display_deficit_kwh(0.5, 0.5) == 0.5


def test_display_deficit_continuous_and_slope_one_at_sigma():
    sigma = 0.5
    h = 1e-7
    # Value: the two branches meet at u = σ.
    assert tank.display_deficit_kwh(sigma - h, sigma) == pytest.approx(sigma, abs=1e-6)
    # Slope: the curved branch arrives at the kink with derivative 1 (C¹).
    left = (tank.display_deficit_kwh(sigma, sigma) - tank.display_deficit_kwh(sigma - h, sigma)) / h
    assert left == pytest.approx(1.0, abs=1e-4)


def test_display_deficit_positive_and_decreasing_past_full():
    sigma = 0.5
    values = [tank.display_deficit_kwh(u, sigma) for u in (0.0, -1.0, -10.0, -1000.0)]
    assert all(v > 0.0 for v in values)
    assert values == sorted(values, reverse=True)
    # 1/|u| tail: σ² / (2σ − u).
    assert tank.display_deficit_kwh(-1.0, 0.5) == pytest.approx(0.25 / 2.0)


def test_display_deficit_sigma_floored():
    # σ below SIGMA_MIN_KWH is lifted to it, so the curve never divides by ~0.
    assert tank.display_deficit_kwh(-1.0, 0.0) == pytest.approx(
        tank.display_deficit_kwh(-1.0, tank.SIGMA_MIN_KWH)
    )
    assert tank.display_deficit_kwh(-1.0, 0.0) == pytest.approx(0.05**2 / (0.1 + 1.0))


def test_uncertainty_kwh_scales_with_flow_and_floors():
    assert tank.uncertainty_kwh(0.15, 10.0) == pytest.approx(1.5)
    assert tank.uncertainty_kwh(0.15, 0.1) == tank.SIGMA_MIN_KWH  # 0.015 → floored
    assert tank.uncertainty_kwh(0.15, 0.0) == tank.SIGMA_MIN_KWH
    assert tank.uncertainty_kwh(0.5, -3.0) == tank.SIGMA_MIN_KWH  # negative gross guarded


# ── should_anchor (truth table) ───────────────────────────────────────────────


def test_should_anchor_all_conditions_met():
    assert tank.should_anchor(True, False, 120.0, 60.0) is True


def test_should_anchor_contactor_duration_boundary():
    assert tank.should_anchor(True, False, 119.0, 60.0) is False
    assert tank.should_anchor(True, False, 120.0, 60.0) is True


def test_should_anchor_heating_off_duration_boundary():
    assert tank.should_anchor(True, False, 120.0, 59.0) is False
    assert tank.should_anchor(True, False, 120.0, 60.0) is True


def test_should_anchor_contactor_off():
    assert tank.should_anchor(False, False, 120.0, 60.0) is False


def test_should_anchor_element_still_heating():
    assert tank.should_anchor(True, True, 120.0, 60.0) is False


def test_should_anchor_none_states_fail_closed():
    assert tank.should_anchor(None, False, 120.0, 60.0) is False
    assert tank.should_anchor(True, None, 120.0, 60.0) is False


def test_should_anchor_none_durations_fail_closed():
    assert tank.should_anchor(True, False, None, 60.0) is False
    assert tank.should_anchor(True, False, 120.0, None) is False


# ── latch_holds (truth table) ─────────────────────────────────────────────────


def test_latch_holds_requires_an_existing_latch():
    assert tank.latch_holds(False, True, False) is False
    assert tank.latch_holds(False, None, None) is False


def test_latch_holds_while_commanded_on_and_idle():
    assert tank.latch_holds(True, True, False) is True


def test_latch_holds_through_unknown_states():
    # Unlike should_anchor, the latch fails *open*: an unavailable blip must not
    # drop it (it only dedupes the transition).
    assert tank.latch_holds(True, None, None) is True
    assert tank.latch_holds(True, None, False) is True
    assert tank.latch_holds(True, True, None) is True


def test_latch_releases_on_definite_heating_or_contactor_off():
    assert tank.latch_holds(True, True, True) is False
    assert tank.latch_holds(True, False, False) is False
    assert tank.latch_holds(True, None, True) is False
    assert tank.latch_holds(True, False, None) is False


# ── apply_tick: integrating deficit ───────────────────────────────────────────


def test_apply_tick_energy_in_shrinks_deficit():
    st = _state(
        deficit_kwh=10.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso="2026-07-16T09:00:00+03:00",
        calibrated=True,
    )
    # 60 min, 2 kWh in, zero water draw → deficit − 2 + standby(0.07).
    inp = _inputs(elapsed_s=3600.0, energy_counter_kwh=102.0, water_counter_l=500.0)
    res = tank.apply_tick(st, PARAMS, inp)
    assert res.draw_source == "meter"
    assert res.energy_in_kwh == pytest.approx(2.0)
    assert res.draw_kwh == 0.0
    assert res.standby_kwh == pytest.approx(0.07)
    assert res.state.deficit_kwh == pytest.approx(10.0 + 0.07 - 2.0)
    # The learning ledger starts from the deficit when it was still None.
    assert res.state.cycle_unclamped_kwh == pytest.approx(10.0 + 0.07 - 2.0)


def test_apply_tick_draw_and_standby_grow_deficit():
    st = _state(
        deficit_kwh=5.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso="2026-07-16T09:00:00+03:00",
        calibrated=True,
    )
    # 60 L over 60 min (span from 09:00), no energy in.
    inp = _inputs(elapsed_s=3600.0, energy_counter_kwh=100.0, water_counter_l=560.0)
    res = tank.apply_tick(st, PARAMS, inp)
    draw = tank.draw_kwh_from_liters(60.0, 0.25, 75.0, 12.0)
    assert res.draw_source == "meter"
    assert res.draw_kwh == pytest.approx(draw)
    assert res.state.deficit_kwh == pytest.approx(5.0 + draw + 0.07)


def test_apply_tick_deficit_clamped_to_zero():
    # No water baseline on the state + no reading → fallback, but energy_in dominates.
    st = _state(deficit_kwh=1.0, energy_baseline_kwh=100.0, calibrated=True, standby_w=0.0)
    inp = _inputs(elapsed_s=3600.0, energy_counter_kwh=105.0)  # 5 kWh in ≫ deficit
    res = tank.apply_tick(st, PARAMS, inp)
    # Control ledger clamps at "full"…
    assert res.state.deficit_kwh == 0.0
    # …while the learning ledger keeps the overshoot (it *is* the information).
    assert res.state.cycle_unclamped_kwh < 0.0
    # The display saturates toward 100 % but only an anchor shows exactly full.
    assert res.soc < 1.0
    assert res.soc > 0.999
    assert res.anchored is False


def test_apply_tick_deficit_clamped_to_capacity():
    st = _state(
        deficit_kwh=CAP - 0.1,
        energy_baseline_kwh=100.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T09:00:00+03:00",
        calibrated=True,
    )
    # A huge draw would overflow the deficit → clamped at capacity (SoC 0).
    inp = _inputs(elapsed_s=3600.0, energy_counter_kwh=100.0, water_counter_l=2000.0)
    res = tank.apply_tick(st, PARAMS, inp)
    assert res.state.deficit_kwh == pytest.approx(CAP)
    assert res.state.cycle_unclamped_kwh == pytest.approx(CAP)  # unclamped ledger too
    assert res.deficit_shown_kwh == pytest.approx(CAP)
    assert res.soc == 0.0


def test_apply_tick_draw_uses_the_daypart_hot_fraction():
    profile = (0.8, 0.1, 0.1, 0.1)
    st = _state(
        deficit_kwh=5.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T09:00:00+03:00",
        calibrated=True,
        standby_w=0.0,
        hot_fraction_profile=profile,
    )
    inp = _inputs(
        elapsed_s=3600.0,
        energy_counter_kwh=100.0,
        water_counter_l=1060.0,  # 60 L over the 60 min span
        local_hour=3,  # night bucket → 0.8
    )
    res = tank.apply_tick(st, PARAMS, inp)
    assert res.draw_kwh == pytest.approx(tank.draw_kwh_from_liters(60.0, 0.8, 75.0, 12.0))
    # …and the litres land in that bucket so the learner attributes them there.
    assert res.state.cycle_hot_liters_by_bucket == pytest.approx((60.0, 0.0, 0.0, 0.0))


def test_apply_tick_daypart_defaults_to_now_iso_hour():
    profile = (0.1, 0.1, 0.1, 0.8)
    st = _state(
        deficit_kwh=5.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T19:00:00+03:00",
        calibrated=True,
        standby_w=0.0,
        hot_fraction_profile=profile,
    )
    inp = _inputs(
        now_iso="2026-07-16T20:00:00+03:00",  # evening bucket → 0.8
        elapsed_s=3600.0,
        energy_counter_kwh=100.0,
        water_counter_l=1060.0,
    )
    res = tank.apply_tick(st, PARAMS, inp)
    assert res.draw_kwh == pytest.approx(tank.draw_kwh_from_liters(60.0, 0.8, 75.0, 12.0))
    assert res.state.cycle_hot_liters_by_bucket == pytest.approx((0.0, 0.0, 0.0, 60.0))


# ── apply_tick: LED smoothing between counter steps ──────────────────────────


def test_led_smoothing_grows_while_heating_and_lifts_soc():
    st = _state(
        deficit_kwh=0.5,
        cycle_unclamped_kwh=0.5,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-60),
        calibrated=True,
        standby_w=0.0,
    )
    socs = []
    for tick in range(1, 6):
        res = tank.apply_tick(
            st,
            PARAMS,
            _inputs(
                now_iso=_iso(tick),
                energy_counter_kwh=100.0,  # counter stalled between its 0.5 kWh steps
                water_counter_l=500.0,
                heating_on=True,
                heating_off_for_s=600.0,
                rated_power_kw=3.0,
            ),
        )
        st = res.state
        socs.append(res.soc)
        # 3 kW × 60 s = 0.05 kWh per tick.
        assert st.led_kwh_since_counter == pytest.approx(0.05 * tick)
    assert socs == sorted(socs)
    assert socs[0] < socs[-1]
    # The authoritative ledger is untouched by the display smoothing.
    assert st.cycle_unclamped_kwh == pytest.approx(0.5)


def test_led_smoothing_resets_when_the_counter_steps():
    st = _state(
        deficit_kwh=0.5,
        cycle_unclamped_kwh=0.5,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-60),
        calibrated=True,
        standby_w=0.0,
        led_kwh_since_counter=0.4,
    )
    res = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso=_iso(1),
            energy_counter_kwh=100.5,  # the counter finally moves
            water_counter_l=500.0,
            heating_on=True,
            heating_off_for_s=600.0,
            rated_power_kw=3.0,
        ),
    )
    assert res.energy_in_kwh == pytest.approx(0.5)
    assert res.state.led_kwh_since_counter == 0.0


def test_led_smoothing_capped():
    st = _state(
        deficit_kwh=5.0,
        cycle_unclamped_kwh=5.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-60),
        calibrated=True,
        standby_w=0.0,
    )
    for tick in range(1, 31):
        st = tank.apply_tick(
            st,
            PARAMS,
            _inputs(
                now_iso=_iso(tick),
                energy_counter_kwh=100.0,
                water_counter_l=500.0,
                heating_on=True,
                heating_off_for_s=600.0,
                rated_power_kw=3.0,
            ),
        ).state
    # 30 × 0.05 = 1.5 kWh of on-time, but a stalled counter can't run it away.
    assert st.led_kwh_since_counter == tank.LED_SMOOTHING_CAP_KWH


def test_led_smoothing_needs_heating_and_a_rated_power():
    for heating_on, rated in ((False, 3.0), (None, 3.0), (True, None)):
        st = _state(
            deficit_kwh=0.5,
            cycle_unclamped_kwh=0.5,
            energy_baseline_kwh=100.0,
            water_baseline_l=500.0,
            water_baseline_iso=_iso(-60),
            calibrated=True,
            standby_w=0.0,
        )
        res = tank.apply_tick(
            st,
            PARAMS,
            _inputs(
                now_iso=_iso(1),
                energy_counter_kwh=100.0,
                water_counter_l=500.0,
                heating_on=heating_on,
                heating_off_for_s=600.0,
                rated_power_kw=rated,
            ),
        )
        assert res.state.led_kwh_since_counter == 0.0


# ── apply_tick: never 100 % while heating (soft saturation) ──────────────────


def test_heating_never_reads_full_but_creeps_toward_it():
    # The balance runs past "full" while the element is still on: the % must creep
    # up monotonically and never reach exactly 100 without an anchor.
    st = _state(
        deficit_kwh=0.3,
        cycle_unclamped_kwh=0.3,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-60),
        calibrated=True,
        standby_w=0.0,
    )
    counter = 100.0
    socs = []
    for tick in range(1, 11):
        counter += 0.05  # 3 kW × 60 s
        res = tank.apply_tick(
            st,
            PARAMS,
            _inputs(
                now_iso=_iso(tick),
                energy_counter_kwh=counter,
                water_counter_l=500.0,
                contactor_on=True,
                heating_on=True,
                contactor_on_for_s=1800.0,
                heating_off_for_s=1800.0,
                rated_power_kw=3.0,
            ),
        )
        st = res.state
        socs.append(res.soc)
        assert res.anchored is False
        assert res.soc < 1.0
        assert res.deficit_shown_kwh > 0.0
    assert socs == sorted(socs)  # monotone non-decreasing
    assert socs[-1] > 0.99
    # The control ledger has long since clamped to "full" — the display has not.
    assert st.deficit_kwh == 0.0
    assert st.cycle_unclamped_kwh < 0.0


def test_no_soc_drop_when_the_element_restarts_after_a_trip():
    anchored = tank.apply_tick(
        _state(
            deficit_kwh=6.0,
            energy_baseline_kwh=100.0,
            water_baseline_l=500.0,
            water_baseline_iso=_iso(-10),
            calibrated=True,
            standby_w=0.0,
        ),
        PARAMS,
        _inputs(
            now_iso=_iso(0),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=600.0,
            heating_off_for_s=300.0,
            rated_power_kw=3.0,
        ),
    )
    assert anchored.soc == 1.0
    # The element re-engages. Whether the energy counter has stepped yet or the LED
    # smoothing is standing in, the % must not lurch downward.
    for counter in (100.0, 100.5):
        res = tank.apply_tick(
            anchored.state,
            PARAMS,
            _inputs(
                now_iso=_iso(1),
                energy_counter_kwh=counter,
                water_counter_l=500.0,
                contactor_on=True,
                heating_on=True,
                contactor_on_for_s=660.0,
                heating_off_for_s=1.0,
                rated_power_kw=3.0,
            ),
        )
        assert res.anchored is False
        assert res.latched is False  # definite "heating" releases the latch
        assert anchored.soc - res.soc < 0.005  # < 0.5 percentage points


def test_soc_full_only_on_the_anchor_tick_then_relaxes_while_latched():
    st = _state(
        deficit_kwh=6.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-10),
        calibrated=True,
        standby_w=0.0,
    )
    first = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso=_iso(0),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=600.0,
            heating_off_for_s=300.0,
        ),
    )
    assert first.anchored is True
    assert first.soc == 1.0
    assert first.deficit_shown_kwh == 0.0
    assert first.uncertainty_kwh == tank.SIGMA_MIN_KWH
    socs = [first.soc]
    state = first.state
    for tick in range(1, 4):
        res = tank.apply_tick(
            state,
            PARAMS,
            _inputs(
                now_iso=_iso(tick),
                energy_counter_kwh=100.0,
                water_counter_l=500.0,
                contactor_on=True,
                heating_on=False,
                contactor_on_for_s=600.0 + tick * 60.0,
                heating_off_for_s=300.0 + tick * 60.0,
            ),
        )
        assert res.anchored is False  # the latch dedupes the transition
        assert res.latched is True
        state = res.state
        socs.append(res.soc)
    assert socs[1] < 1.0  # post-trip relaxation pulls it off 100 immediately
    assert socs == sorted(socs, reverse=True)  # …and keeps pulling
    # The relaxation the ticks accrued is exactly the closed-form increment.
    assert state.cycle_relax_kwh == pytest.approx(
        tank.post_trip_relax_kwh(tank.SEED_HYSTERESIS_KWH, 0.0, 3.0 / 60.0)
    )
    assert state.deficit_kwh == pytest.approx(state.cycle_relax_kwh)


# ── apply_tick: anchor transition + latch ─────────────────────────────────────


def test_apply_tick_first_anchor_resets_calibrates_latches_no_learn():
    st = _state(deficit_kwh=10.0, energy_baseline_kwh=100.0, calibrated=False)
    inp = _inputs(
        energy_counter_kwh=100.0,
        contactor_on=True,
        heating_on=False,
        contactor_on_for_s=120.0,
        heating_off_for_s=60.0,
    )
    res = tank.apply_tick(st, PARAMS, inp)
    assert res.anchored is True
    assert res.latched is True
    assert res.state.deficit_kwh == 0.0
    assert res.state.cycle_unclamped_kwh == 0.0
    assert res.state.cycle_relax_kwh == 0.0
    assert res.state.calibrated is True
    assert res.state.anchor_latched is True
    assert res.soc == 1.0
    assert res.deficit_shown_kwh == 0.0
    # First anchor never learns — params stay at the seeds.
    assert res.state.hot_fraction == tank.SEED_HOT_FRACTION
    assert res.state.standby_w == tank.SEED_STANDBY_W
    assert res.state.hysteresis_kwh == tank.SEED_HYSTERESIS_KWH
    assert res.state.residual_ratio == tank.SEED_RESIDUAL_RATIO
    # A fresh cycle opens at the anchor.
    assert res.state.last_anchor_iso == inp.now_iso
    assert res.state.cycle_start_iso == inp.now_iso
    assert res.state.cycle_liters == 0.0
    assert res.state.cycle_energy_in_kwh == 0.0
    assert res.state.cycle_gross_kwh == 0.0
    assert res.state.cycle_hot_liters_by_bucket == (0.0,) * tank.N_DAYPARTS


def test_apply_tick_consecutive_anchor_holds_no_relearn_then_latch_clears():
    # Enter the anchor.
    st = _state(
        deficit_kwh=8.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-10),
        calibrated=False,
    )
    first = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso=_iso(0),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=120.0,
            heating_off_for_s=60.0,
        ),
    )
    assert first.anchored is True
    # A second still-anchored tick is *not* a new transition (the latch dedupes),
    # must not re-learn, and keeps integrating: standby + relaxation accrue so the
    # tank drifts off 100 instead of being pinned there.
    second = tank.apply_tick(
        first.state,
        PARAMS,
        _inputs(
            now_iso=_iso(5),
            elapsed_s=300.0,
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=420.0,
            heating_off_for_s=360.0,
        ),
    )
    assert second.anchored is False
    assert second.latched is True
    assert second.state.deficit_kwh > 0.0
    assert second.state.hot_fraction == first.state.hot_fraction
    assert second.state.standby_w == first.state.standby_w
    assert second.state.hysteresis_kwh == first.state.hysteresis_kwh
    # The cycle is *not* restarted on every latched tick.
    assert second.state.cycle_start_iso == first.state.cycle_start_iso
    assert second.state.last_anchor_iso == first.state.last_anchor_iso
    # Heating resumes (element on) → not an anchor → latch clears.
    third = tank.apply_tick(
        second.state,
        PARAMS,
        _inputs(
            now_iso=_iso(10),
            elapsed_s=300.0,
            energy_counter_kwh=102.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=True,
            contactor_on_for_s=720.0,
            heating_off_for_s=0.0,
        ),
    )
    assert third.anchored is False
    assert third.latched is False
    assert third.state.anchor_latched is False


def test_latch_survives_unknown_blip_without_a_second_anchor():
    st = _state(
        deficit_kwh=6.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-10),
        calibrated=True,
    )
    first = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso=_iso(0),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=600.0,
            heating_off_for_s=300.0,
        ),
    )
    assert first.anchored is True
    # A 1-second `unavailable` blip on both entities.
    blip = tank.apply_tick(
        first.state,
        PARAMS,
        _inputs(
            now_iso=_iso(1.0 / 60.0),
            elapsed_s=1.0,
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=None,
            heating_on=None,
        ),
    )
    assert blip.anchored is False
    assert blip.latched is True
    assert blip.state.last_anchor_iso == first.state.last_anchor_iso
    # Back to commanded-on-but-idle, now with freshly-reset short durations: still
    # the same trip, so no second anchor and no second learn.
    back = tank.apply_tick(
        blip.state,
        PARAMS,
        _inputs(
            now_iso=_iso(1),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=1.0,
            heating_off_for_s=1.0,
        ),
    )
    assert back.anchored is False
    assert back.latched is True
    assert back.state.last_anchor_iso == first.state.last_anchor_iso


def test_latch_releases_on_contactor_off_then_a_new_anchor_fires():
    st = _state(
        deficit_kwh=6.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=500.0,
        water_baseline_iso=_iso(-10),
        calibrated=True,
    )
    first = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso=_iso(0),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=600.0,
            heating_off_for_s=300.0,
        ),
    )
    # Slot ends: the contactor drops → the latch releases.
    released = tank.apply_tick(
        first.state,
        PARAMS,
        _inputs(
            now_iso=_iso(1),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=False,
            heating_on=False,
            contactor_on_for_s=0.0,
            heating_off_for_s=360.0,
        ),
    )
    assert released.latched is False
    assert released.anchored is False
    # A new observed heating run can open a fresh anchor after the latch drops.
    heating = tank.apply_tick(
        released.state,
        PARAMS,
        _inputs(now_iso=_iso(195), contactor_on=True, heating_on=True),
    )
    again = tank.apply_tick(
        heating.state,
        PARAMS,
        _inputs(
            now_iso=_iso(200),
            energy_counter_kwh=100.0,
            water_counter_l=500.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=600.0,
            heating_off_for_s=300.0,
        ),
    )
    assert again.anchored is True
    assert again.latched is True
    assert again.state.last_anchor_iso == _iso(200)


def test_apply_tick_second_anchor_learns_hot_fraction_on_clean_cycle():
    # A calibrated, clean 10 h cycle whose litres all landed in the evening bucket
    # and which trips with a +1 kWh unclamped residual (the model over-estimated
    # the draw) → that bucket's hot fraction must come *down*.
    st = _state(
        deficit_kwh=6.0,
        cycle_unclamped_kwh=1.0,
        calibrated=True,
        cycle_clean=True,
        cycle_liters=100.0,
        cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 100.0),
        cycle_gross_kwh=10.0,
        cycle_start_iso="2026-07-16T00:00:00+03:00",
        energy_baseline_kwh=200.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T09:50:00+03:00",
        standby_w=0.0,
        hot_fraction=0.25,
    )
    inp = _inputs(
        now_iso=_iso(0),
        elapsed_s=600.0,
        energy_counter_kwh=200.0,  # 0 delta this tick
        water_counter_l=1000.0,  # 0 delta this tick
        contactor_on=True,
        heating_on=False,
        contactor_on_for_s=200.0,
        heating_off_for_s=120.0,
    )
    res = tank.apply_tick(st, PARAMS, inp)
    assert res.anchored is True
    assert res.state.deficit_kwh == 0.0
    assert res.state.cycle_unclamped_kwh == 0.0
    # Preconditioned NLMS step shared by the wet bucket and the 10 h of standby,
    # then the ridge pull.
    x = 100.0 * 63.0 * K
    step = _joint_step([0.0, 0.0, 0.0, x], 10.0, 0.0, 1.0)
    stepped = 0.25 + step * tank.PRIOR_HOT_FRACTION**2 * x
    mean = (3 * 0.25 + stepped) / tank.N_DAYPARTS
    assert res.state.hot_fraction_profile[3] == pytest.approx(
        0.95 * stepped + 0.05 * mean, abs=1e-9
    )
    assert res.state.hot_fraction_profile[3] < 0.25
    assert res.state.hot_fraction == pytest.approx(mean, abs=1e-9)
    assert res.state.hot_fraction < 0.25
    # …and the same cycle taught the saturation curve its σ scale.
    assert res.state.residual_ratio == pytest.approx(0.8 * 0.15 + 0.2 * (1.0 / 10.0))


# ── learn_from_cycle: gates ───────────────────────────────────────────────────


def _joint_step(x_hot, hours, cold_kh, residual):
    """The scalar of the preconditioned NLMS step (``−β·r / Σ s²x²``)."""
    norm = (
        tank.PRIOR_HOT_FRACTION**2 * sum(x * x for x in x_hot)
        + tank.PRIOR_STANDBY_W**2 * (hours / 1000.0) ** 2
        + tank.PRIOR_STANDBY_W_PER_K**2 * (cold_kh / 1000.0) ** 2
    )
    return -tank.LEARN_BETA * residual / norm


def _learn(**over) -> TankState:
    base = dict(
        deficit_kwh=0.0,
        calibrated=True,
        cycle_clean=True,
        hot_fraction=0.25,
        standby_w=70.0,
    )
    base.update(over)
    return TankState(**base)


def test_learn_uncalibrated_learns_nothing():
    st = _learn(cycle_liters=100.0, calibrated=False)
    assert tank.learn_from_cycle(st, PARAMS, 10.0, 1.0) is st


def test_learn_dirty_cycle_learns_nothing():
    st = _learn(cycle_liters=100.0, cycle_clean=False)
    assert tank.learn_from_cycle(st, PARAMS, 10.0, 1.0) is st


def test_learn_zero_hours_learns_nothing():
    st = _learn(cycle_liters=100.0)
    assert tank.learn_from_cycle(st, PARAMS, 0.0, 1.0) is st
    assert tank.learn_from_cycle(st, PARAMS, -1.0, 1.0) is st


# ── learn_from_cycle: short cycles teach hysteresis only ─────────────────────


def test_learn_hysteresis_from_short_dry_reheat():
    # An 18-minute, 0 L, 0.81 kWh re-heat: the energy beyond standby *is* the
    # hysteresis band. 0.8×0.8 + 0.2×(0.81 − 70×0.3/1000) = 0.7978.
    st = _learn(cycle_liters=0.0, cycle_energy_in_kwh=0.81)
    out = tank.learn_from_cycle(st, PARAMS, 0.3, 0.0)
    observed = 0.81 - 70.0 * 0.3 / 1000.0
    assert out.hysteresis_kwh == pytest.approx(0.8 * 0.8 + 0.2 * observed)
    assert out.hysteresis_kwh == pytest.approx(0.79780)
    # Nothing else moves on a short cycle.
    assert out.hot_fraction == 0.25
    assert out.hot_fraction_profile == ()
    assert out.standby_w == 70.0
    assert out.residual_ratio == tank.SEED_RESIDUAL_RATIO


def test_learn_hysteresis_needs_a_dry_cycle():
    # Water was drawn during the re-heat → the energy isn't purely the band.
    st = _learn(cycle_liters=20.0, cycle_energy_in_kwh=0.81)
    assert tank.learn_from_cycle(st, PARAMS, 0.3, 0.0) is st


def test_learn_hysteresis_needs_a_real_topup():
    # Below HYSTERESIS_MIN_ENERGY_KWH this was a blip, not a re-heat.
    st = _learn(cycle_liters=0.0, cycle_energy_in_kwh=0.1)
    assert tank.learn_from_cycle(st, PARAMS, 0.3, 0.0) is st


def test_learn_hysteresis_skips_nonpositive_observation():
    # Delivered energy below the cycle's own standby → no information.
    st = _learn(cycle_liters=0.0, cycle_energy_in_kwh=0.25)
    assert tank.learn_from_cycle(st, PARAMS, 3.9, 0.0) is st


def test_learn_hysteresis_clamped():
    st = _learn(cycle_liters=0.0, cycle_energy_in_kwh=50.0)
    out = tank.learn_from_cycle(st, PARAMS, 0.5, 0.0)
    assert out.hysteresis_kwh == tank.HYSTERESIS_MAX_KWH
    st = _learn(cycle_liters=0.0, cycle_energy_in_kwh=0.3, hysteresis_kwh=0.21)
    out = tank.learn_from_cycle(st, PARAMS, 0.3, 0.0)
    assert out.hysteresis_kwh >= tank.HYSTERESIS_MIN_KWH


def test_learn_long_cycle_does_not_touch_hysteresis():
    # A 20 h dry cycle is a standby observation, not a re-heat.
    st = _learn(cycle_liters=0.0, cycle_energy_in_kwh=0.81)
    out = tank.learn_from_cycle(st, PARAMS, 20.0, 0.0)
    assert out.hysteresis_kwh == tank.SEED_HYSTERESIS_KWH


# ── learn_from_cycle: the hot-fraction profile (normalised LMS + ridge) ──────


def test_learn_profile_lms_step_single_bucket():
    # 100 evening litres, +1 kWh residual ⇒ the model over-charged that bucket.
    st = _learn(cycle_liters=100.0, cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 100.0))
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 1.0)
    # x_b = L_b·ΔT·k. The step is shared with the cycle's 10 h of standby,
    # ∝ (prior scale × feature)²: here ~79 % to the bucket, ~21 % to standby.
    x = 100.0 * 63.0 * K
    step = _joint_step([0.0, 0.0, 0.0, x], 10.0, 0.0, 1.0)
    stepped = 0.25 + step * tank.PRIOR_HOT_FRACTION**2 * x
    mean = (3 * 0.25 + stepped) / tank.N_DAYPARTS
    assert out.hot_fraction_profile[3] == pytest.approx(0.95 * stepped + 0.05 * mean, abs=1e-9)
    assert out.hot_fraction_profile[3] == pytest.approx(0.2395892, abs=1e-6)
    # The dry buckets only feel the ridge, not the step.
    for index in (0, 1, 2):
        assert out.hot_fraction_profile[index] == pytest.approx(0.95 * 0.25 + 0.05 * mean, abs=1e-9)
        assert out.hot_fraction_profile[index] == pytest.approx(0.2498648, abs=1e-6)
    # Standby took the rest of the correction: together exactly β × residual.
    d_standby = out.standby_w - 70.0
    assert d_standby < 0
    assert (stepped - 0.25) * x + d_standby * 10.0 / 1000.0 == pytest.approx(-tank.LEARN_BETA * 1.0)
    # hot_fraction is kept as the profile mean, which the ridge preserves.
    assert out.hot_fraction == pytest.approx(mean, abs=1e-9)
    assert out.hot_fraction == pytest.approx(sum(out.hot_fraction_profile) / 4.0)


def test_learn_profile_step_direction_follows_residual_sign():
    st = _learn(cycle_liters=100.0, cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 100.0))
    # Under-estimated the draw (negative residual = tank emptier than modelled)
    # → that bucket's hot fraction goes up.
    up = tank.learn_from_cycle(st, PARAMS, 10.0, -1.0)
    assert up.hot_fraction_profile[3] > 0.25
    assert up.hot_fraction > 0.25
    # A zero residual leaves the step alone (only the ridge acts).
    flat = tank.learn_from_cycle(st, PARAMS, 10.0, 0.0)
    assert flat.hot_fraction_profile == pytest.approx((0.25,) * 4)


def test_learn_profile_step_scales_with_bucket_litres():
    # Twice the litres ⇒ twice the LMS step (x_b ∝ L_b), and the ridge is a linear
    # contraction so the *difference* between buckets scales by (1 − ridge).
    st = _learn(cycle_liters=150.0, cycle_hot_liters_by_bucket=(0.0, 0.0, 50.0, 100.0))
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 1.0)
    x_day = 50.0 * 63.0 * K
    x_eve = 100.0 * 63.0 * K
    step = _joint_step([0.0, 0.0, x_day, x_eve], 10.0, 0.0, 1.0)
    step_day = -step * tank.PRIOR_HOT_FRACTION**2 * x_day
    step_eve = -step * tank.PRIOR_HOT_FRACTION**2 * x_eve
    assert step_eve == pytest.approx(2.0 * step_day)
    assert out.hot_fraction_profile[2] - out.hot_fraction_profile[3] == pytest.approx(
        (1.0 - tank.PROFILE_RIDGE) * (step_eve - step_day), abs=1e-9
    )
    assert out.hot_fraction_profile[3] < out.hot_fraction_profile[2] < 0.25


def test_learn_profile_ridge_pulls_every_bucket_toward_the_mean():
    # Residual 0 isolates the ridge: each bucket moves 5 % of its distance to the
    # profile mean (0.2 here), and the mean itself is preserved.
    st = _learn(
        cycle_liters=100.0,
        cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 100.0),
        hot_fraction_profile=(0.1, 0.1, 0.1, 0.5),
    )
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 0.0)
    assert out.hot_fraction_profile == pytest.approx((0.105, 0.105, 0.105, 0.485))
    assert out.hot_fraction == pytest.approx(0.2)


def test_learn_profile_clamped_both_ends():
    st = _learn(cycle_liters=100.0, cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 100.0))
    low = tank.learn_from_cycle(st, PARAMS, 10.0, 1000.0)
    assert low.hot_fraction_profile[3] == tank.HOT_FRACTION_MIN
    high = tank.learn_from_cycle(st, PARAMS, 10.0, -1000.0)
    assert high.hot_fraction_profile[3] == tank.HOT_FRACTION_MAX
    for profile in (low.hot_fraction_profile, high.hot_fraction_profile):
        assert all(tank.HOT_FRACTION_MIN <= hf <= tank.HOT_FRACTION_MAX for hf in profile)


def test_learn_profile_needs_enough_metered_liters():
    # Below LEARN_MIN_LITERS the attribution is too thin to move the profile.
    st = _learn(cycle_liters=49.0, cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 49.0))
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 1.0)
    assert out.hot_fraction == 0.25
    assert out.hot_fraction_profile == pytest.approx((0.25,) * 4)


def test_learn_profile_skipped_when_no_bucket_carried_liters():
    # Litres were counted but never bucketed (e.g. pre-v2 state) → zero norm, no
    # step; the flat profile is simply materialised.
    st = _learn(cycle_liters=100.0, cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 0.0))
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 1.0)
    assert out.hot_fraction == 0.25
    assert out.hot_fraction_profile == pytest.approx((0.25,) * 4)


def test_learn_profile_tolerates_a_wrong_length_stored_profile():
    st = _learn(
        cycle_liters=100.0,
        cycle_hot_liters_by_bucket=(0.0, 100.0),  # bad shape → treated as zeros
    )
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 1.0)
    assert out.hot_fraction_profile == pytest.approx((0.25,) * 4)


# ── learn_from_cycle: standby on long dry cycles ─────────────────────────────


def test_learn_standby_from_residual():
    # 24 h, < 10 L: standby absorbs the residual. 70 − 0.1×0.48/24×1000 = 68 W.
    st = _learn(cycle_liters=5.0)
    out = tank.learn_from_cycle(st, PARAMS, 24.0, 0.48)
    assert out.standby_w == pytest.approx(68.0)
    assert out.hot_fraction == 0.25  # untouched


def test_learn_standby_direction_follows_residual_sign():
    st = _learn(cycle_liters=5.0)
    out = tank.learn_from_cycle(st, PARAMS, 24.0, -0.48)
    assert out.standby_w == pytest.approx(72.0)


def test_learn_standby_clamped_both_ends():
    st = _learn(cycle_liters=5.0)
    assert tank.learn_from_cycle(st, PARAMS, 24.0, -100.0).standby_w == tank.STANDBY_W_MAX
    assert tank.learn_from_cycle(st, PARAMS, 24.0, 100.0).standby_w == tank.STANDBY_W_MIN


def test_learn_standby_from_any_long_dry_cycle():
    # v0.14.0: no ≥ 12 h gate any more — it never fired between daily anchors, so
    # standby sat at its seed. A 6 h dry cycle teaches it: 70 − 0.1×0.48/6×1000.
    st = _learn(cycle_liters=5.0)
    out = tank.learn_from_cycle(st, PARAMS, 6.0, 0.48)
    assert out.standby_w == pytest.approx(62.0)


def test_learn_midsize_cycle_teaches_standby_not_the_profile():
    # < LEARN_MIN_LITERS can't tell showers from toilets, so the profile stays and
    # standby absorbs the whole step: 70 − 0.1×1.0/24×1000.
    st = _learn(cycle_liters=30.0, cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 30.0))
    out = tank.learn_from_cycle(st, PARAMS, 24.0, 1.0)
    assert out.hot_fraction == 0.25
    assert out.hot_fraction_profile == pytest.approx((0.25,) * 4)
    assert out.standby_w == pytest.approx(70.0 - 100.0 / 24.0)


# ── learn_from_cycle: residual_ratio (the σ scale) ───────────────────────────


def test_learn_residual_ratio_ewma():
    # |residual| / gross = 2/10 = 0.2 → 0.8×0.15 + 0.2×0.2 = 0.16.
    st = _learn(cycle_liters=0.0, cycle_gross_kwh=10.0)
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 2.0)
    assert out.residual_ratio == pytest.approx(0.16)
    # The sign doesn't matter — it's an error *scale*.
    out = tank.learn_from_cycle(st, PARAMS, 10.0, -2.0)
    assert out.residual_ratio == pytest.approx(0.16)


def test_learn_residual_ratio_observation_capped():
    # A wild residual over a tiny cycle can't blow σ up: the observation caps at
    # RESIDUAL_RATIO_MAX before the EWMA.
    st = _learn(cycle_liters=0.0, cycle_gross_kwh=1.0)
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 100.0)
    assert out.residual_ratio == pytest.approx(0.8 * 0.15 + 0.2 * tank.RESIDUAL_RATIO_MAX)


def test_learn_residual_ratio_clamped_low():
    st = _learn(cycle_liters=0.0, cycle_gross_kwh=10.0, residual_ratio=0.05)
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 0.0)
    assert out.residual_ratio == tank.RESIDUAL_RATIO_MIN


def test_learn_residual_ratio_needs_flow():
    # Almost nothing flowed → the residual says nothing about attribution error.
    st = _learn(cycle_liters=0.0, cycle_gross_kwh=0.4)
    out = tank.learn_from_cycle(st, PARAMS, 10.0, 2.0)
    assert out.residual_ratio == tank.SEED_RESIDUAL_RATIO


def test_learn_residual_ratio_not_updated_by_short_cycles():
    st = _learn(cycle_liters=0.0, cycle_energy_in_kwh=0.81, cycle_gross_kwh=10.0)
    out = tank.learn_from_cycle(st, PARAMS, 0.3, 2.0)
    assert out.residual_ratio == tank.SEED_RESIDUAL_RATIO


# ── apply_tick: pending fallback reconciliation ──────────────────────────────


def test_pending_fallback_reconciled_into_next_metered_draw():
    st = _state(
        deficit_kwh=5.0,
        energy_baseline_kwh=0.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T00:00:00+03:00",
        calibrated=True,
        standby_w=0.0,
    )
    # Tick A: meter seen missing for > 900 s → fallback charged, pending accumulates.
    st = replace(st, water_missing_since_iso="2026-07-16T00:00:00+03:00")
    a = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso="2026-07-16T00:16:40+03:00",  # +1000 s
            elapsed_s=60.0,
            energy_counter_kwh=0.0,
            water_counter_l=None,
        ),
    )
    # The first fallback tick charges the whole span since the last valid read
    # (the waited-out ticks included), so nothing is lost if the meter never
    # comes back before the next anchor.
    fb = tank.fallback_draw_kwh(3.0, 2.2, 0.4, 1, 0.0, 1000.0 / 60.0)
    assert a.draw_source == "fallback"
    assert a.state.pending_fallback_kwh == pytest.approx(fb)
    assert a.state.water_baseline_iso == "2026-07-16T00:00:00+03:00"  # not re-baselined
    assert a.state.cycle_clean is False  # a fallback tick dirties the cycle
    # Tick B: a valid metered read returns → its draw is netted against pending.
    b = tank.apply_tick(
        a.state,
        PARAMS,
        _inputs(
            now_iso="2026-07-16T00:33:20+03:00",  # +2000 s from baseline
            elapsed_s=1000.0,
            energy_counter_kwh=0.0,
            water_counter_l=1005.0,  # 5 L over 2000 s span → valid
        ),
    )
    raw = tank.draw_kwh_from_liters(5.0, 0.25, 75.0, 12.0)
    assert b.draw_source == "meter"
    assert b.draw_kwh == pytest.approx(max(0.0, raw - fb))
    assert b.state.pending_fallback_kwh == 0.0


def test_pending_fallback_floors_metered_draw_at_zero():
    # Big accumulated pending vs a tiny metered delta → draw floors to 0, resets.
    st = _state(
        deficit_kwh=5.0,
        energy_baseline_kwh=0.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T00:00:00+03:00",
        calibrated=True,
        standby_w=0.0,
        pending_fallback_kwh=5.0,  # pre-loaded, far bigger than any 1 L draw
    )
    b = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso="2026-07-16T00:16:40+03:00",
            elapsed_s=1000.0,
            energy_counter_kwh=0.0,
            water_counter_l=1001.0,  # 1 L
        ),
    )
    assert b.draw_source == "meter"
    assert b.draw_kwh == 0.0
    assert b.state.pending_fallback_kwh == 0.0


def test_confirmed_water_counter_reset_drops_pending_without_refunding_it():
    st = _state(
        deficit_kwh=5.0,
        energy_baseline_kwh=0.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T00:00:00+03:00",
        calibrated=True,
        standby_w=0.0,
        pending_fallback_kwh=0.5,
    )
    # A rollback first enters quarantine so a transient OCR failure can recover.
    # A second consistent reading confirms the reset, with no possible refund.
    res = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso="2026-07-16T00:16:40+03:00",
            elapsed_s=1000.0,
            energy_counter_kwh=0.0,
            water_counter_l=990.0,
        ),
    )
    fb = tank.fallback_draw_kwh(3.0, 2.2, 0.4, 1, 0.0, 1000.0 / 60.0)
    assert res.draw_source == "fallback"
    assert res.draw_kwh == pytest.approx(fb)  # full fallback, not netted
    assert res.state.pending_fallback_kwh == pytest.approx(0.5 + fb)
    assert res.state.water_baseline_l == 1000.0
    confirmed = tank.apply_tick(
        res.state,
        PARAMS,
        _inputs(
            now_iso="2026-07-16T00:17:40+03:00",
            energy_counter_kwh=0.0,
            water_counter_l=991.0,
        ),
    )
    assert confirmed.draw_source == "fallback"
    assert confirmed.state.pending_fallback_kwh == 0.0
    assert confirmed.state.water_baseline_l == 991.0
    assert confirmed.state.deficit_kwh >= res.state.deficit_kwh
    assert res.state.cycle_clean is False


def test_short_meter_blip_draws_nothing():
    st = _state(
        deficit_kwh=5.0,
        energy_baseline_kwh=0.0,
        water_baseline_l=1000.0,
        water_baseline_iso="2026-07-16T09:59:30+03:00",  # 30 s ago
        calibrated=True,
        standby_w=0.0,
    )
    res = tank.apply_tick(
        st,
        PARAMS,
        _inputs(now_iso="2026-07-16T10:00:00+03:00", elapsed_s=30.0, water_counter_l=None),
    )
    assert res.draw_source == "none"
    assert res.draw_kwh == 0.0
    assert res.state.pending_fallback_kwh == 0.0
    assert res.state.cycle_clean is True  # a blip is not a data-quality problem


# ── apply_tick: restart reconciliation ────────────────────────────────────────


def test_restart_reconciliation_single_tick_over_8h_gap():
    # One tick spans an 8 h restart gap: cumulative deltas + 8 h standby fall out
    # of the ordinary arithmetic; nothing special-cased.
    st = _state(
        deficit_kwh=4.0,
        energy_baseline_kwh=1000.0,
        water_baseline_l=2000.0,
        water_baseline_iso="2026-07-16T02:00:00+03:00",
        last_tick_iso="2026-07-16T02:00:00+03:00",
        calibrated=True,
        standby_w=70.0,
        hot_fraction=0.25,
    )
    inp = _inputs(
        now_iso="2026-07-16T10:00:00+03:00",
        elapsed_s=8 * 3600.0,
        energy_counter_kwh=1002.0,  # 2 kWh in over the gap
        water_counter_l=2100.0,  # 100 L over the gap (all hot: under both caps)
    )
    res = tank.apply_tick(st, PARAMS, inp)
    draw = tank.draw_kwh_from_liters(100.0, 0.25, 75.0, 12.0)
    standby = tank.standby_kwh(70.0, 8 * 60.0)
    assert res.energy_in_kwh == pytest.approx(2.0)
    assert res.draw_source == "meter"
    assert res.draw_kwh == pytest.approx(draw)
    assert res.standby_kwh == pytest.approx(standby)
    assert res.state.deficit_kwh == pytest.approx(4.0 + draw + standby - 2.0)
    assert res.state.energy_baseline_kwh == 1002.0
    assert res.state.water_baseline_l == 2100.0


# ── apply_tick: a missing water meter across an HA restart (v0.14.0) ─────────


def _restart_state(**over) -> TankState:
    base = dict(
        deficit_kwh=4.0,
        energy_baseline_kwh=1000.0,
        water_baseline_l=2000.0,
        water_baseline_iso=_iso(-30),
        last_tick_iso=_iso(-30),
        calibrated=True,
        standby_w=70.0,
        hot_fraction=0.25,
    )
    base.update(over)
    return TankState(**base)


def test_restart_with_meter_not_yet_restored_waits_instead_of_falling_back():
    # HA was down 30 min and the MQTT meter isn't restored on the first tick: the
    # downtime was unobserved, so it isn't a 30-min outage — wait, stay clean.
    res = tank.apply_tick(
        _restart_state(),
        PARAMS,
        _inputs(now_iso=_iso(0), elapsed_s=1800.0, energy_counter_kwh=1000.0),
    )
    assert res.draw_source == "none"
    assert res.draw_kwh == 0.0
    assert res.state.cycle_clean is True
    assert res.state.pending_fallback_kwh == 0.0
    assert res.state.water_missing_since_iso == _iso(0)
    # The meter returns a minute later: the whole gap's litres are metered at once
    # (rated over the time since the last read, so the caps don't clip them).
    back = tank.apply_tick(
        res.state,
        PARAMS,
        _inputs(now_iso=_iso(1), energy_counter_kwh=1000.0, water_counter_l=2040.0),
    )
    assert back.draw_source == "meter"
    assert back.draw_kwh == pytest.approx(tank.draw_kwh_from_liters(40.0, 0.25, 75.0, 12.0))
    assert back.state.water_missing_since_iso == ""
    assert back.state.cycle_clean is True


def test_meter_seen_missing_past_the_stale_age_still_falls_back():
    # The running tracker watched it be missing for 16 min → a real outage.
    st = _restart_state(water_baseline_iso=_iso(-17), water_missing_since_iso=_iso(-16))
    res = tank.apply_tick(
        st, PARAMS, _inputs(now_iso=_iso(0), elapsed_s=60.0, energy_counter_kwh=1000.0)
    )
    assert res.draw_source == "fallback"
    assert res.state.cycle_clean is False
    assert res.state.water_missing_since_iso == _iso(-16)


def test_an_unobserved_gap_restarts_the_missing_clock():
    # Missing since long before a restart: the downtime still doesn't count, so
    # the meter gets a fresh 15 min to come back.
    st = _restart_state(water_missing_since_iso=_iso(-60))
    res = tank.apply_tick(
        st, PARAMS, _inputs(now_iso=_iso(0), elapsed_s=1800.0, energy_counter_kwh=1000.0)
    )
    assert res.draw_source == "none"
    assert res.state.water_missing_since_iso == _iso(0)


def test_stale_water_fallback_prices_only_the_current_tick_after_grace():
    state = _restart_state(water_baseline_iso=_iso(0), last_tick_iso=_iso(0), standby_w=114.0)
    for minute in range(1, 17):
        result = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(minute), people_home=0))
        state = result.state
    assert result.draw_source == "fallback"
    assert state.pending_fallback_kwh == 0.0

    pending = 0.0
    for minute, people in enumerate((2, 1, 0, 1), start=17):
        result = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(minute), people_home=people))
        expected = tank.fallback_draw_kwh(3.0, 2.2, 0.4, people, 114.0, 1.0)
        pending += expected
        assert result.draw_kwh == pytest.approx(expected)
        assert result.state.pending_fallback_kwh == pytest.approx(pending)
        state = result.state

    returned = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(21), water_counter_l=2040.0))
    metered = tank.draw_kwh_from_liters(40.0, 0.25, 75.0, 12.0)
    assert returned.draw_kwh == pytest.approx(metered - pending)
    assert returned.state.pending_fallback_kwh == 0.0
    assert returned.state.deferred_water_fallback_kwh is None


def test_restart_grace_keeps_unbilled_estimates_at_their_original_rate():
    state = _restart_state(water_baseline_iso=_iso(-31), last_tick_iso=_iso(-31), standby_w=114.0)
    before_restart = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(-30), people_home=1))
    earlier = tank.fallback_draw_kwh(3.0, 2.2, 0.4, 1, 114.0, 1.0)
    assert before_restart.draw_source == "none"
    assert before_restart.state.deferred_water_fallback_kwh == pytest.approx(earlier)

    restarted = tank.apply_tick(
        before_restart.state, PARAMS, _inputs(now_iso=_iso(), elapsed_s=1800, people_home=2)
    )
    downtime = tank.fallback_draw_kwh(3.0, 2.2, 0.4, 2, 114.0, 30.0)
    assert restarted.draw_source == "none"
    assert restarted.state.water_missing_since_iso == _iso()
    assert restarted.state.deferred_water_fallback_kwh == pytest.approx(earlier + downtime)

    state = restarted.state
    for minute in range(1, 16):
        result = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(minute), people_home=0))
        state = result.state
    assert result.draw_source == "fallback"
    # Empty house contributes zero over the new grace period, but must not
    # erase the estimate which earlier occupied ticks had accrued.
    assert result.draw_kwh == pytest.approx(earlier + downtime)
    assert state.pending_fallback_kwh == pytest.approx(earlier + downtime)
    assert state.deferred_water_fallback_kwh == 0.0


@pytest.mark.parametrize("bad_reading", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_counter_tick_does_not_replace_baselines(bad_reading):
    state = _restart_state(water_baseline_iso=_iso(-1), last_tick_iso=_iso(-1))
    invalid = tank.apply_tick(
        state,
        PARAMS,
        _inputs(energy_counter_kwh=bad_reading, water_counter_l=bad_reading),
    )
    assert invalid.draw_source == "none"
    assert invalid.energy_in_kwh == 0
    assert invalid.state.energy_baseline_kwh == 1000.0
    assert invalid.state.water_baseline_l == 2000.0
    assert invalid.state.cycle_clean

    returned = tank.apply_tick(
        invalid.state,
        PARAMS,
        _inputs(now_iso=_iso(1), energy_counter_kwh=1000.5, water_counter_l=2004.0),
    )
    assert returned.energy_in_kwh == pytest.approx(0.5)
    assert returned.draw_kwh == pytest.approx(tank.draw_kwh_from_liters(4, 0.25, 75, 12))


# ── cold-weather standing loss (v0.14.0) ──────────────────────────────────────


def test_cold_hinge_and_standby_at():
    st = _state(standby_w=100.0, standby_w_per_k=2.0)
    assert tank.cold_hinge_k(None) == 0.0
    assert tank.cold_hinge_k(tank.STANDBY_REF_C + 5.0) == 0.0
    assert tank.cold_hinge_k(5.0) == pytest.approx(tank.STANDBY_REF_C - 5.0)
    assert tank.standby_w_at(st, None) == 100.0  # no temperature ⇒ base only
    assert tank.standby_w_at(st, 25.0) == 100.0  # warm ⇒ base only
    assert tank.standby_w_at(st, 5.0) == pytest.approx(100.0 + 2.0 * (tank.STANDBY_REF_C - 5.0))
    hot = _state(standby_w=250.0, standby_w_per_k=15.0)
    assert tank.standby_w_at(hot, -30.0) == tank.STANDBY_EFFECTIVE_MAX_W


def test_apply_tick_charges_cold_standby_and_accumulates_cold_hours():
    st = _state(deficit_kwh=5.0, standby_w=100.0, standby_w_per_k=2.0, cycle_start_iso=_iso(-60))
    res = tank.apply_tick(st, PARAMS, _inputs(now_iso=_iso(0), ambient_c=5.0))
    watts = 100.0 + 2.0 * (tank.STANDBY_REF_C - 5.0)
    assert res.standby_w_now == pytest.approx(watts)
    assert res.standby_kwh == pytest.approx(tank.standby_kwh(watts, 1.0))
    assert res.state.cycle_cold_kh == pytest.approx((tank.STANDBY_REF_C - 5.0) / 60.0)
    assert res.state.last_ambient_c == 5.0
    # A temperature dropout holds the last value instead of reading as a warm spell.
    held = tank.apply_tick(res.state, PARAMS, _inputs(now_iso=_iso(1), ambient_c=None))
    assert held.standby_w_now == pytest.approx(watts)
    assert held.state.cycle_cold_kh == pytest.approx(2 * (tank.STANDBY_REF_C - 5.0) / 60.0)


def test_anchor_resets_the_cold_hours():
    st = _state(
        deficit_kwh=0.5,
        calibrated=True,
        cycle_cold_kh=120.0,
        cycle_start_iso=_iso(-60),
        energy_baseline_kwh=10.0,
        water_baseline_l=100.0,
    )
    res = tank.apply_tick(
        st,
        PARAMS,
        _inputs(
            now_iso=_iso(0),
            energy_counter_kwh=10.0,
            water_counter_l=100.0,
            contactor_on=True,
            heating_on=False,
            contactor_on_for_s=300.0,
            heating_off_for_s=90.0,
            ambient_c=0.0,
        ),
    )
    assert res.anchored is True
    assert res.state.cycle_cold_kh == 0.0


def test_learn_cold_dry_cycle_splits_between_base_and_slope():
    # 24 h at a 10 K hinge: base and slope have equal (scale × feature)² here, so
    # each takes half of the β·r correction (r = −1 ⇒ losses under-counted).
    st = _learn(cycle_liters=0.0, cycle_cold_kh=240.0, standby_w=100.0)
    out = tank.learn_from_cycle(st, PARAMS, 24.0, -1.0)
    assert out.standby_w == pytest.approx(100.0 + 0.05 / 0.024)
    assert out.standby_w_per_k == pytest.approx(0.05 / 0.24)
    assert out.hot_fraction_profile == pytest.approx((0.25,) * 4)


def test_learn_without_cold_hours_leaves_the_slope():
    st = _learn(cycle_liters=0.0, standby_w=100.0, standby_w_per_k=1.0)
    out = tank.learn_from_cycle(st, PARAMS, 24.0, -1.0)
    assert out.standby_w_per_k == 1.0
    assert out.standby_w == pytest.approx(100.0 + 0.1 / 0.024)


def test_learn_cold_slope_never_goes_negative():
    st = _learn(cycle_liters=0.0, cycle_cold_kh=240.0, standby_w=100.0)
    out = tank.learn_from_cycle(st, PARAMS, 24.0, 5.0)
    assert out.standby_w_per_k == tank.STANDBY_W_PER_K_MIN
    assert out.standby_w < 100.0


# ── learn_from_cutoff (v0.14.0) ───────────────────────────────────────────────


def _cutoff_learn(**over) -> TankState:
    base = dict(
        cycle_liters=0.0,
        cycle_gross_kwh=8.0,
        standby_w=100.0,
        hysteresis_kwh=0.8,
        residual_ratio=0.1,
    )
    base.update(over)
    return _learn(**base)


def test_learn_from_cutoff_gates():
    st = _cutoff_learn()
    for bad in (
        replace(st, calibrated=False),
        replace(st, cycle_clean=False),
    ):
        assert tank.learn_from_cutoff(bad, PARAMS, 20.0, -5.0) == (bad, 0.0)
    # A short cycle is a post-trip re-heat: being past the first trip is normal.
    assert tank.learn_from_cutoff(st, PARAMS, 3.0, -5.0) == (st, 0.0)


def test_learn_from_cutoff_ignores_a_contradiction_inside_the_band():
    st = _cutoff_learn()
    tolerance = 0.8 + tank.CUTOFF_LEARN_MARGIN_KWH
    assert tank.learn_from_cutoff(st, PARAMS, 20.0, -tolerance + 0.01) == (st, 0.0)


def test_learn_from_cutoff_steps_on_the_excess_and_reports_the_rebase():
    # Ledger −3.1 kWh with a 1.1 kWh band ⇒ excess −2.0 on a dry 20 h cycle: all
    # standby, +β·2.0 kWh over 20 h = +10 W, and the cycle now explains +0.2 kWh.
    st = _cutoff_learn()
    out, extra = tank.learn_from_cutoff(st, PARAMS, 20.0, -3.1)
    assert out.standby_w == pytest.approx(110.0)
    assert extra == pytest.approx(0.2)
    # σ's scale may only grow on a bound: 0.8·0.1 + 0.2·(2.0 / 8.0).
    assert out.residual_ratio == pytest.approx(0.13)
    already_wide = replace(st, residual_ratio=0.5)
    out2, _ = tank.learn_from_cutoff(already_wide, PARAMS, 20.0, -3.1)
    assert out2.residual_ratio == 0.5


# ── apply_tick: no-trip cut-offs (v0.14.0) ────────────────────────────────────


def _cut_state(**over) -> TankState:
    base = dict(
        deficit_kwh=0.0,
        cycle_unclamped_kwh=-3.0,
        calibrated=True,
        cycle_clean=True,
        cycle_start_iso=_iso(-20 * 60),
        cycle_gross_kwh=8.0,
        cycle_liters=0.0,
        energy_baseline_kwh=100.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(-1),
        last_tick_iso=_iso(-1),
        heating_prev=True,
        standby_w=100.0,
        hysteresis_kwh=0.8,
        residual_ratio=0.1,
    )
    base.update(over)
    return TankState(**base)


def _off_tick(minute: float, **over) -> TickInputs:
    base = dict(
        now_iso=_iso(minute),
        energy_counter_kwh=100.0,
        water_counter_l=1000.0,
        contactor_on=False,
        heating_on=False,
        contactor_on_for_s=20.0 + minute * 60.0,
        heating_off_for_s=20.0 + minute * 60.0,
    )
    base.update(over)
    return _inputs(**base)


def _run(state: TankState, minutes, **over):
    results = []
    for minute in minutes:
        res = tank.apply_tick(state, PARAMS, _off_tick(minute, **over))
        results.append(res)
        state = res.state
    return results


def test_cutoff_settles_floors_and_learns():
    first, second, settled, after = _run(_cut_state(), (0, 1, 2, 3))
    # Seen, then waiting out the settle delay: nothing changes yet.
    assert first.state.cutoff_pending_iso == _iso(0)
    assert not first.cutoff and not second.cutoff
    assert first.deficit_shown_kwh < first.uncertainty_kwh  # the curve still credits a surplus
    # Settled: learned more standby, re-based the ledger, floored display + control.
    assert settled.cutoff is True
    assert settled.state.cutoff_pending_iso == ""
    assert settled.state.last_cutoff_iso == _iso(2)
    assert settled.state.standby_w > 100.0
    assert settled.state.cycle_unclamped_kwh > second.state.cycle_unclamped_kwh + 0.1
    assert settled.deficit_shown_kwh == pytest.approx(settled.uncertainty_kwh)
    assert settled.state.deficit_kwh >= settled.uncertainty_kwh - 1e-9
    assert settled.soc < second.soc
    # From here on the display tracks losses one-for-one.
    assert after.deficit_shown_kwh - settled.deficit_shown_kwh == pytest.approx(
        after.standby_kwh, rel=0.05
    )


def test_cutoff_inside_the_band_floors_without_learning():
    _, _, settled = _run(_cut_state(cycle_unclamped_kwh=-0.5), (0, 1, 2))
    assert settled.cutoff is True
    assert settled.state.standby_w == 100.0
    assert settled.deficit_shown_kwh == pytest.approx(settled.uncertainty_kwh)


def test_cutoff_on_a_dirty_cycle_floors_without_learning():
    _, _, settled = _run(_cut_state(cycle_clean=False), (0, 1, 2))
    assert settled.cutoff is True
    assert settled.state.standby_w == 100.0
    assert settled.deficit_shown_kwh == pytest.approx(settled.uncertainty_kwh)


def test_thermostat_trip_just_before_the_contactor_is_not_a_cutoff():
    st = _cut_state()
    res = tank.apply_tick(
        st, PARAMS, _off_tick(0, heating_off_for_s=20.0 + tank.CUTOFF_TRIP_MARGIN_S)
    )
    assert res.state.cutoff_pending_iso == ""


def test_no_cutoff_without_having_seen_the_element_heat():
    for prev in (None, False):
        res = tank.apply_tick(_cut_state(heating_prev=prev), PARAMS, _off_tick(0))
        assert res.state.cutoff_pending_iso == ""


def test_unknown_states_never_start_a_cutoff():
    st = _cut_state()
    unknown = tank.apply_tick(st, PARAMS, _off_tick(0, contactor_on=None))
    assert unknown.state.cutoff_pending_iso == ""
    blip = tank.apply_tick(st, PARAMS, _off_tick(0, heating_on=None))
    assert blip.state.cutoff_pending_iso == ""
    assert blip.state.heating_prev is True  # a blip doesn't overwrite the last known state


def test_a_run_resuming_inside_the_settle_delay_cancels_the_cutoff():
    st = _cut_state()
    seen = tank.apply_tick(st, PARAMS, _off_tick(0))
    resumed = tank.apply_tick(
        seen.state,
        PARAMS,
        _off_tick(1, contactor_on=True, heating_on=True, heating_off_for_s=30.0),
    )
    assert resumed.state.cutoff_pending_iso == ""
    assert resumed.cutoff is False
    assert resumed.state.standby_w == 100.0


def test_anchor_clears_the_cutoff_lift_and_pending():
    st = _cut_state(
        deficit_kwh=0.5,
        cycle_display_lift_kwh=1.2,
        cutoff_pending_iso=_iso(-1),
        heating_prev=False,
    )
    res = tank.apply_tick(
        st,
        PARAMS,
        _off_tick(0, contactor_on=True, contactor_on_for_s=300.0, heating_off_for_s=90.0),
    )
    assert res.anchored is True
    assert res.state.cycle_display_lift_kwh == 0.0
    assert res.state.cutoff_pending_iso == ""


def test_a_second_cutoff_without_new_evidence_learns_nothing_more():
    # Two cut-offs in one stretch with no energy delivered in between: the second
    # sees the same contradiction (already learned down to the mark) → no step,
    # and the floor isn't stacked on the first lift.
    *_, settled = _run(_cut_state(), (0, 1, 2))
    assert settled.state.cycle_cutoff_mark_kwh is not None
    again = replace(settled.state, heating_prev=True)
    *_, second = _run(again, (10, 11, 12))
    assert second.cutoff is True
    assert second.state.standby_w == settled.state.standby_w
    assert second.state.residual_ratio == settled.state.residual_ratio
    assert second.deficit_shown_kwh == pytest.approx(
        settled.deficit_shown_kwh + 4 * settled.standby_kwh, rel=0.05
    )


def test_a_second_cutoff_learns_from_energy_delivered_since():
    # Another run delivered 2 kWh without a trip → the ledger went 2 kWh further
    # past the mark: that, and only that, is new evidence.
    *_, settled = _run(_cut_state(), (0, 1, 2))
    mark = settled.state.cycle_cutoff_mark_kwh
    again = replace(
        settled.state,
        heating_prev=True,
        cycle_unclamped_kwh=settled.state.cycle_unclamped_kwh - 2.0,
    )
    *_, second = _run(again, (10, 11, 12))
    assert second.state.standby_w > settled.state.standby_w
    assert second.state.cycle_cutoff_mark_kwh < mark


def test_cutoff_waits_for_a_missing_water_reading():
    # Due to settle while the meter is briefly missing: its draws aren't in the
    # ledger yet, so learning now would chase a phantom surplus. Wait; settle on
    # the tick the reading (and its litres) returns.
    st = _cut_state()
    seen, _ = _run(st, (0, 1))
    waiting = tank.apply_tick(seen.state, PARAMS, _off_tick(2, water_counter_l=None))
    assert waiting.cutoff is False
    assert waiting.state.cutoff_pending_iso == _iso(0)
    back = tank.apply_tick(waiting.state, PARAMS, _off_tick(3, water_counter_l=1020.0))
    assert back.cutoff is True
    assert back.draw_kwh > 0


def test_cutoff_waits_for_a_missing_energy_reading():
    seen, _ = _run(_cut_state(), (0, 1))
    waiting = tank.apply_tick(seen.state, PARAMS, _off_tick(2, energy_counter_kwh=None))
    assert waiting.cutoff is False
    assert waiting.state.cutoff_pending_iso == _iso(0)


def test_no_cutoff_detected_across_an_unobserved_gap():
    # First tick after a restart: both states look freshly changed (startup
    # resets last_changed), so a trip during downtime would pass the margin.
    res = tank.apply_tick(_cut_state(), PARAMS, _off_tick(0, elapsed_s=1800.0))
    assert res.state.cutoff_pending_iso == ""
    assert res.state.heating_prev is False


def test_cutoff_in_a_post_trip_reheat_cycle_is_dropped():
    # < LEARN_MIN_CYCLE_HOURS since the anchor: past the first trip's level is
    # physics there, so no floor (it would discard real stored heat) and no learning.
    st = _cut_state(cycle_start_iso=_iso(-90), cycle_unclamped_kwh=-0.7, cycle_gross_kwh=0.5)
    *_, settled = _run(st, (0, 1, 2))
    assert settled.cutoff is False
    assert settled.state.cutoff_pending_iso == ""
    assert settled.state.cycle_display_lift_kwh == 0.0
    assert settled.state.standby_w == 100.0


def test_led_dropping_seconds_before_the_contactor_still_counts_as_a_cutoff():
    # 2026-10-24: the LED went off 22 s before the contactor. The tick between
    # the two must not record "idle", or the cut-off is lost.
    st = _cut_state()
    between = tank.apply_tick(
        st,
        PARAMS,
        _off_tick(0, contactor_on=True, contactor_on_for_s=3600.0, heating_off_for_s=10.0),
    )
    assert between.state.heating_prev is True
    cut = tank.apply_tick(
        between.state, PARAMS, _off_tick(1, heating_off_for_s=70.0, contactor_on_for_s=48.0)
    )
    assert cut.state.cutoff_pending_iso == _iso(1)


def test_an_idle_element_with_the_contactor_on_is_a_trip_not_a_heating_prev():
    st = _cut_state()
    idle = tank.apply_tick(
        st,
        PARAMS,
        _off_tick(0, contactor_on=True, contactor_on_for_s=3600.0, heating_off_for_s=45.0),
    )
    assert idle.state.heating_prev is False


def test_ambient_is_held_only_for_a_while():
    st = _state(deficit_kwh=5.0, standby_w=100.0, standby_w_per_k=2.0)
    read = tank.apply_tick(st, PARAMS, _inputs(now_iso=_iso(0), ambient_c=5.0))
    assert read.state.last_ambient_iso == _iso(0)
    held = tank.apply_tick(read.state, PARAMS, _inputs(now_iso=_iso(60), ambient_c=None))
    assert held.standby_w_now > 100.0
    expired = tank.apply_tick(
        held.state, PARAMS, _inputs(now_iso=_iso(60 * (tank.AMBIENT_HOLD_H + 1)), ambient_c=None)
    )
    assert expired.standby_w_now == 100.0
    assert expired.state.last_ambient_c is None


# ── should_boost (truth table) ────────────────────────────────────────────────


def test_boost_uncalibrated_never_fires():
    st = _state(calibrated=False, boost_armed=True)
    fire, _ = tank.should_boost(
        st, soc_value=0.10, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert fire is False


def test_boost_below_threshold_armed_fires_once():
    st = _state(calibrated=True, boost_armed=True, last_boost_iso="")
    fire, out = tank.should_boost(
        st, soc_value=0.10, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert fire is True
    assert out.boost_armed is False
    assert out.last_boost_iso == "2026-07-16T10:00:00+03:00"


def test_boost_rate_limited_within_interval():
    st = _state(calibrated=True, boost_armed=True, last_boost_iso="2026-07-16T07:00:00+03:00")
    # Only 3 h since the last boost (< 6 h) → suppressed.
    fire, out = tank.should_boost(
        st, soc_value=0.10, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert fire is False
    assert out.boost_armed is True  # still armed for later


def test_boost_fires_after_interval_elapsed():
    st = _state(calibrated=True, boost_armed=True, last_boost_iso="2026-07-16T03:00:00+03:00")
    # 7 h since the last boost (≥ 6 h) → fires.
    fire, _ = tank.should_boost(
        st, soc_value=0.10, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert fire is True


def test_boost_rearms_only_above_threshold_plus_margin():
    # Disarmed; SoC 30 % is below threshold+margin (35 %) → stays disarmed.
    st = _state(calibrated=True, boost_armed=False)
    fire, out = tank.should_boost(
        st, soc_value=0.30, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert fire is False
    assert out.boost_armed is False
    # SoC 40 % ≥ 35 % → re-arm (but doesn't fire — it's above the threshold).
    fire, out = tank.should_boost(
        st, soc_value=0.40, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert fire is False
    assert out.boost_armed is True


def test_boost_disarmed_below_threshold_does_not_fire():
    st = _state(calibrated=True, boost_armed=False)
    fire, out = tank.should_boost(
        st, soc_value=0.10, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert fire is False
    assert out.boost_armed is False


def test_boost_rearm_capped_at_full_for_high_thresholds():
    # Threshold 90 + margin 15 = 105 % is unreachable; the re-arm level is capped
    # at 100, which the control ledger reads exactly at an anchor.
    st = _state(calibrated=True, boost_armed=False)
    fire, out = tank.should_boost(
        st, soc_value=0.995, threshold_pct=90.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert out.boost_armed is False  # 99.5 % is not full
    fire, out = tank.should_boost(
        st,
        soc_value=tank.soc(0.0, CAP),  # an anchor: deficit 0 → exactly 1.0
        threshold_pct=90.0,
        now_iso="2026-07-16T10:00:00+03:00",
    )
    assert fire is False
    assert out.boost_armed is True


def test_boost_rearm_uncapped_below_the_cap_is_unchanged():
    # 20 + 15 = 35 < 100 → the ordinary margin still applies.
    st = _state(calibrated=True, boost_armed=False)
    _, out = tank.should_boost(
        st, soc_value=0.34, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert out.boost_armed is False
    _, out = tank.should_boost(
        st, soc_value=0.35, threshold_pct=20.0, now_iso="2026-07-16T10:00:00+03:00"
    )
    assert out.boost_armed is True


# ── counters unavailable across an anchor ─────────────────────────────────────


def _anchor_inputs(**over) -> TickInputs:
    base = dict(
        now_iso=_iso(0),
        elapsed_s=60.0,
        contactor_on=True,
        heating_on=False,
        contactor_on_for_s=200.0,
        heating_off_for_s=120.0,
    )
    base.update(over)
    return _inputs(**base)


def _wet_cycle_state(**over) -> TankState:
    base = dict(
        deficit_kwh=6.0,
        cycle_unclamped_kwh=1.0,
        calibrated=True,
        cycle_clean=True,
        cycle_liters=100.0,
        cycle_hot_liters_by_bucket=(0.0, 0.0, 0.0, 100.0),
        cycle_gross_kwh=10.0,
        cycle_start_iso="2026-07-16T00:00:00+03:00",
        energy_baseline_kwh=200.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(-1),
        standby_w=0.0,
        hot_fraction=0.25,
    )
    base.update(over)
    return _state(**base)


def test_anchor_with_energy_counter_unavailable_drops_baseline_and_skips_learning():
    st = _wet_cycle_state(pending_fallback_kwh=0.3)
    res = tank.apply_tick(
        st, PARAMS, _anchor_inputs(energy_counter_kwh=None, water_counter_l=1000.0)
    )
    assert res.anchored is True
    assert res.state.deficit_kwh == 0.0
    # The closed cycle's balance is missing the in-flight energy → no learning.
    assert res.state.hot_fraction_profile == st.hot_fraction_profile
    assert res.state.residual_ratio == st.residual_ratio
    # Baseline dropped, pending (the closed cycle's) cleared, new cycle dirty.
    assert res.state.energy_baseline_kwh is None
    assert res.state.pending_fallback_kwh == 0.0
    assert res.state.cycle_clean is False
    # The counter returns having counted +6 kWh before the anchor: adopted, not
    # credited against the new cycle.
    back = tank.apply_tick(
        res.state,
        PARAMS,
        _inputs(
            now_iso=_iso(30), elapsed_s=1740.0, energy_counter_kwh=206.0, water_counter_l=1000.0
        ),
    )
    assert back.energy_in_kwh == 0.0
    assert back.state.energy_baseline_kwh == 206.0
    assert back.state.cycle_unclamped_kwh >= 0.0  # no −6 kWh bogus "over-full"


def test_anchor_with_both_counters_present_still_learns():
    # Control for the test above: the same cycle with the counter present learns.
    st = _wet_cycle_state()
    res = tank.apply_tick(
        st, PARAMS, _anchor_inputs(energy_counter_kwh=200.0, water_counter_l=1000.0)
    )
    assert res.anchored is True
    assert res.state.hot_fraction_profile != ()
    assert res.state.cycle_clean is True
    assert res.state.energy_baseline_kwh == 200.0


def test_anchor_with_water_meter_unavailable_drops_its_baseline():
    st = _wet_cycle_state(pending_fallback_kwh=0.4)
    res = tank.apply_tick(
        st, PARAMS, _anchor_inputs(energy_counter_kwh=200.0, water_counter_l=None)
    )
    assert res.anchored is True
    assert res.state.hot_fraction_profile == st.hot_fraction_profile  # no learning
    assert res.state.water_baseline_l is None
    assert res.state.pending_fallback_kwh == 0.0
    assert res.state.cycle_clean is False
    assert res.state.energy_baseline_kwh == 200.0  # the present counter is kept
    # The meter returns 80 L higher (pre-anchor draw): adopted with zero draw.
    back = tank.apply_tick(
        res.state,
        PARAMS,
        _inputs(now_iso=_iso(1), energy_counter_kwh=200.0, water_counter_l=1080.0),
    )
    assert back.draw_kwh == 0.0
    assert back.draw_source == "none"
    assert back.state.water_baseline_l == 1080.0


def test_energy_outage_across_two_anchors_keeps_cycles_dirty():
    # The counter drops out, then two anchors pass before it returns. By the
    # second anchor the baseline is already gone — the cycle it opens must still
    # be dirty, or a later long cycle would learn from draws + standby with zero
    # delivered energy recorded.
    st = _wet_cycle_state()
    first = tank.apply_tick(
        st, PARAMS, _anchor_inputs(energy_counter_kwh=None, water_counter_l=1000.0)
    )
    assert first.anchored and first.state.cycle_clean is False
    assert first.state.energy_baseline_kwh is None
    # The contactor drops (latch releases), then a second trip — counter still out.
    off = tank.apply_tick(
        first.state,
        PARAMS,
        _inputs(now_iso=_iso(60), elapsed_s=3600.0, water_counter_l=1000.0, contactor_on=False),
    )
    heating = tank.apply_tick(
        off.state,
        PARAMS,
        _inputs(
            now_iso=_iso(290),
            water_counter_l=1000.0,
            contactor_on=True,
            heating_on=True,
        ),
    )
    second = tank.apply_tick(
        heating.state,
        PARAMS,
        _anchor_inputs(now_iso=_iso(300), energy_counter_kwh=None, water_counter_l=1000.0),
    )
    assert second.anchored is True
    assert second.state.cycle_clean is False  # still dirty: energy never came back
    # The counter returns mid-cycle: adopted, but this cycle stays dirty…
    back = tank.apply_tick(
        second.state,
        PARAMS,
        _inputs(now_iso=_iso(301), energy_counter_kwh=250.0, water_counter_l=1000.0),
    )
    assert back.state.energy_baseline_kwh == 250.0
    assert back.state.cycle_clean is False
    # …and the next anchor, with the counter present, opens a clean one.
    off2 = tank.apply_tick(
        back.state,
        PARAMS,
        _inputs(
            now_iso=_iso(360),
            elapsed_s=3540.0,
            energy_counter_kwh=250.0,
            water_counter_l=1000.0,
            contactor_on=False,
        ),
    )
    heating2 = tank.apply_tick(
        off2.state,
        PARAMS,
        _inputs(
            now_iso=_iso(586),
            water_counter_l=1000.0,
            energy_counter_kwh=250.0,
            contactor_on=True,
            heating_on=True,
        ),
    )
    third = tank.apply_tick(
        heating2.state,
        PARAMS,
        _anchor_inputs(now_iso=_iso(600), energy_counter_kwh=251.0, water_counter_l=1000.0),
    )
    assert third.anchored is True
    assert third.state.cycle_clean is True


def test_anchor_without_a_water_reading_opens_a_dirty_cycle():
    # Unavailable at the anchor — with or without an existing baseline — is a gap.
    st = _wet_cycle_state(water_baseline_l=None, water_baseline_iso="")
    res = tank.apply_tick(
        st, PARAMS, _anchor_inputs(energy_counter_kwh=200.0, water_counter_l=None)
    )
    assert res.anchored is True
    assert res.state.cycle_clean is False


# ── first water reading ───────────────────────────────────────────────────────


def test_first_water_reading_adopts_baseline_without_fallback():
    st = _state(deficit_kwh=5.0, calibrated=True, standby_w=0.0, pending_fallback_kwh=0.2)
    res = tank.apply_tick(st, PARAMS, _inputs(water_counter_l=41536.0))
    assert res.draw_source == "none"
    assert res.draw_kwh == 0.0
    assert res.state.cycle_clean is True
    assert res.state.water_baseline_l == 41536.0
    assert res.state.pending_fallback_kwh == 0.0
    # …and the next reading is an ordinary metered delta.
    nxt = tank.apply_tick(res.state, PARAMS, _inputs(now_iso=_iso(1), water_counter_l=41540.0))
    assert nxt.draw_source == "meter"
    assert nxt.draw_kwh == pytest.approx(tank.draw_kwh_from_liters(4.0, 0.25, 75.0, 12.0))


# ── slow water meters ─────────────────────────────────────────────────────────


def _meter_tick(state, minute, reading, changed_minute):
    return tank.apply_tick(
        state,
        PARAMS,
        _inputs(
            now_iso=_iso(minute),
            elapsed_s=60.0,
            water_counter_l=reading,
            water_changed_iso=_iso(changed_minute),
        ),
    )


def test_slow_meter_steps_are_rated_over_their_own_interval():
    # A meter publishing a 50 L step every 10 min during a long shower (5 L/min).
    # Its first step after idle can't be told from a burst (one-tick span →
    # misread), but once one 10-min interval has been seen the steps pass the
    # misread guard and the hot-flow cap sees 5 L/min, not 50 L/min.
    st = _state(
        deficit_kwh=5.0,
        calibrated=True,
        standby_w=0.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(-1),
        water_changed_iso=_iso(-600),  # idle for hours before the shower
    )
    reading = 1000.0
    sources = []
    hot_liters = []
    for minute in range(1, 41):
        if minute % 10 == 0:
            reading += 50.0
        changed = (minute // 10) * 10 if minute >= 10 else -600
        res = _meter_tick(st, minute, reading, changed)
        if minute % 10 == 0:
            sources.append(res.draw_source)
            hot_liters.append(res.state.cycle_liters - st.cycle_liters)
        st = res.state
    assert sources[0] == "fallback"  # first step after idle: indistinguishable
    assert sources[1:] == ["meter", "meter", "meter"]
    assert hot_liters[1:] == [pytest.approx(50.0)] * 3  # not clipped to 8 L
    assert st.water_cadence_min == pytest.approx(10.0)


def test_fast_meter_keeps_one_tick_caps():
    # A responsive meter (2 L every 30 s) teaches a sub-minute cadence, so its
    # first 20 L step after idle is still clipped at 8 L/tick like before.
    st = _state(
        deficit_kwh=5.0,
        calibrated=True,
        standby_w=0.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(29),  # read (unchanged) every tick while idle
        water_changed_iso=_iso(0),
        water_cadence_min=0.5,
    )
    res = _meter_tick(st, 30, 1020.0, 29.9)  # after 30 min idle
    assert res.draw_source == "meter"
    assert res.state.cycle_liters - st.cycle_liters == pytest.approx(8.0)


def test_isolated_small_draws_never_raise_the_cadence():
    # A responsive meter with isolated 2 L draws 10 min apart: every step is
    # plausible over one tick, so nothing evidences batching — an unknown cadence
    # stays at one tick (0) and a learned sub-minute one doesn't creep up.
    for start_cadence in (0.0, 0.5):
        st = _state(
            deficit_kwh=5.0,
            water_baseline_l=1000.0,
            water_baseline_iso=_iso(-1),
            water_changed_iso=_iso(-10),
            water_cadence_min=start_cadence,
        )
        reading = 1000.0
        for minute in range(60):
            if minute % 10 == 0:
                reading += 2.0
            st = _meter_tick(st, minute, reading, (minute // 10) * 10).state
        assert st.water_cadence_min == start_cadence


def test_rejected_readings_do_not_train_the_cadence():
    base = dict(
        deficit_kwh=5.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(-1),
        water_changed_iso=_iso(-10),
    )
    # Rollback / reset (negative delta) → misread, cadence untouched.
    res = _meter_tick(_state(**base), 0, 900.0, 0)
    assert res.draw_source == "fallback"
    assert res.state.water_cadence_min == 0.0
    # A spike implausible even over the meter's own 10-min interval (100 L/min).
    res = _meter_tick(_state(**base), 0, 2000.0, 0)
    assert res.draw_source == "fallback"
    assert res.state.water_cadence_min == 0.0
    # A first-reading adoption doesn't train it either.
    res = _meter_tick(_state(deficit_kwh=5.0), 0, 1000.0, 0)
    assert res.state.water_cadence_min == 0.0


def test_batched_step_raises_cadence_but_is_itself_rejected():
    # 60 L one tick after a change 12 min ago: impossible over 1 min, plausible
    # (5 L/min) over the meter's own interval → the cadence learns 12 min, while
    # the step itself isn't charged (it can't yet be told from an OCR spike).
    st = _state(
        deficit_kwh=5.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(-1),
        water_changed_iso=_iso(-12),
    )
    res = _meter_tick(st, 0, 1060.0, 0)
    assert res.draw_source == "fallback"
    assert res.state.water_cadence_min == pytest.approx(12.0)


def test_unchanged_reading_keeps_the_change_stamp():
    st = _state(
        deficit_kwh=5.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(-1),
        water_changed_iso=_iso(-5),
    )
    res = tank.apply_tick(st, PARAMS, _inputs(now_iso=_iso(0), water_counter_l=1000.0))
    assert res.state.water_baseline_iso == _iso(0)  # read time advances
    assert res.state.water_changed_iso == _iso(-5)  # change time doesn't


# ── counter source changes ────────────────────────────────────────────────


def test_rebind_sources_rebaselines_a_changed_entity():
    st = _state(
        energy_baseline_kwh=100.0,
        energy_source="sensor.lvv_energy",
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(-1),
        water_source="sensor.water",
        pending_fallback_kwh=0.2,
        cycle_clean=True,
    )
    out = tank.rebind_sources(st, "sensor.lvv_energy_2", "sensor.water")
    assert out.energy_source == "sensor.lvv_energy_2"
    assert out.energy_baseline_kwh is None
    assert out.water_baseline_l == 1000.0  # unchanged source kept
    assert out.pending_fallback_kwh == 0.2
    assert out.cycle_clean is False
    # The new counter's (much higher) first reading is adopted, not credited.
    res = tank.apply_tick(out, PARAMS, _inputs(energy_counter_kwh=8115.0))
    assert res.energy_in_kwh == 0.0
    assert res.state.energy_baseline_kwh == 8115.0


def test_rebind_sources_water_change_and_unchanged_noop():
    st = _state(
        water_baseline_l=1000.0,
        water_source="sensor.water",
        water_cadence_min=10.0,
        water_missing_since_iso=_iso(-5),
        pending_fallback_kwh=0.2,
        deferred_water_fallback_kwh=0.3,
    )
    assert tank.rebind_sources(st, "", "sensor.water") is st  # nothing changed
    out = tank.rebind_sources(st, "", "sensor.water_new")
    assert out.water_baseline_l is None
    assert out.water_cadence_min == 0.0
    assert out.water_missing_since_iso == ""
    assert out.pending_fallback_kwh == 0.0
    assert out.deferred_water_fallback_kwh is None
    assert out.cycle_clean is False
    seeded = _meter_tick(out, 0, 2000.0, 0).state
    idle = _meter_tick(seeded, 9, 2000.0, 0).state
    burst = _meter_tick(idle, 10, 2020.0, 10)
    assert burst.state.cycle_liters == pytest.approx(8.0)


def test_rebind_sources_adopts_when_nothing_was_recorded():
    # State saved before sources were recorded: adopt the configured entities
    # without re-baselining, so the upgrade loses no energy.
    st = _state(energy_baseline_kwh=100.0, water_baseline_l=1000.0)
    out = tank.rebind_sources(st, "sensor.lvv_energy", "sensor.water")
    assert out.energy_source == "sensor.lvv_energy"
    assert out.water_source == "sensor.water"
    assert out.energy_baseline_kwh == 100.0
    assert out.water_baseline_l == 1000.0
    assert out.cycle_clean is True


# ── deficit_minutes_from_kwh ──────────────────────────────────────────────────


def test_deficit_minutes_from_kwh():
    assert tank.deficit_minutes_from_kwh(3.0, 3.0) == pytest.approx(60.0)
    assert tank.deficit_minutes_from_kwh(1.5, 3.0) == pytest.approx(30.0)


def test_deficit_minutes_rejects_nonpositive_power():
    with pytest.raises(ValueError):
        tank.deficit_minutes_from_kwh(5.0, 0.0)


# ── liters_at_temp / showers_left ─────────────────────────────────────────────


def test_liters_at_temp():
    # 5 kWh available at 40 °C mix, 12 °C inlet → ΔT 28 K.
    assert tank.liters_at_temp(5.0, 12.0) == pytest.approx(5.0 / (28.0 * K))


def test_liters_at_temp_delta_t_floored():
    assert tank.liters_at_temp(5.0, 45.0, 40.0) == pytest.approx(5.0 / (1.0 * K))


def test_liters_at_temp_negative_available_is_zero():
    assert tank.liters_at_temp(-1.0, 12.0) == 0.0


def test_showers_left():
    assert tank.showers_left(160.0) == pytest.approx(4.0)
    assert tank.showers_left(0.0) == 0.0
    assert tank.showers_left(160.0, per_shower=0.0) == 0.0


# ── HA-free contract ──────────────────────────────────────────────────────────


def test_no_homeassistant_import():
    src = _PATH.read_text()
    assert "homeassistant" not in src


def test_reenergizing_an_idle_element_does_not_create_another_anchor():
    state = _state(
        deficit_kwh=1.0,
        calibrated=True,
        anchor_latched=True,
        last_anchor_iso=_iso(-60),
        last_tick_iso=_iso(),
        energy_baseline_kwh=100.0,
        water_baseline_l=1000.0,
    )
    common = dict(
        energy_counter_kwh=100.0,
        water_counter_l=1000.0,
        heating_on=False,
        heating_off_for_s=120.0,
        contactor_on_for_s=120.0,
    )
    off = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(1), contactor_on=False, **common))
    idle = tank.apply_tick(off.state, PARAMS, _inputs(now_iso=_iso(2), contactor_on=True, **common))
    assert not idle.anchored
    assert idle.state.deficit_kwh > 1.0
    common.update(contactor_on=True, heating_on=True)
    heated = tank.apply_tick(idle.state, PARAMS, _inputs(now_iso=_iso(3), **common))
    assert heated.state.heated_since_anchor
    common.update(heating_on=False, energy_counter_kwh=100.05)
    trip = tank.apply_tick(heated.state, PARAMS, _inputs(now_iso=_iso(5), **common))
    assert trip.anchored
    assert not trip.state.heated_since_anchor


def test_energy_counter_spike_keeps_last_trusted_baseline():
    state = _state(energy_baseline_kwh=100.0, last_tick_iso=_iso(), water_baseline_l=1000.0)
    common = dict(water_counter_l=1000.0, rated_power_kw=3.0)
    bad = tank.apply_tick(
        state, PARAMS, _inputs(now_iso=_iso(1), energy_counter_kwh=1000.0, **common)
    )
    assert bad.energy_in_kwh == 0.0
    assert not bad.energy_reading_valid
    assert not bad.state.cycle_clean
    recovered = tank.apply_tick(
        bad.state, PARAMS, _inputs(now_iso=_iso(2), energy_counter_kwh=100.05, **common)
    )
    assert recovered.energy_in_kwh == pytest.approx(0.05)
    assert recovered.energy_reading_valid


def test_energy_counter_reset_cannot_teach_anchor():
    state = _state(
        deficit_kwh=4.0,
        cycle_start_iso=_iso(-1200),
        last_anchor_iso=_iso(-1200),
        calibrated=True,
        energy_baseline_kwh=100.0,
        last_tick_iso=_iso(),
        water_baseline_l=1000.0,
    )
    common = dict(water_counter_l=1000.0, rated_power_kw=3.0, energy_counter_kwh=0.0)
    reset = tank.apply_tick(
        state, PARAMS, _inputs(now_iso=_iso(1), heating_on=True, contactor_on=True, **common)
    )
    assert not reset.state.cycle_clean
    trip = tank.apply_tick(
        reset.state,
        PARAMS,
        _inputs(
            now_iso=_iso(3),
            heating_on=False,
            contactor_on=True,
            contactor_on_for_s=120,
            heating_off_for_s=120,
            **common,
        ),
    )
    assert trip.anchored
    assert trip.state.standby_w == state.standby_w


def test_ocr_spike_does_not_erase_the_next_trusted_draw():
    state = _state(water_baseline_l=1000.0, water_baseline_iso=_iso(), last_tick_iso=_iso())
    bad = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(1), water_counter_l=9000.0))
    assert bad.state.water_baseline_l == 1000.0
    repeated = tank.apply_tick(bad.state, PARAMS, _inputs(now_iso=_iso(2), water_counter_l=9000.0))
    assert repeated.state.water_baseline_l == 1000.0
    valid = tank.apply_tick(
        repeated.state, PARAMS, _inputs(now_iso=_iso(3), water_counter_l=1020.0)
    )
    assert valid.draw_source == "meter"
    assert valid.state.cycle_liters == pytest.approx(20.0)


def test_dry_water_recovery_does_not_refund_fallback_lost_to_full_deficit_clamp():
    state = _state(
        deficit_kwh=CAP,
        cycle_unclamped_kwh=CAP,
        standby_w=0.0,
        water_baseline_l=1000.0,
        water_baseline_iso=_iso(),
        water_missing_since_iso=_iso(),
        last_tick_iso=_iso(15),
    )
    missing = tank.apply_tick(state, PARAMS, _inputs(now_iso=_iso(16), water_counter_l=None))
    assert missing.state.pending_fallback_kwh > 0
    final = tank.apply_tick(
        missing.state, PARAMS, _inputs(now_iso=_iso(17), water_counter_l=1000.0)
    )
    assert final.state.deficit_kwh == CAP
    assert final.state.cycle_unclamped_kwh == CAP
    assert final.state.pending_fallback_kwh == 0


def test_capped_standby_does_not_create_imaginary_cutoff_recovery():
    state = _state(
        calibrated=True,
        standby_w=240.0,
        standby_w_per_k=14.0,
        cycle_cold_kh=200.0,
        cycle_gross_kwh=3.2,
        cycle_standby_capped=True,
        cycle_standby_kwh=3.2,
    )
    learned, extra = tank.learn_from_cutoff(state, PARAMS, 8.0, -3.0)
    assert extra == 0.0
    assert learned.standby_w == state.standby_w
    assert learned.standby_w_per_k == state.standby_w_per_k
    assert tank._standby_over_cycle_kwh(state, 8.0) == 3.2


def test_energy_counter_accepts_coarse_batch_supported_by_observed_heating():
    state = _state(energy_baseline_kwh=100.0, last_tick_iso=_iso(), water_baseline_l=1000.0)
    common = dict(
        water_counter_l=1000.0,
        rated_power_kw=3.0,
        contactor_on=True,
        heating_on=True,
    )
    for minute in range(1, 30):
        state = tank.apply_tick(
            state,
            PARAMS,
            _inputs(
                now_iso=_iso(minute),
                energy_counter_kwh=100.0,
                **common,
            ),
        ).state
    batch = tank.apply_tick(
        state,
        PARAMS,
        _inputs(
            now_iso=_iso(30),
            energy_counter_kwh=101.5,
            **common,
        ),
    )
    assert batch.energy_reading_valid
    assert batch.energy_in_kwh == 1.5


def test_dry_water_recovery_refunds_provisional_draw_after_intervening_heat():
    state = _state(
        deficit_kwh=4.0,
        cycle_unclamped_kwh=4.0,
        standby_w=0.0,
        water_baseline_l=1000.0,
        energy_baseline_kwh=100.0,
        water_baseline_iso=_iso(),
        water_missing_since_iso=_iso(),
        last_tick_iso=_iso(16),
        deferred_water_fallback_kwh=0.0,
    )
    wait = tank.apply_tick(
        state,
        PARAMS,
        _inputs(
            now_iso=_iso(17),
            energy_counter_kwh=100.0,
            water_counter_l=None,
        ),
    )
    warm = tank.apply_tick(
        wait.state,
        PARAMS,
        _inputs(
            now_iso=_iso(18),
            energy_counter_kwh=100.5,
            water_counter_l=None,
        ),
    )
    assert warm.state.deficit_kwh > 3.5
    dry = tank.apply_tick(
        warm.state,
        PARAMS,
        _inputs(
            now_iso=_iso(19),
            energy_counter_kwh=100.5,
            water_counter_l=1000.0,
        ),
    )
    assert dry.state.pending_fallback_kwh == 0
    assert dry.state.deficit_kwh == pytest.approx(3.5)
    assert dry.state.cycle_unclamped_kwh == pytest.approx(3.5)
