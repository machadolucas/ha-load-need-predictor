"""Pure prediction model for Load Need Predictor.

**This module imports nothing from Home Assistant.** It is the testable heart of
the integration and is loaded standalone (via ``importlib``) by the pure unit
tests, so keep it dependency-free.

Why the model looks the way it does (see CLAUDE.md for the full analysis): on
~3–4 months of long-term statistics, daily hot-water energy turned out to be
dominated by stochastic *draw*, with temperature/season and total-water carrying
no usable day-ahead signal — a flat constant beat every weather model. The one
feature with real leverage, occupancy, has no statistics history. So the model
is a calibrated constant gated by occupancy:

    predicted_kWh = occupancy_factor × [E_base + E_draw_per_person × people_home]
                    + guest_bonus × guests
    predicted_kWh ×= gain                      # online EWMA drift correction
                                               # (→ true actual/pre-gain ratio)
    minutes = clamp(predicted_kWh / rated_kW × 60, min, max)

``E_base`` / ``E_draw_per_person`` are seeded from priors and refined from
self-logged data; ``gain`` tracks slow drift day to day. Temperature/water live
on the ``FeatureVector`` only so they are logged for a future v2 — the v1
``predict_kwh`` never reads them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

# ── Seed priors (cold start, day 1) ──────────────────────────────────────────
# Back-solved from the observed ~7.3 kWh/day mean: 2 people ≈ 3.0 + 2×2.2 = 7.4.
SEED_E_BASE = 3.0  # kWh/day: standby + minimal-occupancy floor (~p10 of observed)
SEED_E_DRAW_PER_PERSON = 2.2  # kWh per resident physically home that day
SEED_GUEST_BONUS = 2.5  # kWh added when guests are present (~1 extra person)
SEED_GAIN = 1.0  # neutral multiplicative calibration
SEED_EMPTY_HOUSE_FACTOR = 0.4  # scale base when nobody is home (still some standby)

# ── Online-gain tuning ───────────────────────────────────────────────────────
GAIN_BETA = 0.15  # EWMA weight on the newest day → ~6-day half-life
GAIN_MIN = 0.7  # anti-drift guardrail: the gain may correct ±50%, never run away
GAIN_MAX = 1.5
RATIO_MIN = 0.5  # reject single-day outliers before they hit the gain
RATIO_MAX = 2.0

# ── Prior ↔ empirical blend ──────────────────────────────────────────────────
# The prior is worth this many days of data; after ~N_PRIOR logged days the
# empirical estimate carries half the weight.
N_PRIOR = 10

# ── Data-quality gate (kWh/day) ──────────────────────────────────────────────
# Exclude meter resets / zero-read days from calibration (≈5 of 90 in the data).
ENERGY_VALID_MIN = 0.2
ENERGY_VALID_MAX = 18.0

# ── Output rounding ──────────────────────────────────────────────────────────
DEFAULT_STEP_MINUTES = 15  # the scheduler's target number accepts 15-min steps

MODEL_VERSION = "v1"


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` to the inclusive ``[lo, hi]`` range."""
    return max(lo, min(value, hi))


@dataclass(frozen=True)
class FeatureVector:
    """Inputs for one day's prediction.

    Only ``people_home`` and ``guests`` drive the v1 model; the remaining fields
    are recorded for evaluation and a future weather-aware model but are not read
    by :func:`predict_kwh`.

    ``people_home`` is a count of residents (see ``occupancy`` for how it's
    measured — residents home for most of the trailing day). ``guests`` is a
    *guest-equivalent weight* (not a 0/1 flag): e.g. 0 for none, ~0.5 for a short
    visit, ~2.0 for a long one. The model multiplies ``guest_bonus`` by it.
    """

    people_home: int
    guests: float = 0.0
    weekend: bool = False
    # Log-only context (None when the source sensor is missing/unavailable).
    supply_temp: float | None = None
    outdoor_temp: float | None = None
    inside_temp: float | None = None
    water_total_delta: float | None = None


@dataclass(frozen=True)
class ModelState:
    """The learnable + seeded parameters. Immutable; updates return a new state."""

    e_base: float = SEED_E_BASE
    e_draw_per_person: float = SEED_E_DRAW_PER_PERSON
    guest_bonus: float = SEED_GUEST_BONUS
    gain: float = SEED_GAIN
    empty_house_factor: float = SEED_EMPTY_HOUSE_FACTOR
    sample_count: int = 0  # valid daily outcomes folded in so far (confidence)
    version: str = MODEL_VERSION
    # ── Deficit carryover (backlog across predict→predict cycles) ──────────────
    # A one-number proxy for tank state-of-charge: runtime (minutes) still owed
    # because the scheduler skipped/under-ran past cycles. ``pending_owed_minutes``
    # is the *uncapped* ask of the currently-open cycle and ``cycle_start_iso`` is
    # when it opened — together they let the next predict measure how much
    # actually ran and roll the unmet remainder forward. All neutral (0 / "")
    # when no controlled-switch entity is configured, so the model degrades to
    # the plain daily predictor. See :func:`close_cycle` / :func:`open_cycle`.
    deficit_minutes: float = 0.0
    pending_owed_minutes: float = 0.0
    cycle_start_iso: str = ""


def default_model_state() -> ModelState:
    """The seeded model used on day 1, before any data has been logged."""
    return ModelState()


def build_features(snapshot: dict) -> FeatureVector:
    """Assemble a :class:`FeatureVector` from a plain snapshot dict.

    The Home-Assistant layer (occupancy + statistics sources) produces the dict;
    this stays pure so it is unit-testable. Occupancy missing → assume one person
    present (conservative: never under-serve the tank). Context temps stay ``None``
    when absent.
    """
    people = snapshot.get("people_home")
    people = 1 if people is None else max(0, int(people))
    return FeatureVector(
        people_home=people,
        guests=_opt_float(snapshot.get("guests")) or 0.0,
        weekend=bool(snapshot.get("weekend", False)),
        supply_temp=_opt_float(snapshot.get("supply_temp")),
        outdoor_temp=_opt_float(snapshot.get("outdoor_temp")),
        inside_temp=_opt_float(snapshot.get("inside_temp")),
        water_total_delta=_opt_float(snapshot.get("water_total_delta")),
    )


def _opt_float(value) -> float | None:
    """Coerce to float, or ``None`` if missing/unparseable (log-only fields)."""
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def predict_kwh(state: ModelState, features: FeatureVector) -> float:
    """Predict the day's delivered energy (kWh) from occupancy + guests."""
    people = max(0, features.people_home)
    occupancy_factor = 1.0 if people > 0 else state.empty_house_factor
    base = state.e_base + state.e_draw_per_person * people
    kwh = occupancy_factor * base
    # guests is a guest-equivalent weight (0 / ~0.5 short visit / ~2.0 long visit),
    # so the bonus scales with how much the guests are expected to draw.
    kwh += state.guest_bonus * max(0.0, features.guests)
    kwh *= state.gain
    return max(0.0, kwh)


def kwh_to_minutes(kwh: float, rated_power_kw: float) -> float:
    """Convert delivered energy to heater runtime minutes at the rated power."""
    if rated_power_kw <= 0:
        raise ValueError("rated_power_kw must be positive")
    return kwh / rated_power_kw * 60.0


def clamp_minutes(
    minutes: float,
    min_minutes: float,
    max_minutes: float,
    step: int = DEFAULT_STEP_MINUTES,
) -> int:
    """Round to the nearest ``step`` and clamp inside ``[min, max]``.

    The bounds are pulled *inward* to the nearest step multiple (ceil the low
    bound, floor the high bound) so the result is always a valid step value that
    still respects the safety floor and the cap. If no step multiple fits the
    band, the floor-rounded cap wins (never above ``max_minutes``, never < 0).
    """
    lo = math.ceil(min_minutes / step) * step
    hi = max(0, math.floor(max_minutes / step) * step)
    if hi < lo:
        # Degenerate config (no step multiple inside [min, max], e.g. min=max=40;
        # the config flow now rejects these, but legacy entries may carry one):
        # honour the cap, never the floor — the scheduler's number must not be
        # asked for more than the user allowed, and never for a negative runtime.
        return int(hi)
    val = round(minutes / step) * step
    return int(_clamp(val, lo, hi))


def predict_minutes(
    state: ModelState,
    features: FeatureVector,
    *,
    rated_power_kw: float,
    min_minutes: float,
    max_minutes: float,
    step: int = DEFAULT_STEP_MINUTES,
) -> int:
    """End-to-end: features → kWh → clamped runtime minutes for the scheduler."""
    kwh = predict_kwh(state, features)
    minutes = kwh_to_minutes(kwh, rated_power_kw)
    return clamp_minutes(minutes, min_minutes, max_minutes, step)


# ── Deficit carryover ─────────────────────────────────────────────────────────
# The scheduler decides *when* to run and may skip/defer a day on price or solar.
# Neither side carries the unmet runtime forward, so a skipped day is lost. These
# two pure functions implement a bounded backlog: the open cycle records what we
# asked the tank to absorb; the next predict measures how much actually ran
# (commanded switch on-time, from the recorder — *not* the thermostat-gated
# energy meter) and rolls the remainder forward. An over-ask self-heals: the
# contactor stays commanded so it clears to 0, while the tank thermostat trips
# early to keep the water from overheating. See the coordinator for the wiring.


def close_cycle(pending_owed_minutes: float, commanded_minutes: float, cap_minutes: float) -> float:
    """Backlog (minutes) left after a predict→predict cycle.

    ``pending_owed_minutes`` is what that cycle asked the tank to absorb (its
    fresh need + the backlog carried in). ``commanded_minutes`` is how long the
    load was actually switched on over the cycle (any source). Whatever did not
    run rolls forward, clamped to ``[0, cap]`` so a long skip can't build an
    unbounded backlog and a generous run clears it to zero.
    """
    residual = max(0.0, pending_owed_minutes) - max(0.0, commanded_minutes)
    return _clamp(residual, 0.0, max(0.0, cap_minutes))


def open_cycle(
    need_minutes: float,
    deficit_minutes: float,
    min_minutes: float,
    max_minutes: float,
    step: int = DEFAULT_STEP_MINUTES,
) -> tuple[float, int]:
    """Begin a cycle: return ``(pending_owed, pushed_target)``.

    ``pending_owed`` is the *uncapped* ask (this cycle's need + carried backlog),
    kept uncapped so a deficit the per-day ``max`` clamp can't satisfy persists
    into the next cycle. ``pushed_target`` is that ask clamped to the load's
    runtime band — the value sent to the scheduler. With ``deficit_minutes`` 0
    this reduces to :func:`predict_minutes`' clamping, so the no-backlog path is
    byte-for-byte the plain predictor.
    """
    pending_owed = max(0.0, need_minutes) + max(0.0, deficit_minutes)
    pushed = clamp_minutes(pending_owed, min_minutes, max_minutes, step)
    return pending_owed, pushed


def explain_load(
    state: ModelState,
    features: FeatureVector,
    *,
    rated_power_kw: float,
    min_minutes: float,
    max_minutes: float,
    step: int = DEFAULT_STEP_MINUTES,
    deficit_minutes: float = 0.0,
) -> dict:
    """Break the prediction into its terms for a human-readable rationale.

    Returns every intermediate the dashboard card needs to *explain* the number
    in plain language — the inputs, the model parameters, each kWh contribution,
    and the final clamped minutes. It recomputes the same arithmetic as
    :func:`predict_kwh` / :func:`predict_minutes`; the pure tests assert the two
    agree so this can never silently drift from the real prediction.

    ``predicted_minutes`` is the occupancy need alone (it equals
    :func:`predict_minutes`); ``deficit_minutes`` is the carried backlog and
    ``target_minutes`` is what the scheduler is actually asked to run
    (``need + backlog``, clamped — it equals :func:`open_cycle`'s pushed value).
    """
    people = max(0, features.people_home)
    occupancy_factor = 1.0 if people > 0 else state.empty_house_factor
    base = state.e_base + state.e_draw_per_person * people
    occupied_kwh = occupancy_factor * base
    guest_kwh = state.guest_bonus * max(0.0, features.guests)
    pre_gain_kwh = occupied_kwh + guest_kwh
    predicted_kwh = max(0.0, pre_gain_kwh * state.gain)
    raw_minutes = kwh_to_minutes(predicted_kwh, rated_power_kw)
    minutes = clamp_minutes(raw_minutes, min_minutes, max_minutes, step)
    deficit = max(0.0, deficit_minutes)
    pending, target_minutes = open_cycle(raw_minutes, deficit, min_minutes, max_minutes, step)
    # "clamped" = the safety floor or cap moved the answer (vs. only step-rounding).
    stepped = round(pending / step) * step
    return {
        # Inputs (the day's feature snapshot).
        "people_home": people,
        "guests": features.guests,
        "weekend": features.weekend,
        "context": {
            "supply_temp": features.supply_temp,
            "outdoor_temp": features.outdoor_temp,
            "inside_temp": features.inside_temp,
            "water_total_delta": features.water_total_delta,
        },
        # Model parameters in force.
        "e_base": state.e_base,
        "e_draw_per_person": state.e_draw_per_person,
        "guest_bonus": state.guest_bonus,
        "empty_house_factor": state.empty_house_factor,
        "gain": state.gain,
        "sample_count": state.sample_count,
        "model_version": state.version,
        # Derived terms (the steps of the formula).
        "occupancy_factor": occupancy_factor,
        "base_kwh": base,
        "occupied_kwh": occupied_kwh,
        "guest_kwh": guest_kwh,
        "pre_gain_kwh": pre_gain_kwh,
        "predicted_kwh": predicted_kwh,
        "raw_minutes": raw_minutes,
        "predicted_minutes": minutes,
        # Deficit carryover: backlog owed + the actual target pushed (need + backlog).
        "deficit_minutes": round(deficit, 1),
        "target_minutes": target_minutes,
        "clamped": target_minutes != stepped,
        # Conversion / clamp config (so the card can show the limits applied).
        "rated_power_kw": rated_power_kw,
        "min_minutes": min_minutes,
        "max_minutes": max_minutes,
    }


def is_valid_delivery(
    kwh: float | None,
    lo: float = ENERGY_VALID_MIN,
    hi: float = ENERGY_VALID_MAX,
) -> bool:
    """True when a measured daily delivery is plausible (not a meter reset)."""
    return kwh is not None and lo <= kwh <= hi


def update_gain(
    state: ModelState,
    predicted_kwh: float,
    actual_kwh: float,
    *,
    predicted_gain: float | None = None,
    beta: float = GAIN_BETA,
) -> ModelState:
    """EWMA-update the calibration gain from one day's actual/predicted ratio.

    ``predicted_kwh`` already has the gain in force *at prediction time* baked
    in, so ``actual / predicted`` is the ratio to the *pre-gain* model scaled by
    ``1 / g_pred``. EWMA-ing that raw ratio has the fixed point ``g = true / g``
    — i.e. ``√true`` — so the target is re-scaled by ``predicted_gain``
    (``g_pred · ratio`` → converges to the true ratio). ``predicted_gain``
    defaults to the current gain for legacy rows that didn't record it.

    No-op for a near-zero prediction (ratio undefined). The ratio and the gain
    are both clamped so a single wild day can't destabilise the model.
    """
    if predicted_kwh <= 0.5:
        return state
    g_pred = state.gain if predicted_gain is None or predicted_gain <= 0 else predicted_gain
    ratio = _clamp(actual_kwh / predicted_kwh, RATIO_MIN, RATIO_MAX)
    target = g_pred * ratio
    new_gain = _clamp((1.0 - beta) * state.gain + beta * target, GAIN_MIN, GAIN_MAX)
    return replace(state, gain=new_gain)


def apply_observation(
    state: ModelState,
    predicted_kwh: float,
    actual_kwh: float,
    *,
    predicted_gain: float | None = None,
) -> ModelState:
    """Fold one valid day's outcome into the model: update gain + bump count.

    The caller must gate on :func:`is_valid_delivery` first. ``predicted_gain``
    is the gain the prediction was made with (see :func:`update_gain`).
    """
    state = update_gain(state, predicted_kwh, actual_kwh, predicted_gain=predicted_gain)
    return replace(state, sample_count=state.sample_count + 1)


def energy_balance_demand(
    delivered_kwh: float, deficit_end_kwh: float, deficit_prev_kwh: float
) -> float:
    """Demand drawn over a window from energy in and the tank's Δ state-of-charge.

    Energy conservation over the capture→capture window: what the household
    drew = what the element delivered + how much deeper the tank's deficit got
    (a refill day delivers backlog *on top of* demand, so its Δdeficit is
    negative; a skipped day under-delivers and the deficit grows). Unlike the
    raw meter, this is a demand sample whatever the scheduler did, so it can
    teach the gain on skip/refill days. Floored at 0 (model noise on an empty
    house can't mean negative draw).
    """
    return max(0.0, delivered_kwh + deficit_end_kwh - deficit_prev_kwh)


def blend_param(prior: float, empirical: float, n: int, n_prior: int = N_PRIOR) -> float:
    """Sample-count weighted blend of a prior and an empirical estimate."""
    return (n_prior * prior + n * empirical) / (n_prior + n)


def refit_occupancy_params(
    rows: Sequence[tuple[float, ...]],
    *,
    guest_bonus: float = SEED_GUEST_BONUS,
    empty_house_factor: float = SEED_EMPTY_HOUSE_FACTOR,
) -> tuple[float, float] | None:
    """2-parameter OLS of the de-gained occupancy demand on ``people_home``.

    ``rows`` holds ``(people_home, kwh)`` or ``(people_home, kwh, guests, gain)``
    (guests default 0, gain 1). ``kwh`` is what :func:`predict_kwh` models —
    ``gain × (factor × (E_base + E_draw × p) + guest_bonus × guests)`` — so each
    row is first mapped back to the bracket this fit estimates: divide out the
    row's gain (else the online gain double-applies on top of the refit), drop
    the guest term, and for ``p == 0`` rows divide by ``empty_house_factor``
    (an empty house is scaled, not a lower point on the same line). Then
    ``y ~ p`` by OLS → ``(e_base, e_draw_per_person)``, each floored at 0 since
    negatives are unphysical.

    ``None`` when the structure isn't identifiable: the contract needs at least
    one zero-person day (pins ``E_base``) *and* one multi-person day (``p ≥ 2``,
    so the slope isn't just a 0-vs-1 contrast).
    """
    pts: list[tuple[float, float]] = []
    for row in rows:
        people = max(0.0, float(row[0]))
        kwh = float(row[1])
        guests = max(0.0, float(row[2])) if len(row) > 2 and row[2] is not None else 0.0
        gain = float(row[3]) if len(row) > 3 and row[3] else 1.0
        y = kwh / gain - guest_bonus * guests
        if people == 0:
            if empty_house_factor <= 0:
                continue  # an empty house carries no E_base information then
            y /= empty_house_factor
        pts.append((people, y))
    if not any(p == 0 for p, _ in pts) or not any(p >= 2 for p, _ in pts):
        return None
    xs = [p for p, _ in pts]
    ys = [y for _, y in pts]
    n = len(pts)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    sxx = sum((x - mean_x) ** 2 for x in xs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    if sxx == 0:
        return None
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    return (max(0.0, intercept), max(0.0, slope))


def rolling_mae(errors: Sequence[float | None]) -> float:
    """Mean absolute error over the given errors (None entries ignored)."""
    vals = [abs(e) for e in errors if e is not None]
    if not vals:
        return 0.0
    return sum(vals) / len(vals)
