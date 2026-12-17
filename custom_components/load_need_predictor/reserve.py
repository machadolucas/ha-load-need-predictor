"""Pure hot-water reserve forecast for consumers of the tank charge sensor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TypedDict

from .tank_model import KWH_PER_LITER_KELVIN

_HOUR = timedelta(hours=1)
_HORIZON = timedelta(hours=36)
_RECOVERY_TIME = timedelta(hours=2)
_ANCHOR_MAX_AGE = timedelta(hours=48)
_HYSTERESIS_PCT = 5.0


@dataclass(frozen=True)
class ReservePolicy:
    """The minimum charge and the shower energy to hold above it."""

    floor_pct: float = 35.0
    showers: int = 2
    shower_liters: float = 90.0


@dataclass
class DrawHour:
    """Recency-weighted metered energy and coverage for a local hour of day."""

    kwh: float = 0.0
    hours: float = 0.0
    updated_at: str = ""

    def weight(self, now: datetime) -> float:
        """Give historical samples a two-week half-life."""
        if not self.updated_at:
            return 0.0
        age_days = max(0.0, (now - datetime.fromisoformat(self.updated_at)).total_seconds()) / 86400
        return 2.0 ** (-age_days / 14)


@dataclass
class ReserveState:
    """Forecast-only state, independent of the tank and runtime learners."""

    profile: list[DrawHour] = field(default_factory=lambda: [DrawHour() for _ in range(24)])
    recovery_by: str = ""
    urgent: bool = False
    water_entity: str = ""

    def observe(self, now: datetime, elapsed_s: float, metered_kwh: float) -> None:
        """Accumulate valid occupied readings and skip gaps and fallback estimates."""
        if not 0 < elapsed_s <= 120:
            return
        instant = now.astimezone(UTC)
        midpoint = (instant - timedelta(seconds=elapsed_s / 2)).astimezone(now.tzinfo)
        sample = self.profile[midpoint.hour]
        weight = sample.weight(instant)
        sample.kwh = sample.kwh * weight + metered_kwh
        sample.hours = sample.hours * weight + elapsed_s / 3600
        sample.updated_at = instant.isoformat()

    @classmethod
    def from_dict(cls, data: dict) -> ReserveState:
        """Restore forecast state independently of the tank model."""
        profile = data.get("profile")
        if not isinstance(profile, list) or len(profile) != 24:
            return cls()
        try:
            state = cls(
                profile=[DrawHour(**sample) for sample in profile],
                recovery_by=data.get("recovery_by", ""),
                urgent=data.get("urgent") is True,
                water_entity=data.get("water_entity", ""),
            )
            for sample in state.profile:
                sample.weight(datetime.now(UTC))
                if not all(math.isfinite(x) and x >= 0 for x in (sample.kwh, sample.hours)):
                    return cls()
            if state.recovery_by and datetime.fromisoformat(state.recovery_by).utcoffset() is None:
                return cls()
        except (TypeError, ValueError):
            return cls()
        return state


class ReservePoint(TypedDict):
    by: str
    kwh: float


class ReserveRequirement(ReservePoint):
    reason: str


class ReserveForecast(TypedDict):
    version: int
    generated_at: str
    target_entity: str
    charge_pct: float
    capacity_kwh: float
    ready_pct: float
    floor_pct: float
    shower_kwh: float
    showers: int
    anchor_age_hours: float
    quality: str
    away: bool
    critical: bool
    urgent: bool
    requirements: list[ReserveRequirement]
    losses: list[ReservePoint]


def _next_calibration_deadline(local_now: datetime) -> datetime:
    """Use a fixed daily deadline so a missed opportunity expires."""
    morning = local_now.replace(hour=7, minute=0, second=0, microsecond=0)
    if morning <= local_now:
        morning += timedelta(days=1)
    return morning.astimezone(UTC)


def build_reserve_forecast(
    state: ReserveState,
    policy: ReservePolicy,
    *,
    local_now: datetime,
    target_entity: str,
    capacity_kwh: float,
    charge_pct: float,
    cold_in_c: float,
    last_anchor: datetime,
    uncertainty_kwh: float,
    standby_kw: float,
    fallback_draw_kw: float,
    away_draw_kw: float,
    away: bool,
    rated_kw: float,
    occupied_at: datetime | None = None,
    sources_available: bool = True,
) -> ReserveForecast:
    """Forecast cumulative losses and the total heating due at each checkpoint.

    Each requirement already includes its projected losses. Samples use UTC
    instants and local clock-hour demand rates, including across DST transitions.
    """
    now = local_now.astimezone(UTC)
    end = now + _HORIZON
    occupied_at = occupied_at.astimezone(UTC) if occupied_at is not None else None
    anchor_age = max(timedelta(), now - last_anchor.astimezone(UTC))
    stale = anchor_age > _ANCHOR_MAX_AGE
    add_margin = stale or uncertainty_kwh > 0.1 * capacity_kwh
    degraded = add_margin or not sources_available
    shower_kwh = policy.shower_liters * max(0.0, 40 - cold_in_c) * KWH_PER_LITER_KELVIN
    ready = min(95, math.ceil(policy.floor_pct + 100 * policy.showers * shower_kwh / capacity_kwh))
    if add_margin:
        ready = min(95, ready + 5)

    # Away uses the underlying floor. The caller decides when an absence is
    # established, so a quick errand cannot drop the reserve.
    recovered_pct = min(100, max(ready, policy.floor_pct + 10) + _HYSTERESIS_PCT)
    urgent_trigger = charge_pct < policy.floor_pct + 10
    critical = charge_pct < policy.floor_pct
    if away or charge_pct >= recovered_pct:
        state.recovery_by, state.urgent = "", False
    elif (urgent_trigger or critical) and not state.urgent:
        energy = (recovered_pct - charge_pct) * capacity_kwh / 100
        net_kw = max(rated_kw / 2, rated_kw - standby_kw - fallback_draw_kw)
        quarters = math.ceil(4 * energy / net_kw) + 1
        state.recovery_by = min(end, now + timedelta(minutes=15 * quarters)).isoformat()
        state.urgent = True
    elif charge_pct < ready and not state.recovery_by:
        state.recovery_by = (now + _RECOVERY_TIME).isoformat()
    recovery_by = datetime.fromisoformat(state.recovery_by) if state.recovery_by else None
    calibration_by = _next_calibration_deadline(local_now) if stale and not away else None
    if calibration_by is not None and recovery_by is not None and calibration_by <= recovery_by:
        calibration_by = None

    # Checkpoint at each local hour, plus any deadlines between them. Step in
    # absolute time after the first boundary, including the repeated DST hour.
    cursor = now + timedelta(
        minutes=60 - local_now.minute,
        seconds=-local_now.second,
        microseconds=-local_now.microsecond,
    )
    checkpoints = {end}
    while cursor < end:
        checkpoints.add(cursor)
        cursor += _HOUR
    checkpoints.update(
        max(now, due)
        for due in (recovery_by, calibration_by, occupied_at)
        if due is not None and due <= end
    )
    # Sparse or stale buckets use a constant occupied demand estimate. Fresh
    # buckets still retain a small draw baseline.
    draw_by_hour = [
        max(fallback_draw_kw / 4, sample.kwh / sample.hours)
        if sample.hours * sample.weight(now) >= 3
        else fallback_draw_kw
        for sample in state.profile
    ]
    losses: list[ReservePoint] = [{"by": now.isoformat(), "kwh": 0.0}]
    requirements: list[ReserveRequirement] = []
    previous, projected_losses, required = now, 0.0, 0.0
    stored_kwh = charge_pct * capacity_kwh / 100
    for by in sorted(checkpoints):
        elapsed_h = (by - previous).total_seconds() / 3600
        draw = (
            away_draw_kw
            if away and (occupied_at is None or previous < occupied_at)
            else draw_by_hour[previous.astimezone(local_now.tzinfo).hour]
        )
        projected_losses += elapsed_h * (standby_kw + draw)
        if by > now:
            losses.append({"by": by.isoformat(), "kwh": round(projected_losses, 4)})
        previous = by

        reason = "reserve"
        target_pct = ready
        if away and (occupied_at is None or by < occupied_at):
            continue
        if recovery_by is not None:
            if by < recovery_by:
                target_pct = policy.floor_pct
            elif by == max(now, recovery_by):
                target_pct = max(target_pct, recovered_pct)
                reason = "recovery"
        if calibration_by is not None and by == calibration_by:
            target_pct, reason = 100.0, "calibration"
        # Give the thermostat and its detector time to prove a full anchor.
        detector_allowance = rated_kw / 4 if reason == "calibration" else 0.0
        needed = round(
            target_pct * capacity_kwh / 100 - stored_kwh + projected_losses + detector_allowance,
            4,
        )
        if needed > required or reason == "recovery":
            required = max(required, needed, 0.0001)
            # Overdue recovery retains the original deadline until observed.
            deadline = recovery_by if reason == "recovery" else by
            requirements.append({"by": deadline.isoformat(), "kwh": required, "reason": reason})

    return {
        "version": 1,
        "generated_at": now.isoformat(),
        "target_entity": target_entity,
        "charge_pct": charge_pct,
        "capacity_kwh": capacity_kwh,
        "ready_pct": float(ready),
        "floor_pct": policy.floor_pct,
        "shower_kwh": round(shower_kwh, 3),
        "showers": policy.showers,
        "anchor_age_hours": round(anchor_age.total_seconds() / 3600, 3),
        "quality": "degraded" if degraded else "normal",
        "away": away,
        "critical": critical,
        "urgent": state.urgent,
        "requirements": requirements,
        "losses": losses,
    }
