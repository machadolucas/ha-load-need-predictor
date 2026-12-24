"""Pure hot-water reserve forecast for consumers of the tank charge sensor."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TypedDict

from .tank_model import KWH_PER_LITER_KELVIN

_HOUR = timedelta(hours=1)
_HORIZON = timedelta(hours=72)
# Ask for the guests' showers this long before they come: a whole night of cheap
# hours is then left to heat for them.
STAY_LEAD = timedelta(hours=24)


@dataclass(frozen=True)
class ReservePreferences:
    """Preferred charge remaining after the requested number of showers."""

    floor_pct: float = 35.0
    showers: int = 2
    shower_liters: float = 90.0
    guest_showers: int = 2  # added while guests stay overnight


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
    water_entity: str = ""
    # Overnight stays as (start, end) in ISO format. Kept across restarts, because the
    # calendar may load later than this integration, or not at all.
    guest_stays: list[list[str]] = field(default_factory=list)

    def guest_stay(self, now: datetime) -> tuple[datetime, datetime] | None:
        """The stay in progress, or else the next one that is known."""
        stays = (
            (datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in self.guest_stays
        )
        return min((stay for stay in stays if stay[1] > now), default=None)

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
                water_entity=data.get("water_entity", ""),
            )
            for sample in state.profile:
                sample.weight(datetime.now(UTC))
                if not all(math.isfinite(x) and x >= 0 for x in (sample.kwh, sample.hours)):
                    return cls()
        except TypeError, ValueError, OverflowError, AttributeError:
            return cls()
        try:
            state.guest_stays = data.get("guest_stays", [])
            state.guest_stay(datetime.now(UTC))
        except TypeError, ValueError:
            state.guest_stays = []  # the calendar is read again within minutes
        return state


class ReservePoint(TypedDict):
    by: str
    kwh: float


class ReserveForecast(TypedDict):
    version: int
    generated_at: str
    target_entity: str
    charge_pct: float
    capacity_kwh: float
    floor_pct: float
    shower_kwh: float
    showers: int
    guest_showers: int
    anchor_age_hours: float
    quality: str
    away: bool
    occupied_at: str | None
    losses: list[ReservePoint]


def build_reserve_forecast(
    state: ReserveState,
    preferences: ReservePreferences,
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
    occupied_at: datetime | None = None,
    sources_available: bool = True,
    shadow_rates: list[float] | None = None,
    guests_staying: bool = False,
) -> ReserveForecast:
    """Forecast standing and usage losses from the current tank reading.

    Integrate over absolute time while looking up draw rates by local clock hour.
    """
    now = local_now.astimezone(UTC)
    end = now + _HORIZON
    occupied_at = occupied_at.astimezone(UTC) if occupied_at is not None else None
    anchor_age = max(timedelta(), now - last_anchor.astimezone(UTC))
    degraded = uncertainty_kwh > 0.1 * capacity_kwh or not sources_available
    shower_kwh = preferences.shower_liters * max(0.0, 40 - cold_in_c) * KWH_PER_LITER_KELVIN
    guest_showers = preferences.guest_showers if guests_staying else 0

    # Checkpoint at each local hour, plus a known arrival between two hours.
    # Step in absolute time after the first boundary, including the repeated DST hour.
    cursor = now + timedelta(
        minutes=60 - local_now.minute,
        seconds=-local_now.second,
        microseconds=-local_now.microsecond,
    )
    checkpoints = {end}
    while cursor < end:
        checkpoints.add(cursor)
        cursor += _HOUR
    if occupied_at is not None and now < occupied_at < end:
        checkpoints.add(occupied_at)

    # Sparse or stale buckets use a constant occupied demand estimate. Fresh
    # buckets still retain a small draw baseline.
    draw_by_hour = (
        shadow_rates
        if shadow_rates is not None
        else [
            max(fallback_draw_kw / 4, sample.kwh / sample.hours)
            if sample.hours * sample.weight(now) >= 3
            else fallback_draw_kw
            for sample in state.profile
        ]
    )
    losses: list[ReservePoint] = [{"by": now.isoformat(), "kwh": 0.0}]
    previous, projected_losses = now, 0.0
    for by in sorted(checkpoints):
        elapsed_h = (by - previous).total_seconds() / 3600
        draw = (
            away_draw_kw
            if away and (occupied_at is None or previous < occupied_at)
            else draw_by_hour[previous.astimezone(local_now.tzinfo).hour]
        )
        projected_losses += elapsed_h * (standby_kw + draw)
        losses.append({"by": by.isoformat(), "kwh": round(projected_losses, 4)})
        previous = by

    return {
        "version": 2,
        "generated_at": now.isoformat(),
        "target_entity": target_entity,
        "charge_pct": charge_pct,
        "capacity_kwh": capacity_kwh,
        "floor_pct": preferences.floor_pct,
        "shower_kwh": round(shower_kwh, 3),
        "showers": preferences.showers + guest_showers,
        "guest_showers": guest_showers,
        "anchor_age_hours": round(anchor_age.total_seconds() / 3600, 3),
        "quality": "degraded" if degraded else "normal",
        "away": away,
        "occupied_at": occupied_at.isoformat() if occupied_at is not None else None,
        "losses": losses,
    }


def calibrated_profile(state, now, daily_kwh, standby_kw):
    """Shrink sparse hours to the occupied prior, preserving the daily energy budget."""
    budget = max(0.0, daily_kwh - 24 * standby_kw)
    rates = []
    coverage = 0.0
    for sample in state.profile:
        effective = sample.hours * sample.weight(now)
        weight = effective / (effective + 3)
        coverage += weight
        mean = sample.kwh / sample.hours if sample.hours else 0
        rates.append(weight * mean + (1 - weight) * budget / 24)
    total = sum(rates)
    return [rate * budget / total if total else 0.0 for rate in rates], round(coverage / 24, 4)
