"""Pure spot-price forecast → retail-price series.

**No Home Assistant imports** — loaded standalone (via ``importlib``) by the pure
unit tests, like ``price_model.py``.

Wattcast publishes a probabilistic *spot* forecast (€/MWh, ex-VAT, UTC slot
starts, p10/p50/p90) roughly a week ahead. The scheduler, however, compares
slots in the user's *all-in* retail price (€/kWh: VAT + margin + possibly a
time-of-use transfer tariff). So this module:

1. parses the Wattcast payload tolerantly (``parse_wattcast``) and caches it
   compactly (``WattcastSeries.to_dict``) — the API allows ≤ 1 request/hour, so
   the cache must survive restarts;
2. learns the spot → retail mapping from paired history (``fit_retail_mapping``):
   a piecewise slope (negative spot is often *not* VAT-scaled, so it gets its
   own slope) plus an intercept per (daytype, local hour) bucket — that bucket
   grid is exactly the shape of a day/night transfer tariff;
3. learns an intraday shape for the local (weather-regression) fallback, which
   only predicts a *daily* mean (``fit_intraday_shape``);
4. merges Wattcast's settled spot, its forecast and the local fallback into
   15-min ``{start, end, buy}`` slots, per-slot and DST-safe (``build_slots``),
   and scores sources per day so the best one is published
   (``hourly_vectors`` / ``hourly_mae`` / ``select_primary``).

All time stepping is done in UTC; local time is only used for bucketing and for
the ISO strings the scheduler reads, so 23- and 25-hour days fall out naturally.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta, tzinfo
from typing import Any

# Mon–Fri / Saturday / Sunday. Finnish transfer tariffs split weekdays from
# Sunday (and sometimes Saturday), so three daytypes cover the real contracts
# without fragmenting 14 days of history into 7 sparse weekday buckets.
DAYTYPES = ("wd", "sat", "sun")

SOURCES = ("wattcast", "wattcast_raw", "local")

SLOT = timedelta(minutes=15)

# Below this many (spot, buy) pairs the bucket grid can't be trusted: keep the
# VAT-only slopes and fit just a single intercept.
MIN_MAPPING_PAIRS = 24

# A separate negative-spot slope needs a handful of negative quarters to be
# identifiable; with fewer it would be fit to noise, so reuse the positive one.
MIN_NEGATIVE_PAIRS = 8

# Upper bound of the offset shrinkage λ (shrink factor n / (n + λ)). The
# effective λ scales with how noisy the level is (see ``_shrunk_level``): a
# deterministic tariff is recovered exactly, a noisy one is pulled toward the
# parent level as if ~4 extra pairs of "no deviation" had been seen.
SHRINK_LAMBDA = 4.0

# Coordinate-descent rounds between slopes and offsets. The slopes start from
# the within-bucket estimate, which is already unbiased, so few are needed.
FIT_ROUNDS = 3

# Anti-garbage guardrails on the learned slopes (VAT-scaled ≈ 1.255; a contract
# that floors negative spot at 0 gives slope_neg ≈ 0).
SLOPE_POS_RANGE = (0.5, 3.0)
SLOPE_NEG_RANGE = (0.0, 3.0)

# An edit of the contract's fees: how many hours must have been re-priced (one odd
# slot is no edit) and the smallest step that isn't rounding (€/kWh).
REPRICED_MIN_HOURS = 12
REPRICED_MIN_STEP = 0.00005

# Intraday shape: a day needs most of its hours to give a meaningful
# "price − day mean"; buckets shrink toward the hour's all-daytype mean.
SHAPE_MIN_HOURS = 20
SHAPE_LAMBDA = 4.0


def _daytype(local_dt: datetime) -> str:
    wd = local_dt.weekday()
    if wd < 5:
        return "wd"
    return "sat" if wd == 5 else "sun"


def bucket_key(local_dt: datetime) -> str:
    """``"<daytype>:<HH>"`` for a *local* datetime (the caller converts)."""
    return f"{_daytype(local_dt)}:{local_dt.hour:02d}"


def _num(value: Any) -> float | None:
    """A finite float, or None (bools and NaN/inf are not prices)."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except TypeError, ValueError, OverflowError:
        return None
    return out if math.isfinite(out) else None


def _rows(value: Any) -> Sequence[Any]:
    """Only real lists count as item arrays (a string or number would iterate
    into nonsense or raise)."""
    return value if isinstance(value, (list, tuple)) else ()


def _parse_time(epoch: Any, iso: Any) -> datetime | None:
    """UTC datetime from an epoch-seconds value, falling back to an ISO string."""
    ts = _num(epoch)
    if ts is not None:
        try:
            return datetime.fromtimestamp(ts, UTC)
        except OverflowError, OSError, ValueError:
            pass
    if isinstance(iso, str) and iso:
        try:
            dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        except ValueError:
            return None
        # A naive ISO here would be ambiguous; Wattcast always sends UTC.
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None


def _epoch(dt: datetime) -> int:
    return int(dt.timestamp())


# ── Wattcast series ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SpotPoint:
    """A settled day-ahead spot slot (``start`` tz-aware UTC, €/MWh ex-VAT)."""

    start: datetime
    eur_mwh: float


@dataclass(frozen=True)
class ForecastPoint:
    """A forecast spot slot. ``p50_raw`` is the pre-LLM-adjustment median
    (equal to ``p50`` on unadjusted slots), kept so the raw model can be scored
    separately from Wattcast's adjusted one."""

    start: datetime
    k: int
    p10: float
    p50: float
    p90: float
    p50_raw: float


@dataclass(frozen=True)
class WattcastSeries:
    made_at: datetime | None
    slot_minutes: int
    known: tuple[SpotPoint, ...]
    forecast: tuple[ForecastPoint, ...]

    @property
    def coverage_end(self) -> datetime | None:
        """End of the last forecast slot (None without a forecast)."""
        if not self.forecast:
            return None
        return self.forecast[-1].start + timedelta(minutes=self.slot_minutes)

    @property
    def known_end(self) -> datetime | None:
        """End of the last settled slot (None without known prices)."""
        if not self.known:
            return None
        return self.known[-1].start + timedelta(minutes=self.slot_minutes)

    def to_dict(self) -> dict:
        # Rows as positional lists keep a week of quarters (~700 rows) small in
        # the persisted cache; epoch seconds avoid re-parsing ISO strings.
        return {
            "made_at": _epoch(self.made_at) if self.made_at else None,
            "slot_minutes": self.slot_minutes,
            "known": [[_epoch(p.start), p.eur_mwh] for p in self.known],
            "forecast": [
                [_epoch(p.start), p.k, p.p10, p.p50, p.p90, p.p50_raw] for p in self.forecast
            ],
        }

    @classmethod
    def from_dict(cls, data: Any) -> WattcastSeries | None:
        if not isinstance(data, Mapping):
            return None
        slot = data.get("slot_minutes")
        if slot not in (15, 60):
            return None
        known: dict[datetime, SpotPoint] = {}
        for row in _rows(data.get("known")):
            if not isinstance(row, (list, tuple)) or len(row) < 2:
                continue
            start, value = _parse_time(row[0], None), _num(row[1])
            if start is not None and value is not None:
                known[start] = SpotPoint(start, value)
        forecast: dict[datetime, ForecastPoint] = {}
        for row in _rows(data.get("forecast")):
            if not isinstance(row, (list, tuple)) or len(row) < 6:
                continue
            start = _parse_time(row[0], None)
            k = _num(row[1])
            vals = [value for v in row[2:6] if (value := _num(v)) is not None]
            if start is None or k is None or len(vals) != 4:
                continue
            forecast[start] = ForecastPoint(start, int(k), *vals)
        if not known and not forecast:
            return None
        made = data.get("made_at")
        return cls(
            made_at=_parse_time(made, None) if made is not None else None,
            slot_minutes=int(slot),
            known=tuple(known[s] for s in sorted(known)),
            forecast=tuple(forecast[s] for s in sorted(forecast)),
        )


def _slot_minutes(payload: Mapping, starts: Sequence[datetime]) -> int:
    resolution = payload.get("resolution")
    if isinstance(resolution, str):
        res = resolution.strip().lower()
        if res in ("15min", "15m", "quarter"):
            return 15
        if res in ("hour", "hourly", "60min", "1h", "60m"):
            return 60
    # Unknown/missing label: infer from the tightest spacing between slots.
    ordered = sorted(set(starts))
    gaps = [(b - a).total_seconds() for a, b in zip(ordered, ordered[1:], strict=False)]
    return 60 if gaps and min(gaps) >= 3600 else 15


def parse_wattcast(payload: Any) -> WattcastSeries | None:
    """Parse a Wattcast ``/v1/forecast`` response.

    Tolerant by design (it's a free, unofficial API): missing optional keys get
    defaults, malformed items are skipped, and only a payload with no usable
    item at all returns ``None`` so the caller keeps its cached series.
    """
    if not isinstance(payload, Mapping):
        return None

    known: dict[datetime, SpotPoint] = {}
    for item in _rows(payload.get("known")):
        if not isinstance(item, Mapping):
            continue
        start = _parse_time(item.get("ts"), item.get("startsAt"))
        value = _num(item.get("eurMwh"))
        if value is None:
            # ct/kWh is the same number /10 — accept it if that's all we got.
            ct = _num(item.get("ctKwh"))
            value = ct * 10.0 if ct is not None else None
        if start is not None and value is not None:
            known.setdefault(start, SpotPoint(start, value))

    forecast: dict[datetime, ForecastPoint] = {}
    for item in _rows(payload.get("forecast")):
        if not isinstance(item, Mapping):
            continue
        start = _parse_time(item.get("ts"), item.get("startsAt"))
        p50 = _num(item.get("p50"))
        if start is None or p50 is None:
            continue
        p10 = _num(item.get("p10"))
        p90 = _num(item.get("p90"))
        raw = _num(item.get("p50Raw"))  # present only on LLM-adjusted slots
        k = _num(item.get("k"))
        forecast.setdefault(
            start,
            ForecastPoint(
                start=start,
                k=int(k) if k is not None else 0,
                p10=p10 if p10 is not None else p50,
                p50=p50,
                p90=p90 if p90 is not None else p50,
                p50_raw=raw if raw is not None else p50,
            ),
        )

    if not known and not forecast:
        return None
    return WattcastSeries(
        made_at=_parse_time(payload.get("madeAt"), payload.get("madeAtIso")),
        slot_minutes=_slot_minutes(payload, [*known, *forecast]),
        known=tuple(known[s] for s in sorted(known)),
        forecast=tuple(forecast[s] for s in sorted(forecast)),
    )


# ── Spot → retail mapping ────────────────────────────────────────────────────


@dataclass(frozen=True)
class RetailMapping:
    """spot €/MWh → all-in buy €/kWh.

    ``buy = slope_pos·max(s,0)/1000 + slope_neg·min(s,0)/1000 + offset(bucket)``;
    a bucket with no learned offset uses ``base``.
    """

    slope_pos: float
    slope_neg: float
    offsets: dict[str, float]
    base: float
    n: int
    mae: float | None

    def apply(self, eur_mwh: float, local_dt: datetime) -> float:
        spot = eur_mwh / 1000.0
        offset = self.offsets.get(bucket_key(local_dt), self.base)
        return self.slope_pos * max(spot, 0.0) + self.slope_neg * min(spot, 0.0) + offset

    def to_dict(self) -> dict:
        return {
            "slope_pos": self.slope_pos,
            "slope_neg": self.slope_neg,
            "offsets": dict(self.offsets),
            "base": self.base,
            "n": self.n,
            "mae": self.mae,
        }

    @classmethod
    def from_dict(cls, data: Any) -> RetailMapping | None:
        if not isinstance(data, Mapping):
            return None
        slope_pos = _num(data.get("slope_pos"))
        slope_neg = _num(data.get("slope_neg"))
        base = _num(data.get("base"))
        n = _num(data.get("n"))
        if slope_pos is None or slope_neg is None or base is None or n is None:
            return None
        offsets: dict[str, float] = {}
        raw = data.get("offsets")
        if isinstance(raw, Mapping):
            for key, value in raw.items():
                val = _num(value)
                if isinstance(key, str) and val is not None:
                    offsets[key] = val
        return cls(
            slope_pos=slope_pos,
            slope_neg=slope_neg,
            offsets=offsets,
            base=base,
            n=int(n),
            mae=_num(data.get("mae")),
        )


def seed_mapping(vat: float) -> RetailMapping:
    """VAT-only mapping for the cold start (no margin, no tariff known yet)."""
    slope = 1.0 + vat
    return RetailMapping(slope_pos=slope, slope_neg=slope, offsets={}, base=0.0, n=0, mae=None)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _clamp(value: float, bounds: tuple[float, float]) -> float:
    return min(max(value, bounds[0]), bounds[1])


def _lstsq(cols: Sequence[Sequence[float]], y: Sequence[float]) -> list[float] | None:
    """No-intercept least squares for 1–2 regressors (closed-form normal eqs)."""
    if len(cols) == 1:
        (x,) = cols
        sxx = sum(v * v for v in x)
        if sxx < 1e-18:
            return None
        return [sum(a * b for a, b in zip(x, y, strict=True)) / sxx]
    x1, x2 = cols
    s11 = sum(v * v for v in x1)
    s22 = sum(v * v for v in x2)
    s12 = sum(a * b for a, b in zip(x1, x2, strict=True))
    s1y = sum(a * b for a, b in zip(x1, y, strict=True))
    s2y = sum(a * b for a, b in zip(x2, y, strict=True))
    det = s11 * s22 - s12 * s12
    # Relative singularity test: the regressors are ~0.01–0.1 in €/kWh units.
    if abs(det) <= 1e-12 * max(s11 * s22, 1e-300):
        return None
    return [(s1y * s22 - s2y * s12) / det, (s2y * s11 - s1y * s12) / det]


def _demean(values: Sequence[float], groups: Sequence[str]) -> list[float]:
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for v, g in zip(values, groups, strict=True):
        sums[g] = sums.get(g, 0.0) + v
        counts[g] = counts.get(g, 0) + 1
    return [v - sums[g] / counts[g] for v, g in zip(values, groups, strict=True)]


def _shrunk_level(resid: Sequence[float], groups: Sequence[str]) -> dict[str, float]:
    """Per-group mean of ``resid``, shrunk toward 0 by ``n / (n + λ)``.

    λ is ``SHRINK_LAMBDA`` scaled by the level's noise share σ²_w / (σ²_w + τ²)
    (within-group residual variance vs. the variance of the group means). A
    real tariff makes residuals group-constant (σ²_w → 0), so it's recovered
    without bias; genuinely noisy groups (or ones carrying no real deviation)
    are pulled back toward the parent level, which is the point of the
    hierarchy when a bucket has only a couple of pairs.
    """
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for r, g in zip(resid, groups, strict=True):
        sums[g] = sums.get(g, 0.0) + r
        counts[g] = counts.get(g, 0) + 1
    means = {g: sums[g] / counts[g] for g in sums}
    n_total = len(resid)
    dof = n_total - len(means)
    within = (
        sum((r - means[g]) ** 2 for r, g in zip(resid, groups, strict=True)) / dof
        if dof > 0
        else 0.0
    )
    raw_between = sum(counts[g] * means[g] ** 2 for g in means) / n_total if n_total else 0.0
    # The group means themselves carry σ²_w/n of noise; don't count it as signal.
    between = max(0.0, raw_between - within * len(means) / max(n_total, 1))
    if dof <= 0:
        # One pair per group (e.g. day 1 of an hourly series): the noise can't
        # be told apart from a real deviation, so ``within = 0`` would read as
        # "deterministic" and let every group absorb its own noise. Shrink
        # fully instead — a genuine tariff re-emerges as more pairs arrive.
        noise_share = 1.0
    elif within + between > 1e-30:
        noise_share = within / (within + between)
    else:
        noise_share = 0.0
    lam = SHRINK_LAMBDA * noise_share
    return {g: means[g] * counts[g] / (counts[g] + lam) for g in means}


def _fit_offsets(
    resid: Sequence[float], hours: Sequence[str], buckets: Sequence[str]
) -> tuple[float, dict[str, float]]:
    """Hierarchical intercepts: base (global mean) + hour dev + daytype×hour dev.

    Returns ``(base, offsets)``; ``offsets`` is filled for every daytype of every
    hour that was seen, so an unseen daytype inherits its hour's level instead
    of dropping to the global base.
    """
    base = sum(resid) / len(resid)
    r1 = [r - base for r in resid]
    hour_dev = _shrunk_level(r1, hours)
    r2 = [r - hour_dev[h] for r, h in zip(r1, hours, strict=True)]
    bucket_dev = _shrunk_level(r2, buckets)
    offsets: dict[str, float] = {}
    for hour, dev in hour_dev.items():
        for daytype in DAYTYPES:
            key = f"{daytype}:{hour}"
            offsets[key] = base + dev + bucket_dev.get(key, 0.0)
    return base, offsets


def fit_retail_mapping(pairs: Sequence[tuple[datetime, float, float]], vat: float) -> RetailMapping:
    """Learn the spot → retail mapping from ``(local start, spot €/MWh, buy €/kWh)``.

    With too few pairs, keep the VAT slopes and fit only a robust (median)
    intercept. Otherwise the slopes are first estimated *within* buckets (spot
    demeaned per bucket, so a tariff that happens to coincide with expensive
    daytime hours can't leak into the slope), then refined by a few rounds of
    coordinate descent against the hierarchical offsets.
    """
    clean = [
        (dt, s, b)
        for dt, s, b in pairs
        if isinstance(dt, datetime) and _num(s) is not None and _num(b) is not None
    ]
    seed = 1.0 + vat
    n = len(clean)
    if n < MIN_MAPPING_PAIRS:
        if not clean:
            return seed_mapping(vat)
        base = _median([b - seed * s / 1000.0 for _, s, b in clean])
        mae = sum(abs(b - seed * s / 1000.0 - base) for _, s, b in clean) / n
        return RetailMapping(slope_pos=seed, slope_neg=seed, offsets={}, base=base, n=n, mae=mae)

    pos = [max(s, 0.0) / 1000.0 for _, s, _ in clean]
    neg = [min(s, 0.0) / 1000.0 for _, s, _ in clean]
    y = [float(b) for _, _, b in clean]
    buckets = [bucket_key(dt) for dt, _, _ in clean]
    hours = [key.split(":")[1] for key in buckets]
    split = sum(1 for v in neg if v < 0.0) >= MIN_NEGATIVE_PAIRS
    # Single-slope mode regresses on the signed spot so both halves share it.
    regressors = [pos, neg] if split else [[p + q for p, q in zip(pos, neg, strict=True)]]

    def to_slopes(coef: list[float] | None, fallback: tuple[float, float]) -> tuple[float, float]:
        if coef is None:
            return fallback
        if split:
            return _clamp(coef[0], SLOPE_POS_RANGE), _clamp(coef[1], SLOPE_NEG_RANGE)
        slope = _clamp(coef[0], SLOPE_POS_RANGE)
        return slope, slope

    within = _lstsq([_demean(x, buckets) for x in regressors], _demean(y, buckets))
    if within is None:
        # Every bucket holds a single pair (or spot is constant within them):
        # pooled regression with one intercept instead.
        pooled = _lstsq([_demean(x, ["all"] * n) for x in regressors], _demean(y, ["all"] * n))
        slopes = to_slopes(pooled, (seed, seed))
    else:
        slopes = to_slopes(within, (seed, seed))

    def residual(sp: tuple[float, float]) -> list[float]:
        return [yi - sp[0] * p - sp[1] * q for yi, p, q in zip(y, pos, neg, strict=True)]

    base, offsets = _fit_offsets(residual(slopes), hours, buckets)
    for _ in range(FIT_ROUNDS):
        after = [yi - offsets[k] for yi, k in zip(y, buckets, strict=True)]
        slopes = to_slopes(_lstsq(regressors, after), slopes)
        base, offsets = _fit_offsets(residual(slopes), hours, buckets)

    mapping = RetailMapping(
        slope_pos=slopes[0],
        slope_neg=slopes[1],
        offsets=offsets,
        base=base,
        n=n,
        mae=None,
    )
    mae = sum(abs(mapping.apply(s, dt) - b) for dt, s, b in clean) / n
    return RetailMapping(
        slope_pos=slopes[0],
        slope_neg=slopes[1],
        offsets=offsets,
        base=base,
        n=n,
        mae=mae,
    )


def repriced_by_hour(changes: Iterable[tuple[int, float]]) -> dict[int, float]:
    """What an edit of the contract's fees added to each local hour, else ``{}``.

    ``changes`` holds ``(local hour, new − old price)`` for slots that were already
    known with the same spot price. Such a slot keeps its price for good, unless
    the fees themselves are edited, which re-prices the whole list at once. A
    tariff that simply differs by date never shows up here: its slots are new.
    """
    by_hour: dict[int, list[float]] = {}
    for hour, change in changes:
        by_hour.setdefault(hour, []).append(change)
    steps = {hour: _median(values) for hour, values in by_hour.items()}
    if len(steps) < REPRICED_MIN_HOURS or all(
        abs(step) < REPRICED_MIN_STEP for step in steps.values()
    ):
        return {}
    return steps


# ── Intraday shape (for the daily-mean local forecast) ───────────────────────


def fit_intraday_shape(
    rows: Sequence[tuple[datetime, float]], min_days: int = 3
) -> dict[str, float]:
    """Per-bucket offset of the hourly all-in price from its local day's mean.

    ``rows`` = ``(local hour start, hourly mean €/kWh)``. Only near-complete days
    count (a half day's mean would bias every deviation). Each daytype×hour
    offset is shrunk toward the hour's all-daytype mean, so a bucket seen on one
    Sunday doesn't dictate every Sunday. ``{}`` until ``min_days`` days exist.
    """
    by_day: dict[date, list[tuple[datetime, float]]] = {}
    for dt, price in rows:
        value = _num(price)
        if isinstance(dt, datetime) and value is not None:
            by_day.setdefault(dt.date(), []).append((dt, value))
    days = [vals for vals in by_day.values() if len({dt.hour for dt, _ in vals}) >= SHAPE_MIN_HOURS]
    if len(days) < min_days:
        return {}

    hour_sum: dict[int, float] = {}
    hour_n: dict[int, int] = {}
    bucket_sum: dict[str, float] = {}
    bucket_n: dict[str, int] = {}
    for vals in days:
        mean = sum(v for _, v in vals) / len(vals)
        for dt, value in vals:
            dev = value - mean
            hour_sum[dt.hour] = hour_sum.get(dt.hour, 0.0) + dev
            hour_n[dt.hour] = hour_n.get(dt.hour, 0) + 1
            key = bucket_key(dt)
            bucket_sum[key] = bucket_sum.get(key, 0.0) + dev
            bucket_n[key] = bucket_n.get(key, 0) + 1

    shape: dict[str, float] = {}
    for hour, total in hour_sum.items():
        hour_mean = total / hour_n[hour]
        for daytype in DAYTYPES:
            key = f"{daytype}:{hour:02d}"
            n = bucket_n.get(key, 0)
            if n:
                bucket_mean = bucket_sum[key] / n
                shape[key] = hour_mean + (bucket_mean - hour_mean) * n / (n + SHAPE_LAMBDA)
            else:
                shape[key] = hour_mean
    return shape


def apply_shape(shape: Mapping[str, float] | None, daily_price: float, local_dt: datetime) -> float:
    """Daily mean + the bucket's intraday offset (flat when no shape)."""
    if not shape:
        return daily_price
    return daily_price + shape.get(bucket_key(local_dt), 0.0)


# ── Slot building ────────────────────────────────────────────────────────────


def _floor_quarter(dt: datetime) -> datetime:
    utc = dt.astimezone(UTC)
    return utc.replace(minute=utc.minute - utc.minute % 15, second=0, microsecond=0)


def _aware(dt: datetime, tz: tzinfo) -> datetime:
    return dt.replace(tzinfo=tz) if dt.tzinfo is None else dt


def build_slots(
    *,
    start: datetime,
    end: datetime,
    tz: tzinfo,
    wattcast: WattcastSeries | None,
    variant: str,
    mapping: RetailMapping,
    local_daily: Mapping[date, float],
    shape: Mapping[str, float] | None,
    prefer_local: bool = False,
) -> list[dict]:
    """15-min retail slots over ``[start, end)``, source chosen per slot.

    Precedence: Wattcast's *settled* spot (``known``, mapped to retail, tagged
    ``src="wattcast_known"`` with ``p10 = p90 = buy``) wherever it exists —
    it's the real day-ahead price, only the retail mapping is estimated, so it
    beats any forecast when the real-price entity lags behind Wattcast. Then
    the forecast sources: Wattcast's forecast and the local daily forecast
    (shaped), in that order — or the reverse with ``prefer_local`` (the local
    model scored best), so each still fills the slots the other can't reach.
    Nothing where no source covers.

    Stepping is in UTC, so a DST day yields 92 or 100 quarters, not 96. An
    hourly Wattcast series fills all four quarters of each hour. ``variant``
    only picks which median is mapped (``"wattcast_raw"`` → ``p50_raw``).
    """
    horizon = prepare_horizon(
        start=start,
        end=end,
        tz=tz,
        wattcast=wattcast,
        mapping=mapping,
        local_daily=local_daily,
        shape=shape,
    )
    return horizon.publish(variant, prefer_local=prefer_local)


@dataclass(slots=True)
class _Quarter:
    start: datetime
    end: datetime
    prices: dict[str, float]
    band: tuple[float, float] | None = None


@dataclass(slots=True)
class PriceHorizon:
    """One UTC traversal feeds both the public slots and per-source scoring."""

    quarters: list[_Quarter]

    def publish(
        self, variant: str, *, prefer_local: bool = False, allow_wattcast: bool = True
    ) -> list[dict]:
        """Serialize only the winning quote for each quarter."""
        out = []
        wc = "wattcast_raw" if variant == "wattcast_raw" else "wattcast"
        for q in self.quarters:
            if "wattcast_known" in q.prices:
                source = key = "wattcast_known"
            elif allow_wattcast and wc in q.prices and not (prefer_local and "local" in q.prices):
                key, source = wc, "wattcast"
            elif "local" in q.prices:
                source = key = "local"
            else:
                continue
            buy = q.prices[key]
            slot = {
                "start": q.start.isoformat(),
                "end": q.end.isoformat(),
                "buy": buy,
                "src": source,
            }
            if source != "local" and q.band is not None:
                # The raw median can sit outside the adjusted band.
                slot.update(p10=min(q.band[0], buy), p90=max(q.band[1], buy))
            out.append(slot)
        return out

    def vectors(
        self, tz: tzinfo, *, allow_wattcast: bool = True, quarters: bool = False
    ) -> dict[str, dict[str, list[float | None]]]:
        # A settled quarter contains only wattcast_known and never enters a snapshot.
        step = SLOT if quarters else timedelta(hours=1)
        return {
            src: vec
            for src in SOURCES
            if (allow_wattcast or src == "local")
            and (
                vec := _delivery_vectors(
                    (
                        {"start": q.start, "buy": q.prices[src]}
                        for q in self.quarters
                        if src in q.prices
                    ),
                    tz,
                    step=step,
                    min_samples=1 if quarters else 4,
                )
            )
        }


def prepare_horizon(
    *,
    start: datetime,
    end: datetime,
    tz: tzinfo,
    wattcast: WattcastSeries | None,
    mapping: RetailMapping,
    local_daily: Mapping[date, float],
    shape: Mapping[str, float] | None,
) -> PriceHorizon:
    """Price a quarter once per source. Only unsettled slots have alternatives."""
    cover = {_epoch(p.start): p for p in wattcast.forecast} if wattcast else {}
    settled = {_epoch(p.start): p for p in wattcast.known} if wattcast else {}
    step = wattcast.slot_minutes * 60 if wattcast else 900
    out = []
    t = _floor_quarter(_aware(start, tz))
    stop = _aware(end, tz).astimezone(UTC)
    while t < stop:
        local = t.astimezone(tz)
        epoch = _epoch(t)
        key = epoch - epoch % step
        prices = {}
        band = None
        if (known := settled.get(key)) is not None:
            buy = round(mapping.apply(known.eur_mwh, local), 5)
            prices["wattcast_known"] = buy
            band = (buy, buy)
        else:
            if (point := cover.get(key)) is not None:
                prices["wattcast"] = round(mapping.apply(point.p50, local), 5)
                prices["wattcast_raw"] = round(mapping.apply(point.p50_raw, local), 5)
                band = (
                    round(mapping.apply(point.p10, local), 5),
                    round(mapping.apply(point.p90, local), 5),
                )
            if (value := _num(local_daily.get(local.date()))) is not None:
                prices["local"] = round(apply_shape(shape, value, local), 5)
        t += SLOT
        if prices:
            out.append(_Quarter(local, t.astimezone(tz), prices, band))
    return PriceHorizon(out)


# ── Scoring + source selection ───────────────────────────────────────────────


def hourly_vectors(slots: Iterable[dict], tz: tzinfo) -> dict[str, list[float | None]]:
    """Local date ISO → 24 hourly mean buys (None for an hour with no slots).

    Indexing by local wall-clock hour makes a forecast and the realised prices
    comparable hour-for-hour; the DST fall-back hour's 8 quarters merge into
    one value and the spring-forward hour is simply None.
    """
    sums: dict[str, list[float]] = {}
    counts: dict[str, list[int]] = {}
    for slot in slots:
        if not isinstance(slot, Mapping):
            continue
        buy = _num(slot.get("buy"))
        raw = slot.get("start")
        if buy is None or not isinstance(raw, (str, datetime)):
            continue
        try:
            dt = raw if isinstance(raw, datetime) else datetime.fromisoformat(raw)
        except ValueError:
            continue
        local = _aware(dt, tz).astimezone(tz)
        key = local.date().isoformat()
        if key not in sums:
            sums[key] = [0.0] * 24
            counts[key] = [0] * 24
        sums[key][local.hour] += buy
        counts[key][local.hour] += 1
    return {
        key: [s / c if c else None for s, c in zip(sums[key], counts[key], strict=True)]
        for key in sorted(sums)
    }


def delivery_hour_vectors(slots: Iterable[dict], tz: tzinfo) -> dict[str, list[float | None]]:
    """Date → hourly means in UTC delivery order, including both DST folds."""
    return _delivery_vectors(slots, tz, step=timedelta(hours=1), min_samples=1)


def delivery_quarter_vectors(slots: Iterable[dict], tz: tzinfo) -> dict[str, list[float | None]]:
    """Date → observed quarter prices in UTC delivery order."""
    return _delivery_vectors(slots, tz, step=SLOT, min_samples=1)


def _delivery_vectors(
    slots: Iterable[dict], tz: tzinfo, *, step: timedelta, min_samples: int
) -> dict[str, list[float | None]]:
    by_day: dict[str, list[list[float]]] = {}
    day_starts: dict[date, datetime] = {}
    for slot in slots:
        value = _num(slot.get("buy"))
        when = slot.get("start")
        if value is None or not isinstance(when, datetime):
            continue
        local = _aware(when, tz).astimezone(tz)
        day = local.date()
        key = day.isoformat()
        start = day_starts.get(day)
        if start is None:
            midnight = datetime.combine(day, datetime.min.time(), tzinfo=tz)
            start = day_starts[day] = midnight.astimezone(UTC)
            end = (midnight + timedelta(days=1)).astimezone(UTC)
            by_day[key] = [[] for _ in range((end - start) // step)]
        index = (_aware(when, tz).astimezone(UTC) - start) // step
        if 0 <= index < len(by_day[key]):
            by_day[key][index].append(value)
    return {
        key: [sum(quotes) / len(quotes) if len(quotes) >= min_samples else None for quotes in hours]
        for key, hours in by_day.items()
    }


def shared_hour_scores(
    vectors: Mapping[str, Sequence[float | None]],
    actual: Sequence[float | None],
    *,
    min_hours: int,
) -> dict[str, float]:
    """Score only hours observed and forecast by every qualifying contender."""
    common = {index for index, value in enumerate(actual) if value is not None}
    candidates = []
    for source in SOURCES:
        available = {
            index for index, value in enumerate(vectors.get(source, ())) if value is not None
        }
        overlap = common & available
        if len(overlap) >= min_hours:
            common = overlap
            candidates.append(source)
    if len(candidates) < 2:
        return {}
    scores = {}
    for source in candidates:
        errors = [
            abs(predicted - observed)
            for i in sorted(common)
            if (predicted := vectors[source][i]) is not None and (observed := actual[i]) is not None
        ]
        scores[source] = round(sum(errors) / len(common), 5)
    return scores


def cheapest_window_regret(
    forecast: Sequence[float | None], actual: Sequence[float | None], *, window_slots: int
) -> float | None:
    """Extra €/kWh paid in the selected contiguous window versus hindsight."""
    candidates = []
    for start in range(min(len(forecast), len(actual)) - window_slots + 1):
        predicted = [v for v in forecast[start : start + window_slots] if v is not None]
        observed = [v for v in actual[start : start + window_slots] if v is not None]
        if len(predicted) == len(observed) == window_slots:
            candidates.append((sum(predicted), sum(observed)))
    if not candidates or window_slots <= 0:
        return None
    selected_actual = min(candidates, key=lambda pair: pair[0])[1]
    cheapest_actual = min(observed for _, observed in candidates)
    return (selected_actual - cheapest_actual) / window_slots


def hourly_mae(pred: Sequence[float | None], actual: Sequence[float | None]) -> float | None:
    """Mean |pred − actual| over hours where both exist (None if none do)."""
    errors = [
        abs(predicted - observed)
        for p, a in zip(pred, actual, strict=False)
        if (predicted := _num(p)) is not None and (observed := _num(a)) is not None
    ]
    return sum(errors) / len(errors) if errors else None


def daily_mean(vec: Sequence[float | None]) -> float | None:
    values = [value for v in vec if (value := _num(v)) is not None]
    return sum(values) / len(values) if values else None


def select_primary(
    scores: Mapping[str, Sequence[float | None]],
    *,
    available: Collection[str],
    window: int = 14,
    min_days: int = 7,
) -> str:
    """Compare only shared recent dates, using None for missing daily scores.

    The default source must also have evidence. Admit each additional source
    only if all contenders still share at least min_days. Adjusted and raw
    Wattcast have the same coverage, and a sparse local history cannot
    disqualify their comparison. Source order breaks ties.
    """
    default = "wattcast" if "wattcast" in available else "local"
    if default == "local":
        return default
    candidates: list[str] = []
    common: set[int] = set()
    for src in SOURCES:
        if src not in available:
            continue
        history = scores.get(src, ())
        days = {
            i
            for i, v in enumerate(reversed(history), 1)
            if (window <= 0 or i <= window) and _num(v) is not None
        }
        paired = common & days if candidates else days
        if len(paired) < min_days or not paired:
            if src == default:
                return default
            continue
        candidates.append(src)
        common = paired

    def total(src: str) -> float:
        return math.fsum(v for i in common if (v := _num(scores[src][-i])) is not None)

    return min(candidates, key=total)
