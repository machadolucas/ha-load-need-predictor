"""Read delivered energy + commanded runtime from the recorder.

Raw history isn't retained long here, so the training target — the energy
delivered over the capture window — comes from the recorder's ``change``
statistic on the ``total_increasing`` energy sensor (the
``leddetector_water_heater_energy`` for the LVV). Every helper degrades to
``None`` when the recorder isn't available (recorder is a soft dep) *or* the
query fails — a DB hiccup must never take the sensors or the daily jobs down.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta
from functools import partial

from homeassistant.core import HomeAssistant, State
from homeassistant.helpers import entity_registry as er
from homeassistant.util import dt as dt_util

_LOGGER = logging.getLogger(__name__)

# States that count as the load actually drawing (the contactor is closed). A
# switch reports "on"/"off"; we also accept a few synonyms and any positive
# numeric reading so a power/relay sensor works too. Everything else (incl.
# "unknown"/"unavailable") counts as off.
_ON_STATES = frozenset({"on", "true", "heat", "heating", "active", "open"})


def _is_on(value: str) -> bool:
    """True when a recorded state string means the load was running."""
    text = str(value).strip().lower()
    if text in _ON_STATES:
        return True
    try:
        return float(text) > 0.0
    except TypeError, ValueError:
        return False


# The recorder compiles a 5-min short-term stat a few seconds *after* its period
# ends; ending the window this far back guarantees the last bucket exists.
_COMPILE_LAG = timedelta(minutes=1)

_TOTALS = frozenset({"total", "total_increasing"})

# How far from an instant a recorded level may be and still stand for it.
_LEVEL_TOL = timedelta(minutes=15)


def capture_window(now: datetime) -> tuple[datetime, datetime]:
    """The capture's ``[start, end]`` (UTC), deterministic and already compiled.

    ``end`` is ``now − 1 min`` floored to the 5-minute short-term grid (a 23:55:00
    capture ends at 23:50 — the 23:50–23:55 bucket isn't written until ~23:55:10,
    and the singular stats API silently returns whatever exists). Flooring also
    drops the seconds/µs of ``now`` so the baseline bucket never shifts.

    ``start`` is the same local wall-clock time on the previous day, so daily
    captures at a fixed local time tile the timeline exactly — including across
    DST, where that span is 23 or 25 elapsed hours (a fixed 24 h would leave a
    1-hour gap or overlap between consecutive captures). The arithmetic is done
    explicitly on the local date, then converted back to UTC.
    """
    utc = dt_util.as_utc(now) - _COMPILE_LAG
    end = utc.replace(second=0, microsecond=0)
    end -= timedelta(minutes=end.minute % 5)
    local_end = dt_util.as_local(end)
    # Naive wall-clock minus one day, re-attached to the zone: zoneinfo then
    # resolves that date's own UTC offset.
    wall = local_end.replace(tzinfo=None) - timedelta(days=1)
    start = dt_util.as_utc(wall.replace(tzinfo=local_end.tzinfo))
    return start, end


def _finite(value) -> float | None:
    """A finite float, or ``None`` (bools, text and NaN/inf are not readings)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except TypeError, ValueError, OverflowError:
        return None
    return number if math.isfinite(number) else None


def is_running_total(hass: HomeAssistant, entity_id: str) -> bool | None:
    """Whether the recorder keeps a running total for a sensor (``None``: can't tell).

    Only ``total``/``total_increasing`` sensors have one, and a daily reading is
    the difference between two totals. A rolling value ("runtime in the last
    24 h") looks like a meter but can never be read that way.
    """
    state = hass.states.get(entity_id)
    if state is None or state.state in ("unknown", "unavailable"):
        # A loading or offline sensor may not carry its attributes yet.
        entry = er.async_get(hass).async_get(entity_id)
        state_class = (entry.capabilities or {}).get("state_class") if entry else None
        return None if state_class is None else state_class in _TOTALS
    return state.attributes.get("state_class") in _TOTALS


def to_minute(when: datetime) -> datetime:
    """The nearest whole minute.

    Core treats a window as starting on the hour from ``.minute`` alone, then
    rounds it *up*: a job that fires at 14:00:00.08 would be read from 15:00.
    """
    return (when + timedelta(seconds=30)).replace(second=0, microsecond=0)


async def async_statistic_change(
    hass: HomeAssistant,
    entity_id: str,
    start: datetime,
    end: datetime,
    units: dict[str, str] | None = None,
) -> float | None:
    """The statistic's ``change`` over ``[start, end]``, or ``None``.

    Uses the singular ``statistic_during_period``, which blends the 5-minute
    short-term stats into the hourly ones — so an unaligned window (e.g. the
    trailing 24 h ending at 23:55) is read in full, including the current hour
    that the hourly compiler hasn't reached yet. ``units`` converts to a display
    unit per unit class (``{"energy": "kWh"}`` normalises a Wh meter); ``None``
    keeps the sensor's native unit.
    """
    start, end = to_minute(start), to_minute(end)
    if not entity_id or end <= start:
        return None
    try:
        from homeassistant.components.recorder import get_instance
        from homeassistant.components.recorder.statistics import statistic_during_period
    except ImportError:  # recorder not installed at all
        return None

    try:
        instance = get_instance(hass)
    except KeyError:  # recorder not set up in this instance
        _LOGGER.debug("Recorder not available; cannot read statistics for %s", entity_id)
        return None

    try:
        stat = await instance.async_add_executor_job(
            statistic_during_period, hass, start, end, entity_id, {"change"}, units
        )
    except Exception:  # noqa: BLE001 - a recorder/DB failure degrades to "unknown"
        _LOGGER.warning("Reading the %s statistic failed", entity_id, exc_info=True)
        return None
    return _finite((stat or {}).get("change"))


async def async_daily_delivered_kwh(
    hass: HomeAssistant, entity_id: str, start: datetime, end: datetime
) -> float | None:
    """Energy (kWh) delivered over ``[start, end]`` — the capture's training target.

    Endpoints are UTC instants for the same local schedule on consecutive
    days. Normalise to kWh whatever the meter's own energy unit.
    """
    return await async_statistic_change(hass, entity_id, start, end, {"energy": "kWh"})


async def async_recorded_level(
    hass: HomeAssistant, entity_id: str | None, when: datetime
) -> float | None:
    """What a calibrated level sensor showed at ``when``, or ``None``.

    Needs a state that was really written around that time. The value from before
    the window is no substitute: after an outage it can be many hours old.
    """
    if not entity_id:
        return None
    try:
        from homeassistant.components.recorder import get_instance
        from homeassistant.components.recorder.history import get_significant_states
    except ImportError:  # recorder not installed at all
        return None

    try:
        history = await get_instance(hass).async_add_executor_job(
            partial(
                get_significant_states,
                hass,
                when - _LEVEL_TOL,
                when + _LEVEL_TOL,
                [entity_id],
                include_start_time_state=False,
                significant_changes_only=False,
            )
        )
    except KeyError:  # recorder not set up in this instance
        _LOGGER.debug("Recorder not available; cannot read %s", entity_id)
        return None
    except Exception:  # noqa: BLE001 - a recorder/DB failure degrades to "unknown"
        _LOGGER.warning("Reading the %s history failed", entity_id, exc_info=True)
        return None
    levels = [
        (abs(state.last_updated - when), level)
        for state in history.get(entity_id, [])
        if isinstance(state, State)
        and (level := _finite(state.state)) is not None
        and state.attributes.get("calibrated")
    ]
    return min(levels)[1] if levels else None


def _on_minutes(states: list[State], start: datetime, end: datetime) -> float:
    """Minutes the recorded entity spent ON within ``[start, end)``.

    Each state holds until the next change; the final state holds to ``end``.
    Segments are clipped to the window so a state that began before ``start``
    only counts from ``start`` onward.
    """
    on_seconds = 0.0
    n = len(states)
    for i, st in enumerate(states):
        seg_start = max(st.last_changed, start)
        seg_end = states[i + 1].last_changed if i + 1 < n else end
        seg_end = min(seg_end, end)
        if seg_end <= seg_start:
            continue
        if _is_on(st.state):
            on_seconds += (seg_end - seg_start).total_seconds()
    return on_seconds / 60.0


async def async_commanded_minutes(
    hass: HomeAssistant, entity_id: str | None, start: datetime, end: datetime
) -> float | None:
    """Minutes ``entity_id`` was switched ON over ``[start, end)``, from history.

    This is the runtime actually delivered to the load — the controlled
    switch/contactor's on-time from *any* source (the scheduler, a manual boost,
    a comfort automation) — which the deficit accounting compares against what
    was asked for the cycle. It reads raw state-change history rather than the
    daily statistic so the window can be an arbitrary predict→predict span.

    Returns ``None`` when the recorder is unavailable or there's no history for
    the entity, so the caller skips the cycle rather than reading a false zero.
    """
    if not entity_id or end <= start:
        return None
    try:
        from homeassistant.components.recorder import get_instance
        from homeassistant.components.recorder.history import state_changes_during_period
    except ImportError:  # recorder not installed at all
        return None

    try:
        instance = get_instance(hass)
    except KeyError:  # recorder not set up in this instance
        _LOGGER.debug("Recorder not available; cannot read commanded runtime")
        return None

    try:
        history = await instance.async_add_executor_job(
            partial(
                state_changes_during_period,
                hass,
                start,
                end,
                entity_id,
                include_start_time_state=True,
                no_attributes=True,
            )
        )
    except Exception:  # noqa: BLE001 - a recorder/DB failure degrades to "unknown"
        _LOGGER.warning("Reading the %s history failed", entity_id, exc_info=True)
        return None
    states = (history or {}).get(entity_id)
    if not states or all(s.state in ("unknown", "unavailable") for s in states):
        return None
    return _on_minutes(states, start, end)


async def async_runtime_energy(
    hass: HomeAssistant, entity_id: str, start: datetime, end: datetime, rated_kw: float
) -> float | None:
    """Normalize a cumulative duration statistic before converting to equivalent kWh."""
    from homeassistant.util.unit_conversion import DurationConverter

    state = hass.states.get(entity_id)
    if (
        not state
        or state.attributes.get("unit_of_measurement") not in DurationConverter.VALID_UNITS
    ):
        return None
    hours = await async_statistic_change(hass, entity_id, start, end, {"duration": "h"})
    if hours is None or not 0 <= hours <= (end - start).total_seconds() / 3600 + 1 / 60:
        return None
    return hours * rated_kw
