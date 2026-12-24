"""HA-side tank charge tracker: a self-ticking coordinator.

The pure energy balance lives in :mod:`tank_model`; this is the thin Home
Assistant shell that feeds it. Once per :data:`TANK_TICK_SECONDS` it reads each
tank-load's counters/meter/binary states straight from ``hass.states`` (never the
recorder — the tank math is purely instantaneous), unit-normalises both
counters (energy → kWh, water → L, via HA's own converters; an unknown unit reads
as unavailable, never guessed), re-baselines a counter whose configured entity
changed, computes sustained-state durations from ``last_changed``, calls
:func:`tank_model.apply_tick`, and publishes a :class:`TankResult`.

**Why a self-driven tick instead of ``update_interval``.** A polling
``DataUpdateCoordinator`` only polls while an entity is listening, so a disabled
tank-charge sensor would silently freeze the integration and its parameter
learning. We register our own ``async_track_time_interval`` (only when a load has
opted in) so the balance advances regardless of who's watching — mirroring how
``PredictorJobs`` owns its own time listeners.

**Tank state ownership.** The :class:`tank_model.TankState` lives in
``LoadNeedPredictorCoordinator.tanks`` (not here), because that coordinator's
``_runtime_snapshot`` rebuilds the whole per-subentry Store dict on every save —
a key owned elsewhere would be silently dropped. This tracker mutates that dict
and asks the load coordinator to persist.

**Two deficits, two audiences.** The model keeps a clamped *control* ledger and
a saturation-curve *display* deficit (see :mod:`tank_model`). What we publish as
``deficit_kwh`` (and therefore the stored-heat %) is the shown one:
it reaches exactly 100 % only on a real anchor *transition* and then drifts back
down as the tank relaxes past the thermostat trip — a latched tank is **not**
held at 100 %. The raw control ledger rides along as ``deficit_raw_kwh``, which
is what the SoC→prediction feedback in the load coordinator asks heating for.
Because ``anchored`` is now the transition tick alone, it is still exactly the
"learned something, persist now" signal.

**SoC → prediction feedback #2 (low-charge boost).** After each tick, if a
calibrated tank's SoC has fallen below the load's boost threshold, the tracker
re-runs the load's predict/push (which, via feedback #1 in the coordinator, folds
the measured deficit into a bigger target) so the scheduler books more heating
before the tank empties. A scheduler target reporting ``reserve_mode: unified``
owns recovery and skips this trigger. Hysteresis + a rate limit live in the pure
model. The push runs as its own task, and the tracker suspends the boost check
while that task is running. It applies the disarm onto the *latest* tank
state only once the push actually succeeded (a dead scheduler target must not
consume the trigger), and a failed push is retried at most every
:data:`BOOST_RETRY_INTERVAL` after it completed, so it can't re-plan every tick.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any

from homeassistant.const import UnitOfEnergy, UnitOfTemperature, UnitOfVolume
from homeassistant.core import CALLBACK_TYPE, HomeAssistant, callback
from homeassistant.helpers.event import async_track_state_change_event, async_track_time_interval
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util
from homeassistant.util.unit_conversion import (
    BaseUnitConverter,
    EnergyConverter,
    TemperatureConverter,
    VolumeConverter,
)

from . import occupancy
from .const import DOMAIN, TANK_TICK_SECONDS
from .coordinator import LoadNeedPredictorCoordinator
from .evaluation import loss_at, track_losses
from .models import LoadConfig
from .predictor import FeatureVector, predict_kwh
from .recovery import instant
from .reserve import (
    STAY_LEAD,
    ReserveForecast,
    ReserveState,
    build_reserve_forecast,
    calibrated_profile,
)
from .runtime import LoadNeedPredictorConfigEntry
from .source_health import appliance_offline, appliance_state, source_health_warnings
from .tank_model import (
    TankParams,
    TankState,
    TickInputs,
    TickResult,
    apply_tick,
    capacity_kwh,
    cold_hinge_k,
    draw_kwh_from_liters,
    fallback_draw_kwh,
    initial_state,
    liters_at_temp,
    profile_of,
    rebind_sources,
    should_boost,
)
from .tank_model import soc as model_soc
from .tank_observation import (
    ObservationCache,
    ObservationInputs,
    advance_observation,
    record_feedback,
    summarize_observation,
)

_LOGGER = logging.getLogger(__name__)

TICK_INTERVAL = timedelta(seconds=TANK_TICK_SECONDS)
# Persist at least this often even without an anchor/learn/boost, so a long quiet
# stretch of drift still survives a restart within ~15 minutes.
PERSIST_EVERY_TICKS = 15

# A failed boost push (scheduler target unavailable) keeps the trigger armed but
# is retried no more often than this, so a dead target can't re-plan every tick.
BOOST_RETRY_INTERVAL = timedelta(minutes=15)

# The guests calendar is read this often, and with the next tick after it changed.
# Its entity shows only one visit: a dinner hides the stay that follows it.
STAYS_EVERY = timedelta(hours=1)
STAYS_RETRY = timedelta(minutes=5)
STAYS_TIMEOUT_S = 60

# Spellings of "litres" seen on template/legacy meters that HA's VolumeConverter
# (which only knows ``L``) would otherwise reject; accepted as before.
_LITER_ALIASES = frozenset({"l", "liter", "liters", "Liter", "litre", "litres"})

_UNKNOWN_STATES = ("unknown", "unavailable")


def _decoded_activity(state, previous) -> bool | None:
    """The run activity a state carries, for boundary counting only.

    Offline is powered off — unless it dropped straight out of a non-idle
    state, which is a lost connection (unknown), as in ``_record_motion``.
    """
    if state is None:
        return None
    if appliance_offline(state):
        if (
            previous is not None
            and not appliance_offline(previous)
            and appliance_state(previous.state) is not False
        ):
            return None
        return False
    return appliance_state(state.state)


@dataclass
class TankResult:
    """What the tank charge sensor publishes for one load.

    Two deficits are published on purpose: ``deficit_kwh`` is the *shown* one
    (the saturation-curve display value the SoC % is derived from), while
    ``deficit_raw_kwh`` is the clamped control ledger the SoC→prediction feedback
    actually asks heating for. ``uncertainty_kwh`` is the σ that curve uses, so
    the card can say how much of the reading is model slack. ``standby_w`` is the
    learned *base* standing loss, ``standby_w_per_k`` its cold-weather slope and
    ``standby_now_w`` what the model charges at the current outdoor temperature.
    """

    soc_pct: float
    deficit_kwh: float
    deficit_raw_kwh: float
    uncertainty_kwh: float
    hysteresis_kwh: float
    capacity_kwh: float
    hot_fraction: float
    hot_fraction_profile: list[float]
    standby_w: float
    calibrated: bool
    latched: bool
    last_full: str | None
    draw_source: str
    liters_40c: float
    standby_w_per_k: float = 0.0
    standby_now_w: float | None = None
    last_cutoff: str | None = None
    anchor_age_hours: float | None = None
    quality_warnings: list[str] = field(default_factory=list)
    observation: dict = field(default_factory=dict)
    observation_enabled: bool = False
    reserve_forecast: ReserveForecast | None = None
    reserve_shadow: dict | None = None
    # The overnight stay of guests in progress, or the next one that is known.
    guest_stay: dict[str, str] | None = None


class TankTracker(DataUpdateCoordinator[dict[str, TankResult]]):
    """Ticks the pure tank model on its own timer and publishes each load's SoC."""

    config_entry: LoadNeedPredictorConfigEntry

    def __init__(
        self,
        hass: HomeAssistant,
        entry: LoadNeedPredictorConfigEntry,
        load: LoadNeedPredictorCoordinator,
    ) -> None:
        # update_interval=None → no polling; our own time interval drives ticks.
        super().__init__(
            hass, _LOGGER, config_entry=entry, name=f"{DOMAIN}_tank", update_interval=None
        )
        self._load = load
        self._unsub: CALLBACK_TYPE | None = None
        self._unsub_people: CALLBACK_TYPE | None = None
        self._unsub_motion: CALLBACK_TYPE | None = None
        self._unsub_calendars: CALLBACK_TYPE | None = None
        # What each guests calendar last answered (None: nothing, so what was saved
        # stays valid), and when to ask again (None: with the next tick).
        self._stays: dict[str, list[list[str]] | None] = {}
        self._stays_due: datetime | None = None
        self._motion_seen: set[str] = set()
        self._appliance_changed: set[str] = set()
        self._appliance_change_counts: dict[str, int] = {}
        # Appliances seen dropping offline straight out of a run (or an
        # undecodable state): that one is a lost connection, not a power-off.
        self._appliance_lost_mid_run: set[str] = set()
        self._observation_started: set[str] = set()
        self._observation_cache: dict[str, ObservationCache] = {}
        self._ticks = 0
        # Per-load "don't retry the boost push before" after a failed push
        # (in memory: a restart may retry at once, which is harmless).
        self._boost_retry_at: dict[str, datetime] = {}
        # Loads whose boost push is running right now (see ``_async_boost``).
        self._boost_in_flight: set[str] = set()
        # Their tasks, so unload can drain them before the final flush (a boost
        # finishing after it would lose its cooldown and re-fire on reload).
        self._boost_tasks: set[asyncio.Task] = set()
        # (entity_id, unit) pairs already warned about, so a misconfigured unit
        # logs once instead of every minute.
        self._warned_units: set[tuple[str, str | None]] = set()

    # ── config access ──────────────────────────────────────────────────────────

    def tank_configs(self) -> dict[str, LoadConfig]:
        """Loads that opted into tank tracking (``LoadConfig.tank_tracking_enabled``)."""
        return {
            sid: cfg for sid, cfg in self._load.load_configs().items() if cfg.tank_tracking_enabled
        }

    @property
    def has_tanks(self) -> bool:
        """True when at least one load has tank tracking enabled."""
        return bool(self.tank_configs())

    # ── lifecycle ──────────────────────────────────────────────────────────────

    @callback
    def async_start(self) -> None:
        """Register the periodic tick — only when a load opted in (idempotent)."""
        if self._unsub is not None or not self.has_tanks:
            return
        self._unsub = async_track_time_interval(self.hass, self._handle_tick, TICK_INTERVAL)
        people = {eid for cfg in self.tank_configs().values() for eid in cfg.person_entities}
        if people:
            self._unsub_people = async_track_state_change_event(self.hass, people, self._presence)
        motion_entities = {
            entity_id
            for cfg in self.tank_configs().values()
            for entity_id in (
                cfg.shower_motion_entity,
                *cfg.appliance_household_activity_entities,
                *cfg.cold_appliance_entities,
            )
            if entity_id
        }
        if motion_entities:
            self._unsub_motion = async_track_state_change_event(
                self.hass, motion_entities, self._record_motion
            )
        if calendars := self._guest_calendars():
            self._unsub_calendars = async_track_state_change_event(
                self.hass, calendars, self._calendar_changed
            )

    def _guest_calendars(self) -> set[str]:
        return {
            cfg.guests_calendar_entity
            for cfg in self.tank_configs().values()
            if cfg.guests_calendar_entity
        }

    @callback
    def _calendar_changed(self, _event) -> None:
        self._stays_due = None

    async def _async_read_stays(self) -> None:
        """Ask the guests calendars for overnight stays.

        Runs beside the ticks: they must go on while a calendar takes its time.
        """
        retry = self._stays_due = dt_util.utcnow() + STAYS_RETRY
        answers = {}
        try:
            async with asyncio.timeout(STAYS_TIMEOUT_S):
                for entity_id in self._guest_calendars():
                    answers[entity_id] = await occupancy.async_guest_stays(self.hass, entity_id)
        except TimeoutError:
            _LOGGER.debug("The guests calendar did not answer in %s s", STAYS_TIMEOUT_S)
            return
        self._stays = answers
        if None not in answers.values() and self._stays_due == retry:
            self._stays_due = dt_util.utcnow() + STAYS_EVERY

    @callback
    def _presence(self, event):
        new = event.data.get("new_state")
        if new is None or new.state in ("home", "unavailable", "unknown"):
            for sid, cfg in self.tank_configs().items():
                if event.data["entity_id"] in cfg.person_entities:
                    self._load.validation.get(sid, {}).pop("away_since", None)

    @callback
    def _record_motion(self, event) -> None:
        """Remember short motion pulses between the one-minute ticks."""
        new = event.data.get("new_state")
        old = event.data.get("old_state")
        entity_id = event.data["entity_id"]
        if new is not None and new.state == "on":
            self._motion_seen.add(entity_id)
        if appliance_offline(new) and old is not None and not appliance_offline(old):
            if appliance_state(old.state) is not False:
                self._appliance_lost_mid_run.add(entity_id)
        elif new is not None and not appliance_offline(new):
            self._appliance_lost_mid_run.discard(entity_id)
        if old is None or new is None or old.state != new.state:
            self._appliance_changed.add(entity_id)
        # Only a change in *decoded run activity* can hide a run boundary. An LG
        # washer reports unavailable → initial → detecting → running within one
        # minute; counting raw strings saw 3 changes, so every washer start was
        # recorded as unobserved (14 Oct–4 Nov: 7 of 7 runs) though it was one
        # idle→running edge. Two activity flips inside one tick still hide one.
        if (
            old is None
            or new is None
            or _decoded_activity(old, None) != _decoded_activity(new, old)
        ):
            self._appliance_change_counts[entity_id] = (
                self._appliance_change_counts.get(entity_id, 0) + 1
            )

    @callback
    def async_shutdown_ticker(self) -> None:
        """Cancel the tick (idempotent; safe on unload)."""
        if self._unsub is not None:
            self._unsub()
            self._unsub = None
        if self._unsub_people:
            self._unsub_people()
            self._unsub_people = None
        if self._unsub_motion is not None:
            self._unsub_motion()
            self._unsub_motion = None
        if self._unsub_calendars is not None:
            self._unsub_calendars()
            self._unsub_calendars = None
        self._motion_seen.clear()
        self._appliance_changed.clear()
        self._appliance_change_counts.clear()
        self._appliance_lost_mid_run.clear()

    async def _handle_tick(self, now: datetime) -> None:
        """Timer callback → run one tick."""
        await self.async_tick()

    # ── state reads (instantaneous — no recorder) ───────────────────────────────

    def _counter(
        self,
        entity_id: str | None,
        converter: type[BaseUnitConverter],
        target_unit: str,
        aliases: dict[str, str] | None = None,
    ) -> float | None:
        """A cumulative counter normalised to ``target_unit``, or ``None``.

        The model's baselines are in kWh / L, so a Wh counter stepping 500 must
        read as 0.5 kWh, not 500 — the unit comes from ``unit_of_measurement`` via
        HA's own converter. A missing or unsupported unit is treated as
        *unavailable* (logged once), never guessed: a wrong guess is a bogus
        delta the balance can't take back, whereas "unavailable" just waits.
        """
        if not entity_id:
            return None
        state = self.hass.states.get(entity_id)
        if state is None or state.state in _UNKNOWN_STATES:
            return None
        try:
            value = float(state.state)
        except TypeError, ValueError:
            return None
        unit = state.attributes.get("unit_of_measurement")
        unit = (aliases or {}).get(unit or "", unit)
        if unit not in converter.VALID_UNITS:
            if (entity_id, unit) not in self._warned_units:
                self._warned_units.add((entity_id, unit))
                _LOGGER.warning(
                    "Tank counter %s has unit %r, which can't be converted to %s; "
                    "ignoring its readings until the unit is fixed",
                    entity_id,
                    unit,
                    target_unit,
                )
            return None
        converted = converter.convert(value, unit, target_unit)
        return converted if math.isfinite(converted) else None

    def _energy_kwh(self, entity_id: str | None) -> float | None:
        """Delivered-energy counter in kWh (Wh/MWh/J/… converted), or ``None``."""
        return self._counter(entity_id, EnergyConverter, UnitOfEnergy.KILO_WATT_HOUR)

    def _water_liters(self, entity_id: str | None) -> float | None:
        """Cold-meter reading in litres (m³/gal/ft³/mL/… converted), or ``None``."""
        return self._counter(
            entity_id,
            VolumeConverter,
            UnitOfVolume.LITERS,
            aliases=dict.fromkeys(_LITER_ALIASES, UnitOfVolume.LITERS),
        )

    def _changed_iso(self, entity_id: str | None) -> str | None:
        """When the entity's state last changed (ISO), or ``None`` if unknown."""
        state = self.hass.states.get(entity_id) if entity_id else None
        return state.last_changed.isoformat() if state is not None else None

    def _bool_and_duration(
        self, entity_id: str | None, now: datetime
    ) -> tuple[bool | None, float | None]:
        """Tri-state on/off + seconds held → ``(is_on|None, held_s|None)``.

        ``"on"`` → True, ``"off"`` → False; anything else (unknown/unavailable/
        missing) → ``None`` so the model can fail closed (a missing sensor never
        anchors). The duration is seconds since ``last_changed`` — which the
        ``unavailable`` blips both entities show reset, so it self-debounces.
        """
        state = self.hass.states.get(entity_id) if entity_id else None
        if state is None:
            return None, None
        if state.state == "on":
            is_on: bool | None = True
        elif state.state == "off":
            is_on = False
        else:
            return None, None
        return is_on, (now - state.last_changed).total_seconds()

    # ── the tick ─────────────────────────────────────────────────────────────────

    async def async_tick(self) -> None:
        """Advance every tank-load by one tick and publish the results.

        Each load's work is isolated in ``try/except`` — one broken entity or load
        must never kill the loop or raise (the integration degrades, never breaks).
        """
        self._ticks += 1
        now = dt_util.utcnow()
        now_iso = now.isoformat()
        results: dict[str, TankResult] = dict(self.data or {})
        persist_needed = self._ticks % PERSIST_EVERY_TICKS == 0
        if self._guest_calendars() and (self._stays_due is None or now >= self._stays_due):
            self.config_entry.async_create_background_task(
                self.hass, self._async_read_stays(), "lnp-guest-stays"
            )

        for sid, cfg in self.tank_configs().items():
            try:
                result, changed = await self._tick_one(sid, cfg, now, now_iso)
            except Exception:  # noqa: BLE001 - a broken load must not stop the others
                _LOGGER.exception("Tank tick failed for load %s", sid)
                continue
            results[sid] = result
            persist_needed = persist_needed or changed

        if persist_needed:
            self._load.async_persist()
        self.async_set_updated_data(results)
        self._motion_seen.clear()
        self._appliance_changed.clear()
        self._appliance_change_counts.clear()

    async def _tick_one(
        self, sid: str, cfg: LoadConfig, now: datetime, now_iso: str
    ) -> tuple[TankResult, bool]:
        """Run one load's tick; returns ``(result, save_now)``.

        ``save_now`` is True when the tick took an anchor *transition* or settled
        a no-trip cut-off (the only times the model learns) — the events worth
        persisting promptly (a successful boost persists from its own task).
        Ordinary latched ticks are just drift and ride the periodic save.
        """
        params = TankParams(cfg.tank_volume_l, cfg.tank_setpoint_c, cfg.tank_cold_in_c)
        capacity = capacity_kwh(cfg.tank_volume_l, cfg.tank_setpoint_c, cfg.tank_cold_in_c)
        state = self._load.tanks.get(sid) or initial_state(capacity)
        # A baseline belongs to one entity: a reconfigured counter re-baselines.
        state = rebind_sources(
            state, cfg.delivered_energy_entity or "", cfg.water_total_entity or ""
        )

        # Elapsed since the last tick — restart reconciliation is just this same
        # arithmetic over the (possibly long) gap since the persisted timestamp.
        last = dt_util.parse_datetime(state.last_tick_iso) if state.last_tick_iso else None
        elapsed_s = (now - last).total_seconds() if last is not None else float(TANK_TICK_SECONDS)

        contactor_on, contactor_on_for_s = self._bool_and_duration(
            cfg.controlled_switch_entity, now
        )
        heating_on, heating_off_for_s = self._bool_and_duration(cfg.heating_active_entity, now)

        model = self._load.model_for(sid)
        water_l = self._water_liters(cfg.water_total_entity)
        inputs = TickInputs(
            now_iso=now_iso,
            elapsed_s=elapsed_s,
            energy_counter_kwh=self._energy_kwh(cfg.delivered_energy_entity),
            water_counter_l=water_l,
            contactor_on=contactor_on,
            heating_on=heating_on,
            contactor_on_for_s=contactor_on_for_s,
            heating_off_for_s=heating_off_for_s,
            # Instantaneous count (the fallback estimate needs no history here).
            people_home=occupancy.count_people_home(self.hass, cfg.person_entities),
            e_base=model.e_base,
            e_draw_per_person=model.e_draw_per_person,
            empty_house_factor=model.empty_house_factor,
            # Display-only smoothing between the energy counter's coarse steps.
            rated_power_kw=cfg.rated_power_kw,
            # The daypart hot-fraction buckets are wall-clock buckets (evenings
            # are showers), so the model needs the *local* hour — ``now`` is UTC.
            local_hour=dt_util.as_local(now).hour,
            # The meter's own step time, so a slow meter's step is rated over
            # its real interval rather than the tick it happened to land in.
            water_changed_iso=(
                self._changed_iso(cfg.water_total_entity) if water_l is not None else None
            ),
            # Drives the cold-weather standing loss (the tank's corner gets colder
            # with the weather); unknown ⇒ the model holds the last value.
            ambient_c=self._number(cfg.outdoor_temp_entity, temperature=True),
        )

        tick = apply_tick(state, params, inputs)
        self._load.tanks[sid] = tick.state
        saved = self._load.validation.setdefault(sid, {})
        sources = [
            cfg.delivered_energy_entity,
            cfg.water_total_entity,
            cfg.heating_active_entity,
            cfg.delivered_runtime_entity,
            cfg.rated_power_kw,
            *cfg.person_entities,
        ]
        if sources != saved.get("sources"):
            saved.clear()
            saved["sources"] = sources
        valid = (
            tick.energy_reading_valid
            and tick.state.energy_baseline_kwh is not None
            and tick.state.calibrated
            and tick.state.cycle_clean
            and not tick.standby_capped
            and (not cfg.water_total_entity or tick.draw_source == "meter")
        )
        if not valid or not saved.get("valid") or elapsed_s > 300 or elapsed_s < 0:
            saved["generation"] = now_iso
            saved.pop("origins", None)
        saved["valid"] = valid
        if inputs.people_home or not cfg.person_entities or elapsed_s > 300 or elapsed_s < 0:
            saved.pop("away_since", None)
        elif not instant(saved.get("away_since")):
            saved["away_since"] = now_iso
        saved.pop("latest", None)

        if (
            cfg.tank_boost_soc_pct is not None
            and sid not in self._boost_in_flight
            and not self._has_unified_reserve(cfg.target_number_entity)
        ):
            # The boost is a *control* decision, so it reads the same clamped raw
            # ledger the coordinator sizes the ask from — not the display curve.
            # While a boost push is in flight nothing is evaluated: another fire
            # would only queue a duplicate predict behind the coordinator lock.
            fire, boosted_state = should_boost(
                tick.state,
                model_soc(tick.state.deficit_kwh, tick.capacity_kwh),
                cfg.tank_boost_soc_pct,
                now_iso,
            )
            retry_at = self._boost_retry_at.get(sid)
            if fire and retry_at is not None and now < retry_at:
                # A recent push failed: don't re-plan before the retry time, and
                # commit nothing — ``boosted_state`` is the disarmed one, while
                # the tick's own state is still armed for the retry.
                pass
            elif not fire:
                # Store any re-arm so hysteresis persists across ticks.
                self._load.tanks[sid] = boosted_state
            else:
                _LOGGER.info(
                    "Tank charge for %s fell to %.0f%% (< %.0f%%); requesting an early re-plan",
                    sid,
                    tick.soc * 100.0,
                    cfg.tank_boost_soc_pct,
                )
                # The push (predict → recorder → scheduler) can outlast a tick, so
                # it runs as its own task: the tick loop keeps integrating, and
                # nothing is committed until the push reports back.
                self._boost_in_flight.add(sid)
                task = self.config_entry.async_create_task(
                    self.hass,
                    self._async_boost(sid, boosted_state.last_boost_iso, cfg.target_number_entity),
                    name=f"{DOMAIN}_tank_boost_{sid}",
                )
                self._boost_tasks.add(task)
                task.add_done_callback(self._boost_tasks.discard)

        # Energy-equivalent litres follow the display ledger. They cannot establish
        # usable volume without an outlet temperature and a stratification model.
        available_kwh = tick.capacity_kwh - tick.deficit_shown_kwh
        liters_40c = liters_at_temp(available_kwh, cfg.tank_cold_in_c)
        result = TankResult(
            # Rounding the saturation curve must not turn a near-full tank
            # into an anchor. Reserve exactly 100% for the trip itself.
            soc_pct=100.0 if tick.anchored else min(99.9, round(tick.soc * 100.0, 1)),
            deficit_kwh=tick.deficit_shown_kwh,
            deficit_raw_kwh=tick.state.deficit_kwh,
            uncertainty_kwh=tick.uncertainty_kwh,
            hysteresis_kwh=tick.state.hysteresis_kwh,
            capacity_kwh=tick.capacity_kwh,
            # The profile mean, plus the four per-daypart fractions behind it.
            hot_fraction=tick.state.hot_fraction,
            hot_fraction_profile=list(profile_of(tick.state)),
            standby_w=tick.state.standby_w,
            calibrated=tick.state.calibrated,
            latched=tick.latched,
            # The most recent 100 % anchor (incl. one that just fired this tick).
            last_full=tick.state.last_anchor_iso or None,
            draw_source=tick.draw_source,
            liters_40c=liters_40c,
            standby_w_per_k=tick.state.standby_w_per_k,
            standby_now_w=tick.standby_w_now,
            last_cutoff=tick.state.last_cutoff_iso or None,
        )
        # Observation failures must never prevent the existing tank/boost paths
        # from publishing. No observation value is fed back into either path.
        observation_changed = False
        try:
            result.quality_warnings.extend(source_health_warnings(self.hass, cfg))
            observation_changed = self._observe(sid, cfg, state, tick, inputs, result, now)
        except Exception:  # noqa: BLE001 - diagnostic path cannot break control
            _LOGGER.exception("Tank observation failed for load %s", sid)
            result.quality_warnings.append("Shower observations unavailable")
        try:
            result.reserve_forecast = self._reserve_forecast(sid, cfg, state, tick, inputs, now)
            result.reserve_shadow = saved.get("latest")
            if (reserve := self._load.tank_reserves.get(sid)) and (stay := reserve.guest_stay(now)):
                result.guest_stay = {"start": stay[0].isoformat(), "end": stay[1].isoformat()}
        except Exception:  # noqa: BLE001 - optional forecast cannot break tank tracking
            _LOGGER.exception("Tank reserve forecast failed for load %s", sid)
        return result, tick.anchored or tick.cutoff or observation_changed

    def _reserve_forecast(
        self,
        sid: str,
        cfg: LoadConfig,
        previous: TankState,
        tick: TickResult,
        inputs: TickInputs,
        now: datetime,
    ) -> ReserveForecast | None:
        """Use the raw charge ledger and metered draw, independent of shadow observations."""
        target = cfg.target_number_entity
        if not target:
            self._load.tank_reserves.pop(sid, None)
            return None
        state = self._load.tank_reserves.get(sid)
        water_entity = cfg.water_total_entity or ""
        if state is None or state.water_entity != water_entity:
            state = self._load.tank_reserves[sid] = ReserveState(water_entity=water_entity)
        local_now = dt_util.as_local(now)
        if not cfg.guests_calendar_entity:
            state.guest_stays = []
        elif (stays := self._stays.get(cfg.guests_calendar_entity)) is not None:
            state.guest_stays = stays
        stay = state.guest_stay(now)
        guests = occupancy.guests_active(self.hass, cfg.guests_calendar_entity)
        if (
            (inputs.people_home or guests or not cfg.person_entities)
            and tick.draw_source == "meter"
            and not previous.water_missing_since_iso
            and previous.pending_fallback_kwh == 0
        ):
            state.observe(local_now, inputs.elapsed_s, tick.draw_kwh)
        anchor = dt_util.parse_datetime(tick.state.last_anchor_iso)
        if not tick.state.calibrated or anchor is None or anchor.utcoffset() is None:
            return None
        # Like the daily occupancy policy, require a sustained absence. Unknown
        # or missing occupant states already count as home in the existing helper.
        away = (
            bool(cfg.person_entities)
            and not inputs.people_home
            and not guests
            and all(
                now - person.last_changed >= timedelta(hours=12)
                for entity_id in cfg.person_entities
                if (person := self.hass.states.get(entity_id)) is not None
            )
        )
        occupied_at = None
        saved = self._load.validation.setdefault(sid, {})
        since = instant(saved.get("away_since"))
        shadow_away = bool(since and now - since >= timedelta(hours=12) and not guests)
        if (away or shadow_away) and cfg.guests_calendar_entity:
            calendar = self.hass.states.get(cfg.guests_calendar_entity)
            start = calendar.attributes.get("start_time") if calendar else None
            if isinstance(start, str) and (event := dt_util.parse_datetime(start)) is not None:
                event = dt_util.as_local(event)
                if event > now:
                    occupied_at = event

        draw_args = (inputs.e_base, inputs.e_draw_per_person, inputs.empty_house_factor)
        options: dict[str, Any] = dict(
            local_now=local_now,
            target_entity=target,
            capacity_kwh=tick.capacity_kwh,
            charge_pct=100 * model_soc(tick.state.deficit_kwh, tick.capacity_kwh),
            cold_in_c=cfg.tank_cold_in_c,
            last_anchor=anchor,
            uncertainty_kwh=tick.uncertainty_kwh,
            standby_kw=tick.standby_w_now / 1000,
            fallback_draw_kw=fallback_draw_kwh(
                *draw_args,
                max(1, len(cfg.person_entities), (inputs.people_home or 0) + int(guests)),
                tick.standby_w_now,
                60,
            ),
            away_draw_kw=fallback_draw_kwh(*draw_args, 0, tick.standby_w_now, 60),
            away=away,
            occupied_at=occupied_at if away else None,
            guests_staying=stay is not None and now >= stay[0] - STAY_LEAD,
            sources_available=(
                inputs.energy_counter_kwh is not None
                and inputs.heating_on is not None
                and inputs.contactor_on is not None
                and tick.energy_reading_valid
                and (not cfg.water_total_entity or tick.draw_source == "meter")
            ),
        )

        live = build_reserve_forecast(state, cfg.reserve_preferences, **options)
        try:
            model = self._load.model_for(sid)
            people = max(1, len(cfg.person_entities))
            daily = predict_kwh(model, FeatureVector(people_home=people, guests=float(guests)))
            standby = options["standby_kw"]
            rates, coverage = calibrated_profile(state, now, daily, standby)
            options.update(
                away=shadow_away,
                occupied_at=occupied_at if shadow_away else None,
                away_draw_kw=max(0, predict_kwh(model, FeatureVector(0)) / 24 - standby),
            )
            trial = build_reserve_forecast(
                state, cfg.reserve_preferences, shadow_rates=rates, **options
            )
            saved["latest"] = {
                "at": now.isoformat(),
                "active_24h": loss_at(live, 24),
                "candidate_24h": loss_at(trial, 24),
                "coverage": coverage,
                "standby_24h": round(standby * 24, 4),
                "occupied_draw_24h": round(sum(rates), 4),
                "away": shadow_away,
                "valid": saved.get("valid", False),
            }
            if saved.get("valid"):
                track_losses(
                    saved,
                    now,
                    live,
                    trial,
                    tick.state.energy_baseline_kwh,
                    tick.state.deficit_kwh,
                    saved["generation"],
                )
        except Exception:
            _LOGGER.exception("Could not compare reserve forecasts for %s", sid)
        return live

    def _number(
        self, entity_id: str | None, *, temperature: bool = False, humidity: bool = False
    ) -> float | None:
        """Read diagnostic context without guessing temperature units."""
        state = self.hass.states.get(entity_id) if entity_id else None
        if state is None:
            return None
        try:
            value = float(state.state)
            if humidity and (
                state.attributes.get("unit_of_measurement") != "%" or not 0 <= value <= 100
            ):
                return None
            if temperature:
                if (
                    state.attributes.get("unit_of_measurement")
                    not in TemperatureConverter.VALID_UNITS
                ):
                    return None
                value = TemperatureConverter.convert(
                    value, state.attributes.get("unit_of_measurement"), UnitOfTemperature.CELSIUS
                )
            return value if math.isfinite(value) else None
        except TypeError, ValueError:
            return None

    def _appliance_activity(self, entity_ids: tuple[str, ...]) -> bool | None:
        """Known idle states are evidence; an unfamiliar enum is uncertainty.

        An appliance its integration reports offline is powered down (idle) —
        unless it went offline mid-run, which stays unknown until it returns.
        """
        values = [
            self._appliance_reading(entity_id, self.hass.states.get(entity_id))
            for entity_id in entity_ids
        ]
        if True in values:
            return True
        return None if None in values else False

    def _appliance_reading(self, entity_id: str, state) -> bool | None:
        if state is None:
            return None
        if appliance_offline(state):
            return None if entity_id in self._appliance_lost_mid_run else False
        return appliance_state(state.state)

    def _household_activity(self, cfg: LoadConfig, now: datetime) -> bool | None:
        """No detected motion is a coverage-limited observation, not proof of sleep."""
        if not cfg.appliance_household_activity_entities:
            return None
        values = [
            True if entity_id in self._motion_seen else self._bool_and_duration(entity_id, now)[0]
            for entity_id in cfg.appliance_household_activity_entities
        ]
        if True in values:
            return True
        return None if None in values else False

    def _observe(self, sid, cfg, previous, tick, inputs, result, now) -> bool:
        """Store an independent shadow comparison, never a heating input."""
        anchor = dt_util.parse_datetime(result.last_full) if result.last_full else None
        result.anchor_age_hours = (
            max(0.0, (now - anchor).total_seconds() / 3600) if anchor else None
        )
        warnings = result.quality_warnings
        if not result.calibrated:
            warnings.append("No full-tank anchor observed yet")
        elif result.anchor_age_hours is not None and result.anchor_age_hours > 48:
            warnings.append("Last full-tank anchor is more than 48 hours old")
        if not tick.state.cycle_clean:
            warnings.append("Current tank cycle contains missing or unreliable readings")
        if tick.draw_source == "fallback":
            warnings.append("Water consumption uses an occupancy fallback")
        if inputs.energy_counter_kwh is None:
            warnings.append("Heating energy counter unavailable")
        elif not tick.energy_reading_valid:
            warnings.append("Heating counter discontinuity, reading excluded")
        if inputs.water_counter_l is None:
            warnings.append("Water counter unavailable")
        if tick.uncertainty_kwh > tick.capacity_kwh * 0.10:
            warnings.append(
                "Model uncertainty scale exceeds 10% of capacity; not a confidence interval"
            )
        motion, _ = self._bool_and_duration(cfg.shower_motion_entity, now)
        if motion is not None and cfg.shower_motion_entity in self._motion_seen:
            motion = True
        ventilation, _ = self._bool_and_duration(cfg.shower_ventilation_entity, now)
        result.observation_enabled = bool(cfg.shower_motion_entity and cfg.water_total_entity)
        if result.observation_enabled and motion is None:
            warnings.append("Shower motion unavailable; event attribution uncertain")
        signature = hashlib.sha256(
            json.dumps(
                [
                    cfg.water_total_entity,
                    cfg.delivered_energy_entity,
                    cfg.shower_motion_entity,
                    cfg.shower_humidity_entity,
                    cfg.shower_ventilation_entity,
                    cfg.cold_appliance_entities,
                    cfg.appliance_household_activity_entities,
                    cfg.supply_temp_entity,
                    cfg.shower_target_temp_c,
                    cfg.tank_cold_in_c,
                    cfg.tank_setpoint_c,
                    cfg.tank_volume_l,
                ]
            ).encode()
        ).hexdigest()
        saved = self._load.tank_observations.get(sid)
        updated = advance_observation(
            saved,
            ObservationInputs(
                now_iso=inputs.now_iso,
                source_signature=signature,
                water_l=inputs.water_counter_l,
                motion=motion,
                humidity=self._number(cfg.shower_humidity_entity, humidity=True),
                ventilation=ventilation,
                appliance_active=self._appliance_activity(cfg.cold_appliance_entities),
                appliance_states={
                    entity_id: self._appliance_activity((entity_id,))
                    for entity_id in cfg.cold_appliance_entities
                },
                household_activity=self._household_activity(cfg, now),
                appliance_boundaries_known=(
                    sid in self._observation_started
                    and not any(
                        self._appliance_change_counts.get(entity_id, 0) > 1
                        for entity_id in cfg.cold_appliance_entities
                    )
                ),
                observation_restarted=sid not in self._observation_started,
                supply_temp_c=self._number(cfg.supply_temp_entity, temperature=True),
                target_temp_c=cfg.shower_target_temp_c,
                cold_in_c=cfg.tank_cold_in_c,
                baseline_draw_kwh=tick.draw_kwh,
                energy_in_kwh=tick.energy_in_kwh,
                standby_kwh=tick.standby_kwh,
                previous_cycle_unclamped_kwh=(
                    previous.cycle_unclamped_kwh
                    if previous.cycle_unclamped_kwh is not None
                    else previous.deficit_kwh
                ),
                previous_cycle_clean=(
                    previous.cycle_clean
                    and tick.energy_reading_valid
                    and tick.draw_source != "fallback"
                    and inputs.energy_counter_kwh is not None
                    and inputs.water_counter_l is not None
                ),
                local_hour=dt_util.as_local(now).hour,
                kwh_per_hot_liter=draw_kwh_from_liters(
                    1.0, 1.0, cfg.tank_setpoint_c, cfg.tank_cold_in_c
                ),
                previous_cycle_hot_liters_by_bucket=previous.cycle_hot_liters_by_bucket,
                previous_cycle_cold_kh=previous.cycle_cold_kh,
                previous_hot_fraction_profile=profile_of(previous),
                previous_standby_w=previous.standby_w,
                previous_standby_w_per_k=previous.standby_w_per_k,
                # The mark persists until the anchor and proves cut-off learning.
                # Also exclude settled cut-offs without a step: settling can clamp
                # the ledger, so its balance need not be a single linear cycle.
                previous_cutoff_rebased=(
                    previous.cycle_cutoff_mark_kwh is not None
                    or previous.cycle_display_lift_kwh > 0
                    or bool(
                        (cutoff := instant(previous.last_cutoff_iso))
                        and (cycle_start := instant(previous.cycle_start_iso))
                        and cutoff >= cycle_start
                    )
                ),
                tick_cold_kh=(
                    cold_hinge_k(tick.state.last_ambient_c) * max(0.0, inputs.elapsed_s) / 3600
                ),
                anchored=tick.anchored,
                tank_capacity_kwh=tick.capacity_kwh,
                tank_deficit_kwh=tick.state.deficit_kwh,
                shown_deficit_kwh=tick.deficit_shown_kwh,
                uncertainty_kwh=tick.uncertainty_kwh,
                draw_source=tick.draw_source,
                water_source_quality=(
                    "valid"
                    if inputs.water_counter_l is not None and tick.draw_source != "fallback"
                    else "unavailable"
                ),
                energy_available=inputs.energy_counter_kwh is not None
                and tick.energy_reading_valid,
                standby_capped=tick.standby_capped,
            ),
        )
        self._load.tank_observations[sid] = updated
        self._observation_started.add(sid)
        result.observation = summarize_observation(
            updated, cache=self._observation_cache.setdefault(sid, ObservationCache())
        )
        # Event/anchor transitions are promptly saved; active accumulators also
        # ride the existing periodic save and final unload flush.
        events = updated.get("events", [])
        previous_events = (saved or {}).get("events", [])
        return (
            len(events) != len(previous_events)
            or bool(events and events[-1]["id"] != previous_events[-1]["id"])
            or len(updated.get("appliance_observations", {}).get("runs", []))
            != len((saved or {}).get("appliance_observations", {}).get("runs", []))
            or updated.get("appliance_observations", {}).get("sequence")
            != (saved or {}).get("appliance_observations", {}).get("sequence")
        )

    async def async_report_shower_comfort(self, sid: str, event_id: str, comfort: str) -> None:
        """Attach feedback to one retained event without ticking or actuating."""
        if self._load._closing or sid not in self.tank_configs():
            raise ValueError("Tank observation is not active")
        saved = self._load.tank_observations.get(sid)
        updated = record_feedback(
            saved, event_id=event_id, report=comfort, now_iso=dt_util.utcnow().isoformat()
        )
        self._load.tank_observations[sid] = updated
        self._load.async_persist()
        # Confirm success only after durable storage; do not use async_flush,
        # which closes the coordinator for unloading.
        await self._load._store.async_save_feedback(
            self._load._runtime_snapshot(), sid, event_id, comfort
        )
        if sid in (self.data or {}):
            result = replace(
                self.data[sid], observation=summarize_observation(self._load.tank_observations[sid])
            )
            self.async_set_updated_data({**self.data, sid: result})

    async def async_drain(self, timeout: float = 30.0) -> None:
        """Wait (bounded) for in-flight boost pushes — call after stopping the tick."""
        if self._boost_tasks:
            await asyncio.wait(set(self._boost_tasks), timeout=timeout)

    def _has_unified_reserve(self, target: str | None) -> bool:
        """Read the ownership marker on this load's scheduler target number."""
        state = self.hass.states.get(target) if target else None
        return state is not None and state.attributes.get("reserve_mode") == "unified"

    async def _async_boost(self, sid: str, fired_iso: str, target: str | None) -> None:
        """Run one boost re-plan and commit its bookkeeping only on success.

        Feedback #1 folds the measured deficit into the push. On success only
        the boost fields (disarm + the rate-limit stamp) are applied — onto the
        *latest* tank state, because ticks kept running during the await and may
        have anchored, learned or moved the counters. On failure nothing is
        committed (the trigger stays armed) and the retry waits
        :data:`BOOST_RETRY_INTERVAL` from *completion*, so a push that hung for
        a while doesn't retry the moment it gives up.
        """
        try:
            if self._has_unified_reserve(target):
                return
            try:
                pushed = await self._load.async_predict_and_push(only=sid)
            except Exception:  # noqa: BLE001 - a failed push must not lose the trigger
                _LOGGER.exception("Boost re-plan failed for load %s", sid)
                pushed = False
            # ``None`` (an older signature) counts as success: it can't report
            # failure, and never disarming would re-plan every tick.
            if pushed is False:
                self._boost_retry_at[sid] = dt_util.utcnow() + BOOST_RETRY_INTERVAL
                _LOGGER.warning(
                    "Boost push for %s failed; will retry in %s", sid, BOOST_RETRY_INTERVAL
                )
                return
            self._boost_retry_at.pop(sid, None)
            latest = self._load.tanks.get(sid)
            if latest is not None:
                self._load.tanks[sid] = replace(latest, boost_armed=False, last_boost_iso=fired_iso)
                self._load.async_persist()
        finally:
            self._boost_in_flight.discard(sid)
