"""Store-backed persistence for model state and the self-logged training set.

Everything the predictor learns lives in a ``Store`` under ``.storage/`` (so it
is part of Home Assistant backups): per load, the current :class:`ModelState`,
the capped list of daily training rows (the dataset HA's statistics can't keep,
because it includes occupancy), and a rolling ring of recent errors for the
evaluation sensors.

On-disk shape::

    {
      "<subentry_id>": {
        "model":    {e_base, e_draw_per_person, guest_bonus, gain, ...},
        "training": [ {date, people_home, predicted_kwh, actual_kwh, ...}, ... ],
        "eval":     [error_minutes, ...],
        "tank":     {deficit_kwh, hot_fraction, standby_w, calibrated, ...}
      },
      ...
    }

The ``tank`` key is additive (present only for loads with tank tracking enabled),
so ``STORAGE_VERSION`` stays 1 — an older file without it loads fine.
"""

from __future__ import annotations

from collections.abc import Callable

from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.storage import Store

from .const import DOMAIN, SAVE_DELAY, STORAGE_VERSION
from .predictor import ModelState
from .tank_model import TankState


class PredictorStore:
    """Thin wrapper over ``Store`` keyed per hub config entry."""

    def __init__(self, hass: HomeAssistant, entry_id: str, suffix: str = "") -> None:
        # The load coordinator uses suffix="" (one file per hub); the price
        # forecaster uses a distinct suffix so the two don't clobber each other.
        self._store: Store[dict] = Store(hass, STORAGE_VERSION, f"{DOMAIN}.{entry_id}{suffix}")
        self._hass = hass
        self._key = f"{DOMAIN}.{entry_id}{suffix}"

    async def async_load(self) -> dict:
        """Return the saved ``{subentry_id: {...}}`` mapping (empty if none)."""
        return await self._store.async_load() or {}

    @callback
    def async_schedule_save(self, snapshot: Callable[[], dict]) -> None:
        """Debounced save; ``snapshot`` is called when the write actually fires."""
        self._store.async_delay_save(snapshot, SAVE_DELAY)

    async def async_save_now(self, data: dict) -> None:
        """Write immediately, bypassing the debounce (shutdown / explicit flush)."""
        await self._store.async_save(data)

    async def async_save_feedback(
        self, data: dict, subentry_id: str, event_id: str, report: str
    ) -> None:
        """Read back a feedback write: HA's Store can log and swallow IO errors."""
        await self.async_save_now(data)
        # A fresh Store has no pending in-memory write to return from async_load.
        reader: Store[dict] = Store(self._hass, STORAGE_VERSION, self._key)
        persisted = await reader.async_load() or {}
        events = persisted.get(subentry_id, {}).get("tank_observations", {}).get("events", [])
        if not any(row.get("id") == event_id and row.get("feedback") == report for row in events):
            raise ValueError("Feedback could not be verified in storage; please try again")


def model_to_dict(state: ModelState) -> dict:
    """Serialise a :class:`ModelState` for the Store."""
    return {
        "e_base": state.e_base,
        "e_draw_per_person": state.e_draw_per_person,
        "guest_bonus": state.guest_bonus,
        "gain": state.gain,
        "empty_house_factor": state.empty_house_factor,
        "sample_count": state.sample_count,
        "version": state.version,
        "deficit_minutes": state.deficit_minutes,
        "pending_owed_minutes": state.pending_owed_minutes,
        "cycle_start_iso": state.cycle_start_iso,
    }


def model_from_dict(data: dict | None) -> ModelState:
    """Rebuild a :class:`ModelState`, falling back to the seeded defaults.

    Unknown/absent keys take their dataclass defaults, so an older stored shape
    still loads (forward-compatible).
    """
    if not data:
        return ModelState()
    defaults = ModelState()
    return ModelState(
        e_base=float(data.get("e_base", defaults.e_base)),
        e_draw_per_person=float(data.get("e_draw_per_person", defaults.e_draw_per_person)),
        guest_bonus=float(data.get("guest_bonus", defaults.guest_bonus)),
        gain=float(data.get("gain", defaults.gain)),
        empty_house_factor=float(data.get("empty_house_factor", defaults.empty_house_factor)),
        sample_count=int(data.get("sample_count", defaults.sample_count)),
        version=str(data.get("version", defaults.version)),
        deficit_minutes=float(data.get("deficit_minutes", defaults.deficit_minutes)),
        pending_owed_minutes=float(data.get("pending_owed_minutes", defaults.pending_owed_minutes)),
        cycle_start_iso=str(data.get("cycle_start_iso", defaults.cycle_start_iso)),
    )


def tank_to_dict(state: TankState) -> dict:
    """Serialise a :class:`TankState` for the Store (the ``"tank"`` key)."""
    return {
        "deficit_kwh": state.deficit_kwh,
        "hot_fraction": state.hot_fraction,
        "standby_w": state.standby_w,
        "calibrated": state.calibrated,
        "anchor_latched": state.anchor_latched,
        "energy_baseline_kwh": state.energy_baseline_kwh,
        "water_baseline_l": state.water_baseline_l,
        "water_baseline_iso": state.water_baseline_iso,
        "pending_fallback_kwh": state.pending_fallback_kwh,
        "last_tick_iso": state.last_tick_iso,
        "last_anchor_iso": state.last_anchor_iso,
        "last_boost_iso": state.last_boost_iso,
        "boost_armed": state.boost_armed,
        "cycle_start_iso": state.cycle_start_iso,
        "cycle_energy_in_kwh": state.cycle_energy_in_kwh,
        "cycle_liters": state.cycle_liters,
        "cycle_clean": state.cycle_clean,
        # v2: tuples become JSON lists; ``cycle_unclamped_kwh`` is genuinely
        # nullable (None = "same as the clamped deficit", the pre-v2 shape).
        "hot_fraction_profile": list(state.hot_fraction_profile),
        "hysteresis_kwh": state.hysteresis_kwh,
        "residual_ratio": state.residual_ratio,
        "cycle_unclamped_kwh": state.cycle_unclamped_kwh,
        "cycle_gross_kwh": state.cycle_gross_kwh,
        "cycle_relax_kwh": state.cycle_relax_kwh,
        "cycle_hot_liters_by_bucket": list(state.cycle_hot_liters_by_bucket),
        "led_kwh_since_counter": state.led_kwh_since_counter,
        # Water-meter step timing + which entity each baseline belongs to (all
        # default to "unknown" on load, so older files keep loading unchanged).
        "water_changed_iso": state.water_changed_iso,
        "water_cadence_min": state.water_cadence_min,
        "energy_source": state.energy_source,
        "water_source": state.water_source,
        # v0.14.0: cold-weather standby, no-trip cut-offs, observed meter outage.
        "standby_w_per_k": state.standby_w_per_k,
        "last_ambient_c": state.last_ambient_c,
        "last_ambient_iso": state.last_ambient_iso,
        "cycle_cold_kh": state.cycle_cold_kh,
        "heating_prev": state.heating_prev,
        "cutoff_pending_iso": state.cutoff_pending_iso,
        "last_cutoff_iso": state.last_cutoff_iso,
        "cycle_display_lift_kwh": state.cycle_display_lift_kwh,
        "cycle_cutoff_mark_kwh": state.cycle_cutoff_mark_kwh,
        "water_missing_since_iso": state.water_missing_since_iso,
        "deferred_water_fallback_kwh": state.deferred_water_fallback_kwh,
        "energy_baseline_iso": state.energy_baseline_iso,
        "energy_suspect_kwh": state.energy_suspect_kwh,
        "energy_suspect_iso": state.energy_suspect_iso,
        "energy_heating_min": state.energy_heating_min,
        "water_suspect_l": state.water_suspect_l,
        "water_suspect_iso": state.water_suspect_iso,
        "heated_since_anchor": state.heated_since_anchor,
        "fallback_free_deficit_kwh": state.fallback_free_deficit_kwh,
        "fallback_free_cycle_kwh": state.fallback_free_cycle_kwh,
        "cycle_standby_kwh": state.cycle_standby_kwh,
        "cycle_standby_capped": state.cycle_standby_capped,
        "cycle_max_cold_k": state.cycle_max_cold_k,
        "version": state.version,
    }


def tank_from_dict(data: dict | None) -> TankState | None:
    """Rebuild a :class:`TankState`, or ``None`` when nothing is stored.

    Same defaults-tolerant style as :func:`model_from_dict`: every field falls
    back to its dataclass default, so an older stored shape still loads (a pre-v2
    payload has none of the ``hot_fraction_profile`` / ``cycle_*`` v2 keys and
    gets the seeds — an empty profile means "flat at ``hot_fraction``" and a
    ``None`` ``cycle_unclamped_kwh`` means "start the learning ledger from the
    clamped deficit"). The cumulative baselines and ``cycle_unclamped_kwh`` are
    genuinely nullable, so they pass ``None`` through rather than coercing.
    """
    if not data:
        return None
    defaults = TankState(deficit_kwh=0.0)

    def _opt_float(key: str, fallback: float | None) -> float | None:
        value = data.get(key, fallback)
        return None if value is None else float(value)

    def _opt_bool(key: str, fallback: bool | None) -> bool | None:
        value = data.get(key, fallback)
        return None if value is None else bool(value)

    def _float_tuple(key: str, fallback: tuple[float, ...]) -> tuple[float, ...]:
        value = data.get(key)
        if not value:
            return fallback
        return tuple(float(item) for item in value)

    return TankState(
        deficit_kwh=float(data.get("deficit_kwh", defaults.deficit_kwh)),
        hot_fraction=float(data.get("hot_fraction", defaults.hot_fraction)),
        standby_w=float(data.get("standby_w", defaults.standby_w)),
        calibrated=bool(data.get("calibrated", defaults.calibrated)),
        anchor_latched=bool(data.get("anchor_latched", defaults.anchor_latched)),
        energy_baseline_kwh=_opt_float("energy_baseline_kwh", defaults.energy_baseline_kwh),
        water_baseline_l=_opt_float("water_baseline_l", defaults.water_baseline_l),
        water_baseline_iso=str(data.get("water_baseline_iso", defaults.water_baseline_iso)),
        pending_fallback_kwh=float(data.get("pending_fallback_kwh", defaults.pending_fallback_kwh)),
        last_tick_iso=str(data.get("last_tick_iso", defaults.last_tick_iso)),
        last_anchor_iso=str(data.get("last_anchor_iso", defaults.last_anchor_iso)),
        last_boost_iso=str(data.get("last_boost_iso", defaults.last_boost_iso)),
        boost_armed=bool(data.get("boost_armed", defaults.boost_armed)),
        cycle_start_iso=str(data.get("cycle_start_iso", defaults.cycle_start_iso)),
        cycle_energy_in_kwh=float(data.get("cycle_energy_in_kwh", defaults.cycle_energy_in_kwh)),
        cycle_liters=float(data.get("cycle_liters", defaults.cycle_liters)),
        cycle_clean=bool(data.get("cycle_clean", defaults.cycle_clean)),
        hot_fraction_profile=_float_tuple("hot_fraction_profile", defaults.hot_fraction_profile),
        hysteresis_kwh=float(data.get("hysteresis_kwh", defaults.hysteresis_kwh)),
        residual_ratio=float(data.get("residual_ratio", defaults.residual_ratio)),
        cycle_unclamped_kwh=_opt_float("cycle_unclamped_kwh", defaults.cycle_unclamped_kwh),
        cycle_gross_kwh=float(data.get("cycle_gross_kwh", defaults.cycle_gross_kwh)),
        cycle_relax_kwh=float(data.get("cycle_relax_kwh", defaults.cycle_relax_kwh)),
        cycle_hot_liters_by_bucket=_float_tuple(
            "cycle_hot_liters_by_bucket", defaults.cycle_hot_liters_by_bucket
        ),
        led_kwh_since_counter=float(
            data.get("led_kwh_since_counter", defaults.led_kwh_since_counter)
        ),
        water_changed_iso=str(data.get("water_changed_iso", defaults.water_changed_iso)),
        water_cadence_min=float(data.get("water_cadence_min", defaults.water_cadence_min)),
        energy_source=str(data.get("energy_source", defaults.energy_source)),
        water_source=str(data.get("water_source", defaults.water_source)),
        standby_w_per_k=float(data.get("standby_w_per_k", defaults.standby_w_per_k)),
        last_ambient_c=_opt_float("last_ambient_c", defaults.last_ambient_c),
        last_ambient_iso=str(data.get("last_ambient_iso", defaults.last_ambient_iso)),
        cycle_cold_kh=float(data.get("cycle_cold_kh", defaults.cycle_cold_kh)),
        heating_prev=_opt_bool("heating_prev", defaults.heating_prev),
        cutoff_pending_iso=str(data.get("cutoff_pending_iso", defaults.cutoff_pending_iso)),
        last_cutoff_iso=str(data.get("last_cutoff_iso", defaults.last_cutoff_iso)),
        cycle_display_lift_kwh=float(
            data.get("cycle_display_lift_kwh", defaults.cycle_display_lift_kwh)
        ),
        cycle_cutoff_mark_kwh=_opt_float("cycle_cutoff_mark_kwh", defaults.cycle_cutoff_mark_kwh),
        water_missing_since_iso=str(
            data.get("water_missing_since_iso", defaults.water_missing_since_iso)
        ),
        deferred_water_fallback_kwh=_opt_float(
            "deferred_water_fallback_kwh", defaults.deferred_water_fallback_kwh
        ),
        energy_baseline_iso=str(data.get("energy_baseline_iso", defaults.energy_baseline_iso)),
        energy_suspect_kwh=_opt_float("energy_suspect_kwh", defaults.energy_suspect_kwh),
        energy_suspect_iso=str(data.get("energy_suspect_iso", defaults.energy_suspect_iso)),
        energy_heating_min=float(data.get("energy_heating_min", defaults.energy_heating_min)),
        water_suspect_l=_opt_float("water_suspect_l", defaults.water_suspect_l),
        water_suspect_iso=str(data.get("water_suspect_iso", defaults.water_suspect_iso)),
        heated_since_anchor=bool(data.get("heated_since_anchor", defaults.heated_since_anchor)),
        fallback_free_deficit_kwh=_opt_float(
            "fallback_free_deficit_kwh", defaults.fallback_free_deficit_kwh
        ),
        fallback_free_cycle_kwh=_opt_float(
            "fallback_free_cycle_kwh", defaults.fallback_free_cycle_kwh
        ),
        cycle_standby_kwh=_opt_float("cycle_standby_kwh", defaults.cycle_standby_kwh),
        cycle_standby_capped=bool(data.get("cycle_standby_capped", defaults.cycle_standby_capped)),
        cycle_max_cold_k=float(data.get("cycle_max_cold_k", defaults.cycle_max_cold_k)),
        version=str(data.get("version", defaults.version)),
    )
