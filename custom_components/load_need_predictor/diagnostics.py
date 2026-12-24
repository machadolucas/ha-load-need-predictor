"""Diagnostics dump for support and debugging.

Surfaces the live model state, the recent training rows and the evaluation ring
per load — exactly what's needed to reason about a prediction in the field —
without exposing anything sensitive (entity ids are config, not secrets, but we
redact them anyway to keep shared dumps clean).
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from homeassistant.components.diagnostics import async_redact_data
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util

from .evaluation import backtest, reserve_metrics
from .persistence import model_to_dict, tank_to_dict
from .runtime import LoadNeedPredictorConfigEntry
from .tank_observation import prune_observation, summarize_observation

_REDACT = {
    "target_number_entity",
    "delivered_energy_entity",
    "delivered_runtime_entity",
    "controlled_switch_entity",
    "heating_active_entity",
    "person_entities",
    "guests_calendar_entity",
    "supply_temp_entity",
    "outdoor_temp_entity",
    "water_total_entity",
    "shower_motion_entity",
    "shower_humidity_entity",
    "shower_ventilation_entity",
    "cold_appliance_entities",
    "appliance_household_activity_entities",
    "price_entity",
    "wind_entity",
    "weather_entity",
    "temp_history_entity",
    "price_series_entity",
}
_RECENT_ROWS = 14  # last two weeks of rows is plenty to diagnose


def _to_dict(obj) -> dict | None:
    return obj.to_dict() if obj is not None else None


def _observation_diagnostics(saved: dict | None) -> dict | None:
    """Share evaluation evidence without exporting exact shower/feedback events."""
    if not saved:
        return None
    saved = prune_observation(saved, dt_util.utcnow().isoformat())
    summary = summarize_observation(saved)
    summary.pop("recent_showers", None)
    summary.pop("appliance_runs", None)
    summary.pop("appliance_profiles", None)
    # Appliance entity ids also appear as *keys* in historic cycle features
    # and per-source fit statistics, including sources no longer configured.
    # Keep their correspondence within this download without exposing ids.
    aliases: dict[str, str] = {}

    def anonymize(values: dict) -> dict:
        return {
            aliases.setdefault(source, f"appliance_{len(aliases) + 1}"): value
            for source, value in values.items()
        }

    refit = summary["evaluation"]["appliance_refit"]
    refit["per_appliance"] = anonymize(refit["per_appliance"])
    cycles = []
    for row in saved.get("cycles", []):
        features = row.get("features")
        if isinstance(features, dict) and isinstance(features.get("appliances"), dict):
            features = {**features, "appliances": anonymize(features["appliances"])}
            row = {**row, "features": features}
        cycles.append(row)
    # Cycle boundaries are thermostat anchors, not individual shower times.
    return {
        **summary,
        "source_signature": saved.get("source_signature"),
        "cycles": cycles,
    }


def _wattcast_diag(forecast, subentry_id: str) -> dict:
    series = forecast.wattcast.get(subentry_id)
    fetched_at = forecast.fetched_at.get(subentry_id)
    fetch = forecast.fetch.get(subentry_id)
    return {
        "made_at": series.made_at.isoformat() if series and series.made_at else None,
        "fetched_at": fetched_at.isoformat() if fetched_at else None,
        "forecast_points": len(series.forecast) if series else 0,
        "fetch": vars(fetch) if fetch else None,
    }


async def async_get_config_entry_diagnostics(
    hass: HomeAssistant, entry: LoadNeedPredictorConfigEntry
) -> dict[str, Any]:
    """Return a redacted snapshot of both coordinators' state."""
    runtime = entry.runtime_data
    load = runtime.load
    loads: dict[str, Any] = {}
    for subentry_id, cfg in load.load_configs().items():
        result = (load.data or {}).get(subentry_id)
        tr = (runtime.tank.data or {}).get(subentry_id) if runtime.tank else None
        loads[subentry_id] = {
            "config": async_redact_data(asdict(cfg), _REDACT),
            "model": model_to_dict(load.model_for(subentry_id)),
            "result": vars(result) if result else None,
            "tank": (
                async_redact_data(
                    tank_to_dict(load.tanks[subentry_id]), {"energy_source", "water_source"}
                )
                if subentry_id in load.tanks
                else None
            ),
            "tank_result": (
                {
                    **{
                        key: value
                        for key, value in vars(tr).items()
                        if key not in ("observation", "reserve_forecast")
                    },
                    "quality_warnings": [
                        warning.partition(": ")[2]
                        if warning.startswith("Configured source ")
                        else warning
                        for warning in tr.quality_warnings
                    ],
                }
                if tr
                else None
            ),
            "tank_observations": _observation_diagnostics(load.tank_observations.get(subentry_id)),
            "jobs": async_redact_data(load.jobs.get(subentry_id, {}), {"target"}),
            "forward_minutes": backtest(load.training.get(subentry_id, []), cfg.rated_power_kw),
            "reserve_errors_kwh": reserve_metrics(load.validation.get(subentry_id, {})),
            "training_rows": len(load.training.get(subentry_id, [])),
            "recent_training": load.training.get(subentry_id, [])[-_RECENT_ROWS:],
            "eval_errors": load.eval_errors.get(subentry_id, [])[-_RECENT_ROWS:],
        }

    forecasts: dict[str, Any] = {}
    forecast = runtime.forecast
    if forecast is not None:
        for subentry_id, price_cfg in forecast.forecast_configs().items():
            prices = (forecast.data or {}).get(subentry_id)
            model = forecast.models.get(subentry_id)
            forecasts[subentry_id] = {
                "config": async_redact_data(vars(price_cfg), _REDACT),
                "model": model.to_dict() if model else None,
                "result": {**vars(prices), "slots": prices.slots[:8]} if prices else None,
                "log_rows": len(forecast.log.get(subentry_id, [])),
                "recent_log": forecast.log.get(subentry_id, [])[-_RECENT_ROWS:],
                "shape": forecast.shape.get(subentry_id),
                "mapping": _to_dict(forecast.mapping.get(subentry_id)),
                "retail_pairs": len(forecast.pairs.get(subentry_id, [])),
                "wattcast": _wattcast_diag(forecast, subentry_id),
            }

    return {
        "work": {"load": dict(load.work), "forecast": dict(forecast.work) if forecast else {}},
        "hub": async_redact_data(dict(entry.data), _REDACT),
        "loads": loads,
        "forecasts": forecasts,
    }
