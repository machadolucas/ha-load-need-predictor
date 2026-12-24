"""Per-subentry sensors.

Load subentries publish the runtime forecast + its evaluation metrics; the
price-forecast subentry publishes one sensor whose attributes carry the
scheduler-shaped ``data_today`` slot list, plus forecast-accuracy metrics.
``predicted_runtime`` and the price-forecast sensor are the headline values; the
rest expose actual-vs-predicted so the models can be evaluated from the UI.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import probatio as vol
from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.const import PERCENTAGE, UnitOfEnergy, UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import ServiceValidationError
from homeassistant.helpers import entity_platform
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import SUBENTRY_TYPE_LOAD, SUBENTRY_TYPE_PRICE_FORECAST
from .entity import ForecastEntity, PredictorEntity, TankEntity
from .forecast_coordinator import ForecastResult
from .models import load_config_from_data
from .runtime import LoadNeedPredictorConfigEntry

_EUR_PER_KWH = "€/kWh"


async def _report_shower_comfort(entity, call) -> None:
    """HA's entity-service dispatcher handles target permissions and lifecycle."""
    if not isinstance(entity, TankSocSensor):
        raise ServiceValidationError("Select an estimated stored heat sensor")
    try:
        await entity.coordinator.async_report_shower_comfort(
            entity._subentry_id, call.data["event_id"], call.data["comfort"]
        )
    except ValueError as err:
        raise ServiceValidationError(str(err)) from err


# ── Load sensors ─────────────────────────────────────────────────────────────


@dataclass(frozen=True, kw_only=True)
class PredictorSensorDescription(SensorEntityDescription):
    """A load-sensor description plus how to pull its value from a LoadResult."""

    value_fn: Callable
    # Optional: build the sensor's extra_state_attributes from the LoadResult.
    # Only the headline runtime sensor carries the rationale, so the rest leave
    # this None and expose no attributes.
    attr_fn: Callable | None = None


def _runtime_attributes(result) -> dict:
    """The rationale payload the dashboard card reads off the runtime sensor.

    ``breakdown`` is the prediction split into its terms (see
    :func:`predictor.explain_load`); ``metrics`` is the published actual-vs-
    predicted summary so the card can show everything from this one entity. The
    card classifies a load device by the presence of ``breakdown``.
    """
    return {
        "breakdown": result.rationale,
        "metrics": {
            "last_delivered_kwh": result.last_delivered_kwh,
            "prediction_error_minutes": result.prediction_error_minutes,
            "rolling_mae_minutes": result.rolling_mae_minutes,
            "sample_count": result.sample_count,
            "last_push_ok": result.last_push_ok,
            "deficit_minutes": result.deficit_minutes,
        },
    }


SENSORS: tuple[PredictorSensorDescription, ...] = (
    PredictorSensorDescription(
        key="predicted_runtime",
        translation_key="predicted_runtime",
        device_class=SensorDeviceClass.DURATION,
        native_unit_of_measurement=UnitOfTime.MINUTES,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:timer-cog",
        value_fn=lambda r: r.predicted_minutes,
        attr_fn=_runtime_attributes,
    ),
    PredictorSensorDescription(
        key="predicted_energy",
        translation_key="predicted_energy",
        native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:lightning-bolt",
        value_fn=lambda r: r.predicted_kwh,
    ),
    PredictorSensorDescription(
        key="last_delivered",
        translation_key="last_delivered",
        native_unit_of_measurement=UnitOfEnergy.KILO_WATT_HOUR,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:water-boiler",
        value_fn=lambda r: r.last_delivered_kwh,
    ),
    PredictorSensorDescription(
        key="prediction_error",
        translation_key="prediction_error",
        native_unit_of_measurement=UnitOfTime.MINUTES,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:target",
        value_fn=lambda r: r.prediction_error_minutes,
    ),
    PredictorSensorDescription(
        key="rolling_mae",
        translation_key="rolling_mae",
        native_unit_of_measurement=UnitOfTime.MINUTES,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:chart-bell-curve",
        value_fn=lambda r: r.rolling_mae_minutes,
    ),
    PredictorSensorDescription(
        key="sample_count",
        translation_key="sample_count",
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:counter",
        value_fn=lambda r: r.sample_count,
    ),
)


# ── Price-forecast sensors ───────────────────────────────────────────────────


@dataclass(frozen=True, kw_only=True)
class ForecastSensorDescription(SensorEntityDescription):
    """A forecast-metric description plus how to pull it from a ForecastResult."""

    value_fn: Callable[[ForecastResult], float | int | None]


FORECAST_VALUE_SENSORS: tuple[ForecastSensorDescription, ...] = (
    ForecastSensorDescription(
        key="forecast_error",
        translation_key="forecast_error",
        native_unit_of_measurement=_EUR_PER_KWH,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:target",
        value_fn=lambda r: r.last_error,
    ),
    ForecastSensorDescription(
        key="forecast_mae",
        translation_key="forecast_mae",
        native_unit_of_measurement=_EUR_PER_KWH,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:chart-bell-curve",
        value_fn=lambda r: r.forecast_mae,
    ),
    ForecastSensorDescription(
        key="forecast_hourly_mae",
        translation_key="forecast_hourly_mae",
        native_unit_of_measurement=_EUR_PER_KWH,
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:chart-timeline-variant",
        value_fn=lambda r: r.hourly_mae,
    ),
    ForecastSensorDescription(
        key="forecast_samples",
        translation_key="forecast_samples",
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:counter",
        value_fn=lambda r: r.forecast_samples,
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: LoadNeedPredictorConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up sensors for each subentry (loads and the price forecast)."""
    entity_platform.async_get_current_platform().async_register_entity_service(
        "report_shower_comfort",
        {
            vol.Required("event_id"): vol.All(str, vol.Length(min=1, max=128)),
            vol.Required("comfort"): vol.In(
                ["comfortable", "cooler_than_usual", "not_warm_enough"]
            ),
        },
        _report_shower_comfort,
    )
    runtime = entry.runtime_data
    entities: list[SensorEntity]
    for subentry_id, subentry in entry.subentries.items():
        if subentry.subentry_type == SUBENTRY_TYPE_LOAD:
            entities = [
                PredictorSensor(runtime.load, subentry_id, subentry, description)
                for description in SENSORS
            ]
            # The tank charge sensor is opt-in: only for loads with a heating
            # detector configured (i.e. tank tracking enabled).
            tank_enabled = load_config_from_data(subentry.data).tank_tracking_enabled
            if runtime.tank is not None and tank_enabled:
                entities.append(TankSocSensor(runtime.tank, subentry_id, subentry))
            async_add_entities(entities, config_subentry_id=subentry_id)
        elif (
            subentry.subentry_type == SUBENTRY_TYPE_PRICE_FORECAST and runtime.forecast is not None
        ):
            entities = [PriceForecastSensor(runtime.forecast, subentry_id, subentry)]
            entities.extend(
                ForecastValueSensor(runtime.forecast, subentry_id, subentry, description)
                for description in FORECAST_VALUE_SENSORS
            )
            async_add_entities(entities, config_subentry_id=subentry_id)


class PredictorSensor(PredictorEntity, SensorEntity):
    """One published value from the per-load LoadResult."""

    entity_description: PredictorSensorDescription

    def __init__(self, coordinator, subentry_id, subentry, description) -> None:
        super().__init__(coordinator, subentry_id, subentry, description.key)
        self.entity_description = description

    @property
    def native_value(self) -> float | int | None:
        result = self._result
        if result is None:
            return None
        return self.entity_description.value_fn(result)

    @property
    def extra_state_attributes(self) -> dict | None:
        attr_fn = self.entity_description.attr_fn
        result = self._result
        if attr_fn is None or result is None:
            return None
        return attr_fn(result)


class TankSocSensor(TankEntity, SensorEntity):
    """The tank charge % (energy-balance SoC), with its rationale as attributes.

    State is the current charge — derived from the *shown* deficit, i.e. the
    control ledger passed through the model's saturation curve, so it only reads
    100 % at a genuine thermostat-trip anchor. The attributes expose both
    deficits (``deficit_kwh`` shown, ``deficit_raw_kwh`` the clamped control
    ledger), the curve's uncertainty σ and post-trip hysteresis, and the learned
    parameters (incl. the four per-daypart hot fractions behind the mean) so the
    card can explain the number. ``None`` state (before the first tick) surfaces
    as ``unknown``.
    """

    _attr_native_unit_of_measurement = PERCENTAGE
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:water-percent"
    _attr_suggested_display_precision = 1
    # The per-tick diagnostics change almost every minute, so recording them made
    # the recorder write a fresh attributes row per tick. Nothing reads their
    # history (the card reads them live; the replay tool uses only the state), so
    # keep them out; the slow-moving learned params stay recorded.
    _unrecorded_attributes = frozenset(
        {
            "deficit_kwh",
            "deficit_raw_kwh",
            "uncertainty_kwh",
            "latched",
            "draw_source",
            # Follows the outdoor temperature, so it moves every few minutes.
            "standby_now_w",
            "equivalent_liters_40c",
            "anchor_age_hours",
            "quality_warnings",
            "recent_showers",
            "appliance_profiles",
            "shadow_evaluation",
            "reserve_forecast",
            "reserve_shadow",
            "guest_stay",
            "comfort_risk",
        }
    )

    def __init__(self, coordinator, subentry_id, subentry) -> None:
        super().__init__(coordinator, subentry_id, subentry, "tank_soc")

    @property
    def native_value(self) -> float | None:
        result = self._result
        return result.soc_pct if result else None

    @property
    def extra_state_attributes(self) -> dict | None:
        result = self._result
        if result is None:
            return None
        return {
            "deficit_kwh": round(result.deficit_kwh, 2),
            "deficit_raw_kwh": round(result.deficit_raw_kwh, 2),
            "uncertainty_kwh": round(result.uncertainty_kwh, 2),
            "hysteresis_kwh": round(result.hysteresis_kwh, 2),
            "capacity_kwh": round(result.capacity_kwh, 2),
            "hot_fraction": round(result.hot_fraction, 3),
            "hot_fraction_profile": [round(value, 3) for value in result.hot_fraction_profile],
            "standby_w": round(result.standby_w, 1),
            "standby_w_per_k": round(result.standby_w_per_k, 2),
            "standby_now_w": (
                round(result.standby_now_w, 1) if result.standby_now_w is not None else None
            ),
            "calibrated": result.calibrated,
            "latched": result.latched,
            "last_full": result.last_full,
            "last_cutoff": result.last_cutoff,
            "draw_source": result.draw_source,
            "equivalent_liters_40c": round(result.liters_40c, 0),
            "equivalent_liters_assumption": (
                "Energy equivalent only: assumes heat can be delivered at 40°C; "
                "outlet temperature and usable volume are not measured"
            ),
            "hot_water_availability": "unknown",
            "anchor_age_hours": (
                round(result.anchor_age_hours, 1) if result.anchor_age_hours is not None else None
            ),
            "quality_warnings": result.quality_warnings,
            "observation_enabled": result.observation_enabled,
            "comfort_feedback_supported": True,
            "recent_showers": result.observation.get("recent_showers", []),
            "comfort_risk": result.observation.get("comfort_risk", "unknown"),
            "shadow_evaluation": result.observation.get("evaluation", {}),
            "appliance_profiles": result.observation.get("appliance_profiles", {}),
            **(
                {
                    "reserve_forecast": result.reserve_forecast,
                    "reserve_shadow": result.reserve_shadow,
                    "guest_stay": result.guest_stay,
                }
                if result.reserve_forecast is not None
                else {}
            ),
        }


class PriceForecastSensor(ForecastEntity, SensorEntity):
    """The headline forecast: state = mean predicted price; attrs = scheduler slots."""

    _attr_native_unit_of_measurement = _EUR_PER_KWH
    _attr_state_class = SensorStateClass.MEASUREMENT
    _attr_icon = "mdi:cash-clock"
    _attr_attribution = (
        "Prices: Elering (Nord Pool day-ahead). Weather: Open-Meteo.com (CC BY 4.0). "
        "Forecast: Wattcast (wattcast.eu)."
    )
    # ~7 days of 15-min slots is far past the recorder's 16 KB attribute cap;
    # the history is in the state (mean) and the evaluation sensors anyway.
    _unrecorded_attributes = frozenset(
        {"data_today", "days", "coefficients", "mae_by_source", "retail_mapping"}
    )

    def __init__(self, coordinator, subentry_id, subentry) -> None:
        super().__init__(coordinator, subentry_id, subentry, "price_forecast")

    @property
    def native_value(self) -> float | None:
        result = self._result
        return result.mean_buy if result else None

    @property
    def extra_state_attributes(self) -> dict:
        result = self._result
        if result is None:
            return {}
        # `data_today` is the contract the Load Scheduler parses (15-min slots
        # from the first one without a real price; `p10`/`p90`/`src` are extra
        # keys it ignores); the rest is human-facing context.
        return {
            "data_today": result.slots,
            "status": result.status,
            "source": result.source,
            "known_until": result.known_until,
            "stale": result.stale,
            "wattcast_stale": result.wattcast_stale,
            "wattcast_made_at": result.wattcast_made_at,
            "cache_age_h": result.cache_age_h,
            "fetch_error": result.fetch_error,
            "days": result.days,
            "retail_mapping": result.retail_mapping,
            "mae_by_source": result.mae_by_source,
            "model_samples": result.model_samples,
            "fit_mae_eur_kwh": result.fit_mae,
            "forecast_mae_eur_kwh": result.forecast_mae,
            "forecast_hourly_mae_eur_kwh": result.hourly_mae,
            # Rationale for the dashboard card: how the fallback price is modelled.
            "fitted": result.fitted,
            "coefficients": result.coefficients,
        }


class ForecastValueSensor(ForecastEntity, SensorEntity):
    """One forecast-accuracy metric from the ForecastResult."""

    entity_description: ForecastSensorDescription

    def __init__(self, coordinator, subentry_id, subentry, description) -> None:
        super().__init__(coordinator, subentry_id, subentry, description.key)
        self.entity_description = description

    @property
    def native_value(self) -> float | int | None:
        result = self._result
        if result is None:
            return None
        return self.entity_description.value_fn(result)
