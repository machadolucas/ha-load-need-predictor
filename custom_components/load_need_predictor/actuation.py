"""Push the predicted target into the Load Scheduler.

The only output path implemented in load_scheduler v0.1.0 is writing its target
``number`` via ``number.set_value``. This must never raise: if the scheduler
isn't installed yet, or the entity isn't there, we log and report failure so the
predictor keeps publishing its own sensor and simply retries next cycle.
"""

from __future__ import annotations

import logging

from homeassistant.const import STATE_UNAVAILABLE, STATE_UNKNOWN, UnitOfTime
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError

from .const import SCHEDULER_SET_SERVICE, SCHEDULER_SET_SERVICE_DOMAIN

_LOGGER = logging.getLogger(__name__)


async def async_push_target(
    hass: HomeAssistant, number_entity_id: str | None, minutes: int | None
) -> bool:
    """Set the scheduler target. Returns True on success, False (no raise) otherwise."""
    if not number_entity_id or minutes is None:
        return False
    target = hass.states.get(number_entity_id)
    if (
        target is None
        or target.state in (STATE_UNAVAILABLE, STATE_UNKNOWN)
        or target.attributes.get("restored")
    ):
        _LOGGER.warning(
            "Scheduler target %s is unavailable (is Load Scheduler installed?); "
            "skipping push — the prediction is still published",
            number_entity_id,
        )
        return False
    # Load Scheduler also exposes energy targets. Treating 90 minutes as
    # 90 kWh can be a valid service call with a very different result.
    unit = target.attributes.get("unit_of_measurement")
    if unit and unit != UnitOfTime.MINUTES:
        _LOGGER.warning("Skipping target %s: expected minutes, got %s", number_entity_id, unit)
        return False
    try:
        await hass.services.async_call(
            SCHEDULER_SET_SERVICE_DOMAIN,
            SCHEDULER_SET_SERVICE,
            {"entity_id": number_entity_id, "value": minutes},
            blocking=True,
        )
    except (HomeAssistantError, ValueError) as err:
        _LOGGER.warning("Failed to push target to %s: %s", number_entity_id, err)
        return False
    if unit == UnitOfTime.MINUTES:
        # Load Scheduler publishes its number before the blocking call returns.
        # An entity can disappear during the call without the service raising.
        current = hass.states.get(number_entity_id)
        try:
            if (
                current is not None
                and current.attributes.get("unit_of_measurement") == unit
                and not current.attributes.get("restored")
                and float(current.state) == minutes
            ):
                return True
        except ValueError:
            pass
        _LOGGER.warning("Scheduler target %s did not confirm %s minutes", number_entity_id, minutes)
        return False
    # Older, unitless targets only acknowledge the service call.
    return True
