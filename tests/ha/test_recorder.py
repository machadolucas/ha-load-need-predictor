"""The recorder reads, against a real recorder database.

``test_statistics_source.py`` mocks the recorder, which cannot show what Core
does with a window that starts milliseconds past the hour or with a sensor that
keeps no running total. Both silently cost days of learning once.
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from homeassistant.components.recorder.models import StatisticMeanType
from homeassistant.components.recorder.statistics import async_import_statistics
from homeassistant.core import HomeAssistant
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.components.recorder.common import (
    async_wait_recording_done,
)

from custom_components.load_need_predictor.statistics_source import (
    async_daily_delivered_kwh,
    async_recorded_level,
    async_runtime_energy,
)

NOON = datetime(2026, 1, 10, 12, tzinfo=dt_util.UTC)


@pytest.fixture(autouse=True)
def auto_enable_custom_integrations(recorder_mock, enable_custom_integrations):
    """Shadow the package fixture: the recorder has to exist before ``hass``."""
    yield


async def _import(hass, statistic_id, rows, *, total: bool, unit="kWh", unit_class="energy"):
    async_import_statistics(
        hass,
        {
            "statistic_id": statistic_id,
            "source": "recorder",
            "name": None,
            "unit_of_measurement": unit,
            "unit_class": unit_class,
            "has_sum": total,
            "mean_type": StatisticMeanType.NONE if total else StatisticMeanType.ARITHMETIC,
        },
        rows,
    )
    await async_wait_recording_done(hass)


async def _import_meter(hass, statistic_id="sensor.meter"):
    """1 kWh in every hour, except 5 kWh between 12:00 and 13:00 on the 10th."""
    total, rows = 0.0, []
    for hour in range(-24, 72):
        start = NOON + timedelta(hours=hour)
        total += 5.0 if start == NOON else 1.0
        rows.append({"start": start, "state": total, "sum": total})
    await _import(hass, statistic_id, rows, total=True)


@pytest.mark.parametrize("late", [timedelta(0), timedelta(milliseconds=82), timedelta(seconds=20)])
async def test_a_late_job_reads_the_whole_day(hass: HomeAssistant, late) -> None:
    """The 14:00 job fires a little after 14:00; that must not drop an hour."""
    await _import_meter(hass)
    start = NOON + late
    assert await async_daily_delivered_kwh(
        hass, "sensor.meter", start, start + timedelta(days=1)
    ) == pytest.approx(28.0)


async def test_a_rolling_sensor_has_no_daily_reading(hass: HomeAssistant) -> None:
    """``measurement`` sensors keep means only, so there is nothing to subtract."""
    hass.states.async_set("sensor.last_24h", "4", {"unit_of_measurement": "h"})
    rows = [
        {"start": NOON + timedelta(hours=h), "mean": 4.0, "min": 4.0, "max": 4.0}
        for h in range(-24, 48)
    ]
    await _import(hass, "sensor.last_24h", rows, total=False, unit="h", unit_class="duration")
    assert (
        await async_runtime_energy(hass, "sensor.last_24h", NOON, NOON + timedelta(days=1), 3.0)
        is None
    )


async def _record(hass, freezer, *states) -> None:
    for minute, value, calibrated in states:
        freezer.move_to(NOON + timedelta(minutes=minute))
        hass.states.async_set("sensor.charge", value, {"calibrated": calibrated, "minute": minute})
        await async_wait_recording_done(hass)


async def test_recorded_level_is_the_nearest_one(hass: HomeAssistant, freezer) -> None:
    await _record(hass, freezer, (0, "80.0", True), (9, "79.0", True), (13, "60.0", True))
    when = NOON + timedelta(minutes=10)
    assert await async_recorded_level(hass, "sensor.charge", when) == 79.0
    assert await async_recorded_level(hass, None, when) is None


async def test_recorded_level_ignores_unusable_states(hass: HomeAssistant, freezer) -> None:
    """A restart's ``unknown`` and an uncalibrated guess are not readings."""
    await _record(hass, freezer, (0, "80.0", True), (8, "unknown", True), (9, "50.0", False))
    when = NOON + timedelta(minutes=10)
    assert await async_recorded_level(hass, "sensor.charge", when) == 80.0


async def test_recorded_level_is_unknown_after_an_outage(hass: HomeAssistant, freezer) -> None:
    """The last value from before an outage must not stand in for a later one."""
    await _record(hass, freezer, (0, "80.0", True), (300, "55.0", True))
    assert await async_recorded_level(hass, "sensor.charge", NOON + timedelta(hours=2)) is None
