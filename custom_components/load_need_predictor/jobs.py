"""The two daily jobs, scheduled on the hub's wall-clock times.

- **Predict** (afternoon, after tomorrow's prices publish): each load predicts +
  pushes its target, and the price forecaster (re)fits and publishes the
  beyond-horizon slots.
- **Capture** (late evening): each load captures its actual delivery + calibrates,
  and the price forecaster reconciles past forecasts against realised prices.

Both capabilities share these two times; each coordinator does its own work.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable
from datetime import timedelta

from homeassistant.core import CALLBACK_TYPE, HomeAssistant, callback
from homeassistant.helpers.event import async_track_time_change, async_track_time_interval
from homeassistant.util import dt as dt_util

from .const import CONF_CAPTURE_TIME, CONF_PREDICT_TIME, DEFAULT_CAPTURE_TIME, DEFAULT_PREDICT_TIME
from .recovery import instant
from .runtime import LoadNeedPredictorConfigEntry

_LOGGER = logging.getLogger(__name__)


def _parse_time(value: str) -> tuple[int, int, int]:
    """Parse a ``HH:MM[:SS]`` string into (hour, minute, second)."""
    parts = [int(p) for p in value.split(":")]
    while len(parts) < 3:
        parts.append(0)
    return parts[0], parts[1], parts[2]


class PredictorJobs:
    """Owns the daily time-change listeners for one hub."""

    def __init__(self, hass: HomeAssistant, entry: LoadNeedPredictorConfigEntry) -> None:
        self.hass = hass
        self.entry = entry
        self._recovery: CALLBACK_TYPE | None = None
        self._unsubs: list[CALLBACK_TYPE] = []

    @callback
    def async_start(self) -> None:
        """Register the predict and capture time-change listeners."""
        data = self.entry.data
        ph, pm, ps = _parse_time(data.get(CONF_PREDICT_TIME, DEFAULT_PREDICT_TIME))
        ch, cm, cs = _parse_time(data.get(CONF_CAPTURE_TIME, DEFAULT_CAPTURE_TIME))
        self._unsubs.append(
            async_track_time_change(self.hass, self._handle_predict, hour=ph, minute=pm, second=ps)
        )
        self._unsubs.append(
            async_track_time_change(self.hass, self._handle_capture, hour=ch, minute=cm, second=cs)
        )

        self._recovery = async_track_time_interval(self.hass, self._recover, timedelta(minutes=5))

    async def _recover(self, now):
        """Recover missed work only after a load has actually been configured."""
        runtime = self.entry.runtime_data
        if runtime.load.jobs_new:
            runtime.load.async_persist()
            runtime.load.jobs_new = False
        local = dt_util.as_local(now)

        def due(key, default):
            h, m, s = _parse_time(self.entry.data.get(key, default))
            return local.replace(hour=h, minute=m, second=s, microsecond=0, fold=0)

        predict = due(CONF_PREDICT_TIME, DEFAULT_PREDICT_TIME)
        capture = due(CONF_CAPTURE_TIME, DEFAULT_CAPTURE_TIME)
        if capture > local:
            capture -= timedelta(days=1)
        retry_capture = False
        for sid, job in runtime.load.jobs.items():
            since = instant(job["since"])
            day = local.date().isoformat()
            retry = instant(job.get("retry_at"))
            if job.get("predict") != day and (
                (job.get("attempt") != day and since <= predict <= local)
                or (job.get("attempt") == day and retry and now >= retry)
            ):
                await _run_step(
                    "Recover prediction", runtime.load.async_predict_and_push(sid, recovery=True)
                )
            last = instant(job.get("capture_attempt"))
            if (
                since <= capture
                and job.get("capture") != capture.date().isoformat()
                and (last is None or last < capture or now - last >= timedelta(minutes=30))
            ):
                retry_capture = True
        if retry_capture:
            await _run_step(
                "Recover capture", runtime.load.async_capture_and_log(scheduled_at=capture)
            )
            if runtime.forecast is not None:
                await _run_step("Recover prices", runtime.forecast.async_evaluate())

    @callback
    def async_shutdown(self) -> None:
        """Cancel all listeners (on unload)."""
        if self._recovery:
            self._recovery()
            self._recovery = None
        while self._unsubs:
            self._unsubs.pop()()

    async def _handle_predict(self, now) -> None:
        """Predict + push each load, and (re)build the price forecast."""
        _LOGGER.debug("Predict job firing at %s", now)
        runtime = self.entry.runtime_data
        # Each capability is its own step: a failure in one must never skip the
        # other (they only share the wall-clock time).
        await _run_step("Load predict", runtime.load.async_predict_and_push(scheduled=True))
        if runtime.forecast is not None:
            await _run_step("Price forecast build", runtime.forecast.async_build_forecast())

    async def _handle_capture(self, now) -> None:
        """Capture + calibrate each load, and evaluate past forecasts."""
        _LOGGER.debug("Capture job firing at %s", now)
        runtime = self.entry.runtime_data
        await _run_step("Load capture", runtime.load.async_capture_and_log(scheduled_at=now))
        if runtime.forecast is not None:
            await _run_step("Price forecast evaluation", runtime.forecast.async_evaluate())


async def _run_step(label: str, step: Awaitable) -> None:
    """Await one job step, logging (never raising) its failure."""
    try:
        await step
    except Exception:  # noqa: BLE001 - isolate the capabilities from each other
        _LOGGER.exception("%s job step failed", label)
