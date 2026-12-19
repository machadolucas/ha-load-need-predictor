"""Small, durable job markers. Recovery must never infer permission from a new target."""

from __future__ import annotations

import math
from datetime import datetime, timedelta

from homeassistant.util import dt as dt_util

RETRY_MINUTES = (5, 15, 30)


def instant(value):
    if not isinstance(value, str):
        return None
    try:
        when = dt_util.parse_datetime(value)
    except (ValueError, OverflowError):
        return None
    return when if when and when.utcoffset() is not None else None


def target_value(hass, target):
    state = hass.states.get(target) if target else None
    if state is None or state.attributes.get("restored"):
        return None
    try:
        value = float(state.state)
    except (ValueError, TypeError):
        return None
    return value if math.isfinite(value) else None


def restore_job(saved, now: datetime, target):
    if (
        not isinstance(saved, dict)
        or not instant(saved.get("since"))
        or saved.get("target") != target
    ):
        return {"since": now.isoformat(), "target": target}
    job = {"since": saved["since"], "target": target}
    for key in ("predict", "capture", "attempt", "capture_attempt"):
        if isinstance(saved.get(key), str):
            job[key] = saved[key]
    if instant(saved.get("retry_at")) and saved.get("retries") in (1, 2, 3):
        value = saved.get("expected")
        if value is None or (isinstance(value, (int, float)) and math.isfinite(value)):
            job.update(retry_at=saved["retry_at"], expected=value, retries=int(saved["retries"]))
    return job


def clear_retry(job):
    for key in ("retry_at", "expected", "retries"):
        job.pop(key, None)


def record_attempt(job, now, success, expected):
    date = dt_util.as_local(now).date().isoformat()
    attempts = job.get("retries", 0) if job.get("attempt") == date else 0
    job["attempt"] = date
    clear_retry(job)
    if success:
        job["predict"] = date
    elif attempts < len(RETRY_MINUTES):
        job.update(
            expected=expected,
            retries=attempts + 1,
            retry_at=(dt_util.as_utc(now) + timedelta(minutes=RETRY_MINUTES[attempts])).isoformat(),
        )
