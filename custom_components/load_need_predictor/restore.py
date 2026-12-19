"""Isolate damaged persisted sections while retaining independent history."""

from __future__ import annotations

import logging
import math
from datetime import date

from .persistence import model_from_dict, tank_from_dict
from .predictor import ModelState
from .recovery import instant

_LOGGER = logging.getLogger(__name__)


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def checked(factory, data, default=None):
    try:
        obj = factory(data)
        if obj is None:
            return default
        for key, value in vars(obj).items():
            if isinstance(value, (float, int)) and not math.isfinite(value):
                raise ValueError(key)
            if isinstance(value, tuple) and any(not number(x) for x in value):
                raise ValueError(key)
            if key.endswith("_iso") and value and not instant(value):
                raise ValueError(key)
        if isinstance(obj, ModelState) and (
            obj.gain <= 0 or min(obj.e_base, obj.e_draw_per_person, obj.sample_count) < 0
        ):
            raise ValueError("model bounds")
        return obj
    except (ValueError, TypeError, AttributeError, OverflowError, KeyError):
        _LOGGER.warning("Ignoring invalid saved %s section", factory.__name__)
        return default


def rows(payload):
    history = payload.get("training")
    for row in history if isinstance(history, list) else ():
        if not isinstance(row, dict):
            continue
        try:
            date.fromisoformat(row.get("date", ""))
        except (ValueError, TypeError):
            continue
        if all(
            row.get(k) is None or number(row[k])
            for k in (
                "actual_kwh",
                "predicted_kwh",
                "predicted_minutes",
                "actual_minutes",
                "gain",
                "guests",
                "people_home",
                "demand_kwh",
                "tank_deficit_end_kwh",
                "abs_error_minutes",
                "pushed_minutes",
                "deficit_minutes",
            )
        ):
            yield row


def restore_load(load, sid, payload):
    load.models[sid] = checked(model_from_dict, payload.get("model"), ModelState())
    load.training[sid] = list(rows(payload))
    errors = payload.get("eval")
    load.eval_errors[sid] = [v for v in errors if number(v)] if isinstance(errors, list) else []
    if tank := checked(tank_from_dict, payload.get("tank")):
        load.tanks[sid] = tank


def price_rows(history):
    """Keep good dates even when another vintage or vector was damaged."""
    for row in history if isinstance(history, list) else ():
        if not isinstance(row, dict):
            continue
        try:
            date.fromisoformat(row.get("date", ""))
        except (ValueError, TypeError):
            continue
        if any(
            row.get(k) is not None and not number(row[k])
            for k in ("actual", "predicted", "bucket_ms", "abs_error")
        ):
            continue
        if abs(row.get("bucket_ms") or 0) >= 1e13:
            continue
        for key in (
            "hourly",
            "quarterly",
            "daily",
            "daily_err",
            "scores",
            "shared_scores",
            "quarterly_scores",
            "two_hour_window_regret",
        ):
            data = row.get(key)
            if data is None:
                continue
            if not isinstance(data, dict):
                row.pop(key)
            elif key in ("hourly", "quarterly"):
                row[key] = {
                    k: v
                    for k, v in data.items()
                    if isinstance(v, list)
                    and len(v) <= 100
                    and all(x is None or number(x) for x in v)
                }
            else:
                row[key] = {k: v for k, v in data.items() if number(v)}
        yield row
