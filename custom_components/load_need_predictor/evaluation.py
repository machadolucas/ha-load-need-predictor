"""Chronological, paired forecast comparisons. This module never controls a load."""

from __future__ import annotations

import math
from datetime import UTC, datetime
from statistics import fmean, median

HORIZONS = (6, 12, 24, 48, 72)


def loss_at(forecast, hours):
    """Interpolate cumulative loss exactly at a lead time, including partial hours."""
    start = datetime.fromisoformat(forecast["generated_at"])
    last_t = last_y = 0.0
    for point in forecast["losses"][1:]:
        t = (datetime.fromisoformat(point["by"]) - start).total_seconds() / 3600
        if t >= hours:
            return round(last_y + (point["kwh"] - last_y) * (hours - last_t) / (t - last_t), 5)
        last_t, last_y = t, point["kwh"]
    return last_y


def track_losses(saved, now, live, shadow, counter, deficit, generation):
    """Six-hourly origins. Pair both forecasts with one observed energy balance."""
    stamp = now.astimezone(UTC).timestamp()
    slot = int(stamp // 21600)

    origins = saved.setdefault("origins", [])
    scores = saved.setdefault("scores", {})
    for origin in origins:
        elapsed = (stamp - origin["at"]) / 3600
        for key in list(origin["pending"]):
            if elapsed < int(key) - 2 / 60:
                continue
            pair = origin["pending"].pop(key)
            if abs(elapsed - int(key)) > 2 / 60 or origin["generation"] != generation:
                continue
            actual = counter - origin["counter"] + deficit - origin["deficit"]
            if counter < origin["counter"] or actual < 0:
                continue
            hist = scores.setdefault(key, [])
            hist.append([round(x - actual, 5) for x in pair])
            del hist[:-120]
    saved["origins"] = [q for q in origins if q["pending"] and q["generation"] == generation]
    if saved.get("slot") == slot:
        return
    saved["slot"] = slot
    saved["origins"].append(
        {
            "at": stamp,
            "generation": generation,
            "counter": counter,
            "deficit": deficit,
            "pending": {str(h): [loss_at(live, h), loss_at(shadow, h)] for h in HORIZONS},
        }
    )


def metrics(errors):
    """Positive bias means an overestimate. All errors use the caller's unit."""
    if not errors:
        return {"n": 0}
    absolute = sorted(map(abs, errors))
    return {
        "n": len(errors),
        "mae": round(fmean(absolute), 4),
        "bias": round(fmean(errors), 4),
        "p90": round(absolute[math.ceil(0.9 * len(errors)) - 1], 4),
        "underprediction": round(fmean(e < 0 for e in errors), 4),
    }


def reserve_metrics(saved):
    return {
        hours: {
            name: metrics([pair[i] for pair in pairs])
            for i, name in enumerate(("active", "candidate"))
        }
        for hours, pairs in saved.get("scores", {}).items()
    }


def candidates(row, history):
    """Use only previously completed training rows available at issue time."""
    forecast = row["predicted_kwh"]
    same = [
        r["demand_kwh"]
        for r in history
        if r.get("people_home") == row.get("people_home") and r.get("guests") == row.get("guests")
    ][-30:]
    n = len(same)
    robust = (n * median(same) + 10 * forecast) / (n + 10) if n else forecast
    slow = 1.0
    for old in history[-60:]:
        raw = old["predicted_kwh"] / (old.get("gain") or 1.0)
        if raw > 0.5:
            slow += 0.07 * (min(1.5, max(0.7, old["demand_kwh"] / raw)) - slow)
    result = {
        "current": forecast,
        "occupancy": robust,
        "slow_gain": forecast * slow / (row.get("gain") or 1.0),
    }
    if (profile := row.get("profile_kwh")) is not None:
        result.update(hourly=profile, combined=(profile + robust) / 2)
    return {name: round(value, 5) for name, value in result.items()}


def eligible(row):
    return (
        row.get("clean_cycle")
        and row.get("data_quality")
        and row.get("demand_kwh") is not None
        and row.get("predicted_kwh", 0)
    )


def backtest(rows, rated_kw=3.0, *, forward_only=True):
    """Pair candidates on common dates and never backfill a missing forward forecast."""
    history: list[dict] = []
    pairs: dict[str, tuple[list[float], list[float]]] = {}
    for row in sorted(rows, key=lambda x: x["date"]):
        if not eligible(row):
            continue
        forecasts = row.get("candidates")
        if not forward_only and not forecasts and len(history) >= 14:
            forecasts = candidates(row, history)
        if (
            isinstance(forecasts, dict)
            and (not forward_only or row.get("forward"))
            and isinstance(forecasts.get("current"), (float, int))
            and all(isinstance(v, (float, int)) and math.isfinite(v) for v in forecasts.values())
            and isinstance(row.get("rated_kw", rated_kw), (float, int))
            and row.get("rated_kw", rated_kw) > 0
        ):
            scale = 60 / row.get("rated_kw", rated_kw)
            for name, value in forecasts.items():
                sample = pairs.setdefault(name, ([], []))
                for series, prediction in zip(sample, (forecasts["current"], value), strict=True):
                    series.append((prediction - row["demand_kwh"]) * scale)
        history.append(row)
    report = {}
    for name, (control, trial) in pairs.items():
        old, new = metrics(control), metrics(trial)
        report[name] = {
            "baseline": old,
            "candidate": new,
            "ready_for_review": bool(
                forward_only
                and new["n"] >= 30
                and new["mae"] < old["mae"]
                and new["underprediction"] <= old["underprediction"]
                and new["p90"] <= old["p90"]
            ),
        }
    return report


def restore_validation(data):
    """Discard damaged comparisons without affecting control or future comparisons."""
    if not isinstance(data, dict):
        return {}

    def numeric(x):
        return type(x) in (float, int) and math.isfinite(x)

    def pair(values):
        return isinstance(values, list) and len(values) == 2 and all(map(numeric, values))

    saved = {}
    for key in ("generation", "away_since"):
        if isinstance(data.get(key), str):
            saved[key] = data[key]
    if data.get("valid") is True and "generation" in saved:
        saved["valid"] = True
    if isinstance(data.get("sources"), list):
        saved["sources"] = data["sources"]
    if numeric(data.get("slot")):
        saved["slot"] = data["slot"]
    keys = {str(h) for h in HORIZONS}
    if isinstance(data.get("scores"), dict):
        saved["scores"] = {
            k: [p for p in v[-120:] if pair(p)]
            for k, v in data["scores"].items()
            if k in keys and isinstance(v, list)
        }
    origins = data.get("origins")
    if isinstance(origins, list):
        saved["origins"] = [
            q
            for q in origins[-13:]
            if isinstance(q, dict)
            and all(numeric(q.get(k)) for k in ("at", "counter", "deficit"))
            and isinstance(q.get("generation"), str)
            and isinstance(q.get("pending"), dict)
            and all(k in keys and pair(p) for k, p in q["pending"].items())
        ]
    return saved
