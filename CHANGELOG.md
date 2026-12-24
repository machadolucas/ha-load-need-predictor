# Changelog

## 0.19.0 — 2026-12-24

- **More hot water while guests stay, on its own.** From 24 hours before an
  overnight stay in the guests calendar until it ends, the tank forecast plans for
  two more showers. Nothing has to be set or undone. Evening visits don't count: they
  hardly use more hot water than a normal day.
- The number is adjustable per load (*Extra showers while guests stay overnight*).
  0 turns it off.
- The tank sensor's `guest_stay` attribute shows the stay in progress or the next one
  known, up to seven days ahead.

## 0.18.1 — 2026-12-24

- Fix the daily forecast that stopped learning when "Delivered runtime sensor" is
  a rolling value such as "runtime in the last 24 h". Such a sensor has no running
  total to read. The energy meter now takes over, and the form accepts only
  sensors that count up.
- Learn missed days afterwards from stored statistics, oldest first and up to 30
  days back. A restart during the day no longer discards it.
- Fix daily readings that were shifted by an hour because the job fires a few
  milliseconds after the full hour.
- Score days with guests without learning from them. Their generous allowance
  would otherwise lower the forecast for ordinary days.
- Report in Repairs when daily readings stop for about two days.
- Follow an edit of the electricity fees within about an hour instead of blending
  old and new fees for two weeks.

## 0.18.0 — 2026-12-19

- Freeze scheduled predictions and score them between consecutive scheduled
  runs. Compare metered heat with the change in stored heat, including skips
  and large refills. Keep prior calibration and record replans separately.
- Compare candidate demand and reserve forecasts in diagnostics with paired
  forward metrics. Keep the existing scheduler input and require manual review.
- Reuse successful daily local price fits across restarts, move fitting off
  the event loop and update only changed dashboard sections.

## 0.17.1 — 2026-12-19

- Require fresh heating evidence before a repeat full-tank anchor. Protect meter
  baselines from spikes, reconcile fallback estimates and cap standing loss corrections.
- Restore load and price state independently, recover missed jobs, guard retries
  against manual target changes and support cumulative runtime statistics.
- Keep local and settled prices available through stale Wattcast issues. Batch
  price history reads, avoid redundant mapping fits and compare common delivery
  hours across DST changes. Include quarter-hour and two-hour window errors.

## 0.17.0 — 2026-12-17

- Publish a 72-hour, version 2 tank forecast with current charge, occupancy,
  cumulative heat loss and shower preferences for the unified Load Scheduler planner.
- Let the linked unified planner handle low-charge recovery. Legacy scheduler
  targets continue to receive the optional low-charge runtime boost.

## 0.16.0 — 2026-12-17

- Publish a 36-hour hot-water reserve forecast for calibrated tanks linked to a
  scheduler target. The optional scheduler policy can use recovery, planned
  reserve and calibration deadlines alongside normal demand.
- Report when the combined demand and tank deficit reaches the runtime clamp.

## 0.15.3 — 2026-12-14

- Check scheduler targets before writing and verify the resulting value on
  minute-based targets. A failed write preserves the last successful plan and
  cannot add an unissued request to the backlog. Repeated daily captures no
  longer train the model twice.
- Account for changes in occupancy during water-meter outages, reject invalid
  readings and reserve 100% tank charge for a confirmed thermostat trip.
- Refresh the local forecast hourly and at midnight, including during Wattcast
  outages. Score matching hours, exclude settled prices from forecasts and
  compare sources on recent dates they share.
- Reuse parsed price data, calculate all forecast alternatives in one pass and
  avoid copying history or repeating unchanged appliance fits every minute.
- Remove meter and appliance entity IDs from downloaded diagnostics, including
  historical records and source warnings.

Existing configuration and learned data carry over. Appliance deductions and
comfort feedback remain observation-only.

## 0.15.2 — 2026-11-11

- Declare the optional Lovelace dependency used for dashboard resource registration.
- Enable GitHub Actions tests, lint and Home Assistant/HACS validation.
- Keep prediction, tank tracking and existing configuration unchanged.

## 0.15.1 — 2026-11-11

- Add refreshed integration artwork as bundled 256 px and 512 px icons for
  Home Assistant 2026.3 and later.
- Keep the high-resolution artwork master in `brands/icon-master.png` and
  retain the previous SVG/PNG assets as legacy references.
- Correct the branding guidance: local icons do not require an upstream
  `home-assistant/brands` PR. HACS catalog artwork is a separate concern.
- Keep the existing Home Assistant minimum and runtime behavior unchanged.

For earlier releases, see the [GitHub release history](https://github.com/machadolucas/ha-load-need-predictor/releases).
