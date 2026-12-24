# Load Need Predictor

[![hacs](https://img.shields.io/badge/HACS-Custom-41BDF5.svg)](https://github.com/hacs/integration)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A Home Assistant custom integration with two forecasting capabilities that feed
the [Load Scheduler](https://github.com/machadolucas/ha-load-scheduler):

1. **Load-need prediction** — predicts *how much* a flexible load (the hot-water
   heater first) needs to run each day, and pushes that target to the scheduler,
   which decides *when* (cheapest / greenest slots). Replaces "set the runtime by
   hunch" with a small, explainable, self-improving model.
2. **Beyond-horizon price forecast** — estimates electricity prices for the day
   *after* tomorrow (past Nord Pool's day-ahead horizon) from Finland's wind +
   temperature forecasts, published as the scheduler's `forecast_price_entity` so
   a load with a multi-day horizon can defer an expensive 24 h to a
   forecast-cheaper one.

Both forecast the *forecastable* thing — never day-to-day hot-water demand.

> **Status: alpha.** Install as a HACS custom repository (below). Backed by an
> extensive test suite.

## Integration icon

Home Assistant 2026.3+ uses the icon bundled in
`custom_components/load_need_predictor/brand/`; no upstream brands submission is
needed for the local icon. Legacy HACS catalog displays may use different artwork.

The current artwork master is `brands/icon-master.png`. The older
`brands/icon.svg`, `brands/icon.png` and `brands/icon@2x.png` are legacy assets.
See [release notes](CHANGELOG.md).

## Why a predictor — and why this design

Daily hot-water energy was analysed against ~3–4 months of Home Assistant
long-term statistics. The result shaped the whole design:

- **Daily energy is dominated by stochastic hot-water draw**, not weather. Day to
  day it varies ~45% with almost no autocorrelation.
- **Temperature / season has ~zero day-ahead predictive power.** A regression on
  incoming-water and outdoor temperature backtested *worse than a constant* (it
  systematically over-predicted late season). A flat "predict the average" model
  beat every temperature/season model.
- **Total household water consumption** correlates only *contemporaneously*; the
  causal (lag/trailing) versions you could actually use ahead of time also lose
  to the constant. (And the meter had multi-week dropouts.)
- **Occupancy is the one feature with real leverage** — how many people are home,
  plus guests — yet it has *no* long-term statistics in this setup.

So v1 is deliberately simple: a **calibrated baseline gated by occupancy**, with
an **online calibration gain** that tracks slow drift, and a **safety floor** so
the tank never starves. Temperature and water are *logged* for a future model but
not used in the prediction. The single highest-value thing the integration does
is **log occupancy + the actual outcome every day** — that's the signal Home
Assistant's statistics threw away, and it's what lets the model improve.

## How it works

```
predicted_kWh = occupancy_factor × [ E_base + E_draw_per_person × people_home ]
              + guest_bonus × guests_present
predicted_kWh × = gain            # online EWMA correction → your actual ÷ model ratio
predicted_min  = clamp( predicted_kWh / rated_kW × 60 , min , max )
```

- **Predict + push** runs each afternoon (after tomorrow's prices publish): it
  builds the features, computes minutes (today's need plus any carried-over
  backlog — see *Catching up after a skipped day*), writes the Load Scheduler
  target, and publishes its own `sensor.<load>_predicted_runtime`. A target
  with an explicit unit must use minutes (`min`) and report the requested value
  when the service returns. Older unitless targets still use the service
  acknowledgement. A failed write leaves the previous plan in place without
  adding a new request to the backlog.
- **Capture + log** runs late each evening. It scores the prediction issued
  at the previous day's scheduled run against delivery up to today's run.
  A replan updates the target and leaves the original forecast intact. Only
  complete, consecutive windows train the model, including 23- and 25-hour
  local days. Missing statistics can be retried for up to a week. The first
  scheduled run starts a window, so the first new score needs a second run.
  Existing completed rows and calibration remain available.

### How the runtime is calculated (worked example)

Occupancy is measured by **duration**, not a point-in-time snapshot — so being out
at a meeting when the prediction runs doesn't drop you from the count.

- **Residents** (`people_home`): the number of configured `person.*` entities that
  were `home` for **at least 12 h over the trailing 24 h**. A regular occupant who
  slept home and is out for a daytime meeting still clears 12 h and counts; someone
  genuinely travelling (away overnight) does not. Only `home` counts (`not_home`
  or a zone name like `Tampere` → away); `unknown`/`unavailable` or no recorder →
  treated as present (conservative — never under-serve).
- **Guests**: weighted by **visit length**, from the guests calendar's events in
  the next 24 h. No visit → 0; a **short visit (< 6 h)** → **0.5** guest-equivalents
  (a dinner — little hot water); a **long visit (≥ 6 h, or all-day)** → **2.0**
  guest-equivalents (likely a sauna + showers, possibly several guests — we
  deliberately over-provision so guests never run the tank cold). The longest event
  in the window decides the weight.

These feed the formula above. With the **seed** parameters and a 3 kW heater (so
kWh → minutes is `kWh ÷ 3 × 60`), each factor contributes:

| Factor | Energy | ≈ Runtime at 3 kW |
|---|---|---|
| Base `E_base` (standby + minimal use) | 3.0 kWh | ~60 min |
| **Each resident home ≥ 12 h of the last 24 h** | +2.2 kWh each | **+44 min each** |
| Short guest visit (< 6 h → 0.5 ×) | +1.25 kWh | +25 min |
| Long guest visit (≥ 6 h → 2.0 ×) | +5.0 kWh | +100 min |
| Nobody home (base scaled by 0.4) | 1.2 kWh | ~24 min → floored |

Putting it together (seed values, `gain = 1.0`, clamp 40–240 min, rounded to 15):

| Occupancy over the trailing/upcoming day | Predicted kWh | Pushed runtime |
|---|---|---|
| Nobody home ≥ 12 h | 1.2 | **45 min** (safety floor) |
| 1 resident | 5.2 | **105 min** |
| 2 residents | 7.4 | **150 min** |
| 2 residents + short guest (< 6 h) | 8.65 | **180 min** |
| 2 residents + long guest (≥ 6 h) | 12.4 | **240 min** (hits the cap) |

(The last row shows the cap doing its job — raise *Maximum minutes/day* on the load
if you want long-guest days to reheat even more.)

Two things then adjust these numbers over time:

- **Calibration gain** (`× gain`; starts 1.0, clamped 0.7–1.5, ~6-day EWMA
  half-life) nudges the whole prediction toward your *actual* delivered energy —
  if the model runs ~10 % hot, the gain settles at ~0.9 and every figure above
  scales down ~10 %.
- **Refit** — once ≥14 clean days are logged (including at least one day with
  nobody home and one with two or more residents), `E_base` and
  `E_draw_per_person` are re-fit from *your own* history of delivered energy vs
  `people_home` — with each day's gain and empty-house scaling taken back out
  first, so the refit and the gain never count the same thing twice — and
  blended toward the seeds by sample count. So "+44 min per person" is only the
  starting point; it becomes whatever your household's data says.

Days with guests are measured and scored but change neither of the two. Their
allowance is generous on purpose, so they nearly always look like an
overestimate, and learning from them would lower the forecast for the ordinary
days after the visit.

> Residents look at the **trailing 24 h** (history); guests look at the **next
> 24 h** (calendar). The **pushed** target — and the row logged for training — is
> computed at the predict time, and `sensor.<load>_predicted_runtime` shows exactly
> the last *successfully* pushed value — kept across restarts and reloads (it is
> only computed live before a load's first push, or after you point it at a
> different scheduler target). Thresholds (12 h, 6 h) and the guest weights
> (0.5 / 2.0) live in `occupancy.py`.

### Catching up after a skipped day

The scheduler is free to **skip** a day — defer an expensive, cloudy 24 h expecting
a cheaper or sunnier tomorrow. By default that unmet runtime would simply be lost:
the next day's target is sized for that day's occupancy alone. **Deficit carryover**
fixes that. Point the load at its **controlled switch** (the relay the scheduler
drives) and the predictor measures how long the load actually ran each
predict-to-predict cycle and carries any shortfall forward — so a skipped day is
*added* to the next day's target and made up.

- The runtime actually delivered is read from the **switch's on-time**, from *any*
  source — the scheduler, a manual boost, a comfort automation — so anything that
  heats the tank correctly shrinks the backlog. It must be the real contactor,
  **not** a thermostat-gated power sensor: asking for too much is harmless (the
  tank's own thermostat trips early), and the backlog then clears on its own.
- The backlog is **bounded** (default: twice the daily maximum) so a long outage
  can't make it run away, and the per-day cap still limits one day's catch-up — a
  deep deficit is recovered over several days, not in one giant run.
- The backlog is settled **once a day**: the first predict of each day closes
  the previous day's cycle. Pressing **Predict now** (or a low-charge boost)
  later the same day just re-plans today's target — it never counts the hours
  that haven't happened yet as a skip.
- The calibration gain only learns from **clean** days: ones with no backlog being
  worked off *and* where the load ran roughly the full target. So a price-driven
  skip or defer can no longer trick the model into predicting less. With a
  calibrated tank charge (below) every day can teach: demand is then computed
  from the energy balance — energy delivered minus the change in the tank's
  charge over the same 24 h — so refill and skip days count too.

Leave the controlled switch empty to disable catch-up — the predictor then behaves
exactly as the plain daily model above. When enabled,
`sensor.<load>_predicted_runtime` shows the **target** (need + backlog), and its
`breakdown` attribute (and the dashboard card) splits out the need, the backlog,
and the final target.

### Estimated stored heat — an energy balance

An opt-in, continuously updated **stored-heat estimate** for the hot-water
tank: `sensor.<load>_tank_charge` (0–100 %). It tracks the tank's **energy
deficit below "full at setpoint"** with a minute-by-minute balance, then turns
that into a percentage. This is an energy estimate, not a measurement of outlet
water temperature or guaranteed shower availability. **Hot-water availability is
unknown**: stratification, mixing, flow and the temperature of the upper layer
can make a shower cool even when the energy balance reports heat remaining.

For a calibrated tank linked to a scheduler target, the sensor publishes
`reserve_forecast` for Load Scheduler's unified tank planner. Configure the
preferred charge remaining after the planned showers, the number of showers,
and the volume per shower. The defaults are 35% after two 90 L showers at
40 °C. With a 12 °C inlet, one such shower represents about 2.93 kWh.

While guests stay overnight, two more showers are planned for, without anything to
set or undo: from 24 hours before an overnight stay in the guests calendar until it
ends. A visit is a stay when it lasts past 03:00. Evening visits hardly use more hot
water and don't count. Change the number under *Extra showers while guests stay
overnight*; 0 turns it off. The sensor's `guest_stay` attribute shows the stay in
progress or the next one known, up to seven days ahead.

The forecast projects standing loss and recent metered draw by local clock
hour. Occupied demand fills gaps in the draw profile. The forecast reports the
household away after all configured residents have been away for 12 hours with
no active guest event. An upcoming guest-calendar start supplies a known return
to occupied demand. The forecast uses the raw control charge and meter-based
draw profile, independent of the optional shower and appliance observations.

Version 2 of `reserve_forecast` publishes `generated_at`, `target_entity`,
`charge_pct`, `capacity_kwh`, `anchor_age_hours`, `quality`, `away` and
`occupied_at` (a timezone-aware ISO timestamp or `null`). `losses` contains
`{by, kwh}` points for cumulative expected standing and usage losses, starting
at zero at `generated_at` and covering 72 hours. `shower_kwh` is for one
configured shower, `showers` is the count, `guest_showers` how many of them are for
guests, and `floor_pct` is the preferred remaining charge after that count. Poor sensor availability or uncertainty
above 10% of capacity marks the quality degraded. Load Scheduler sets the
heating plan and calibration timing. When the linked target reports
`reserve_mode: unified`, its planner also owns low-charge recovery. The daily
prediction still refreshes the normal runtime target.

The estimate uses:

- **Energy in** from the delivered-energy counter's deltas (cumulative, so
  restarts and HA downtime lose nothing). Any energy unit HA knows (Wh, kWh,
  MWh, …) is converted.
- **Energy out** from the cold-water meter (any volume unit HA knows — L, m³,
  gal, ft³, …; slow meters that publish a big step every few minutes are
  handled too). A counter with a missing or unrecognised unit is ignored (with
  one log warning) rather than guessed. Household liters are first passed
  through a **hot-flow cap** (~8 L/min sustained — hot water only moves through
  taps and showers, so garden hoses and cold-only appliances beyond the cap are
  attributed cold), then multiplied by a **learned hot fraction** — tracked
  separately for four times of day (night / morning / day / evening), since an
  evening's showers draw a different share of the household's water than a
  daytime's toilets and appliances.
- **Standing loss** as a learned base wattage plus a learned cold-weather slope:
  `standby_w + standby_w_per_k × max(0, 15 °C − outdoor)`, using the load's
  configured outdoor-temperature sensor (a tank on an exterior wall loses more
  when it's cold outside). The slope starts at 0 W/K — the plain constant — and
  only grows once cycles at different temperatures disagree with a constant. No
  outdoor sensor configured ⇒ no cold term.

After the first calibration the tracker requires new heating evidence before
another full reading. An idle relay cycle on its own cannot reset the estimate.
Suspect counter jumps are quarantined. During water outages the tracker
reconciles the fallback estimate against the returning meter, including refunds.

**What "100 %" actually means.** When the contactor is commanded *on* but the
heating-active detector shows the element *idle* for a sustained spell, the
tank's own thermostat has just tripped — the model anchors its energy balance
to the configured setpoint. This does not prove that every layer has that
temperature. That transition is the *only* moment the sensor reads 100 %:

- **While the element is heating**, the % climbs smoothly toward full and only
  actually touches 100 at the trip itself — never before it.
- **Right after a trip, the % starts drifting back down again** — this is
  expected, not a bug. The tank keeps losing a little energy to standing loss
  and internal mixing even with the element idle, and the thermostat won't
  re-engage until that drop is large enough to matter (its own hysteresis) —
  the estimate tracks that decline so the number keeps meaning something
  between trips instead of freezing at 100. A short top-up a little while
  after the trip is normal too; the model has learned roughly how large that
  usually is and folds it in, so the estimate doesn't overshoot what a brief
  re-heat can explain.
- Between two trips the energy balance closes exactly, which is what
  self-calibrates the thermostat's typical top-up size (short re-heat cycles)
  and, on every longer cycle, the loss terms: the cycle's error is split
  between the hot fractions (only when it metered ≥ 50 L), the base standing
  loss and its cold slope, each in proportion to how much energy it accounts
  for in that cycle — a dry cycle teaches standby alone, a cold one also the
  slope. Every learned parameter is clamped and adapts slowly on purpose, so a
  single noisy day can't swing the estimate. The model also tracks its own
  uncertainty, so the estimate is confident right after a trip and gets
  softer as more time passes without one. Until the first trip the sensor
  reports `calibrated: false` and shows a cold-start guess.
- **When heating stops without a trip.** If the contactor opens while the
  element is still drawing power, the thermostat hasn't tripped — so the tank
  is *not* full, whatever the balance says. Two minutes later (so a lagging
  energy counter can catch up) the estimate is floored at its own uncertainty:
  the % can't keep crediting a "beyond full" surplus that would otherwise
  absorb later draws (before v0.14.0 a multi-day stretch of such cut-offs could
  leave it near 99 % with several kWh missing). If the balance claimed the tank
  was past full by more than the thermostat's band, that contradiction is also
  learned from, like a trip — but only from the excess, since it is a lower
  bound on the error, and never twice from the same contradiction. A cut-off
  waits for both counters to be reporting, and one shortly after a trip (a
  re-heat, < 4 h) is ignored — a re-heated tank really can hold more than at
  the trip. The timestamp is in `last_cutoff`.
- If the water meter drops out, the model falls back to an occupancy-based draw
  estimate (flagged via the `draw_source` attribute) and reconciles when the
  meter returns, so OCR dropouts neither stall nor double-count. Only an outage
  the running integration has *watched* for 15 min counts: right after an HA
  restart the meter is often not restored yet, and that downtime is reconciled
  from the cumulative reading instead of being treated as an outage. While
  waiting, the tracker saves each interval's estimate at the occupancy observed
  then, so leaving home midway through a gap preserves the earlier draw.
  A counter that
  is unavailable right at a trip, or whose entity you change in the load's
  settings, simply restarts from its next reading (that cycle isn't used for
  learning) — so neither can make the tank jump to full.

Attributes carry the full rationale:

| Attribute | Meaning |
|---|---|
| `deficit_kwh` | The displayed energy deficit (kWh) the % is derived from — reads 0 only right at a trip, then grows again as above. |
| `deficit_raw_kwh` | The underlying value the scheduler feedback actually acts on. |
| `uncertainty_kwh` | How much slack (kWh) the model currently allows the estimate. |
| `capacity_kwh` | The tank's full-to-empty energy span, from its configured volume/setpoint/cold-inlet. |
| `hot_fraction` | The learned average share of metered water attributed to the tank. |
| `hot_fraction_profile` | That same share, broken out by time of day (night/morning/day/evening). |
| `standby_w` | The learned base standing-loss wattage (outdoor ≥ 15 °C). |
| `standby_w_per_k` | The learned extra standing loss per kelvin below 15 °C outdoors. |
| `standby_now_w` | The standing loss charged right now, at the current outdoor temperature (live-only). |
| `hysteresis_kwh` | The learned size of the thermostat's post-trip top-up. |
| `calibrated` | Whether a first trip has happened yet (before that, the estimate is a cold-start guess). |
| `latched` | Whether the tank is currently sitting right at a trip (contactor on, element idle). |
| `last_full` | Timestamp of the most recent trip. |
| `last_cutoff` | Timestamp of the most recent heating run that ended without a trip (the estimate was floored then). |
| `draw_source` | Where this tick's draw came from: the water meter, the occupancy fallback, or none (a brief meter gap). |
| `equivalent_liters_40c` | Optional energy-equivalent litres at 40 °C under the accompanying assumption; not measured usable water. |
| `equivalent_liters_assumption` | Explicit mixing/temperature assumption needed to interpret equivalent litres. |
| `comfort_risk` | `unknown` with sparse reports; after five reports, a descriptive report-history label, never a temperature or comfort guarantee. |
| `anchor_age_hours` | Time since the most recent thermostat anchor, or unknown before an anchor. |
| `quality_warnings` | Current gaps, fallback inputs or other limitations of the estimate. |
| `appliance_profiles` | Optional 90-day appliance run summaries and unvalidated cold-water exploration; never a heating input. |
| `observation_enabled` | Whether optional shower observation sources have been configured. |
| `recent_showers` | Up to 10 recent possible shower events, newest first, with event ID, times, metered litres, confidence and any comfort feedback. |
| `comfort_feedback_supported` | Whether this backend supports the card's comfort-feedback service. |

The minute-by-minute attributes (`deficit_kwh`, `deficit_raw_kwh`,
`uncertainty_kwh`, `latched`, `draw_source`, `standby_now_w` and recent
observations) are
live-only — they aren't written to the recorder, so they don't bloat the
database; the charge % itself and the learned parameters keep their history.

**The charge feeds back into the prediction** (only once calibrated):

- At predict time, the **measured** tank deficit replaces the commanded-minutes
  backlog bookkeeping — it self-heals on manual boosts, early thermostat trips
  and skipped days alike. Clearing the heating-active detector turns this off
  again (the stored charge is then ignored).
- At each scheduled prediction the tracker snapshots energy and deficit together.
  A clean interval learns from metered energy plus the change in deficit.
  This permits a skipped run or a large refill when the balanced demand is
  within 0.2–18 kWh and the meter agrees with recorder statistics.
- With a legacy scheduler target, the optional **low-charge boost** refreshes
  the runtime target when charge falls below your configured threshold. It
  re-arms after charge recovers by 15 percentage points, capped at full charge,
  and fires at most once every six hours. Failed pushes retry every 15 minutes.
  A target in unified mode manages low-charge recovery through the tank forecast.

Enable it by setting the load's **heating-active detector** (a binary sensor
that is on only while the element actually draws power — e.g. an LED or current
detector) plus the tank volume, set temperature and cold-inlet temperature. The
controlled switch (**required** with the detector — the charge is calibrated at
"contactor on + element idle") and water-meter entities are shared with the
features above.

## Entities (per load)

| Entity | Meaning |
|---|---|
| `sensor.<load>_predicted_runtime` | The pushed target in minutes — today's need plus any carried-over backlog (also the forward-compatible "target source"). |
| `sensor.<load>_predicted_energy` | The forecast in kWh. |
| `sensor.<load>_last_delivered` | Actual delivered energy captured over the last capture's one-day window (kWh). |
| `sensor.<load>_prediction_error` | Yesterday's \|predicted − actual\| in minutes. |
| `sensor.<load>_rolling_mae` | Rolling mean absolute error (minutes) over the evaluation window. |
| `sensor.<load>_sample_count` | How many self-logged days the model has learned from. |
| `sensor.<load>_tank_charge` | Opt-in: estimated stored heat (%) — 100 % only right at a thermostat anchor, drifting down until the next one. Attributes carry the energy deficit/uncertainty, learned parameters, anchor age, quality warnings and optional shower observations. Hot-water availability remains unknown. |
| `button.<load>_predict_now` | Recompute the prediction and push it to the scheduler **now** (no need to wait for the daily predict time). |

### When does it run? Publish time & DST

The daily **predict + push** fires at the hub's `predict_time` (default 14:00) and
**capture + log** at `capture_time`. These are tracked on the **local wall clock**,
so they're DST-correct automatically — 14:00 stays 14:00 local across the spring/
autumn transitions, never drifting by an hour.

About Nord Pool's variable publish hour: the prediction **doesn't depend on the
spot prices** — it answers *how much* (from occupancy) and writes the scheduler's
target; the **scheduler** consumes the prices and re-plans *when* automatically
whenever the prices or the target change. So the exact `predict_time` isn't
critical: 14:00 local sits comfortably after the usual day-ahead publish, and if
prices land late (or you change occupancy/guests), just hit **Predict now**.

To react the moment prices publish — whatever hour that lands on — point an
automation at the button using your Nord Pool "tomorrow prices available" sensor:

```yaml
automation:
  - alias: "Re-predict LVV when tomorrow's prices publish"
    triggers:
      - trigger: state
        entity_id: binary_sensor.nordpool_tomorrow_prices_availability
        to: "on"
    actions:
      - action: button.press
        target:
          entity_id: button.lvv_predict_now
```

## Beyond-horizon price forecast

Nord Pool only publishes prices through tomorrow (around 14:00 Finnish time). This
capability forecasts the next **~7 days at 15-minute resolution** so the scheduler
can plan across days. The same series can be drawn on dashboards (e.g. faded bars
for tomorrow before it's published).

Add a **price forecast** subentry. It publishes `sensor.<name>_price_forecast`,
whose `data_today` attribute is a list of `{start, end, buy, p10, p90, src}`
slots, all in €/kWh. That is the slot shape Nord Pool sensors use, plus a few extra
keys the scheduler ignores. The list starts at the first slot without a real price
and runs `forecast_days` past today. Set this sensor as the scheduler's
`forecast_price_entity` and tune its margin. `button.<name>_forecast_now`
rebuilds on demand and pulls a fresh forecast if the cache is over 15 minutes old.

**Sources.**

- **[Wattcast](https://wattcast.eu)** (primary, on by default) is a free, key-less
  hosted forecast for FI/EE/LV/LT. It uses gradient-boosted trees trained on
  settled Nord Pool prices, calendar features and Open-Meteo weather (wind at
  100 m, temperature and solar across FI/SE/Baltics). It comes with a p10–p90
  band and corrections for known events such as nuclear outages. Their live
  hourly MAE is about 29 €/MWh for tomorrow, rising to about 41 €/MWh six days
  out.
  - **Fetching:** once per hourly issue, at HH:32 just after Wattcast's
    ≈ :25 re-issue, matching their terms. A 5-minute check makes no request
    unless one is due.
  - **Caching:** the response is persisted, so it survives restarts. It is kept
    until a newer fetch succeeds, which means an outage still leaves you with
    the last forecast. A response that would make things worse (no forecast
    left in it, or an older issue than the cached one) is not used; it shows up
    in `fetch_error`, and the next try waits for the next hourly issue (the
    button won't force it sooner). The same issue fetched again only replaces
    the cache if it reaches further. Slots
    that have already passed drop out of the list even while fetches fail.
  - **Failures:** retries back off (5 → 15 → 30 → 60 min, honouring
    `Retry-After`). The backoff survives restarts and reloads. After 6 h of
    failures a **repair issue** appears. It clears itself on the next success,
    and when you remove the price forecast.
  - **Changing the zone** (or the price entities) throws away what was learned
    for the old one: the cached forecast, the price mapping and the scores. The
    new zone is fetched right away.
  - **Attribution:** prices from Elering (Nord Pool day-ahead), weather from
    Open-Meteo.com (CC BY 4.0), forecast by Wattcast.
- **Local model** (fallback) is a small, explainable regression of daily price
  on wind + temperature, with a cold-weather interaction, fit on long-term
  statistics. On ~356 days it found wind r ≈ −0.23 (−0.49 below −5 °C) and
  temperature r ≈ −0.45, R² ≈ 0.37. A learned intraday profile (per hour ×
  weekday/Saturday/Sunday, from the last 28 days) shapes it into slots. It fills
  whatever Wattcast doesn't cover. Days past the wind feed's ~3.5-day reach use
  climatological wind. Temperatures are handled in °C, so a weather entity or
  sensor set to °F works too.

Each slot comes from the best source that covers it. If your Nord Pool sensor
lags behind Wattcast's settled day-ahead prices, those hours use Wattcast's
settled price, converted to your price (`src: "wattcast_known"`, no band).
Next comes the primary forecast source. Where it has no data, the other source
fills in: for example, the local model when Wattcast's coverage ends, or
Wattcast for days past the local model's weather forecast.

**Your price, not the spot price.** Wattcast forecasts the ex-VAT spot price
(€/MWh). The integration learns how that maps to *your* all-in €/kWh: VAT, the
retailer margin, and any time-of-use transfer tariff. The fit is
`buy = a⁺·max(spot,0) + a⁻·min(spot,0) + b[hour, day type]`, using the last 14
days of pairs between Wattcast's settled spot and your real prices. Pairs come
from the optional **price series entity** (a Nord Pool-shaped sensor with
`data_today` / `data_tomorrow` slot lists), or failing that from the buy-price
sensor's current value. Until enough pairs exist, the slope is seeded from the
configured VAT.

The local forecast refreshes hourly and at local midnight even if Wattcast is
unavailable. If a refresh produces no local prices, remaining predictions can
stay in memory for up to three hours from the last successful refresh.

**Scoring.** Before real prices exist for a day, each rebuild snapshots that
day's per-hour forecast from every source: `wattcast`, `wattcast_raw` (Wattcast
without its LLM adjustments) and `local`. The nightly capture job then scores
each snapshot against the realised hourly prices. A day is scored only after its
local midnight has passed and when at least 20 of its hours have recorded
prices. With hourly records, daily errors compare the same hours on both sides.
Settled prices never enter the forecast snapshots. A day that still can't be
scored a week later is skipped for good. `mae_by_source` shows hourly and daily
MAE over the last 30 scored days. To challenge Wattcast as the **primary**,
other sources must share at least 7 scored dates in the previous 14 local days.
The lowest hourly MAE on those dates wins. The existing sensors report the
primary's errors: `sensor.<name>_forecast_mae` (daily mean) and
`_forecast_error`. A new sensor, `_forecast_hourly_mae`, reports its hourly
MAE.

**Other attributes:**

| Attribute | What it holds |
|---|---|
| `source` | the primary source |
| `known_until` | where real prices end |
| `stale`, `wattcast_stale`, `cache_age_h` | Whether the published feed is stale, whether Wattcast is stale, and its cache age in hours. Settled prices and usable local forecasts survive a Wattcast outage. |
| `wattcast_made_at` | when Wattcast issued the cached forecast |
| `fetch_error` | the last fetch error |
| `retail_mapping` | slope, base, pairs and fit MAE |
| `days` | per-day mean/min/max/source |

The large attributes are excluded from the recorder.

## Shower observations and comfort feedback (shadow mode)

Optional shower-area motion, bathroom humidity, shower ventilation boost and
cold-water appliance activity provide context for possible shower events. Water
flow is household flow: a toilet, washing machine or dishwasher can overlap a
shower. Evidence and confidence are recorded; an unavailable input stays unknown.
These observations and comfort reports **do not change heating targets, boosts,
energy accounting or learned tank parameters**. They are retained for 90 days to
compare events with real comfort before making any control-model changes.

Configure these fields by reconfiguring the load under *Settings → Devices &
services → Load Need Predictor*. Every source is optional and starts empty. Shower event recording needs both
the shower-area motion source and the existing household water meter; humidity
and ventilation add supporting evidence.
Examples from the author's existing household (select your own entities):

| Field | Existing source example |
|---|---|
| Shower-area motion | `binary_sensor.shower_motion_sensor_occupancy` |
| Bathroom humidity | `sensor.core_humidity` |
| Shower ventilation boost | `input_boolean.ventilation_boost_reason_shower` |
| Cold-water appliance activity | `binary_sensor.dishwasher_running`, `sensor.front_load_washer_current_status` |
| Household activity near water uses | Select bathroom, toilet and shower motion sensors to flag overlapping use |
| Household water total (existing field) | `sensor.water_meter_mac_ocr_water_total` (m³; converted to litres) |

Prefer actual binary running signals for appliances. For status sensors, select
an actual run-state sensor rather than the appliance's general availability.
The **preferred shower temperature** is 40 °C by default and accepts 30–45 °C;
it records an observation assumption and does not alter the tank thermostat.
`sensor.supply_water_temperature` remains log-only: municipal supply temperature
is not a measurement of the tank inlet or outlet temperature.

In the dashboard card, choose the recent event matching the shower, then select
**Comfortable**, **Cooler than usual** or **Not warm enough**. The card waits for
the service result and shows success or failure; it offers no feedback controls
when connected to an older backend without that capability. Events and source
confidence are visible even when you have not reported comfort.

The same report can be made through *Developer tools → Actions*:

```yaml
action: load_need_predictor.report_shower_comfort
data:
  entity_id: sensor.your_existing_tank_sensor
  event_id: "copy-the-id-from-recent_showers"
  comfort: not_warm_enough
```

Use the load's actual tank sensor ID (it may retain its previous name) and the
ID of a specific logged event. Allowed comfort values are `comfortable`,
`cooler_than_usual` and `not_warm_enough`. Feedback is attached to that event;
it is not a command to turn on heating.

### Cold-water appliance observations

Each selected appliance now has a separate 90-day run log. The tank sensor's
`appliance_profiles` attribute exposes recent runs, gross household litres,
overlap and data-quality flags, and per-source summaries. These are **household
water totals during a run**, not measured appliance consumption. A washer may
use different amounts by program; activity during rinsing, spinning or drying
does not prove water is flowing into it.

Select optional **Household activity near water uses** sensors to flag possible
concurrent taps/showers. Missing coverage remains unknown; no motion is not proof
that everyone is asleep. Short activity pulses are remembered between ticks.
Meter resets, missing readings, restarts, simultaneous appliances and uncertain
run boundaries prevent confident attribution. A separate exploratory upper bound
shows the maximum baseline draw that might be avoided in otherwise quiet
intervals; it is not accepted cold attribution, does not alter the shower
candidate, and cannot promote itself into control. Standby loss continues normally.

All source IDs are editable in the load's reconfiguration form. Real entity-ID
renames are followed through Home Assistant's entity registry. Replacing an
integration creates a different source and requires explicitly selecting it;
the integration does not guess a replacement from its display name. Unsupported
appliance status strings remain unknown; a template binary sensor is suitable
for appliance-specific status mappings. An appliance whose integration reports it
`unavailable` counts as **powered off** — cloud appliances such as LG ThinQ drop
offline when switched off and stay that way after an HA restart — so it raises no
Repair. Two exceptions stay unknown: an appliance that went offline straight out
of a run (a lost connection, not a power-off) and a *restored* state (the source
integration isn't loaded), which is still reported as a source problem.

Configured missing/unavailable or unsupported sources appear in the tank's
quality warnings. Persistent failures also appear under **Settings → System →
Repairs** after 15 minutes of continuous failure. Recovery or correcting the configuration
clears the corresponding issue. Optional fields left empty create no issue.

A separate repair appears when the daily energy readings themselves stop for
about two days, even if every sensor looks healthy.

Each anchor cycle also stores the inputs needed to test a deduction offline:
model-attributable litres per time-of-day bucket, cycle hours, cold K·h, the
parameters in force, and per-appliance run starts and litres per bucket. The
`shadow_evaluation.appliance_refit` report refits the hot fractions and standby
loss on the earlier half of clean cycles twice — without a deduction (B1) and
with a fixed per-run volume for each appliance (C2) — and compares them only on
the later half. A volume is used only when at least five clean, fully observed
runs (no overlapping household use, no meter gaps) agree within a 25 %
coefficient of variation, and a verdict needs at least 12 eligible cycles with 10
held-out cycles containing such runs. C2 passes only with lower held-out RMSE and
no worse absolute bias. The report never changes heating; it is evidence for a
later, separately approved change. Evaluations count only cycles of at least
4 hours that metered water — shorter post-trip re-heats carry no draw to correct.

An appliance run that meters no water at all is recorded as incomplete: these
appliances always fill, so 0 L means the meter missed the run. Run boundaries
count only changes in decoded activity, so an LG washer's
`initial → detecting → running` burst within one minute is one observed start.

Do not subtract a fixed allowance from live tank accounting yet. Existing learned
hot-water fractions already absorb average cold-only usage; introducing an
exclusion requires recalibration and held-out anchor-cycle evaluation, including
bias, rather than reusing those fractions unchanged.

## Dashboard card

A bundled Lovelace card explains, in plain language, **how** each number was
calculated — the occupancy/baseline/gain breakdown behind every load's runtime
(plus any carried-over backlog), and the wind/temperature regression behind the
price forecast — with a "Predict now" / "Update forecast now" button on each.
Loads with tank tracking enabled also get a live **estimated stored heat bar**
(red below 25 %), anchor age and quality warnings. The card explicitly shows
**Hot-water availability unknown**. It never converts the percentage into a
"showers left" claim. If energy-equivalent litres are provided together with an
explicit assumption, they appear as a conditional diagnostic with that caveat.
A backend exposing recent shower observations and feedback support also gets an
event selector and three comfort feedback buttons.

The integration **auto-registers** the card on startup — it adds itself to the
Lovelace **resource registry** (the same mechanism HACS uses), so no manual
resource is needed and a single managed entry appears under *Settings →
Dashboards → Resources*. After a restart you can just add it:

```yaml
type: custom:load-need-predictor-card
# Everything below is optional:
title: Load Need Predictor          # card heading
devices: []                         # leave empty to auto-discover all loads + forecasts
default_expanded: false             # start with the detail section open
show_context: false                 # also show the logged temps / water context
```

It is also available from the dashboard's **“Add card”** picker (with a
graphical editor), is responsive across grid/section sizes, and is compact —
each load/forecast is one collapsible block. The rationale is read from entity
attributes the integration publishes: `breakdown` + `metrics` on
`sensor.<load>_predicted_runtime`, and `coefficients` + `fitted` on
`sensor.<name>_price_forecast`.

## Installation

### HACS (custom repository)

1. HACS → ⋮ → *Custom repositories* → add
   `https://github.com/machadolucas/ha-load-need-predictor`, category
   **Integration**.
2. Install **Load Need Predictor**, then restart Home Assistant.
3. *Settings → Devices & Services → Add Integration → Load Need Predictor.*

### Manual

Copy `custom_components/load_need_predictor` into your Home Assistant
`config/custom_components/` directory and restart.

## Configuration

1. **Add the hub** and (optionally) adjust the predict/capture times.
2. **Add a load** and follow the wizard: the Load Scheduler target `number` to
   drive, the delivered-energy sensor (a meter that only counts up, state class
   `total` or `total_increasing`), the load's rated power, the people and
   guests-calendar entities, optional log-only context sensors, the minute clamp
   (it must contain at least one whole 15-minute step, e.g. 45 — min = max = 40
   is rejected), and — to enable catch-up after skipped days — the load's
   **controlled switch** (the relay the scheduler drives) plus an optional
   backlog cap. To enable the **tank charge %** estimate, also set the
   **heating-active detector** (which requires the controlled switch) and the
   tank volume / set temperature / cold-inlet temperature (and, optionally, the
   low-charge boost threshold).
3. **Add a price forecast** (optional): your all-in buy-price sensor. Optionally
   add a real price series sensor (e.g. the Nord Pool sensor the scheduler
   uses), which lets it learn the spot → your-price mapping within a day. Wattcast
   is on by default (zone FI, VAT 25.5 %). Wind, weather and outdoor-temperature
   entities are optional; they feed only the local fallback model. Then set
   `sensor.<name>_price_forecast` as the scheduler's `forecast_price_entity`.

If Load Scheduler is unavailable, the sensor retains the last successful target
or shows a live estimate before the first success. `last_push_ok` records the
outcome of the latest attempt for the configured target across restarts.

## Development

Prediction, price and tank-model tests run independently of Home Assistant.
The configuration-mapping tests live under `tests/ha/` because their constants
import HA’s `Platform` enum; they remain part of the complete suite.

The `uv.lock` environment is for development and tests only: Python 3.14.10 and
Home Assistant 2026.12.3, selected by an explicit uv override because the test
plugin (pytest-homeassistant-custom-component 0.13.375) pins an older release.
The oldest supported release is in `hacs.json`, and CI tests it too. Root conftest
loads Home Assistant and the plugin only when both are installed; otherwise pure
tests remain runnable with pytest alone. The compatibility shim for the plugin's
removed logger helper raises if called.

```bash
uv sync --locked
uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run mypy
tools/test_core.sh 2026.11.0   # any other release, or "latest"
```

The prediction model
([`predictor.py`](custom_components/load_need_predictor/predictor.py)) has **no
Home Assistant dependency** and is tested in isolation.

See [`CLAUDE.md`](CLAUDE.md) for the architecture, the model contract, and the
data findings behind the design.

## Diagnostics and retention

Shower event details stay in the local Home Assistant Store (and its backups).
Downloaded diagnostics include aggregate feedback and anchor-cycle evaluation.
They omit individual shower timestamps and ratings, redact meter identifiers
and replace appliance entity IDs with consistent labels within each download.
The 90-day retention is enforced during
tracking and normal load/save operations even if tank tracking is disabled.

## License

MIT © Lucas Machado


### Recovery and delivery statistics

The hub checks every five minutes for missed daily work. A failed scheduled push
gets up to three retries after 5, 15 and 30 minutes. Recovery checks the linked
target and its value again before pushing, preserving manual changes. A
configured cumulative runtime counter takes precedence for delivery statistics.
It must be a duration sensor that only counts up. A rolling value such as
"runtime in the last 24 h" has no running total, so the form rejects it, and an
existing one is replaced by the energy meter. Optional temperatures used only
for logging appear in diagnostics.

A day without a reading isn't lost. The recorder keeps hourly statistics for
good, so each missed day is read and learned from once readings return, oldest
first and up to 30 days back (7 days if your predict time isn't on the full
hour). A restart during the day doesn't matter either: only its two ends count.
If Home Assistant was off when a day ended, or the tank reading wasn't reliable
at that moment, the day is left out rather than guessed.

When you edit the fees behind your price sensor and it re-prices the days it has
already listed, the price forecast follows within about an hour.

### Comparing predictions

The tank sensor's unrecorded `reserve_shadow` attribute compares the next 24
hours with an experimental draw profile. Each hour blends observations with
the occupancy estimate according to recent meter coverage. The profile shares
one calibrated daily budget after standing loss. The scheduler continues to
read the existing version 2 `reserve_forecast` only.

Download integration diagnostics for paired errors at 6, 12, 24, 48 and 72
hours, daily model comparisons in minutes, retry status and work counters.
For an offline comparison pipe a private load Store export (or a training row
array) into `python3 tools/backtest_demand.py`. Add `--historical` to explore
older rows, which have different capture windows and cannot qualify a model.
Keep raw exports private.

The daily comparison freezes occupancy, slower gain, hourly and combined
estimates when available. It reports mean absolute error, signed bias, 90th
percentile absolute error and the fraction of underestimates. Review requires
at least 30 qualifying forward pairs, lower mean absolute error and no increase
in the 90th percentile or underprediction rate. No model switches automatically.
