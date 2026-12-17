/*
 * Load Need Predictor — diagnostic dashboard card.
 *
 * A compact, responsive Lovelace card that explains, in plain language, *how*
 * each configured load's runtime and each price forecast was calculated. It is
 * diagnostics, the two "run now" buttons and optional shower-comfort feedback; all the rationale comes
 * from entity attributes the integration publishes:
 *   - load    → the `*_predicted_runtime` sensor's `breakdown` + `metrics` attrs
 *   - forecast → the `*_price_forecast` sensor's `days`, `source`, `retail_mapping`,
 *     `mae_by_source` + `coefficients` attrs
 *
 * No build step: a self-contained custom element (vanilla JS + shadow DOM) so it
 * works offline and ships inside the integration. Devices are auto-discovered
 * from the entity registry (`platform === DOMAIN`), classified by which
 * translation_key entities they own — so renaming entities never breaks it.
 */

const DOMAIN = "load_need_predictor";
const CARD_VERSION = "0.12.0";
const DOC_URL = "https://github.com/machadolucas/ha-load-need-predictor";

// translation_key values the integration assigns to its entities.
const TK = {
  loadPrimary: "predicted_runtime",
  forecastPrimary: "price_forecast",
  tankSoc: "tank_soc",
  predictNow: "predict_now",
  forecastNow: "forecast_now",
};

// ── small formatting helpers ────────────────────────────────────────────────
const isNum = (x) => typeof x === "number" && Number.isFinite(x);
const kwh = (x) => (isNum(x) ? x.toFixed(1) : "—");
const eur = (x) => (isNum(x) ? x.toFixed(3) : "—");
const gain = (x) => (isNum(x) ? "×" + x.toFixed(2) : "—");
const mins = (x) => (isNum(x) ? Math.round(x) + " min" : "—");
const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : s);
const bold = (x) => `<b>${x}</b>`;
const esc = (s) =>
  String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

class LoadNeedPredictorCard extends HTMLElement {
  static getConfigElement() {
    return document.createElement("load-need-predictor-card-editor");
  }
  static getStubConfig() {
    return {}; // empty config = auto-discover every load + forecast
  }

  constructor() {
    super();
    this.attachShadow({ mode: "open" });
    this._config = {};
    this._hass = null;
    this._toggled = new Map(); // deviceId → explicit open/closed (overrides default)
    this._feedback = new Map(); // tank entity → selected event and request status
    this._fingerprint = null;
    this._discovery = null; // memoised _devices() result + the inputs it was built from
    this._watched = null; // state objects the last render read (identity fast path)
    // One delegated listener survives innerHTML re-renders (it's on the root).
    this.shadowRoot.addEventListener("click", (ev) => this._onClick(ev));
    this.shadowRoot.addEventListener("change", (ev) => this._onChange(ev));
  }

  setConfig(config) {
    this._config = config || {};
    this._fingerprint = null; // force a rebuild on next render
    this._discovery = null;
    if (this._hass) this._render();
  }

  set hass(hass) {
    this._hass = hass;
    this._render();
  }

  getCardSize() {
    return Math.max(2, this._devices().length * 3);
  }

  // Sections view: never narrower than half a row, auto height.
  getGridOptions() {
    return { min_columns: 6, min_rows: 2 };
  }

  // ── discovery ─────────────────────────────────────────────────────────────
  // HA pushes `hass` on every state change anywhere, but only swaps the
  // `entities`/`devices` objects when a registry changes — so discovery (a scan
  // of every entity in the install) is memoised on their identity.
  _devices() {
    const hass = this._hass;
    if (!hass || !hass.entities) return [];
    const d = this._discovery;
    if (d && d.entities === hass.entities && d.devices === hass.devices) return d.out;
    const out = this._discover();
    this._discovery = {
      entities: hass.entities,
      devices: hass.devices,
      out,
      // Names + entity mapping join the fingerprint so a rename re-renders
      // (otherwise a button could keep calling its old entity id).
      sig: JSON.stringify(out.map((x) => [x.deviceId, x.name, x.keys])),
    };
    return out;
  }

  _discover() {
    const hass = this._hass;
    const filter = this._config.devices && this._config.devices.length
      ? new Set(this._config.devices)
      : null;

    // Group this integration's entities by device, keyed by translation_key.
    const byDevice = {};
    for (const ent of Object.values(hass.entities)) {
      if (ent.platform !== DOMAIN || !ent.device_id) continue;
      if (filter && !filter.has(ent.device_id)) continue;
      const tk = ent.translation_key;
      if (!tk) continue;
      (byDevice[ent.device_id] ||= {})[tk] = ent.entity_id;
    }

    const out = [];
    for (const [deviceId, keys] of Object.entries(byDevice)) {
      let type = null;
      if (keys[TK.loadPrimary]) type = "load";
      else if (keys[TK.forecastPrimary]) type = "forecast";
      if (!type) continue;
      const dev = (hass.devices && hass.devices[deviceId]) || {};
      out.push({
        deviceId,
        type,
        name: dev.name_by_user || dev.name || deviceId,
        keys,
      });
    }
    // Loads first, then forecasts; alphabetical within each.
    out.sort((a, b) =>
      a.type === b.type ? a.name.localeCompare(b.name) : a.type === "load" ? -1 : 1
    );
    return out;
  }

  // ── render ──────────────────────────────────────────────────────────────--
  _render() {
    if (!this._hass) return;
    const devices = this._devices();

    // The tank-charge sensor updates every minute, unlike the daily primary —
    // it must be watched too or the bar would go stale until midnight.
    const eids = devices.flatMap((d) => {
      const ids = [d.keys[d.type === "load" ? TK.loadPrimary : TK.forecastPrimary]];
      if (d.keys[TK.tankSoc]) ids.push(d.keys[TK.tankSoc]);
      return ids;
    });
    const watched = eids.map((eid) => this._hass.states[eid]);
    // State objects are immutable and replaced on change, so an identity match
    // means nothing this card shows moved — skip even building the fingerprint.
    const prev = this._watched;
    const same =
      this._fingerprint !== null &&
      prev &&
      prev.length === watched.length &&
      watched.every((s, i) => s === prev[i]);
    this._watched = watched;
    if (same && this._fpDiscovery === this._discovery) return;

    // Only rebuild when something the card shows actually changed — avoids
    // thrashing the DOM on every unrelated state update HA pushes.
    const fp = JSON.stringify({
      cfg: this._config,
      exp: [...this._toggled.entries()].sort(),
      feedback: [...this._feedback.entries()],
      dev: this._discovery ? this._discovery.sig : "",
      st: eids.map((eid, i) => {
        const s = watched[i];
        return [eid, s ? [s.state, s.last_updated, s.attributes] : "none"];
      }),
    });
    this._fpDiscovery = this._discovery;
    if (fp === this._fingerprint) return;
    this._fingerprint = fp;

    const title = this._config.title;
    let body;
    if (!devices.length) {
      body = `<div class="empty">No Load Need Predictor loads or forecasts found.</div>`;
    } else {
      body = devices.map((d) => this._renderDevice(d)).join("");
    }

    this.shadowRoot.innerHTML = `
      <style>${STYLES}</style>
      <ha-card>
        ${title ? `<h1 class="card-header">${esc(title)}</h1>` : ""}
        <div class="content">${body}</div>
      </ha-card>`;
  }

  _renderDevice(d) {
    return d.type === "load" ? this._renderLoad(d) : this._renderForecast(d);
  }

  _isOpen(id) {
    return this._toggled.has(id) ? this._toggled.get(id) : !!this._config.default_expanded;
  }

  _renderLoad(d) {
    const hass = this._hass;
    const primary = hass.states[d.keys[TK.loadPrimary]];
    const bd = primary && primary.attributes && primary.attributes.breakdown;
    const m = (primary && primary.attributes && primary.attributes.metrics) || {};
    const open = this._isOpen(d.deviceId);

    const dot = pushDot(m.last_push_ok);
    const headline = primary
      ? `${bold(mins(Number(primary.state)))} <span class="muted">·</span> ~${bold(
          kwh(bd && bd.predicted_kwh)
        )} kWh`
      : `<span class="muted">unavailable</span>`;

    const btn = d.keys[TK.predictNow]
      ? actionBtn("mdi-play", "Predict now", "button.press", d.keys[TK.predictNow])
      : "";

    return `
      <div class="block">
        <div class="head">
          <ha-icon icon="mdi:water-boiler"></ha-icon>
          <span class="name">${esc(d.name)}</span>
          ${dot}
          <span class="spacer"></span>
          ${btn}
        </div>
        <div class="big">${headline}</div>
        ${tankRow(hass.states[d.keys[TK.tankSoc]])}
        ${showerFeedback(hass.states[d.keys[TK.tankSoc]], d.keys[TK.tankSoc], this._feedback.get(d.keys[TK.tankSoc]))}
        ${loadExplanation(bd)}
        <div class="toggle" data-action="toggle" data-device="${d.deviceId}">
          ${open ? "Hide detail ▴" : "Show detail ▾"}
        </div>
        <div class="detail" style="${open ? "" : "display:none"}">
          ${loadDetail(bd, m, this._config.show_context)}
        </div>
      </div>`;
  }

  _renderForecast(d) {
    const hass = this._hass;
    const primary = hass.states[d.keys[TK.forecastPrimary]];
    const a = (primary && primary.attributes) || {};
    const open = this._isOpen(d.deviceId);

    const headline = primary
      ? `mean ${bold(eur(Number(primary.state)))} <span class="muted">€/kWh</span>`
      : `<span class="muted">unavailable</span>`;
    const status =
      a.status && a.status !== "ok" ? `<span class="warn">${esc(a.status)}</span>` : "";

    const btn = d.keys[TK.forecastNow]
      ? actionBtn("mdi-refresh", "Update forecast now", "button.press", d.keys[TK.forecastNow])
      : "";

    return `
      <div class="block">
        <div class="head">
          <ha-icon icon="mdi:cash-clock"></ha-icon>
          <span class="name">${esc(d.name)}</span>
          ${status}
          <span class="spacer"></span>
          ${btn}
        </div>
        <div class="big">${headline}</div>
        ${forecastExplanation(a)}
        <div class="toggle" data-action="toggle" data-device="${d.deviceId}">
          ${open ? "Hide detail ▴" : "Show detail ▾"}
        </div>
        <div class="detail" style="${open ? "" : "display:none"}">
          ${forecastDetail(a)}
        </div>
      </div>`;
  }

  // ── interactivity ─────────────────────────────────────────────────────────
  _onClick(ev) {
    const el = ev.target.closest && ev.target.closest("[data-action]");
    if (!el) return;
    if (el.dataset.action === "toggle") {
      const id = el.dataset.device;
      this._toggled.set(id, !this._isOpen(id));
      this._fingerprint = null; // defeat the identity fast path: the view changed
      this._render();
    } else if (el.dataset.action === "comfort") {
      this._reportComfort(el.dataset.entity, el.dataset.comfort);
    } else if (el.dataset.action === "service" && this._hass) {
      const [domain, service] = el.dataset.service.split(".");
      this._hass.callService(domain, service, {}, { entity_id: el.dataset.entity });
    }
  }

  _onChange(ev) {
    const el = ev.target;
    if (el.dataset.action !== "shower-select") return;
    const previous = this._feedback.get(el.dataset.entity);
    if (previous && previous.pending) return;
    this._feedback.set(el.dataset.entity, { eventId: el.value });
    this._fingerprint = null;
    this._render();
  }

  async _reportComfort(entityId, comfort) {
    const a = this._hass?.states[entityId]?.attributes || {};
    const previous = this._feedback.get(entityId) || {};
    const events = recentShowers(a);
    if (previous.eventId && !events.some((event) => event.id === previous.eventId) && !previous.pending) {
      this._feedback.set(entityId, {
        eventId: events[0]?.id,
        error: true,
        message: "That shower event is no longer available. Choose a recent event before reporting comfort.",
      });
      this._fingerprint = null;
      this._render();
      return;
    }
    const eventId = selectedShower(events, previous)?.id;
    if (a.comfort_feedback_supported !== true || previous.pending || !eventId || !Object.hasOwn(COMFORT_LABELS, comfort)) return;
    const status = { eventId, pending: true, message: "Saving feedback…" };
    this._feedback.set(entityId, status);
    this._fingerprint = null;
    this._render();
    try {
      await this._hass.callService(DOMAIN, "report_shower_comfort", {
        entity_id: entityId, event_id: eventId, comfort,
      });
      status.message = `Saved: ${COMFORT_LABELS[comfort]}.`;
    } catch (err) {
      status.error = true;
      status.message = `Could not save feedback: ${err?.message || "Please try again."}`;
    } finally {
      status.pending = false;
      this._fingerprint = null;
      this._render();
    }
  }
}

// ── tank charge bar (load) ───────────────────────────────────────────────────
// Rendered only when the load has a tank_soc sensor (the tank feature is opt-in);
// absent or non-numeric states (e.g. "unknown" before the first tick) hide the row.
function tankRow(st) {
  if (!st) return "";
  const valid = st.state !== "" && Number.isFinite(Number(st.state));
  const pct = valid ? Math.max(0, Math.min(100, Number(st.state))) : null;
  const a = st.attributes || {};
  const low = pct !== null && pct < 25 ? " low" : "";
  const quality = Array.isArray(a.quality_warnings) ? a.quality_warnings.filter((x) => typeof x === "string") : [];
  const age = isNum(a.anchor_age_hours) ? `${a.anchor_age_hours.toFixed(1)} h ago` : "unknown";
  const assumption = typeof a.equivalent_liters_assumption === "string" && a.equivalent_liters_assumption.trim();
  const equivalent = isNum(a.equivalent_liters_40c) && assumption
    ? `<div class="muted tank-note">Energy equivalent: ~${Math.round(a.equivalent_liters_40c)} L at 40 °C. ${esc(assumption)} This is not a measured volume of usable hot water.</div>`
    : "";
  return `<div class="tank" title="Estimated stored heat, based on an energy balance">
    <span class="tl">Estimated stored heat</span>
    <div class="bar" role="meter" aria-label="Estimated stored heat" aria-valuemin="0" aria-valuemax="100" ${pct === null ? 'aria-valuetext="unknown"' : `aria-valuenow="${pct}"`}><div class="fill${low}" style="width:${pct ?? 0}%"></div></div>
    <span class="tv">${pct === null ? "unknown" : `${pct}%`}</span>
  </div>
  <div class="tank-note">Hot-water availability unknown.</div>
  <div class="muted tank-note">Last thermostat anchor: ${esc(age)}${a.calibrated === false ? " · awaiting first anchor" : ""}</div>
  ${quality.map((warning) => `<div class="warn">${esc(warning)}</div>`).join("")}
  ${equivalent}
  ${a.appliance_profiles?.status === "observational_only" ? `<div class="muted tank-note">Cold-appliance observations active · ${Number(a.appliance_profiles.active_run_count) || 0} runs in progress. Appliance water attribution is unvalidated; stored heat is unchanged by this analysis.</div>` : ""}`;
}

const COMFORT_LABELS = {
  comfortable: "Comfortable",
  cooler_than_usual: "Cooler than usual",
  not_warm_enough: "Not warm enough",
};
function recentShowers(a) {
  return Array.isArray(a.recent_showers)
    ? a.recent_showers.filter((ev) => ev && typeof ev.id === "string" && ev.id.length).slice(0, 10)
    : [];
}
function selectedShower(events, status) {
  return events.find((ev) => ev.id === status?.eventId) || events[0];
}
function showerFeedback(st, entityId, status = {}) {
  const a = st?.attributes || {};
  if (a.comfort_feedback_supported !== true) return "";
  const events = recentShowers(a);
  if (!events.length) {
    return a.observation_enabled
      ? '<div class="muted tank-note">Shower observations active · no recent shower events to rate.</div>'
      : '<div class="muted tank-note">Configure optional shower observation sources to record events.</div>';
  }
  const selected = selectedShower(events, status);
  if (status.eventId && selected.id !== status.eventId && !status.pending) status = {};
  const disabled = status.pending ? "disabled" : "";
  const options = events.map((ev) => {
    const date = new Date(ev.start);
    const when = Number.isNaN(date.getTime()) ? "Time unknown" : date.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
    const water = isNum(ev.water_l) ? ` · ${Math.round(ev.water_l)} L metered` : "";
    const confidence = ev.confidence != null ? ` · confidence ${ev.confidence}` : "";
    const feedback = Object.hasOwn(COMFORT_LABELS, ev.feedback) ? ` · ${COMFORT_LABELS[ev.feedback]}` : "";
    return `<option value="${esc(ev.id)}" ${ev.id === selected.id ? "selected" : ""}>${esc(when + water + confidence + feedback)}</option>`;
  }).join("");
  const buttons = Object.entries(COMFORT_LABELS).map(([value, label]) =>
    `<button class="comfort-button" data-action="comfort" data-entity="${esc(entityId)}" data-comfort="${value}" ${disabled}>${label}</button>`
  ).join("");
  return `<div class="shower-feedback">
    <label>Recent shower observation
      <select aria-label="Recent shower observation" data-action="shower-select" data-entity="${esc(entityId)}" ${disabled}>${options}</select>
    </label>
    <div class="muted tank-note">How warm did this shower feel? Feedback is recorded for observation only.</div>
    <div class="comfort-buttons" role="group" aria-label="Shower comfort">${buttons}</div>
    <div class="tank-note${status.error ? " warn" : ""}" role="status" aria-live="polite">${esc(status.message || "")}</div>
  </div>`;
}

// ── natural-language composition (load) ─────────────────────────────────────
function loadExplanation(bd) {
  if (!bd) {
    return `<div class="explain muted">Rationale unavailable — update the integration
      to v0.5.0+ to see how this is calculated.</div>`;
  }
  const people = bd.people_home || 0;
  let s1;
  if (people > 0) {
    const who = `${bold(people)} ${people === 1 ? "person" : "people"} home`;
    s1 = `${cap(who)} → ${bold(kwh(bd.e_base))} kWh baseline + ${people}×${kwh(
      bd.e_draw_per_person
    )} kWh draw = ${bold(kwh(bd.occupied_kwh))} kWh`;
  } else {
    s1 = `${bold("Nobody home")} → baseline scaled to ${bold(
      Math.round((bd.empty_house_factor || 0) * 100) + "%"
    )} = ${bold(kwh(bd.occupied_kwh))} kWh`;
  }
  if (bd.guest_kwh > 0) s1 += ` + ${bold(kwh(bd.guest_kwh))} kWh for guests`;

  const s2 = `Calibration gain ${bold(gain(bd.gain))} → ${bold(
    kwh(bd.predicted_kwh)
  )} kWh ≈ ${bold(mins(bd.raw_minutes))} at ${kwh(bd.rated_power_kw)} kW`;
  // With a backlog the headline is the *target* (need + carryover); call the
  // need out explicitly so the two numbers don't look contradictory.
  const hasBacklog = isNum(bd.deficit_minutes) && bd.deficit_minutes > 0;
  const need = bold(mins(bd.predicted_minutes)) + (hasBacklog ? " need" : "");
  let s3 = `estimated ${need}`;
  if (hasBacklog) {
    s3 += ` + ${bold(mins(bd.deficit_minutes))} backlog from skipped/short days → target ${bold(
      mins(bd.target_minutes)
    )}`;
  }

  if (bd.clamped) {
    const limits = `${Math.round(bd.min_minutes)}–${Math.round(bd.max_minutes)} min`;
    s3 += ` (runtime limits ${limits})`;
  }

  return `<div class="explain">${s1}. ${s2}, ${s3}.</div>`;
}

function loadDetail(bd, m, showContext) {
  if (!bd) return "";
  const learned = (bd.sample_count || 0) > 0;
  const rows = [
    chip("Model", learned ? `learned (${bd.sample_count} days)` : "seed (no data yet)"),
    chip("Baseline", `${kwh(bd.e_base)} kWh`),
    chip("Per person", `${kwh(bd.e_draw_per_person)} kWh`),
    chip("Guest bonus", `${kwh(bd.guest_bonus)} kWh`),
    chip("Empty-house", `${Math.round((bd.empty_house_factor || 0) * 100)}%`),
    chip("Gain", gain(bd.gain)),
  ];
  // Carried backlog from days the scheduler skipped/under-ran (catch-up enabled).
  if (isNum(bd.deficit_minutes) && bd.deficit_minutes > 0) {
    rows.push(chip("Backlog", mins(bd.deficit_minutes)));
  }
  const acc = [
    chip("Rolling MAE", m.rolling_mae_minutes != null ? mins(m.rolling_mae_minutes) : "—"),
    chip("Last delivered", m.last_delivered_kwh != null ? `${kwh(m.last_delivered_kwh)} kWh` : "—"),
    chip("Last error", m.prediction_error_minutes != null ? mins(m.prediction_error_minutes) : "—"),
  ];
  let ctx = "";
  if (showContext && bd.context) {
    const c = bd.context;
    const items = [];
    if (c.supply_temp != null) items.push(chip("Supply temp", `${c.supply_temp}°C`));
    if (c.outdoor_temp != null) items.push(chip("Outdoor temp", `${c.outdoor_temp}°C`));
    if (c.water_total_delta != null) items.push(chip("Water Δ", `${c.water_total_delta}`));
    if (items.length) ctx = `<div class="sub">Logged context (not used by v1)</div><div class="chips">${items.join("")}</div>`;
  }
  return `
    <div class="sub">Model parameters</div>
    <div class="chips">${rows.join("")}</div>
    <div class="sub">Accuracy</div>
    <div class="chips">${acc.join("")}</div>
    ${ctx}`;
}

// ── natural-language composition (forecast) ─────────────────────────────────
const SRC_LABEL = {
  wattcast: "Wattcast",
  wattcast_raw: "Wattcast (raw)",
  wattcast_known: "Wattcast (settled)",
  local: "local model",
};
const srcLabel = (s) => SRC_LABEL[s] || s || "—";
const ct = (x) => (isNum(x) ? (x * 100).toFixed(1) : "—"); // €/kWh → c/kWh

function forecastExplanation(a) {
  const days = a.days || [];
  const parts = [];
  if (days.length) {
    const first = days[0].mean;
    const last = days[days.length - 1].mean;
    const trend =
      last > first + 0.001 ? "rising" : last < first - 0.001 ? "falling" : "roughly steady";
    parts.push(
      `Next ${bold(days.length)} day${days.length === 1 ? "" : "s"}: ${bold(eur(first))}→${bold(
        eur(last)
      )} €/kWh daily mean (${trend})`
    );
  } else {
    parts.push("No forecast days available yet");
  }

  let src = `Source: ${bold(srcLabel(a.source))}`;
  if (a.source && a.source !== "local" && days.some((d) => d.src === "local")) {
    src += ", local model beyond its reach";
  }
  if (a.stale) {
    src += ` — <span class="warn">cached ${isNum(a.cache_age_h) ? a.cache_age_h.toFixed(1) : "?"} h ago</span>`;
  }
  const m = a.retail_mapping;
  let map = "";
  if (m && m.n) {
    map = ` Spot → your price: ×${bold(isNum(m.slope_pos) ? m.slope_pos.toFixed(3) : "—")} + ~${bold(ct(m.base))} c/kWh (${bold(m.n)} pairs`;
    map += isNum(m.mae) ? `, ±${ct(m.mae)} c)` : ")";
    map += ".";
  }
  return `<div class="explain">${parts.join(". ")}. ${src}.${map}</div>`;
}

function forecastDetail(a) {
  const days = a.days || [];
  let dayList = "";
  if (days.length) {
    const cheapest = Math.min(...days.map((d) => d.mean));
    dayList = days
      .map((d) => {
        const hl = d.mean === cheapest ? ' class="cheap"' : "";
        const ctx = [
          `${ct(d.min)}–${ct(d.max)} c`,
          d.src ? srcLabel(d.src) : null,
          d.temp != null ? `${d.temp}°C` : null,
          d.wind_gw != null ? `${d.wind_gw} GW${d.wind_src === "climatology" ? "*" : ""}` : null,
        ]
          .filter(Boolean)
          .join(" · ");
        return `<div class="day"><span>${esc(d.date)}</span>
          <span class="muted">${esc(ctx)}</span>
          <span${hl}>${eur(d.mean)} €/kWh</span></div>`;
      })
      .join("");
    dayList = `<div class="sub">Forecast days (mean, range)</div><div class="days">${dayList}</div>`;
  }

  let coeffs = "";
  const c = a.coefficients;
  if (c && c.betas && c.features) {
    const rows = c.features
      .map((f, i) => `<div class="day"><span>${esc(f)}</span><span>${isNum(c.betas[i]) ? c.betas[i].toFixed(4) : "—"}</span></div>`)
      .join("");
    coeffs = `<div class="sub">Local fallback model — coefficients (standardised${
      a.fitted ? `, ${a.model_samples} days` : ", seed"
    })</div>
      <div class="days">${rows}
      <div class="day"><span>intercept</span><span>${eur(c.intercept)}</span></div></div>`;
  }

  let bySource = "";
  const mbs = a.mae_by_source || {};
  const srcs = Object.keys(mbs);
  if (srcs.length) {
    bySource = `<div class="sub">Accuracy by source (last 30 days)</div><div class="days">${srcs
      .map((s) => {
        const v = mbs[s] || {};
        const hl = s === a.source ? ' class="cheap"' : "";
        return `<div class="day"><span${hl}>${esc(srcLabel(s))}</span>
          <span class="muted">${v.n} d</span>
          <span>hourly ${eur(v.hourly_mae)} · daily ${eur(v.daily_mae)}</span></div>`;
      })
      .join("")}</div>`;
  }

  const primaryN = a.source && mbs[a.source] ? mbs[a.source].n : null;
  const acc = [
    chip("Hourly MAE", a.forecast_hourly_mae_eur_kwh != null ? `${eur(a.forecast_hourly_mae_eur_kwh)} €/kWh` : "—"),
    chip("Daily MAE", a.forecast_mae_eur_kwh != null ? `${eur(a.forecast_mae_eur_kwh)} €/kWh` : "—"),
    chip("Eval days", primaryN != null ? primaryN : "—"),
  ];
  if (a.wattcast_made_at) {
    acc.push(chip("Wattcast issued", new Date(a.wattcast_made_at).toLocaleString([], { hour: "2-digit", minute: "2-digit", day: "numeric", month: "numeric" })));
  }
  if (a.fetch_error) acc.push(chip("Last fetch error", a.fetch_error));

  return `${dayList}${bySource}${coeffs}
    <div class="sub">Accuracy</div><div class="chips">${acc.join("")}</div>`;
}

// ── shared snippets ─────────────────────────────────────────────────────────
function chip(label, value) {
  return `<span class="chip"><span class="cl">${esc(label)}</span>${esc(value)}</span>`;
}
function pushDot(ok) {
  const cls = ok === true ? "ok" : ok === false ? "bad" : "unk";
  const title = ok === true ? "Pushed OK" : ok === false ? "Push failed" : "Not pushed yet";
  return `<span class="dot ${cls}" title="${title}"></span>`;
}
function actionBtn(icon, label, service, entity) {
  return `<button class="action" title="${esc(label)}"
    data-action="service" data-service="${service}" data-entity="${entity}">
    <ha-icon icon="mdi:${icon.replace("mdi-", "")}"></ha-icon></button>`;
}

const STYLES = `
  :host { display: block; }
  ha-card { padding: 12px 16px 16px; }
  .card-header { font-size: 1.1rem; margin: 0 0 4px; padding: 0; }
  .content { container-type: inline-size; }
  .block { padding: 10px 0; border-top: 1px solid var(--divider-color); }
  .block:first-child { border-top: none; }
  .head { display: flex; align-items: center; gap: 8px; }
  .head ha-icon { color: var(--state-icon-color, var(--primary-color)); --mdc-icon-size: 20px; }
  .name { font-weight: 600; }
  .spacer { flex: 1; }
  .big { font-size: 1.25rem; margin: 4px 0 2px; }
  .muted { color: var(--secondary-text-color); font-weight: 400; }
  .warn { color: var(--warning-color, #ffa600); font-size: 0.8rem; }
  .explain { font-size: 0.92rem; line-height: 1.45; color: var(--primary-text-color); }
  .explain b { font-weight: 600; }
  .tank { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin: 2px 0 4px; font-size: 0.85rem; }
  .tank .tl { color: var(--secondary-text-color); }
  .tank .bar { flex: 1; max-width: 220px; height: 8px; border-radius: 4px;
               background: var(--secondary-background-color); overflow: hidden; }
  .tank .fill { height: 100%; border-radius: 4px; background: var(--primary-color); }
  .tank .fill.low { background: var(--error-color, #db4437); }
  .tank .tv { font-weight: 600; }
  .tank-note { font-size: 0.82rem; line-height: 1.4; margin: 3px 0; }
  .shower-feedback { margin: 10px 0; }
  .shower-feedback label { display: block; font-size: 0.85rem; }
  .shower-feedback select { box-sizing: border-box; width: 100%; min-height: 44px; margin: 4px 0;
    border: 1px solid var(--divider-color); border-radius: 6px; padding: 8px;
    color: var(--primary-text-color); background: var(--card-background-color, #fff); font: inherit; }
  .comfort-buttons { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
  .comfort-button { min-height: 44px; flex: 1 1 120px; border: 1px solid var(--divider-color);
    border-radius: 8px; padding: 8px; cursor: pointer; font: inherit; font-size: 0.85rem;
    background: var(--secondary-background-color); color: var(--primary-color); }
  .comfort-button:disabled, .shower-feedback select:disabled { opacity: 0.6; cursor: wait; }
  .comfort-button:focus-visible, .shower-feedback select:focus-visible { outline: 2px solid var(--primary-color); outline-offset: 2px; }
  .toggle { margin-top: 6px; font-size: 0.82rem; color: var(--primary-color); cursor: pointer; user-select: none; width: fit-content; }
  .detail { margin-top: 6px; }
  .sub { font-size: 0.74rem; text-transform: uppercase; letter-spacing: .04em; color: var(--secondary-text-color); margin: 8px 0 4px; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; }
  .chip { background: var(--secondary-background-color); border-radius: 10px; padding: 2px 8px; font-size: 0.82rem; white-space: nowrap; }
  .chip .cl { color: var(--secondary-text-color); margin-right: 4px; }
  .days { display: flex; flex-direction: column; gap: 2px; }
  .day { display: flex; justify-content: space-between; gap: 10px; font-size: 0.85rem; padding: 1px 0; }
  .day .cheap { color: var(--success-color, #43a047); font-weight: 600; }
  .dot { width: 9px; height: 9px; border-radius: 50%; display: inline-block; }
  .dot.ok { background: var(--success-color, #43a047); }
  .dot.bad { background: var(--error-color, #db4437); }
  .dot.unk { background: var(--disabled-text-color, #9e9e9e); }
  .action { border: none; background: var(--secondary-background-color); color: var(--primary-color);
            border-radius: 8px; padding: 4px 6px; cursor: pointer; display: inline-flex; align-items: center; }
  .action:hover { background: var(--primary-color); color: var(--text-primary-color, #fff); }
  .action ha-icon { --mdc-icon-size: 18px; }
  .empty { color: var(--secondary-text-color); padding: 8px 0; }
  @container (min-width: 420px) {
    .big { font-size: 1.35rem; }
  }
`;

// ── graphical config editor (ha-form + selectors) ───────────────────────────
const EDITOR_SCHEMA = [
  { name: "title", selector: { text: {} } },
  { name: "devices", selector: { device: { integration: DOMAIN, multiple: true } } },
  { name: "default_expanded", selector: { boolean: {} } },
  { name: "show_context", selector: { boolean: {} } },
];
const EDITOR_LABELS = {
  title: "Title (optional)",
  devices: "Loads / forecasts (leave empty for all)",
  default_expanded: "Expand detail by default",
  show_context: "Show logged context (temps, water)",
};

class LoadNeedPredictorCardEditor extends HTMLElement {
  setConfig(config) {
    this._config = { ...config };
    this._update();
  }
  set hass(hass) {
    this._hass = hass;
    this._update();
  }
  _update() {
    if (!this._hass) return;
    if (!this._form) {
      this._form = document.createElement("ha-form");
      this._form.computeLabel = (s) => EDITOR_LABELS[s.name] || s.name;
      this._form.addEventListener("value-changed", (ev) => {
        ev.stopPropagation();
        this.dispatchEvent(
          new CustomEvent("config-changed", {
            detail: { config: ev.detail.value },
            bubbles: true,
            composed: true,
          })
        );
      });
      this.appendChild(this._form);
    }
    this._form.hass = this._hass;
    this._form.schema = EDITOR_SCHEMA;
    this._form.data = this._config || {};
  }
}

// ── registration ────────────────────────────────────────────────────────────
if (!customElements.get("load-need-predictor-card")) {
  customElements.define("load-need-predictor-card", LoadNeedPredictorCard);
}
if (!customElements.get("load-need-predictor-card-editor")) {
  customElements.define("load-need-predictor-card-editor", LoadNeedPredictorCardEditor);
}

window.customCards = window.customCards || [];
if (!window.customCards.some((c) => c.type === "load-need-predictor-card")) {
  window.customCards.push({
    type: "load-need-predictor-card",
    name: "Load Need Predictor",
    description: "Explains how each load's runtime and the price forecast are calculated.",
    preview: true,
    documentationURL: DOC_URL,
  });
}

console.info(
  `%c LOAD-NEED-PREDICTOR-CARD %c v${CARD_VERSION} `,
  "color:#fff;background:#0277bd;border-radius:3px 0 0 3px;padding:2px 4px",
  "color:#0277bd;background:#e1f5fe;border-radius:0 3px 3px 0;padding:2px 4px"
);
