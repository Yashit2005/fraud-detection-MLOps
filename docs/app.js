/*
 * Interactive front-end for the fraud model.
 *
 * The page runs in one of two modes.  Served by the FastAPI app it scores
 * through the real /predict and /predict/batch endpoints; opened as a static
 * page (GitHub Pages) it walks the exported trees in `model.js` locally, so the
 * demo works with no backend and no transaction ever leaves the browser.
 */

(() => {
  "use strict";

  const BUNDLE = window.FRAUD_MODEL || null;
  const V_NAMES = Array.from({ length: 28 }, (_, i) => `V${i + 1}`);
  const INPUT_NAMES = ["Time", "Amount", ...V_NAMES];
  const GAUGE_LENGTH = 264;          // Arc length of the r=84 semicircle.
  const IMPACT_ROWS = 8;

  const el = (id) => document.getElementById(id);
  const dom = {
    modeBadge: el("mode-badge"),
    modelBadge: el("model-badge"),
    examples: el("examples"),
    primaryFields: el("primary-fields"),
    vFields: el("v-fields"),
    reset: el("reset"),
    gaugeFill: el("gauge-fill"),
    gaugeTick: el("gauge-tick"),
    score: el("score"),
    verdict: el("verdict"),
    verdictTitle: el("verdict-title"),
    verdictNote: el("verdict-note"),
    truth: el("truth"),
    truthValue: el("truth-value"),
    threshold: el("threshold"),
    thresholdOut: el("threshold-out"),
    derivedList: el("derived-list"),
    impactList: el("impact-list"),
    batchPanel: el("batch-panel"),
    csvForm: el("csv-form"),
    csvResult: el("csv-result"),
  };

  const state = {
    mode: "local",                   // "local" | "api"
    values: {},                      // Raw transaction inputs.
    fields: new Map(),               // name -> { wrapper, number, range }
    exampleButtons: new Map(),       // example id -> button
    activeExample: null,
    probability: null,
    threshold: 0.5,
    requestToken: 0,
  };

  /* ------------------------------------------------------------ inference */

  // The three rules src/data/ingest.py applies, kept in one place so the page
  // and the pipeline cannot drift apart.
  const hourOf = (time) => Math.floor((time % 86400) / 3600);
  const isNight = (time) => hourOf(time) < 6 || hourOf(time) > 22;
  const isHighAmountNight = (time, amount) =>
    amount > BUNDLE.preprocessing.highAmountCutoff && isNight(time);

  /** Rebuild the 35 engineered + scaled columns the model was trained on. */
  function buildFeatureVector(values) {
    const p = BUNDLE.preprocessing;
    const time = values.Time;
    const amount = values.Amount;

    const derived = {
      Time: time,
      Amount: amount,
      hour_of_day: hourOf(time),
      is_night: isNight(time) ? 1 : 0,
      log_amount: Math.log1p(amount),
      amount_zscore: (amount - p.amountMean) / p.amountStd,
      high_amount_night: isHighAmountNight(time, amount) ? 1 : 0,
    };

    // Scaling happens after feature engineering, matching src/data/ingest.py.
    p.scalerColumns.forEach((column, i) => {
      derived[column] = (derived[column] - p.scalerMean[i]) / p.scalerScale[i];
    });

    // Float32Array narrows the values the way XGBoost's DMatrix does, so a row
    // sitting right on a split threshold branches identically here and there.
    return Float32Array.from(
      BUNDLE.features.map((name) => (name in derived ? derived[name] : values[name]))
    );
  }

  /**
   * Typed views over the exported arrays.  `value` in particular must be a
   * Float32Array: the thresholds are stored as the shortest decimal that
   * round-trips as float32, and comparing a float32 feature against the float64
   * reading of that decimal flips branches on near-threshold rows.
   */
  const TREES = BUNDLE && {
    offsets: Int32Array.from(BUNDLE.trees.offsets),
    feature: Int8Array.from(BUNDLE.trees.feature),
    value: Float32Array.from(BUNDLE.trees.value),
    left: Int32Array.from(BUNDLE.trees.left),
    right: Int32Array.from(BUNDLE.trees.right),
    defaultLeft: Uint8Array.from(BUNDLE.trees.defaultLeft),
  };

  /** Sum the leaf weights across every boosted tree. */
  function rawMargin(vector) {
    const { offsets, feature, value, left, right, defaultLeft } = TREES;
    let total = 0;
    for (let tree = 0; tree < offsets.length - 1; tree += 1) {
      let node = offsets[tree];
      while (feature[node] >= 0) {
        const x = vector[feature[node]];
        node = Number.isNaN(x)
          ? defaultLeft[node] ? left[node] : right[node]
          : x < value[node] ? left[node] : right[node];
      }
      total += value[node];
    }
    return total;
  }

  const logit = (p) => Math.log(p / (1 - p));

  function scoreLocally(values) {
    const margin = rawMargin(buildFeatureVector(values)) + logit(BUNDLE.baseScore);
    return 1 / (1 + Math.exp(-margin));
  }

  /**
   * Turn an error body into one readable line.  FastAPI answers a rejected
   * field with `detail` as a list of objects, not a string, so the obvious
   * `body.detail` renders as "[object Object]".
   */
  function apiError(body, fallback) {
    const detail = body && body.detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      const lines = detail
        .map((item) => {
          const field = Array.isArray(item.loc) ? item.loc[item.loc.length - 1] : null;
          return field ? `${field}: ${item.msg}` : item.msg;
        })
        .filter(Boolean);
      if (lines.length) return lines.join("; ");
    }
    return fallback;
  }

  /** The constraints the API enforces, applied locally so both modes agree. */
  function validate(values) {
    for (const name of INPUT_NAMES) {
      if (!Number.isFinite(values[name])) throw new Error(`${name}: enter a number.`);
    }
    if (values.Time < 0) throw new Error("Time: must be greater than or equal to 0.");
    if (values.Amount < 0) throw new Error("Amount: must be greater than or equal to 0.");
  }

  /* ---------------------------------------------------------------- modes */

  async function scoreOne(values) {
    validate(values);
    if (state.mode === "local") return scoreLocally(values);
    const response = await fetch("predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(values),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(apiError(body, "The API rejected this transaction."));
    return body.fraud_probability;
  }

  async function scoreMany(rows) {
    if (state.mode === "local") return rows.map(scoreLocally);
    const response = await fetch("predict/batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ transactions: rows }),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(apiError(body, "Batch scoring failed."));
    return body.predictions.map((p) => p.fraud_probability);
  }

  /* ----------------------------------------------------------- formatting */

  function percent(probability) {
    const value = probability * 100;
    if (value >= 10) return `${value.toFixed(1)}%`;
    if (value >= 1) return `${value.toFixed(2)}%`;
    if (value >= 0.01) return `${value.toFixed(3)}%`;
    // Two significant digits below 0.01%, so a 0.001% score stays visibly
    // different from a 0.0054% one rather than collapsing to "<0.01%".
    return value > 0 ? `${Number(value.toPrecision(2))}%` : "0%";
  }

  const trim = (value, places = 4) =>
    Number.parseFloat(value.toFixed(places)).toString();

  function clockTime(seconds) {
    const hours = Math.floor((seconds % 86400) / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    return `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}`;
  }

  /* --------------------------------------------------------------- fields */

  function buildField(name, options = {}) {
    const spec = BUNDLE.ranges[name];
    const wrapper = document.createElement("div");
    wrapper.className = "field";
    wrapper.dataset.name = name;

    const top = document.createElement("div");
    top.className = "field-top";
    const label = document.createElement("label");
    label.htmlFor = `f-${name}`;
    label.textContent = options.title || name;
    top.append(label);

    const unit = document.createElement("span");
    unit.className = "unit";
    top.append(unit);

    const number = document.createElement("input");
    number.type = "number";
    number.id = `f-${name}`;
    number.step = options.step || "any";
    if (options.min !== undefined) number.min = options.min;

    const range = document.createElement("input");
    range.type = "range";
    range.min = spec.min;
    range.max = spec.max;
    range.step = options.step || (spec.max - spec.min) / 1000;
    range.tabIndex = -1;
    range.setAttribute("aria-label", `${name} slider`);

    wrapper.append(top, number, range);
    state.fields.set(name, { wrapper, number, range, unit, describe: options.describe });
    return wrapper;
  }

  function renderFieldValue(name) {
    const field = state.fields.get(name);
    const spec = BUNDLE.ranges[name];
    const value = state.values[name];

    if (document.activeElement !== field.number) field.number.value = trim(value, 6);

    // The default bounds cover the 0.1st–99.9th percentile, which keeps the
    // slider usable — but real transactions live outside it, so widen rather
    // than let the thumb sit at the end showing a value that is not the one
    // being scored.  Recomputed from the base each time so it narrows back.
    field.range.min = Math.min(spec.min, value);
    field.range.max = Math.max(spec.max, value);
    field.range.value = value;

    if (field.describe) field.unit.textContent = field.describe(value);
    field.wrapper.classList.toggle("changed", Math.abs(value - spec.median) > 1e-9);
  }

  function setValue(name, value, { fromExample = false } = {}) {
    if (!Number.isFinite(value)) return;
    state.values[name] = value;
    renderFieldValue(name);
    if (!fromExample) clearExampleSelection();
  }

  function buildFields() {
    dom.primaryFields.append(
      buildField("Time", {
        title: "Time",
        step: "1",
        min: 0,
        describe: (v) => `${clockTime(v)} · ${isNight(v) ? "night" : "day"}`,
      }),
      buildField("Amount", {
        title: "Amount",
        step: "0.01",
        min: 0,
        describe: (v) => `€${v.toFixed(2)}`,
      })
    );
    V_NAMES.forEach((name) => dom.vFields.append(buildField(name)));

    state.fields.forEach((field, name) => {
      field.number.addEventListener("input", () => {
        const parsed = Number.parseFloat(field.number.value);
        if (Number.isFinite(parsed)) setValue(name, parsed);
        schedule();
      });
      field.range.addEventListener("input", () => {
        setValue(name, Number.parseFloat(field.range.value));
        schedule();
      });
    });
  }

  /* ------------------------------------------------------------- examples */

  function clearExampleSelection() {
    if (!state.activeExample) return;
    state.activeExample = null;
    dom.examples.querySelectorAll(".example").forEach((node) =>
      node.setAttribute("aria-pressed", "false")
    );
    dom.truth.hidden = true;
  }

  function applyExample(example, button) {
    INPUT_NAMES.forEach((name) => setValue(name, example.values[name], { fromExample: true }));
    state.activeExample = example;

    dom.examples.querySelectorAll(".example").forEach((node) =>
      node.setAttribute("aria-pressed", String(node === button))
    );

    dom.truth.hidden = false;
    dom.truthValue.textContent = example.actual === 1 ? "Fraudulent" : "Genuine";
    dom.truthValue.dataset.tone = example.actual === 1 ? "alert" : "safe";
    schedule();
  }

  function buildExamples() {
    if (!BUNDLE.examples.length) {
      dom.examples.innerHTML = '<p class="impact-empty">No examples were exported.</p>';
      return;
    }
    BUNDLE.examples.forEach((example) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "example";
      button.setAttribute("aria-pressed", "false");
      button.innerHTML = `
        <span class="example-top">
          <span class="example-name"></span>
          <span class="pill" data-tone="${example.actual === 1 ? "alert" : "safe"}">${
            example.actual === 1 ? "fraud" : "genuine"
          }</span>
        </span>
        <span class="example-blurb"></span>
        <span class="example-score">scores ${percent(example.expected)}</span>`;
      button.querySelector(".example-name").textContent = example.label;
      button.querySelector(".example-blurb").textContent = example.blurb;
      button.addEventListener("click", () => applyExample(example, button));
      state.exampleButtons.set(example.id, button);
      dom.examples.append(button);
    });
  }

  /* --------------------------------------------------------------- render */

  function toneFor(probability) {
    if (probability >= state.threshold) return "alert";
    if (probability >= state.threshold / 2) return "watch";
    return "safe";
  }

  function renderGauge() {
    const probability = state.probability;
    dom.gaugeTick.style.transform = `rotate(${state.threshold * 180 - 90}deg)`;

    if (probability === null) {
      dom.gaugeFill.style.strokeDashoffset = GAUGE_LENGTH;
      dom.score.textContent = "—";
      return;
    }
    const tone = toneFor(probability);
    dom.gaugeFill.style.strokeDashoffset = GAUGE_LENGTH * (1 - probability);
    dom.gaugeFill.style.stroke = `var(--${tone})`;
    dom.score.textContent = percent(probability);
    dom.score.style.color = `var(--${tone})`;
  }

  function renderVerdict() {
    const probability = state.probability;
    if (probability === null) return;
    const tone = toneFor(probability);
    const copy = {
      alert: ["Flag for review", "Above the decision threshold — hold the payment and verify."],
      watch: ["Cleared, but not clean", "Under the threshold, yet far above a routine transaction."],
      safe: ["Approve", "Comfortably below the threshold. This looks like ordinary traffic."],
    }[tone];

    dom.verdict.dataset.state = tone;
    dom.verdictTitle.textContent = copy[0];
    dom.verdictNote.textContent = `${copy[1]} Scored ${percent(probability)} against a ${percent(
      state.threshold
    )} threshold.`;
  }

  function renderDerived() {
    const p = BUNDLE.preprocessing;
    const { Time: time, Amount: amount } = state.values;

    const rows = [
      ["hour_of_day", String(hourOf(time))],
      ["is_night", isNight(time) ? "1 — yes" : "0 — no"],
      ["log_amount", trim(Math.log1p(amount), 3)],
      ["amount_zscore", trim((amount - p.amountMean) / p.amountStd, 3)],
      ["high_amount_night", isHighAmountNight(time, amount) ? "1 — yes" : "0 — no"],
    ];

    dom.derivedList.replaceChildren(
      ...rows.flatMap(([name, value]) => {
        const dt = document.createElement("dt");
        dt.textContent = name;
        const dd = document.createElement("dd");
        dd.textContent = value;
        return [dt, dd];
      })
    );
  }

  function renderImpact(impacts) {
    if (!impacts.length) {
      dom.impactList.innerHTML = '<p class="impact-empty">Every input is already at its median.</p>';
      return;
    }
    const largest = Math.max(...impacts.map((item) => Math.abs(item.delta)));

    dom.impactList.replaceChildren(
      ...impacts.map(({ name, delta }) => {
        const row = document.createElement("div");
        row.className = "impact-row";

        const label = document.createElement("span");
        label.className = "impact-name";
        label.textContent = name;

        const track = document.createElement("div");
        track.className = "impact-track";
        const bar = document.createElement("div");
        bar.className = "impact-bar";
        bar.dataset.dir = delta >= 0 ? "up" : "down";
        const width = (Math.abs(delta) / largest) * 50;
        bar.style.width = `${width}%`;
        bar.style.left = delta >= 0 ? "50%" : `${50 - width}%`;
        track.append(bar);

        const value = document.createElement("span");
        value.className = "impact-value";
        value.textContent = `${delta >= 0 ? "+" : "−"}${percent(Math.abs(delta))}`;

        row.append(label, track, value);
        return row;
      })
    );
  }

  /* ----------------------------------------------------------- evaluation */

  /**
   * Rank inputs by how much the score moves when one of them is replaced by its
   * dataset median.  It is a one-at-a-time sensitivity, not a SHAP value — but
   * it is computed against the same model, so the direction is real.
   */
  async function computeImpacts(probability) {
    const movable = INPUT_NAMES.filter(
      (name) => Math.abs(state.values[name] - BUNDLE.ranges[name].median) > 1e-9
    );
    if (!movable.length) return [];

    const rows = movable.map((name) => ({
      ...state.values,
      [name]: BUNDLE.ranges[name].median,
    }));
    const scores = await scoreMany(rows);

    return movable
      .map((name, i) => ({ name, delta: probability - scores[i] }))
      .filter((item) => Math.abs(item.delta) > 1e-6)
      .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))
      .slice(0, IMPACT_ROWS);
  }

  async function evaluate() {
    const token = (state.requestToken += 1);
    renderDerived();

    try {
      const probability = await scoreOne(state.values);
      if (token !== state.requestToken) return;

      state.probability = probability;
      renderGauge();
      renderVerdict();

      const impacts = await computeImpacts(probability);
      if (token === state.requestToken) renderImpact(impacts);
    } catch (error) {
      if (token !== state.requestToken) return;
      state.probability = null;
      renderGauge();
      dom.verdict.dataset.state = "idle";
      dom.verdictTitle.textContent = "Could not score this transaction";
      dom.verdictNote.textContent = error.message;
      dom.impactList.replaceChildren();
    }
  }

  let pending = 0;
  function schedule() {
    clearTimeout(pending);
    pending = setTimeout(evaluate, state.mode === "api" ? 220 : 60);
  }

  /* ------------------------------------------------------------ csv batch */

  async function submitCsv(event) {
    event.preventDefault();
    const button = dom.csvForm.querySelector("button");
    button.disabled = true;
    dom.csvResult.hidden = false;
    dom.csvResult.dataset.tone = "";
    dom.csvResult.textContent = "Scoring…";

    try {
      const response = await fetch("predict/csv", {
        method: "POST",
        body: new FormData(dom.csvForm),
      });
      const body = await response.json();
      if (!response.ok) throw new Error(apiError(body, "The file could not be scored."));

      const flagged = body.predictions.filter((p) => p.is_fraud).length;
      const highest = Math.max(...body.predictions.map((p) => p.fraud_probability));
      dom.csvResult.textContent =
        `${body.count} transaction${body.count === 1 ? "" : "s"} scored — ` +
        `${flagged} above the server threshold of ${percent(body.predictions[0].threshold)}. ` +
        `Highest score in the file: ${percent(highest)}.`;
    } catch (error) {
      dom.csvResult.dataset.tone = "alert";
      dom.csvResult.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  }

  /* ----------------------------------------------------------------- boot */

  function resetToMedian() {
    INPUT_NAMES.forEach((name) => setValue(name, BUNDLE.ranges[name].median, { fromExample: true }));
    clearExampleSelection();
    schedule();
  }

  async function detectMode() {
    try {
      const response = await fetch("health", { method: "GET" });
      if (!response.ok) throw new Error("unavailable");
      const body = await response.json();
      if (body.model_loaded) {
        state.mode = "api";
        dom.modeBadge.dataset.state = "api";
        dom.modeBadge.textContent = "Scoring through the live API";
        dom.batchPanel.hidden = false;
        dom.csvForm.addEventListener("submit", submitCsv);
        return;
      }
    } catch {
      /* No backend — the exported trees below are the fallback, and the norm
         for the published GitHub Pages demo. */
    }
    state.mode = "local";
    dom.modeBadge.dataset.state = "local";
    dom.modeBadge.textContent = "Running in your browser";
  }

  function fail(message) {
    dom.modeBadge.dataset.state = "error";
    dom.modeBadge.textContent = "Model unavailable";
    dom.verdictTitle.textContent = "Model bundle missing";
    dom.verdictNote.textContent = message;
  }

  async function start() {
    if (!BUNDLE) {
      fail("Run `python scripts/export_web_model.py` to generate docs/model.js.");
      return;
    }

    dom.modelBadge.textContent = `${BUNDLE.meta.trees} trees · ${BUNDLE.meta.rows.toLocaleString()} transactions · ${(
      BUNDLE.meta.fraudRate * 100
    ).toFixed(3)}% fraud`;

    INPUT_NAMES.forEach((name) => {
      state.values[name] = BUNDLE.ranges[name].median;
    });

    buildExamples();
    buildFields();
    INPUT_NAMES.forEach(renderFieldValue);

    dom.threshold.addEventListener("input", () => {
      state.threshold = Number(dom.threshold.value) / 100;
      dom.thresholdOut.textContent = `${dom.threshold.value}%`;
      renderGauge();
      renderVerdict();
    });
    dom.reset.addEventListener("click", resetToMedian);

    await detectMode();

    // Open on a caught fraud: it is the most legible starting point, and it
    // makes the gauge and the impact bars meaningful before anyone clicks.
    const opener = BUNDLE.examples.find((item) => item.id === "fraud-caught") || BUNDLE.examples[0];
    if (opener) applyExample(opener, state.exampleButtons.get(opener.id));
    else schedule();
  }

  start();
})();
