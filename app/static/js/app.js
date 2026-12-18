/* Windcast front-end: fetches the API and drives every section. */
(function () {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const api = (p, opt) => fetch(p, opt).then((r) => { if (!r.ok) throw new Error(`${p}: ${r.status}`); return r.json(); });
  const nf0 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
  const nf1 = new Intl.NumberFormat("en-US", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
  const kw = (v) => `${nf0.format(v)} kW`;
  const pct = (v, d = 1) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(d)}%`;
  const toMs = (s) => new Date(s).getTime();
  const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const HLABEL = { 10: "10 min", 30: "30 min", 60: "1 h", 120: "2 h", 360: "6 h" };

  /* ----------------------------------------------------------- reveal on scroll */
  const io = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.12 });
  $$(".reveal").forEach((n) => io.observe(n));

  /* ------------------------------------------------------------ range fill */
  const fill = (inp) => inp.style.setProperty("--fill", `${((inp.value - inp.min) / (inp.max - inp.min)) * 100}%`);
  $$("input[type=range]").forEach((i) => { fill(i); i.addEventListener("input", () => fill(i)); });

  /* ------------------------------------------------------------ rotors */
  const rotorState = { hero: { el: $("#hero-rotor"), cx: 200, cy: 162, ws: 9, a: 0 }, sim: { el: $("#sim-rotor"), cx: 60, cy: 44, ws: 9, a: 0 } };
  const rpm = (ws) => (ws < 3 || ws >= 25 ? 0.6 : Math.min(16, 6 + (ws - 3) * 1.1)); // 0.6 rpm idling
  let last = performance.now();
  function spin(now) {
    const dt = Math.min(0.05, (now - last) / 1000); last = now;
    for (const r of Object.values(rotorState)) {
      if (!r.el) continue;
      r.a = (r.a + rpm(r.ws) * 6 * 2.2 * dt) % 360; // visually sped-up ×2.2
      r.el.setAttribute("transform", `rotate(${r.a.toFixed(2)} ${r.cx} ${r.cy})`);
    }
    requestAnimationFrame(spin);
  }
  if (!reduceMotion) requestAnimationFrame(spin);

  /* ------------------------------------------------------------ count-up */
  function countUp(node, to, fmt) {
    if (reduceMotion) { node.textContent = fmt(to); return; }
    const t0 = performance.now(), dur = 1400;
    const step = (t) => { const k = Math.max(0, Math.min(1, (t - t0) / dur)), e = 1 - Math.pow(1 - k, 3); node.textContent = fmt(to * e); if (k < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
    setTimeout(() => { node.textContent = fmt(to); }, dur + 200); // land on the exact value even if rAF is throttled
  }

  /* ------------------------------------------------------------ resize */
  const renderers = [];
  const onResize = debounce(() => renderers.forEach((f) => f()), 150);
  addEventListener("resize", onResize);
  const register = (f) => { renderers.push(f); f(); };

  /* =========================================================== SUMMARY-DRIVEN */
  api("/api/summary").then((S) => {
    const tuned = S.holdout["Random Forest (tuned)"];
    const cvT = S.cv.benchmark["Random Forest (tuned)"];
    const h1 = S.horizons.find((h) => h.minutes === 60);
    const heroIO = new IntersectionObserver((es) => {
      if (!es[0].isIntersecting) return; heroIO.disconnect();
      countUp($("[data-bind=r2]"), tuned.r2, (v) => v.toFixed(3));
      countUp($("[data-bind=cvr2]"), cvT.r2_mean, (v) => v.toFixed(3));
      countUp($("[data-bind=skill1h]"), h1.rf.skill_vs_persistence_pct, (v) => `${v.toFixed(1)}%`);
    });
    heroIO.observe($("#hero-stats"));
    $$("[data-bind=records]").forEach((n) => (n.textContent = nf0.format(S.dataset.records)));
    $$("[data-bind=features]").forEach((n) => (n.textContent = S.features.length));

    benchmark(S); tss(S); holdoutTable(S); importance(S); wsErrors(S); featureChips(S); horizons(S); monthly(S);
  }).catch((e) => console.error(e));

  /* ---------------------------------------------------------- benchmark */
  function benchmark(S) {
    let metric = "rmse";
    const B = S.cv.benchmark;
    const names = Object.keys(B);
    const titles = { rmse: "Error (RMSE, kW) — lower is better", r2: "R² — higher is better", skill: "RMSE reduction vs. persistence (%)" };
    const draw = () => {
      let items = names.map((n) => {
        const b = B[n], base = b.kind === "baseline";
        const v = metric === "rmse" ? b.rmse_mean : metric === "r2" ? b.r2_mean : b.skill_vs_persistence_pct_mean;
        const sd = metric === "rmse" ? b.rmse_std : metric === "r2" ? b.r2_std : b.skill_vs_persistence_pct_std;
        return { label: n, sub: base ? "baseline" : n.includes("tuned") ? "selected model" : "", value: v, sd, strong: n.includes("tuned"), base,
                 color: base ? "--series-base" : "--series-1", b };
      });
      if (metric === "skill") items = items.filter((d) => !d.base);
      items.sort((a, b) => (metric === "rmse" ? a.value - b.value : b.value - a.value));
      const fmt = metric === "rmse" ? (v) => nf1.format(v) : metric === "r2" ? (v) => v.toFixed(4) : (v) => `${v.toFixed(2)}%`;
      Viz.hbar($("#bench-chart"), {
        items, format: fmt, tickFormat: metric === "r2" ? (v) => v.toFixed(1) : metric === "rmse" ? (v) => nf0.format(v) : (v) => `${v}%`,
        labelWidth: 190, rowHeight: 44, ariaLabel: "Model benchmark",
        tipRows: (d) => [
          { color: Viz.cssVar($("#bench-chart"), d.base ? "--series-base" : "--series-1"), shape: "box", value: fmt(d.value), name: "mean of 5 folds" },
          { color: "transparent", value: `± ${fmt(d.sd).replace("+", "")}`, name: "std across folds" },
          ...d.b.folds.map((f) => ({ color: "transparent", value: metric === "rmse" ? nf1.format(f.rmse) : metric === "r2" ? f.r2.toFixed(4) : `${f.skill_vs_persistence_pct.toFixed(2)}%`, name: `fold ${f.fold} (${nf0.format(f.n_train)} train rows)` })),
        ],
      });
      $("#bench-title").textContent = titles[metric];
    };
    $$("#bench-metric button").forEach((b) => b.addEventListener("click", () => {
      $$("#bench-metric button").forEach((x) => x.classList.toggle("on", x === b)); metric = b.dataset.m; draw();
    }));
    register(draw);
    const foot = $("#bench-chart").parentElement.querySelector(".footnote");
    foot.textContent = "Bars show the mean across the 5 folds; hover a bar for each fold. Gray bars are naive baselines. Differences are small at 10 minutes because the turbine’s output barely changes in that time. See the horizon section for where models separate.";
  }

  function tss(S) {
    const folds = S.cv.benchmark["Random Forest (tuned)"].folds;
    const trainTotal = S.dataset.train_rows, total = trainTotal + S.dataset.test_rows;
    const host = $("#tss"); host.replaceChildren();
    folds.forEach((f) => {
      const row = document.createElement("div"); row.className = "tss-row";
      const lab = document.createElement("span"); lab.className = "lab"; lab.textContent = `Fold ${f.fold}`;
      const bar = document.createElement("div"); bar.className = "tss-bar";
      const seg = (cls, n) => { const i = document.createElement("i"); i.className = cls; i.style.flex = `${n} 0 0`; bar.appendChild(i); };
      const gap = S.cv.gap * 6; // exaggerate the 1-h gap so it is visible
      seg("train", f.n_train); seg("gap", gap); seg("val", f.n_val);
      const rest = trainTotal - f.n_train - S.cv.gap - f.n_val; if (rest > 0) seg("none", rest);
      seg("test", S.dataset.test_rows);
      row.append(lab, bar); host.appendChild(row);
    });
    const dl = $("#best-params"); dl.replaceChildren();
    const P = S.tuning.best_params;
    const show = { n_estimators: "trees", max_depth: "max depth", min_samples_leaf: "min leaf", max_features: "max features", max_samples: "bootstrap frac." };
    for (const k in show) {
      const d = document.createElement("div"); const dt = document.createElement("dt"); dt.textContent = k; const dd = document.createElement("dd");
      dd.textContent = P[k] === null ? "None" : P[k]; d.append(dt, dd); dl.appendChild(d);
    }
    const d = document.createElement("div"); const dt = document.createElement("dt"); dt.textContent = "target"; const dd = document.createElement("dd"); dd.textContent = "ΔP"; d.append(dt, dd); dl.appendChild(d);
    $("#tuning-note").textContent = `Randomised search over ${S.tuning.n_iter} configurations × ${S.cv.n_splits} folds, scored by RMSE. The forest learns the change in power (ΔP) over the horizon and adds it to the current output, so trees focus on ramps instead of re-learning the level.`;
  }

  function holdoutTable(S) {
    const t = $("#holdout-table"); t.replaceChildren();
    const head = t.createTHead().insertRow();
    ["Model", "R²", "RMSE (kW)", "MAE (kW)", "nRMSE", "vs. persistence"].forEach((h) => { const th = document.createElement("th"); th.textContent = h; head.appendChild(th); });
    const body = t.createTBody();
    const order = ["Persistence", "Theoretical power curve", "Ridge Regression", "K-Nearest Neighbours", "MLP Neural Network", "Gradient Boosting", "Random Forest", "Random Forest (tuned)"];
    for (const n of order) {
      const m = S.holdout[n]; if (!m) continue;
      const r = body.insertRow();
      if (n.includes("tuned")) r.className = "best";
      if (n === "Persistence" || n.startsWith("Theoretical")) r.className = "baseline";
      const sk = m.skill_vs_persistence_pct;
      [n, m.r2.toFixed(4), nf1.format(m.rmse), nf1.format(m.mae), `${m.nrmse_pct.toFixed(2)}%`, n === "Persistence" ? "—" : pct(sk)].forEach((v, i) => {
        const c = r.insertCell(); c.textContent = v; if (i === 5 && n !== "Persistence") c.className = sk >= 0 ? "pos" : "neg";
      });
    }
  }

  function importance(S) {
    const items = S.importance.slice(0, 10).map((d) => ({ label: d.label, sub: d.group, value: Math.max(0, d.permutation_rmse_increase), d }));
    register(() => Viz.hbar($("#imp-chart"), {
      items, format: (v) => nf1.format(v), tickFormat: (v) => nf0.format(v), labelWidth: 180, rowHeight: 42, ariaLabel: "Permutation importance",
      tipRows: (it) => [
        { color: Viz.cssVar($("#imp-chart"), "--series-1"), shape: "box", value: `+${nf1.format(it.d.permutation_rmse_increase)} kW`, name: "RMSE when shuffled" },
        { color: "transparent", value: `${(it.d.impurity * 100).toFixed(1)}%`, name: "impurity importance" },
      ],
    }));
  }

  function wsErrors(S) {
    const E = S.error_by_wind_speed;
    Viz.legend($("#ws-legend"), [{ name: "Random Forest", color: Viz.cssVar($("#ws-chart"), "--series-1"), shape: "box" }, { name: "Persistence", color: Viz.cssVar($("#ws-chart"), "--series-2"), shape: "box" }]);
    register(() => Viz.columns($("#ws-chart"), {
      categories: E.map((e) => e.bin), height: 300, yLabel: "RMSE, kW", yFormat: (v) => nf0.format(v), tipFormat: (v) => `${nf1.format(v)} kW`,
      tipTitle: (c) => `Wind ${c} m/s · ${nf0.format(E.find((e) => e.bin === c).n)} forecasts`,
      series: [{ name: "Random Forest", color: "--series-1", values: E.map((e) => e.rmse_rf) }, { name: "Persistence", color: "--series-2", values: E.map((e) => e.rmse_persistence) }],
    }));
  }

  function featureChips(S) {
    const host = $("#feature-chips"); host.replaceChildren();
    const groups = {};
    S.features.forEach((f) => (groups[f.group] ||= []).push(f));
    for (const g of ["Power history", "Rolling window", "Wind", "Calendar"]) {
      if (!groups[g]) continue;
      const box = document.createElement("div"); box.className = "fgroup";
      const h = document.createElement("h4"); h.textContent = g; const c = document.createElement("span"); c.textContent = groups[g].length; h.appendChild(c);
      const ul = document.createElement("ul");
      for (const f of groups[g]) { const li = document.createElement("li"); li.textContent = f.label; const code = document.createElement("code"); code.textContent = f.name; li.appendChild(code); ul.appendChild(li); }
      box.append(h, ul); host.appendChild(box);
    }
  }

  function horizons(S) {
    const H = S.horizons, xs = H.map((_, i) => i);
    const host = $("#hz-chart");
    const series = [
      { name: "With wind forecast (upper bound)", key: "with_wind_forecast", color: "--series-3" },
      { name: "Random Forest", key: "rf", color: "--series-1" },
      { name: "Persistence", key: "persistence", color: "--series-2" },
    ];
    Viz.legend($("#hz-legend"), series.map((s) => ({ name: s.name, color: Viz.cssVar(host, s.color) })));
    const ymin = Math.floor(Math.min(...H.map((h) => h.persistence.r2)) * 10) / 10;
    register(() => {
      const layers = [];
      for (const s of series) {
        const ys = H.map((h) => h[s.key].r2);
        layers.push({ type: "line", name: s.name, x: xs, y: ys, color: s.color, width: 2 });
        layers.push({ type: "dots", x: xs, y: ys, color: s.color, r: 4.5, hover: false });
      }
      const lastI = xs.length - 1;
      Viz.xy(host, {
        height: 380, layers, xTicks: xs, xFormat: (i) => HLABEL[H[i]?.minutes] || "", yMin: Math.max(0, ymin - 0.05), yMax: 1,
        yFormat: (v) => v.toFixed(1), tipFormat: (v) => v.toFixed(3), tipTitle: (i) => `${HLABEL[H[i].minutes]} ahead`, yLabel: "R²",
        margin: { top: 30, right: 30, left: 44 }, snapPx: 80, ariaLabel: "R squared by forecast horizon",
      });
    });
    const host2 = $("#hz-tiles"); host2.replaceChildren();
    const maxSkill = Math.max(...H.map((h) => h.rf.skill_vs_persistence_pct));
    for (const h of H) {
      const t = document.createElement("div"); t.className = "hz-tile";
      const a = document.createElement("span"); a.className = "h"; a.textContent = HLABEL[h.minutes];
      const bar = document.createElement("div"); bar.className = "bar"; const i = document.createElement("i");
      i.style.width = `${Math.max(2, (h.rf.skill_vs_persistence_pct / maxSkill) * 100)}%`; bar.appendChild(i);
      const s = document.createElement("span"); s.className = "s"; s.textContent = pct(h.rf.skill_vs_persistence_pct);
      const sm = document.createElement("small"); sm.textContent = `R² ${h.rf.r2.toFixed(3)} vs ${h.persistence.r2.toFixed(3)}`; s.appendChild(sm);
      t.append(a, bar, s); host2.appendChild(t);
    }
    const cap = document.createElement("p"); cap.className = "hz-caption"; cap.textContent = "Random Forest RMSE reduction vs. persistence on the hold-out set, by horizon.";
    host2.appendChild(cap);
  }

  function monthly(S) {
    const M = S.monthly;
    const names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
    $("#cf-title").textContent = `${(S.dataset.capacity_factor * 100).toFixed(1)}% average in 2018`;
    register(() => Viz.columns($("#cf-chart"), {
      categories: M.map((m) => names[+m.month.slice(5) - 1].slice(0, 1)), height: 220, yFormat: (v) => `${Math.round(v * 100)}%`,
      tipFormat: (v) => `${(v * 100).toFixed(1)}%`, tipTitle: (c) => c, yMax: Math.max(...M.map((m) => m.capacity_factor)),
      series: [{ name: "capacity factor", color: "--series-1", values: M.map((m) => m.capacity_factor) }],
    }));
    // fix tooltip titles to full month names
    $("#cf-chart").dataset.months = names.join(",");
    const ms = $("#curve-stats"); ms.replaceChildren();
    const add = (v, l) => { const d = document.createElement("div"); const b = document.createElement("b"); b.textContent = v; const s = document.createElement("span"); s.textContent = l; d.append(b, s); ms.appendChild(d); };
    add(`${nf1.format(S.dataset.energy_mwh / 1000)} GWh`, "energy generated in 2018");
    add(`${nf1.format(S.dataset.mean_wind_speed)} m/s`, "mean hub-height wind");
    add(`${nf1.format(S.dataset.downtime_pct)}%`, "readings flagged as downtime");
    add(nf0.format(S.dataset.missing_slots), "missing 10-min slots");
  }

  /* =========================================================== REPLAY */
  const R = { data: null, days: 3, start: 0, playing: false, timer: null, showPersist: false };
  api("/api/timeseries").then((d) => {
    R.data = { ...d, ms: d.t.map(toMs) };
    const sc = $("#replay-scrub"); sc.max = d.t.length - 1; sc.value = 0; fill(sc);
    const ends = $(".scrub-ends").children;
    ends[0].textContent = Viz.fmtDay(new Date(R.data.ms[0])); ends[1].textContent = Viz.fmtDay(new Date(R.data.ms[R.data.ms.length - 1]));
    register(drawReplay);
    initMoment();
  }).catch((e) => console.error(e));

  function drawReplay() {
    const D = R.data; if (!D) return;
    const n = R.days * 144, N = D.t.length;
    R.start = Math.max(0, Math.min(R.start, N - n));
    const a = R.start, b = Math.min(N, a + n);
    const xs = D.ms.slice(a, b);
    const layers = [
      { type: "area", x: xs, y: D.actual.slice(a, b), color: "--series-actual", opacity: 0.05, hover: false },
      { type: "line", name: "Actual output", x: xs, y: D.actual.slice(a, b), color: "--series-actual", width: 2 },
      { type: "line", name: "Random Forest (10-min forecast)", x: xs, y: D.rf.slice(a, b), color: "--series-1", width: 2 },
    ];
    if (R.showPersist) layers.push({ type: "line", name: "Persistence", x: xs, y: D.persistence.slice(a, b), color: "--series-2", width: 1.5 });
    const host = $("#replay-chart");
    Viz.legend($("#replay-legend"), layers.filter((l) => l.name).map((l) => ({ name: l.name, color: Viz.cssVar(host, l.color) })));
    Viz.xy(host, { xType: "time", height: 380, layers, yMin: 0, yMax: 3700, yFormat: (v) => nf0.format(v), tipFormat: kw, yLabel: "kW", snapPx: 30, ariaLabel: "Actual vs forecast power" });
    // window stats
    let se = 0, sp = 0, sum = 0, ss = 0, cnt = 0;
    for (let i = a; i < b; i++) { const y = D.actual[i]; se += (y - D.rf[i]) ** 2; sp += (y - D.persistence[i]) ** 2; sum += y; cnt++; }
    const mean = sum / cnt; for (let i = a; i < b; i++) ss += (D.actual[i] - mean) ** 2;
    $("#rp-rf").innerHTML = `${nf0.format(Math.sqrt(se / cnt))}<small>kW</small>`;
    $("#rp-pe").innerHTML = `${nf0.format(Math.sqrt(sp / cnt))}<small>kW</small>`;
    $("#rp-r2").textContent = ss > 0 ? (1 - se / ss).toFixed(3) : "—";
    $("#rp-mwh").innerHTML = `${nf0.format(sum / 6 / 1000)}<small>MWh</small>`;
    $("#replay-label").textContent = `${Viz.fmtFull(new Date(D.ms[a]))} – ${Viz.fmtFull(new Date(D.ms[b - 1]))}`;
    const sc = $("#replay-scrub"); sc.value = a; fill(sc);
    rotorState.hero.ws = D.wind_speed[b - 1];
  }
  $$("#replay-span button").forEach((b) => b.addEventListener("click", () => {
    $$("#replay-span button").forEach((x) => x.classList.toggle("on", x === b)); R.days = +b.dataset.days; drawReplay();
  }));
  $("#replay-scrub").addEventListener("input", (e) => { R.start = +e.target.value; drawReplay(); });
  $("#replay-persist").addEventListener("change", (e) => { R.showPersist = e.target.checked; drawReplay(); });
  $("#replay-play").addEventListener("click", () => {
    const btn = $("#replay-play");
    R.playing = !R.playing; btn.classList.toggle("playing", R.playing); btn.querySelector("span").textContent = R.playing ? "Pause" : "Play";
    btn.setAttribute("aria-label", R.playing ? "Pause replay" : "Play replay");
    clearInterval(R.timer);
    if (R.playing) R.timer = setInterval(() => {
      const N = R.data.t.length, n = R.days * 144;
      R.start += Math.max(2, Math.round(R.days * 2)); if (R.start > N - n) R.start = 0; drawReplay();
    }, 70);
  });

  /* =========================================================== ANY MOMENT */
  let momentOrigins = [];
  function initMoment() {
    // valid origins: every hold-out point whose 6-h future is inside the data
    momentOrigins = R.data.ms.map((t) => t - 10 * 60e3).filter((t, i, a) => t + 6 * 3600e3 <= a[a.length - 1]);
    const sc = $("#moment-scrub"); sc.max = momentOrigins.length - 1;
    // open on an interesting moment: the steepest 2-hour ramp-up in the hold-out
    const D = R.data; let best = 0, bi = 0;
    for (let i = 0; i + 12 < D.actual.length; i += 3) { const d = D.actual[i + 12] - D.actual[i]; if (d > best && D.actual[i] > 200) { best = d; bi = i; } }
    bi = Math.max(0, bi - 3);
    sc.value = Math.min(bi, momentOrigins.length - 1); fill(sc);
    loadMoment();
  }
  const isoLocal = (ms) => { const d = new Date(ms); const p = (n) => String(n).padStart(2, "0"); return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`; };
  let momentData = null;
  const loadMoment = debounce(() => {
    const t = momentOrigins[+$("#moment-scrub").value];
    $("#moment-chart").classList.add("loading");
    api(`/api/forecast?origin=${encodeURIComponent(isoLocal(t))}`).then((d) => { momentData = d; drawMoment(); })
      .catch(() => { $("#moment-origin").textContent = "No forecast here"; $("#moment-now").textContent = "This moment sits right after a data gap. Move the slider a little."; })
      .finally(() => $("#moment-chart").classList.remove("loading"));
  }, 90);
  $("#moment-scrub").addEventListener("input", loadMoment);
  $("#moment-random").addEventListener("click", () => { const sc = $("#moment-scrub"); sc.value = Math.floor(Math.random() * momentOrigins.length); fill(sc); loadMoment(); });

  function drawMoment() {
    const d = momentData; if (!d) return;
    const o = toMs(d.origin);
    const hx = d.history.t.map(toMs), fx = d.future.t.map(toMs);
    const fcX = [o, ...d.forecasts.map((f) => toMs(f.target_time))];
    const fcY = [d.now.power, ...d.forecasts.map((f) => f.power)];
    const lo = [d.now.power, ...d.forecasts.map((f) => f.interval ? f.interval.lo : f.power)];
    const hi = [d.now.power, ...d.forecasts.map((f) => f.interval ? f.interval.hi : f.power)];
    const host = $("#moment-chart");
    const layers = [
      { type: "band", x: fcX, lo, hi, color: "--series-1", opacity: 0.13 },
      { type: "line", name: "Observed before", x: hx, y: d.history.power, color: "--series-actual", width: 2 },
      { type: "line", name: "What actually happened", x: fx, y: d.future.power, color: "--series-actual", width: 2, opacity: 0.35 },
      { type: "line", name: "Forecast", x: fcX, y: fcY, color: "--series-1", width: 2 },
      { type: "dots", x: fcX.slice(1), y: fcY.slice(1), color: "--series-1", r: 5, hover: false },
    ];
    Viz.legend($("#moment-legend"), [
      { name: "Observed", color: Viz.cssVar(host, "--series-actual") },
      { name: "What actually happened", color: "rgba(127,127,127,.55)" },
      { name: "Forecast", color: Viz.cssVar(host, "--series-1") },
      { name: "90% interval", color: Viz.cssVar(host, "--series-1"), shape: "band" },
    ]);
    Viz.xy(host, { xType: "time", height: 400, layers, yMin: 0, yMax: 3700, yFormat: (v) => nf0.format(v), tipFormat: kw, yLabel: "kW", snapPx: 30,
      annotations: [{ type: "vline", x: o, label: "Forecast issued", color: "--viz-axis" }], ariaLabel: "Forecast from selected moment" });
    $("#moment-origin").textContent = Viz.fmtFull(new Date(o));
    $("#moment-now").textContent = `Output ${kw(d.now.power)} · wind ${d.now.wind_speed.toFixed(1)} m/s`;
    const ol = $("#moment-rows"); ol.replaceChildren();
    for (const f of d.forecasts) {
      const li = document.createElement("li");
      const h = document.createElement("span"); h.className = "h"; h.textContent = `+${HLABEL[f.minutes]}`;
      const v = document.createElement("span"); v.className = "v"; v.textContent = nf0.format(f.power);
      const sm = document.createElement("small"); sm.textContent = f.interval ? `${nf0.format(f.interval.lo)}–${nf0.format(f.interval.hi)}` : "kW"; v.appendChild(sm);
      const a = document.createElement("span"); a.className = "a";
      const b = document.createElement("b"); b.textContent = f.actual == null ? "n/a" : nf0.format(f.actual);
      a.append(b, document.createTextNode(f.actual == null ? "" : `error ${f.power - f.actual >= 0 ? "+" : "−"}${nf0.format(Math.abs(f.power - f.actual))}`));
      li.append(h, v, a); ol.appendChild(li);
    }
  }
  renderers.push(drawMoment);

  /* =========================================================== POWER CURVE + SIM */
  let curveTable = null;
  api("/api/power-curve").then((P) => {
    curveTable = P.theoretical;
    const nx = [], ny = [], dx = [], dy = [];
    P.points.wind_speed.forEach((w, i) => (P.points.downtime[i] ? (dx.push(w), dy.push(P.points.power[i])) : (nx.push(w), ny.push(P.points.power[i]))));
    const host = $("#pc-chart");
    Viz.legend($("#pc-legend"), [
      { name: "SCADA reading", color: Viz.cssVar(host, "--series-1"), shape: "dot" },
      { name: "Downtime / curtailed", color: Viz.cssVar(host, "--status-critical"), shape: "dot" },
      { name: "Manufacturer curve", color: Viz.cssVar(host, "--series-actual") },
      { name: "Observed median", color: Viz.cssVar(host, "--series-2") },
    ]);
    register(() => Viz.xy(host, {
      height: 420, xMin: 0, xMax: 25, yMin: 0, yMax: 3700, yFormat: (v) => nf0.format(v), xFormat: (v) => `${v}`, xLabel: "wind speed, m/s", yLabel: "kW",
      ariaLabel: "Power curve scatter",
      layers: [
        { type: "scatter", name: "SCADA reading", x: nx, y: ny, color: "--series-1", r: 2, opacity: 0.28 },
        { type: "scatter", name: "Downtime / curtailed", x: dx, y: dy, color: "--status-critical", r: 2.5, opacity: 0.75 },
        { type: "line", name: "Manufacturer curve", x: P.theoretical.wind_speed, y: P.theoretical.power, color: "--series-actual", width: 2, hover: false },
        { type: "line", name: "Observed median", x: P.empirical.wind_speed, y: P.empirical.power, color: "--series-2", width: 2, hover: false },
      ],
      tipTitle: (x, L) => L.name, tipRows: (L, i) => [{ color: Viz.cssVar(host, L.color), shape: "dot", value: kw(L.y[i]), name: `at ${L.x[i].toFixed(1)} m/s` }],
    }));
    simulate();
  }).catch((e) => console.error(e));

  const theo = (ws) => {
    const T = curveTable; if (!T || ws >= 25) return 0;
    const xs = T.wind_speed, ys = T.power;
    if (ws <= xs[0]) return 0; if (ws >= xs[xs.length - 1]) return ys[ys.length - 1];
    let i = 1; while (xs[i] < ws) i++;
    return ys[i - 1] + (ys[i] - ys[i - 1]) * (ws - xs[i - 1]) / (xs[i] - xs[i - 1]);
  };
  const sim = { ws: $("#s-ws"), ramp: $("#s-ramp"), dir: $("#s-dir"), hour: $("#s-hour"), avail: $("#s-avail") };
  const outs = () => {
    $("#o-ws").textContent = `${(+sim.ws.value).toFixed(1)} m/s`;
    $("#o-ramp").textContent = `${+sim.ramp.value >= 0 ? "+" : "−"}${Math.abs(+sim.ramp.value).toFixed(1)} m/s`;
    $("#o-dir").textContent = `${sim.dir.value}°`;
    $("#o-hour").textContent = `${String(sim.hour.value).padStart(2, "0")}:00`;
    $("#o-avail").textContent = `${sim.avail.value}%`;
  };
  const simulate = debounce(() => {
    if (!curveTable) return;
    outs();
    const ws = +sim.ws.value, ramp = +sim.ramp.value, av = +sim.avail.value / 100, dir = +sim.dir.value, hr = +sim.hour.value;
    const now = new Date(2018, 11, 1, hr, 0).getTime();
    const history = [];
    for (let i = 0; i <= 36; i++) {
      const k = 36 - i; // steps before now
      const w = Math.max(0, k <= 6 ? ws - ramp * (k / 6) : ws - ramp);
      history.push({ timestamp: isoLocal(now - k * 600e3), wind_speed: +w.toFixed(3), wind_direction: dir, power: +Math.min(3618, theo(w) * av).toFixed(1) });
    }
    rotorState.sim.ws = av > 0 ? ws : 0;
    api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ history }) }).then((r) => {
      const f0 = r.forecasts[0];
      $("#sim-main").textContent = nf0.format(f0.power);
      $("#sim-int").textContent = f0.interval ? `90% interval ${nf0.format(f0.interval.lo)} – ${nf0.format(f0.interval.hi)} kW` : "";
      const host = $("#sim-hz"); host.replaceChildren();
      for (const f of r.forecasts) {
        const row = document.createElement("div"); row.className = "sim-row";
        const h = document.createElement("span"); h.className = "h"; h.textContent = `+${HLABEL[f.minutes]}`;
        const tr = document.createElement("div"); tr.className = "track";
        if (f.interval) { const b = document.createElement("i"); b.className = "band"; b.style.left = `${(f.interval.lo / 3600) * 100}%`; b.style.width = `${((f.interval.hi - f.interval.lo) / 3600) * 100}%`; tr.appendChild(b); }
        const p = document.createElement("i"); p.className = "pt"; p.style.left = `${Math.min(100, (f.power / 3600) * 100)}%`; tr.appendChild(p);
        const v = document.createElement("span"); v.className = "val"; v.textContent = kw(f.power);
        row.append(h, tr, v); host.appendChild(row);
      }
      $("#sim-note").textContent = `Scenario output now: ${kw(history[36].power)} (power curve at ${ws.toFixed(1)} m/s: ${kw(theo(ws))}). Bars span 0–3,600 kW rated power.`;
    }).catch((e) => { $("#sim-int").textContent = "Prediction service unavailable."; console.error(e); });
  }, 120);
  Object.values(sim).forEach((i) => i.addEventListener("input", simulate));
  const PRESETS = {
    calm: { ws: 3.4, ramp: -0.6, dir: 40, hour: 2, avail: 100 },
    ramp: { ws: 10.5, ramp: 4, dir: 210, hour: 8, avail: 100 },
    storm: { ws: 23.5, ramp: 2.5, dir: 200, hour: 17, avail: 100 },
    stopped: { ws: 11, ramp: 0, dir: 60, hour: 12, avail: 0 },
  };
  $$("[data-preset]").forEach((b) => b.addEventListener("click", () => {
    const p = PRESETS[b.dataset.preset];
    for (const k in p) { sim[k].value = p[k]; fill(sim[k]); }
    simulate();
  }));
  outs();
})();
