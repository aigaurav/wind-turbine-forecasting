/* Minimal SVG chart kit: XY (lines, bands, dots, scatter), horizontal bars, grouped columns.
   Colors come from CSS custom properties on the container, so light and dark sections both work.
   Every chart ships a hover layer (crosshair for XY, per-mark for bars). */
(function () {
  "use strict";
  const NS = "http://www.w3.org/2000/svg";

  const el = (tag, attrs = {}, parent) => {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  };
  const cssVar = (node, name) => getComputedStyle(node).getPropertyValue(name).trim();
  const resolve = (node, c) => (c && c.startsWith("--") ? cssVar(node, c) : c);

  function linear(d0, d1, r0, r1) {
    const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
    const f = (v) => r0 + (v - d0) * k;
    f.invert = (p) => d0 + (p - r0) / (k || 1);
    return f;
  }

  function niceTicks(min, max, count = 5) {
    const span = max - min || 1;
    const raw = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const n = raw / mag;
    const step = (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + step * 1e-6; v += step) out.push(+v.toFixed(10));
    return out;
  }

  const MIN = 60e3, HOUR = 3600e3, DAY = 24 * HOUR;
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const pad = (n) => String(n).padStart(2, "0");
  const fmtTime = (d) => `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  const fmtDay = (d) => `${MONTHS[d.getMonth()]} ${d.getDate()}`;
  const fmtFull = (d) => `${fmtDay(d)}, ${fmtTime(d)}`;

  function timeTicks(t0, t1, maxTicks) {
    const steps = [10 * MIN, 30 * MIN, HOUR, 2 * HOUR, 3 * HOUR, 6 * HOUR, 12 * HOUR, DAY, 2 * DAY, 7 * DAY, 14 * DAY];
    const step = steps.find((s) => (t1 - t0) / s <= maxTicks) || 30 * DAY;
    const tz = new Date(t0).getTimezoneOffset() * MIN;
    let t = Math.ceil((t0 - tz) / step) * step + tz;
    if (step >= DAY) { const d = new Date(t0); d.setHours(0, 0, 0, 0); t = +d; while (t < t0) t += step; }
    const out = [];
    for (; t <= t1; t += step) out.push(t);
    const dayOrTime = (v) => { const d = new Date(v); return d.getHours() === 0 && d.getMinutes() === 0 ? fmtDay(d) : fmtTime(d); };
    return { ticks: out, fmt: step >= DAY ? (v) => fmtDay(new Date(v)) : dayOrTime };
  }

  /* ----------------------------------------------------------------- tooltip */
  function tooltip(host) {
    let tip = host.querySelector(":scope > .viz-tip");
    if (!tip) { tip = document.createElement("div"); tip.className = "viz-tip"; host.appendChild(tip); }
    return {
      show(x, y, title, rows) {
        tip.replaceChildren();
        if (title) { const t = document.createElement("div"); t.className = "viz-tip-title"; t.textContent = title; tip.appendChild(t); }
        for (const r of rows) {
          const row = document.createElement("div"); row.className = "viz-tip-row";
          const key = document.createElement("span"); key.className = "viz-tip-key " + (r.shape || "line"); key.style.background = r.color;
          const v = document.createElement("strong"); v.textContent = r.value;
          const n = document.createElement("span"); n.className = "viz-tip-name"; n.textContent = r.name;
          row.append(key, v, n); tip.appendChild(row);
        }
        tip.style.opacity = 1;
        const hw = host.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
        let left = x + 16; if (left + tw > hw - 4) left = x - tw - 16;
        tip.style.left = Math.max(4, left) + "px";
        tip.style.top = Math.max(4, Math.min(y - th / 2, host.clientHeight - th - 4)) + "px";
      },
      hide() { tip.style.opacity = 0; },
    };
  }

  function legend(host, items) {
    if (!host) return;
    host.replaceChildren();
    for (const it of items) {
      const s = document.createElement("span"); s.className = "viz-legend-item";
      const k = document.createElement("i"); k.className = "viz-legend-key " + (it.shape || "line");
      k.style.background = it.color; s.appendChild(k);
      s.appendChild(document.createTextNode(it.name)); host.appendChild(s);
    }
  }

  function bisect(xs, v) {
    let lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { const m = (lo + hi) >> 1; if (xs[m] < v) lo = m; else hi = m; }
    return Math.abs(xs[lo] - v) <= Math.abs(xs[hi] - v) ? lo : hi;
  }

  /* ---------------------------------------------------------------- XY chart
     layers: {type:'line'|'area'|'band'|'dots'|'scatter'|'whisker', name, x, y, lo, hi, color, width, opacity, r, hover}
  */
  function xy(host, o) {
    const W = host.clientWidth || 600, H = o.height || 360;
    const m = Object.assign({ top: 16, right: 20, bottom: o.xLabel ? 52 : 34, left: 56 }, o.margin || {});
    host.querySelector("svg")?.remove();
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.ariaLabel || "chart", class: "viz-svg" });
    host.prepend(svg);
    const isTime = o.xType === "time";
    const allX = [], allY = [];
    for (const L of o.layers) {
      if (L.x) for (const v of L.x) allX.push(v);
      for (const k of ["y", "lo", "hi"]) if (L[k]) for (const v of L[k]) if (v != null && !Number.isNaN(v)) allY.push(v);
    }
    const xmin = o.xMin ?? Math.min(...allX), xmax = o.xMax ?? Math.max(...allX);
    let ymin = o.yMin ?? Math.min(0, ...allY), ymax = o.yMax ?? Math.max(...allY);
    const yt = niceTicks(ymin, ymax, o.yTickCount || 5);
    if (o.yMax == null) ymax = Math.max(ymax, yt[yt.length - 1]);
    const X = linear(xmin, xmax, m.left, W - m.right), Y = linear(ymin, ymax, H - m.bottom, m.top);
    const ink = cssVar(host, "--viz-muted"), grid = cssVar(host, "--viz-grid"), base = cssVar(host, "--viz-axis");

    // grid + y axis
    const g = el("g", { class: "viz-axis" }, svg);
    for (const t of yt) {
      if (t < ymin - 1e-9 || t > ymax + 1e-9) continue;
      el("line", { x1: m.left, x2: W - m.right, y1: Y(t), y2: Y(t), stroke: t === 0 ? base : grid, "stroke-width": 1, "shape-rendering": "crispEdges" }, g);
      const tx = el("text", { x: m.left - 10, y: Y(t), "text-anchor": "end", "dominant-baseline": "middle", fill: ink }, g);
      tx.textContent = (o.yFormat || String)(t);
    }
    if (o.yLabel) { const t = el("text", { x: m.left, y: m.top - 4, fill: ink, class: "viz-ylabel" }, g); t.textContent = o.yLabel; }
    // x axis
    let xt, xf;
    if (isTime) { const r = timeTicks(xmin, xmax, Math.max(3, Math.floor((W - m.left - m.right) / 90))); xt = r.ticks; xf = r.fmt; }
    else { xt = o.xTicks || niceTicks(xmin, xmax, Math.max(3, Math.floor((W - m.left - m.right) / 80))); xf = o.xFormat || String; }
    for (const t of xt) {
      if (t < xmin || t > xmax) continue;
      const tx = el("text", { x: X(t), y: H - m.bottom + 20, "text-anchor": "middle", fill: ink }, g);
      tx.textContent = xf(t);
    }
    if (o.xLabel) { const t = el("text", { x: W - m.right, y: H - 4, "text-anchor": "end", fill: ink, class: "viz-xlabel" }, g); t.textContent = o.xLabel; }

    // marks
    const clipId = "clip" + Math.random().toString(36).slice(2);
    const cp = el("clipPath", { id: clipId }, el("defs", {}, svg));
    el("rect", { x: m.left, y: m.top - 6, width: W - m.left - m.right, height: H - m.top - m.bottom + 6 }, cp);
    const marks = el("g", { "clip-path": `url(#${clipId})` }, svg);
    const pathOf = (xs, ys) => {
      let d = "", pen = false;
      for (let i = 0; i < xs.length; i++) {
        const v = ys[i];
        if (v == null || Number.isNaN(v)) { pen = false; continue; }
        d += (pen ? "L" : "M") + X(xs[i]).toFixed(1) + "," + Y(v).toFixed(1); pen = true;
      }
      return d;
    };
    for (const L of o.layers) {
      const c = resolve(host, L.color);
      if (L.type === "band") {
        let d = "";
        for (let i = 0; i < L.x.length; i++) d += (i ? "L" : "M") + X(L.x[i]) + "," + Y(L.hi[i]);
        for (let i = L.x.length - 1; i >= 0; i--) d += "L" + X(L.x[i]) + "," + Y(L.lo[i]);
        el("path", { d: d + "Z", fill: c, opacity: L.opacity ?? 0.14 }, marks);
      } else if (L.type === "area") {
        const d = pathOf(L.x, L.y);
        if (d) el("path", { d: d + `L${X(L.x[L.x.length - 1])},${Y(0)}L${X(L.x[0])},${Y(0)}Z`, fill: c, opacity: L.opacity ?? 0.1 }, marks);
      } else if (L.type === "line") {
        el("path", { d: pathOf(L.x, L.y), fill: "none", stroke: c, "stroke-width": L.width || 2, "stroke-linejoin": "round", "stroke-linecap": "round", opacity: L.opacity ?? 1 }, marks);
      } else if (L.type === "whisker") {
        for (let i = 0; i < L.x.length; i++) {
          if (L.lo[i] == null) continue;
          el("line", { x1: X(L.x[i]), x2: X(L.x[i]), y1: Y(L.lo[i]), y2: Y(L.hi[i]), stroke: c, "stroke-width": 6, "stroke-linecap": "round", opacity: 0.25 }, marks);
        }
      } else if (L.type === "dots" || L.type === "scatter") {
        const surf = cssVar(host, "--viz-surface");
        const gg = el("g", {}, marks);
        for (let i = 0; i < L.x.length; i++) {
          if (L.y[i] == null) continue;
          el("circle", { cx: X(L.x[i]).toFixed(1), cy: Y(L.y[i]).toFixed(1), r: L.r || 4, fill: c, opacity: L.opacity ?? 1,
            stroke: L.type === "dots" ? surf : "none", "stroke-width": L.type === "dots" ? 2 : 0 }, gg);
        }
      }
    }
    // markers / annotations
    for (const a of o.annotations || []) {
      const c = resolve(host, a.color || "--viz-axis");
      if (a.type === "vline") {
        el("line", { x1: X(a.x), x2: X(a.x), y1: m.top, y2: H - m.bottom, stroke: c, "stroke-width": 1 }, svg);
        if (a.label) { const t = el("text", { x: X(a.x) + 6, y: m.top + 10, fill: resolve(host, "--viz-muted"), class: "viz-annot" }, svg); t.textContent = a.label; }
      } else if (a.type === "label") {
        const t = el("text", { x: X(a.x) + (a.dx || 0), y: Y(a.y) + (a.dy || 0), fill: resolve(host, a.ink || "--viz-ink"), "text-anchor": a.anchor || "start", class: "viz-direct" }, svg);
        t.textContent = a.text;
      }
    }

    // hover layer
    const hov = o.layers.filter((L) => L.hover !== false && L.name && L.type !== "band" && L.type !== "whisker");
    if (!hov.length || o.hover === false) return { X, Y };
    const tip = tooltip(host);
    const cross = el("line", { y1: m.top, y2: H - m.bottom, stroke: cssVar(host, "--viz-axis"), "stroke-width": 1, opacity: 0 }, svg);
    const dots = hov.map((L) => el("circle", { r: 5, fill: resolve(host, L.color), stroke: cssVar(host, "--viz-surface"), "stroke-width": 2, opacity: 0 }, svg));
    const hit = el("rect", { x: m.left, y: m.top, width: W - m.left - m.right, height: H - m.top - m.bottom, fill: "transparent" }, svg);
    const scatter = hov.every((L) => L.type === "scatter");
    const move = (ev) => {
      const r = svg.getBoundingClientRect();
      const px = ev.clientX - r.left, py = ev.clientY - r.top;
      if (scatter) {
        let best = null;
        for (const [j, L] of hov.entries()) for (let i = 0; i < L.x.length; i++) {
          const d = (X(L.x[i]) - px) ** 2 + (Y(L.y[i]) - py) ** 2;
          if (!best || d < best.d) best = { d, j, i };
        }
        if (!best || best.d > 900) { leave(); return; }
        const L = hov[best.j];
        dots.forEach((d, k) => d.setAttribute("opacity", k === best.j ? 1 : 0));
        dots[best.j].setAttribute("cx", X(L.x[best.i])); dots[best.j].setAttribute("cy", Y(L.y[best.i]));
        tip.show(px, py, o.tipTitle ? o.tipTitle(L.x[best.i], L, best.i) : L.name,
          (o.tipRows ? o.tipRows(L, best.i) : [{ color: resolve(host, L.color), value: (o.yFormat || String)(L.y[best.i]), name: L.name }]));
        return;
      }
      const xv = X.invert(px);
      let rows = [], snapX = null;
      hov.forEach((L, k) => {
        const i = bisect(L.x, xv);
        const v = L.y[i];
        const near = Math.abs(X(L.x[i]) - px) < (o.snapPx || 40);
        if (v == null || !near) { dots[k].setAttribute("opacity", 0); return; }
        if (snapX == null) snapX = L.x[i];
        dots[k].setAttribute("cx", X(L.x[i])); dots[k].setAttribute("cy", Y(v)); dots[k].setAttribute("opacity", 1);
        rows.push({ color: resolve(host, L.color), value: (o.tipFormat || o.yFormat || String)(v), name: L.name, x: L.x[i] });
      });
      if (!rows.length) { leave(); return; }
      cross.setAttribute("x1", X(snapX)); cross.setAttribute("x2", X(snapX)); cross.setAttribute("opacity", 1);
      const title = isTime ? fmtFull(new Date(snapX)) : (o.tipTitle ? o.tipTitle(snapX) : (o.xFormat || String)(snapX));
      tip.show(X(snapX), py, title, rows);
    };
    const leave = () => { cross.setAttribute("opacity", 0); dots.forEach((d) => d.setAttribute("opacity", 0)); tip.hide(); };
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerleave", leave);
    return { X, Y };
  }

  /* ---------------------------------------------------- horizontal bar chart
     items: [{label, sub, value, err, color}]  */
  function hbar(host, o) {
    const W = host.clientWidth || 600;
    const rowH = o.rowHeight || 40, barH = Math.min(o.barHeight || 20, 24);
    const labelW = o.labelWidth || Math.min(220, W * 0.38);
    const m = { top: 8, right: 64, bottom: 28, left: labelW };
    const H = m.top + m.bottom + rowH * o.items.length;
    host.querySelector("svg")?.remove();
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.ariaLabel || "bar chart", class: "viz-svg" });
    host.prepend(svg);
    const vals = o.items.map((d) => d.value + (d.err || 0));
    const xmin = o.min ?? 0, xmax = o.max ?? Math.max(...vals);
    const ticks = niceTicks(xmin, xmax, Math.max(2, Math.floor((W - labelW - m.right) / 90)));
    const xm = Math.max(xmax, ticks[ticks.length - 1]);
    const X = linear(xmin, xm, m.left, W - m.right);
    const ink = cssVar(host, "--viz-muted"), grid = cssVar(host, "--viz-grid"), primary = cssVar(host, "--viz-ink"), secondary = cssVar(host, "--viz-ink-2");
    for (const t of ticks) {
      el("line", { x1: X(t), x2: X(t), y1: m.top, y2: H - m.bottom, stroke: t === xmin ? cssVar(host, "--viz-axis") : grid, "shape-rendering": "crispEdges" }, svg);
      const tx = el("text", { x: X(t), y: H - 8, "text-anchor": "middle", fill: ink }, svg); tx.textContent = (o.tickFormat || o.format || String)(t);
    }
    const tip = tooltip(host);
    o.items.forEach((d, i) => {
      const cy = m.top + rowH * i + rowH / 2;
      const lab = el("text", { x: 0, y: o.items[i].sub ? cy - 3 : cy, "dominant-baseline": "middle", fill: primary, class: "viz-cat" + (d.strong ? " strong" : "") }, svg);
      lab.textContent = d.label;
      if (d.sub) { const s = el("text", { x: 0, y: cy + 12, "dominant-baseline": "middle", fill: secondary, class: "viz-sub" }, svg); s.textContent = d.sub; }
      const x0 = X(xmin), x1 = Math.max(X(d.value), x0 + 2), y0 = cy - barH / 2, r = Math.min(4, (x1 - x0) / 2);
      const c = resolve(host, d.color || o.color || "--series-1");
      const bar = el("path", { d: `M${x0},${y0}H${x1 - r}A${r},${r} 0 0 1 ${x1},${y0 + r}V${y0 + barH - r}A${r},${r} 0 0 1 ${x1 - r},${y0 + barH}H${x0}Z`, fill: c, class: "viz-bar" }, svg);
      if (d.err) {
        el("line", { x1: X(d.value - d.err), x2: X(d.value + d.err), y1: cy, y2: cy, stroke: primary, "stroke-width": 1.5, opacity: 0.55 }, svg);
        for (const s of [-1, 1]) el("line", { x1: X(d.value + s * d.err), x2: X(d.value + s * d.err), y1: cy - 5, y2: cy + 5, stroke: primary, "stroke-width": 1.5, opacity: 0.55 }, svg);
      }
      const vx = X(d.value + (d.err || 0)) + 8;
      const vl = el("text", { x: vx, y: cy, "dominant-baseline": "middle", fill: primary, class: "viz-val" }, svg);
      vl.textContent = (o.format || String)(d.value);
      const hitR = el("rect", { x: 0, y: cy - rowH / 2, width: W, height: rowH, fill: "transparent" }, svg);
      hitR.addEventListener("pointermove", (ev) => {
        const rr = svg.getBoundingClientRect();
        bar.classList.add("hover");
        tip.show(ev.clientX - rr.left, ev.clientY - rr.top, d.label, (o.tipRows ? o.tipRows(d) : [{ color: c, shape: "box", value: (o.format || String)(d.value), name: o.valueName || "" }]));
      });
      hitR.addEventListener("pointerleave", () => { bar.classList.remove("hover"); tip.hide(); });
    });
  }

  /* --------------------------------------------------- grouped column chart */
  function columns(host, o) {
    const W = host.clientWidth || 600, H = o.height || 300;
    const m = { top: 20, right: 12, bottom: 34, left: 52 };
    host.querySelector("svg")?.remove();
    const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.ariaLabel || "column chart", class: "viz-svg" });
    host.prepend(svg);
    const all = o.series.flatMap((s) => s.values);
    const yt = niceTicks(0, o.yMax ?? Math.max(...all), 4);
    const Y = linear(0, yt[yt.length - 1], H - m.bottom, m.top);
    const ink = cssVar(host, "--viz-muted"), grid = cssVar(host, "--viz-grid");
    for (const t of yt) {
      el("line", { x1: m.left, x2: W - m.right, y1: Y(t), y2: Y(t), stroke: t === 0 ? cssVar(host, "--viz-axis") : grid, "shape-rendering": "crispEdges" }, svg);
      const tx = el("text", { x: m.left - 10, y: Y(t), "text-anchor": "end", "dominant-baseline": "middle", fill: ink }, svg); tx.textContent = (o.yFormat || String)(t);
    }
    if (o.yLabel) { const t = el("text", { x: m.left, y: 10, fill: ink, class: "viz-ylabel" }, svg); t.textContent = o.yLabel; }
    const n = o.categories.length, k = o.series.length;
    const band = (W - m.left - m.right) / n;
    const bw = Math.min(24, (band * 0.7 - 2 * (k - 1)) / k);
    const tip = tooltip(host);
    o.categories.forEach((cat, i) => {
      const cx = m.left + band * i + band / 2;
      const groupW = k * bw + (k - 1) * 2;
      const lab = el("text", { x: cx, y: H - m.bottom + 20, "text-anchor": "middle", fill: ink }, svg); lab.textContent = cat;
      const bars = [];
      o.series.forEach((s, j) => {
        const v = s.values[i], x0 = cx - groupW / 2 + j * (bw + 2), y1 = Y(v), y0 = Y(0), r = Math.min(4, (y0 - y1) / 2, bw / 2);
        const c = resolve(host, s.color);
        bars.push(el("path", { d: `M${x0},${y0}V${y1 + r}A${r},${r} 0 0 1 ${x0 + r},${y1}H${x0 + bw - r}A${r},${r} 0 0 1 ${x0 + bw},${y1 + r}V${y0}Z`, fill: c, class: "viz-bar" }, svg));
      });
      const hitR = el("rect", { x: cx - band / 2, y: m.top, width: band, height: H - m.top - m.bottom, fill: "transparent" }, svg);
      hitR.addEventListener("pointermove", (ev) => {
        const rr = svg.getBoundingClientRect();
        bars.forEach((b) => b.classList.add("hover"));
        tip.show(ev.clientX - rr.left, ev.clientY - rr.top, o.tipTitle ? o.tipTitle(cat) : cat,
          o.series.map((s) => ({ color: resolve(host, s.color), shape: "box", value: (o.tipFormat || o.yFormat || String)(s.values[i]), name: s.name })));
      });
      hitR.addEventListener("pointerleave", () => { bars.forEach((b) => b.classList.remove("hover")); tip.hide(); });
    });
  }

  window.Viz = { xy, hbar, columns, legend, fmtFull, fmtDay, fmtTime, cssVar };
})();
