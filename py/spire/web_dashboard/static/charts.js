/* Lightweight zero-dependency interactive SVG charts for SpireNet Dashboard */
(function () {
  "use strict";

  const PALETTE = [
    "var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)",
    "var(--s5)", "var(--s6)", "var(--s7)", "var(--s8)",
    "var(--s9)", "var(--s10)", "var(--s11)", "var(--s12)",
  ];

  const SVG_NS = "http://www.w3.org/2000/svg";

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v !== null && v !== undefined) node.setAttribute(k, String(v));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function niceTicks(lo, hi, count) {
    if (!Number.isFinite(lo) || !Number.isFinite(hi)) return [0, 1];
    if (hi <= lo) hi = lo + 1;
    const raw = (hi - lo) / Math.max(1, count || 5);
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const mults = [1, 2, 2.5, 5, 10];
    let step = raw;
    for (const m of mults) {
      if (m * mag >= raw) {
        step = m * mag;
        break;
      }
    }
    const ticks = [];
    let t = Math.ceil(lo / step) * step;
    let guard = 0;
    while (t <= hi + 1e-9 * step && guard < 40) {
      ticks.push(Math.round(t * 1e10) / 1e10);
      t += step;
      guard++;
    }
    return ticks;
  }

  function defaultFmt(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "–";
    const a = Math.abs(v);
    if (a >= 1e9) return (v / 1e9).toFixed(2) + "B";
    if (a >= 1e6) return (v / 1e6).toFixed(2) + "M";
    if (a >= 1e3) return (v / 1e3).toFixed(1) + "K";
    if (a >= 100) return v.toFixed(0);
    if (a === 0) return "0";
    if (a < 0.001) return v.toExponential(1);
    return Number(v.toPrecision(3)).toString();
  }

  function pctFmt(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return "–";
    return (v * 100).toFixed(1) + "%";
  }

  function nearestIdx(xs, x) {
    let lo = 0, hi = xs.length - 1;
    if (hi < 0) return -1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (xs[m] < x) lo = m;
      else hi = m;
    }
    return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
  }

  // Persist legend mute state by chart key so auto-refresh preserves user toggles
  const mutedState = new Map();

  function renderLineChart(container, opts) {
    if (!container) return;
    container.innerHTML = "";
    const title = opts.title || "";
    const subtitle = opts.subtitle || "";
    const xLabel = opts.xLabel || "";
    const yLabel = opts.yLabel || "";
    const xFmt = opts.xFmt || defaultFmt;
    const yFmt = opts.yFmt || defaultFmt;
    const yRange = opts.yRange || [null, null];
    const refs = opts.refs || [];
    const chartKey = opts.key || title;
    const rawSeries = (opts.series || []).filter(s => s && Array.isArray(s.x) && s.x.length > 0);

    const header = document.createElement("div");
    header.className = "card-header";
    const hWrap = document.createElement("div");
    const h3 = document.createElement("h3");
    h3.textContent = title;
    hWrap.appendChild(h3);
    if (subtitle) {
      const sub = document.createElement("p");
      sub.className = "sub";
      sub.textContent = subtitle;
      hWrap.appendChild(sub);
    }
    header.appendChild(hWrap);
    container.appendChild(header);

    const muted = mutedState.get(chartKey) || new Set();

    const activeSeries = rawSeries.filter(s => !muted.has(s.name));
    let hasPoints = false;
    for (const s of activeSeries) {
      if (s.y.some(v => v !== null && v !== undefined && Number.isFinite(v))) {
        hasPoints = true;
        break;
      }
    }

    if (rawSeries.length > 1) {
      const legend = document.createElement("div");
      legend.className = "legend";
      rawSeries.forEach((s, idx) => {
        const color = s.color || PALETTE[idx % PALETTE.length];
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "legend-item" + (muted.has(s.name) ? " muted" : "");
        const sw = document.createElement("span");
        sw.className = "legend-swatch";
        sw.style.background = color;
        btn.appendChild(sw);
        const lbl = document.createElement("span");
        lbl.textContent = s.name;
        btn.appendChild(lbl);
        btn.addEventListener("click", () => {
          const cur = mutedState.get(chartKey) || new Set();
          if (cur.has(s.name)) cur.delete(s.name);
          else cur.add(s.name);
          mutedState.set(chartKey, cur);
          renderLineChart(container, opts);
        });
        legend.appendChild(btn);
      });
      container.appendChild(legend);
    }

    if (!rawSeries.length || !hasPoints) {
      const empty = document.createElement("p");
      empty.className = "empty";
      empty.textContent = rawSeries.length ? "All series hidden or no finite values." : "No data yet.";
      container.appendChild(empty);
      return;
    }

    const W = 680, H = 232;
    const PL = 54, PR = 14, PT = 14, PB = 36;
    const PW = W - PL - PR, PH = H - PT - PB;

    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const s of activeSeries) {
      for (let i = 0; i < s.x.length; i++) {
        const xv = s.x[i], yv = s.y[i];
        if (yv === null || yv === undefined || !Number.isFinite(yv)) continue;
        if (xv < x0) x0 = xv;
        if (xv > x1) x1 = xv;
        if (yv < y0) y0 = yv;
        if (yv > y1) y1 = yv;
        if (s.lo && s.lo[i] !== null && Number.isFinite(s.lo[i]) && s.lo[i] < y0) y0 = s.lo[i];
        if (s.hi && s.hi[i] !== null && Number.isFinite(s.hi[i]) && s.hi[i] > y1) y1 = s.hi[i];
      }
    }
    for (const r of refs) {
      if (r.y < y0) y0 = r.y;
      if (r.y > y1) y1 = r.y;
    }
    if (x1 <= x0) x1 = x0 + 1;
    if (yRange[0] !== null && yRange[0] !== undefined) y0 = yRange[0];
    if (yRange[1] !== null && yRange[1] !== undefined) y1 = yRange[1];
    if (y1 <= y0) y1 = y0 + (Math.abs(y0) || 1);

    const sx = x => PL + ((x - x0) / (x1 - x0)) * PW;
    const sy = y => PT + (1 - (Math.min(Math.max(y, y0), y1) - y0) / (y1 - y0)) * PH;

    const wrap = document.createElement("div");
    wrap.className = "chart-wrap";
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": title }, wrap);

    // Y grid & ticks
    for (const t of niceTicks(y0, y1, 5)) {
      const py = sy(t);
      el("line", { class: "grid", x1: PL, x2: W - PR, y1: py, y2: py }, svg);
      const txt = el("text", { class: "tick", x: PL - 7, y: py + 3.5, "text-anchor": "end" }, svg);
      txt.textContent = yFmt(t);
    }
    // X ticks
    for (const t of niceTicks(x0, x1, 6)) {
      const px = sx(t);
      const txt = el("text", { class: "tick", x: px, y: H - PB + 15, "text-anchor": "middle" }, svg);
      txt.textContent = xFmt(t);
    }
    el("line", { class: "axis", x1: PL, x2: W - PR, y1: PT + PH, y2: PT + PH }, svg);
    if (xLabel) {
      const ax = el("text", { class: "axlabel", x: PL + PW / 2, y: H - 5, "text-anchor": "middle" }, svg);
      ax.textContent = xLabel;
    }
    if (yLabel) {
      const ay = el("text", {
        class: "axlabel",
        transform: `translate(11 ${PT + PH / 2}) rotate(-90)`,
        "text-anchor": "middle",
      }, svg);
      ay.textContent = yLabel;
    }

    // Reference lines
    for (const r of refs) {
      if (r.y >= y0 && r.y <= y1) {
        const py = sy(r.y);
        el("line", { class: "ref", x1: PL, x2: W - PR, y1: py, y2: py }, svg);
        const rl = el("text", { class: "reflabel", x: PL + 6, y: py - 4 }, svg);
        rl.textContent = r.label;
      }
    }

    // Draw series
    rawSeries.forEach((s, idx) => {
      if (muted.has(s.name)) return;
      const color = s.color || PALETTE[idx % PALETTE.length];

      if (s.lo && s.hi) {
        const up = [], dn = [];
        for (let i = 0; i < s.x.length; i++) {
          if (s.y[i] === null || s.lo[i] === null || s.hi[i] === null) continue;
          up.push(`${sx(s.x[i]).toFixed(1)},${sy(s.hi[i]).toFixed(1)}`);
          dn.push(`${sx(s.x[i]).toFixed(1)},${sy(s.lo[i]).toFixed(1)}`);
        }
        if (up.length > 1) {
          el("polygon", {
            class: "band",
            fill: color,
            points: up.concat(dn.reverse()).join(" "),
          }, svg);
        }
      }

      let seg = [];
      for (let i = 0; i < s.x.length; i++) {
        const yv = s.y[i];
        if (yv === null || yv === undefined || !Number.isFinite(yv)) {
          if (seg.length > 1) {
            el("polyline", { class: "line", stroke: color, points: seg.join(" ") }, svg);
          }
          seg = [];
          continue;
        }
        seg.push(`${sx(s.x[i]).toFixed(1)},${sy(yv).toFixed(1)}`);
      }
      if (seg.length > 1) {
        el("polyline", { class: "line", stroke: color, points: seg.join(" ") }, svg);
      }
      // End dot
      for (let i = s.x.length - 1; i >= 0; i--) {
        const yv = s.y[i];
        if (yv !== null && yv !== undefined && Number.isFinite(yv)) {
          el("circle", { class: "dot", fill: color, cx: sx(s.x[i]), cy: sy(yv), r: 3.6 }, svg);
          break;
        }
      }
    });

    const cross = el("line", { class: "cross", x1: 0, x2: 0, y1: PT, y2: PT + PH, visibility: "hidden" }, svg);
    const hit = el("rect", { class: "hit", x: PL, y: PT, width: PW, height: PH }, svg);

    const tip = document.createElement("div");
    tip.className = "chart-tip";
    tip.hidden = true;
    wrap.appendChild(tip);

    hit.addEventListener("pointermove", (ev) => {
      const rect = svg.getBoundingClientRect();
      if (!rect.width) return;
      const scale = W / rect.width;
      const px = (ev.clientX - rect.left) * scale;
      const xVal = x0 + ((px - PL) / PW) * (x1 - x0);

      tip.innerHTML = "";
      let bestX = null;
      const rows = [];
      rawSeries.forEach((s, idx) => {
        if (muted.has(s.name)) return;
        const i = nearestIdx(s.x, xVal);
        if (i < 0) return;
        if (bestX === null) bestX = s.x[i];
        const color = s.color || PALETTE[idx % PALETTE.length];
        let valText = yFmt(s.y[i]);
        if (s.lo && s.hi && s.lo[i] !== null && s.hi[i] !== null) {
          valText += ` [${yFmt(s.lo[i])}, ${yFmt(s.hi[i])}]`;
        }
        rows.push({ color, valText, name: s.name });
      });
      if (bestX === null) return;

      const head = document.createElement("div");
      head.className = "tip-head";
      head.textContent = `${xLabel || "x"}: ${xFmt(bestX)}`;
      tip.appendChild(head);

      for (const r of rows) {
        const row = document.createElement("div");
        row.className = "tip-row";
        const sw = document.createElement("span");
        sw.className = "legend-swatch";
        sw.style.background = r.color;
        row.appendChild(sw);
        const val = document.createElement("span");
        val.className = "tip-val";
        val.textContent = r.valText;
        row.appendChild(val);
        if (rawSeries.length > 1) {
          const nm = document.createElement("span");
          nm.className = "tip-name";
          nm.textContent = r.name;
          row.appendChild(nm);
        }
        tip.appendChild(row);
      }

      const cx = sx(bestX);
      cross.setAttribute("x1", String(cx));
      cross.setAttribute("x2", String(cx));
      cross.setAttribute("visibility", "visible");

      tip.hidden = false;
      let left = cx / scale + 12;
      if (left + tip.offsetWidth > rect.width) {
        left = cx / scale - tip.offsetWidth - 12;
      }
      tip.style.left = Math.max(0, left) + "px";
      tip.style.top = "8px";
    });

    hit.addEventListener("pointerleave", () => {
      tip.hidden = true;
      cross.setAttribute("visibility", "hidden");
    });

    container.appendChild(wrap);
  }

  function renderBarChart(container, opts) {
    if (!container) return;
    container.innerHTML = "";
    const title = opts.title || "";
    const subtitle = opts.subtitle || "";
    const labels = opts.labels || [];
    const values = opts.values || [];
    const fmt = opts.fmt || defaultFmt;
    const unit = opts.unit || "";
    const horizontal = Boolean(opts.horizontal);

    const header = document.createElement("div");
    header.className = "card-header";
    const hWrap = document.createElement("div");
    const h3 = document.createElement("h3");
    h3.textContent = title;
    hWrap.appendChild(h3);
    if (subtitle) {
      const sub = document.createElement("p");
      sub.className = "sub";
      sub.textContent = subtitle;
      hWrap.appendChild(sub);
    }
    header.appendChild(hWrap);
    container.appendChild(header);

    if (!values.length) {
      const empty = document.createElement("p");
      empty.className = "empty";
      empty.textContent = "No data yet.";
      container.appendChild(empty);
      return;
    }

    const vmax = Math.max(1e-12, ...values.map(v => Number(v) || 0));
    const W = 680;
    const wrap = document.createElement("div");
    wrap.className = "chart-wrap";

    if (horizontal) {
      const rowH = 22;
      const H = rowH * values.length + 10;
      const LW = 112;
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": title }, wrap);
      values.forEach((v, i) => {
        const y = 5 + i * rowH;
        const bw = Math.max(0, (Number(v) || 0) / vmax * (W - LW - 88));
        const lbl = el("text", { class: "tick", x: LW - 8, y: y + 13.5, "text-anchor": "end" }, svg);
        lbl.textContent = String(labels[i]);
        const rect = el("rect", { class: "bar", fill: PALETTE[0], x: LW, y: y + 3, width: bw, height: 14, rx: 3 }, svg);
        const tt = el("title", null, rect);
        tt.textContent = `${labels[i]}: ${fmt(v)}${unit}`;
        const val = el("text", { class: "tick", x: LW + bw + 6, y: y + 13.5 }, svg);
        val.textContent = `${fmt(v)}${unit}`;
      });
    } else {
      const H = 195;
      const PL = 46, PR = 14, PT = 12, PB = 30;
      const PH = H - PT - PB;
      const band = (W - PL - PR) / values.length;
      const bw = Math.min(24, Math.max(2, band - 2));
      const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img", "aria-label": title }, wrap);

      for (const t of niceTicks(0, vmax, 4)) {
        const gy = PT + (1 - t / vmax) * PH;
        el("line", { class: "grid", x1: PL, x2: W - PR, y1: gy, y2: gy }, svg);
        const txt = el("text", { class: "tick", x: PL - 6, y: gy + 3.5, "text-anchor": "end" }, svg);
        txt.textContent = fmt(t);
      }
      const step = Math.max(1, Math.ceil(values.length / 22));
      values.forEach((v, i) => {
        const x = PL + i * band + (band - bw) / 2;
        const bh = Math.max(0, ((Number(v) || 0) / vmax) * PH);
        const rect = el("rect", {
          class: "bar",
          fill: PALETTE[0],
          x,
          y: PT + PH - bh,
          width: bw,
          height: bh,
          rx: 2.5,
        }, svg);
        const tt = el("title", null, rect);
        tt.textContent = `${labels[i]}: ${fmt(v)}${unit}`;
        if (i % step === 0) {
          const lx = el("text", { class: "tick", x: x + bw / 2, y: H - 10, "text-anchor": "middle" }, svg);
          lx.textContent = String(labels[i]);
        }
      });
      el("line", { class: "axis", x1: PL, x2: W - PR, y1: PT + PH, y2: PT + PH }, svg);
    }

    container.appendChild(wrap);
  }

  window.SpireCharts = {
    renderLineChart,
    renderBarChart,
    fmt: defaultFmt,
    pct: pctFmt,
    PALETTE,
  };
})();
