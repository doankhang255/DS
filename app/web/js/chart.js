// Biểu đồ tự vẽ (không cần thư viện): cột chồng có lưới và trục số, cột nhỏ ở tin tâm điểm, vòng tròn tỉ lệ.

import { clear, h } from "./dom.js";
import { fmtInt, fmtPeriod, fmtPeriodLong } from "./format.js";

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * p;
}

/** Mốc trục y: 0 → đỉnh "tròn" ≥ max, khoảng 4 khoảng. */
export function niceTicks(max, intervals = 4) {
  const step = Math.max(1, niceStep(Math.max(max, 1) / intervals));
  const top = Math.max(step, Math.ceil(max / step) * step);
  const ticks = [];
  for (let v = 0; v <= top + 1e-9; v += step) ticks.push(v);
  return ticks;
}

/**
 * items: [{period, total, values:{key:n}}]; series: [{key, name, color}] theo thứ tự từ dưới lên.
 */
export function renderStackedBars(container, { items, series, bucket }) {
  const max = Math.max(1, ...items.map((p) => p.total));
  const ticks = niceTicks(max);
  const top = ticks[ticks.length - 1];
  const n = items.length;
  const tip = h("div", { class: "tip hidden", role: "status" });
  const bars = h("div", { class: `bars${n > 40 ? " dense" : n > 18 ? " mid" : ""}` });
  const plot = h("div", { class: "plot" },
    h("div", { class: "grid-y", "aria-hidden": "true" }, ticks.map((v) => h("div", null, h("span", { text: fmtInt(v) })))),
    bars, tip);

  const showTip = (point, barEl) => {
    clear(tip, h("b", { text: `${fmtPeriodLong(point.period, bucket)} · ${fmtInt(point.total)} tin` }),
      series.filter((s) => point.values[s.key]).slice().reverse().map((s) =>
        h("div", null, h("span", { class: "ldot", style: { background: s.color } }), s.name,
          h("em", { text: fmtInt(point.values[s.key]) }))));
    tip.classList.remove("hidden");
    const box = plot.getBoundingClientRect();
    const bar = barEl.getBoundingClientRect();
    const width = tip.offsetWidth;
    let left = bar.left - box.left + bar.width / 2 + 10;
    if (left + width > box.width) left = bar.left - box.left + bar.width / 2 - width - 10;
    tip.style.left = `${Math.max(0, left)}px`;
    tip.style.top = "6px";
  };
  const hideTip = () => tip.classList.add("hidden");

  for (const point of items) {
    const bar = h("div", { class: "b" });
    for (const s of series) {
      const v = point.values[s.key] || 0;
      if (v) bar.append(h("i", { style: { height: `${(v / top) * 100}%`, background: s.color } }));
    }
    if (point.total) {
      bar.addEventListener("mouseenter", () => showTip(point, bar));
      bar.addEventListener("mouseleave", hideTip);
    }
    bars.append(bar);
  }

  // Nhãn trục x: khoảng 4–6 mốc cách đều.
  const axis = h("div", { class: "xax", "aria-hidden": "true" });
  if (n) {
    const count = Math.min(n, n <= 6 ? n : 5);
    const used = new Set();
    for (let t = 0; t < count; t += 1) {
      const i = count === 1 ? 0 : Math.round((t * (n - 1)) / (count - 1));
      if (used.has(i)) continue;
      used.add(i);
      const cls = n > 1 && i === 0 ? "first" : n > 1 && i === n - 1 ? "last" : null;
      const left = cls === "first" ? 0 : cls === "last" ? 100 : ((i + 0.5) / n) * 100;
      axis.append(h("span", { class: cls, style: { left: `${left}%` }, text: fmtPeriod(items[i].period, bucket) }));
    }
  }

  const total = items.reduce((acc, p) => acc + p.total, 0);
  const peak = items.reduce((a, p) => (p.total > (a?.total ?? -1) ? p : a), null);
  container.replaceChildren(h("div", {
    class: "chartbox", role: "img",
    "aria-label": `${fmtInt(total)} tin trong ${n} kỳ${peak && peak.total ? `, nhiều nhất ${fmtInt(peak.total)} tin `
      + `(${fmtPeriodLong(peak.period, bucket)})` : ""}.`,
  }, plot, axis));
}

/** Cột nhỏ không trục (tin tâm điểm ở trang chủ). */
export function renderSpark(container, { items, series }) {
  const max = Math.max(1, ...items.map((p) => p.total));
  container.replaceChildren(...items.map((point) => h("span", { class: "b", title: point.total ? `${fmtInt(point.total)} tin` : null },
    series.filter((s) => point.values[s.key]).map((s) =>
      h("i", { style: { height: `${(point.values[s.key] / max) * 100}%`, background: s.color } })))));
}

const SVG_NS = "http://www.w3.org/2000/svg";
function svg(tag, attrs) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}

/** Vòng tròn tỉ lệ. parts: [{n, color}]. */
export function donut(parts, size = 64, stroke = 9) {
  const r = (size - stroke) / 2;
  const c = 2 * Math.PI * r;
  const sum = parts.reduce((acc, p) => acc + p.n, 0);
  const root = svg("svg", { width: size, height: size, viewBox: `0 0 ${size} ${size}`, "aria-hidden": "true" });
  root.append(svg("circle", { r, cx: size / 2, cy: size / 2, fill: "none", stroke: "var(--neu-soft)", "stroke-width": stroke }));
  if (!sum) return root;
  const shown = parts.filter((p) => p.n);
  const gap = shown.length > 1 ? 1.5 : 0;
  let offset = 0;
  for (const p of shown) {
    const len = (p.n / sum) * c;
    root.append(svg("circle", {
      r, cx: size / 2, cy: size / 2, fill: "none", stroke: p.color, "stroke-width": stroke,
      "stroke-dasharray": `${Math.max(len - gap, 0.5).toFixed(2)} ${c.toFixed(2)}`, "stroke-dashoffset": (-offset).toFixed(2),
      transform: `rotate(-90 ${size / 2} ${size / 2})`,
    }));
    offset += len;
  }
  return root;
}
