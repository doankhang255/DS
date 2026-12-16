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

/** Hộp chú thích hiện khi rê chuột vào 1 cột (dùng chung cho các biểu đồ cột). */
function makeTip(plot) {
  const tip = h("div", { class: "tip hidden", role: "status" });
  const show = (barEl, ...content) => {
    clear(tip, content);
    tip.classList.remove("hidden");
    const box = plot.getBoundingClientRect();
    const bar = barEl.getBoundingClientRect();
    const width = tip.offsetWidth;
    let left = bar.left - box.left + bar.width / 2 + 10;
    if (left + width > box.width) left = bar.left - box.left + bar.width / 2 - width - 10;
    tip.style.left = `${Math.max(0, left)}px`;
    tip.style.top = "6px";
  };
  return { tip, show, hide: () => tip.classList.add("hidden") };
}

/** Nhãn trục x: khoảng 4–6 mốc cách đều. */
function xAxis(items, bucket) {
  const n = items.length;
  const axis = h("div", { class: "xax", "aria-hidden": "true" });
  if (!n) return axis;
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
  return axis;
}

const barsClass = (n) => `bars${n > 40 ? " dense" : n > 18 ? " mid" : ""}`;

/**
 * items: [{period, total, values:{key:n}}]; series: [{key, name, color}] theo thứ tự từ dưới lên.
 */
export function renderStackedBars(container, { items, series, bucket }) {
  const max = Math.max(1, ...items.map((p) => p.total));
  const ticks = niceTicks(max);
  const top = ticks[ticks.length - 1];
  const n = items.length;
  const bars = h("div", { class: barsClass(n) });
  const plot = h("div", { class: "plot" },
    h("div", { class: "grid-y", "aria-hidden": "true" }, ticks.map((v) => h("div", null, h("span", { text: fmtInt(v) })))));
  const { tip, show, hide } = makeTip(plot);
  plot.append(bars, tip);

  for (const point of items) {
    const bar = h("div", { class: "b" });
    for (const s of series) {
      const v = point.values[s.key] || 0;
      if (v) bar.append(h("i", { style: { height: `${(v / top) * 100}%`, background: s.color } }));
    }
    if (point.total) {
      bar.addEventListener("mouseenter", () => show(bar, h("b", { text: `${fmtPeriodLong(point.period, bucket)} · ${fmtInt(point.total)} tin` }),
        series.filter((s) => point.values[s.key]).slice().reverse().map((s) =>
          h("div", null, h("span", { class: "ldot", style: { background: s.color } }), s.name,
            h("em", { text: fmtInt(point.values[s.key]) })))));
      bar.addEventListener("mouseleave", hide);
    }
    bars.append(bar);
  }

  const total = items.reduce((acc, p) => acc + p.total, 0);
  const peak = items.reduce((a, p) => (p.total > (a?.total ?? -1) ? p : a), null);
  container.replaceChildren(h("div", {
    class: "chartbox", role: "img",
    "aria-label": `${fmtInt(total)} tin trong ${n} kỳ${peak && peak.total ? `, nhiều nhất ${fmtInt(peak.total)} tin `
      + `(${fmtPeriodLong(peak.period, bucket)})` : ""}.`,
  }, plot, xAxis(items, bucket)));
}

/**
 * Tích cực (cột xanh, trên trục 0) đối với tiêu cực (cột đỏ, dưới trục 0) theo kỳ: nhìn là thấy sắc thái nghiêng bên nào.
 * items: như renderStackedBars, values theo 5 mức. Tích cực = Tích cực + neutral-positive; tiêu cực = Tiêu cực + neutral-negative.
 */
export function renderToneBars(container, { items, bucket }) {
  const rows = items.map((p) => {
    const v = p.values;
    return { period: p.period, pos: (v.positive || 0) + (v["positive-neutral"] || 0),
      neg: (v.negative || 0) + (v["neutral-negative"] || 0), neu: v.neutral || 0, unscored: v.unscored || 0 };
  });
  const max = Math.max(1, ...rows.map((r) => Math.max(r.pos, r.neg)));
  const ticks = niceTicks(max, 2);
  const top = ticks[ticks.length - 1];
  const n = rows.length;
  const bars = h("div", { class: `${barsClass(n)} tone` });
  const plot = h("div", { class: "plot tone" },
    h("div", { class: "grid-t", "aria-hidden": "true" },
      h("div", { style: { top: "0%" } }, h("span", { text: fmtInt(top) })),
      h("div", { class: "zero", style: { top: "50%" } }, h("span", { text: "0" })),
      h("div", { style: { top: "100%" } }, h("span", { text: fmtInt(top) }))));
  const { tip, show, hide } = makeTip(plot);
  plot.append(bars, tip);
  for (const r of rows) {
    const bar = h("div", { class: "b" },
      r.pos ? h("i", { class: "up", style: { height: `${(r.pos / top) * 50}%` } }) : null,
      r.neg ? h("i", { class: "dn", style: { height: `${(r.neg / top) * 50}%` } }) : null);
    if (r.pos || r.neg || r.neu) {
      bar.addEventListener("mouseenter", () => show(bar, h("b", { text: fmtPeriodLong(r.period, bucket) }),
        h("div", null, h("span", { class: "ldot", style: { background: "var(--pos)" } }), "Tích cực", h("em", { text: fmtInt(r.pos) })),
        h("div", null, h("span", { class: "ldot", style: { background: "var(--neg)" } }), "Tiêu cực", h("em", { text: fmtInt(r.neg) })),
        h("div", null, h("span", { class: "ldot", style: { background: "var(--neu)" } }), "Trung lập", h("em", { text: fmtInt(r.neu) }))));
      bar.addEventListener("mouseleave", hide);
    }
    bars.append(bar);
  }
  const pos = rows.reduce((a, r) => a + r.pos, 0);
  const neg = rows.reduce((a, r) => a + r.neg, 0);
  container.replaceChildren(h("div", { class: "chartbox", role: "img",
    "aria-label": `Trong ${n} kỳ có ${fmtInt(pos)} tin tích cực và ${fmtInt(neg)} tin tiêu cực.` }, plot, xAxis(rows, bucket)));
}

/**
 * Biểu đồ nhỏ theo ngày: cột cao theo số tin, `recent` ngày cuối tô đậm (kỳ đang so sánh), phần trước mờ (mức thường ngày).
 * series: [{date, total}].
 */
export function sparkBars(series, recent, label) {
  const max = Math.max(1, ...series.map((d) => d.total));
  return h("div", { class: "spark", role: "img", "aria-label": label },
    series.map((d, i) => h("i", { class: i >= series.length - recent ? "r" : null, title: `${fmtPeriod(d.date, "day")}: ${d.total} tin`,
      style: { height: `${Math.max(d.total ? 12 : 4, (d.total / max) * 100)}%` } })));
}

/**
 * Cột nhỏ quanh trục 0: `up` (xanh, phía trên) và `down` (đỏ, phía dưới) mỗi ngày. points: [{up, down, dim, title}],
 * dim = ngày ít mẫu (vẽ mờ). `max` là giá trị ứng với nửa chiều cao; mặc định lấy lớn nhất của dữ liệu.
 */
export function divBars(points, label, { max = null } = {}) {
  const top = max || Math.max(1e-9, ...points.map((p) => Math.max(p.up || 0, p.down || 0)));
  return h("div", { class: "dbars", role: "img", "aria-label": label },
    points.map((p) => h("div", { class: p.dim ? "d dim" : "d", title: p.title },
      p.up ? h("i", { class: "up", style: { height: `${Math.min(100, (p.up / top) * 100)}%` } }) : null,
      p.down ? h("i", { class: "dn", style: { height: `${Math.min(100, (p.down / top) * 100)}%` } }) : null)));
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
