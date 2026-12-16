// Trang 1 công ty: thẻ đầu (ô mã, tên, sàn, vòng tròn tỉ lệ), thanh lọc một hàng, thẻ số tin theo nhãn (bấm để lọc),
// biểu đồ theo kỳ (theo nhãn / theo nguồn), danh sách tin, cột phải: tin theo nguồn, tên gọi và mã.
// Chưa có điểm sentiment (meta.features.sentiment = false): thẻ và biểu đồ chia theo nguồn.

import { api, getMeta, isAbort, latest } from "./api.js";
import { $, clear, h, icon } from "./dom.js";
import {
  LABEL_COLORS, LABEL_NAMES, LABEL_STACK, LEVELS, LEVEL_STACK, addDays, daysBetween, exchangeName, fmtAvg, fmtDate, fmtDec, fmtInt,
  fmtRatio, fmtShortDate, fmtSignedScore, pct, shortSource, sourceColor,
} from "./format.js";
import { BASE_DAYS, SHIFT_MIN, SPIKE_MIN_N, SPIKE_RATIO, companyInsights, coverageBadge } from "./insight.js";
import { done, emptyState, errorState, loading, renderChrome } from "./layout.js";
import { articleRow, avatar, distBar, externalLink, labelPill, pager, sourceTag } from "./list.js";
import { mountSearch } from "./search.js";
import { donut, renderStackedBars, renderToneBars, sparkBars } from "./chart.js";
import { readState, writeState } from "./url.js";
import { watchButton } from "./watch.js";

const SCHEMA = {
  symbol: { default: "" },
  from: { default: null },
  to: { default: null },
  source: { default: "all" },
  label: { default: null },
  level: { default: null },
  sort: { default: "date_desc" },
  page: { default: 1, type: "int" },
  mentions: { default: false, type: "bool" },
  group: { default: "level" },
};
const PAGE_SIZE = 20;
const PRESETS = [
  { key: "1m", text: "1 tháng", days: 30 },
  { key: "3m", text: "3 tháng", days: 90 },
  { key: "1y", text: "1 năm", days: 365 },
  { key: "all", text: "Tất cả" },
];
const BUCKET_NAMES = { day: "ngày", week: "tuần", month: "tháng" };
const NAME_TYPES = { official: "tên chính thức", old: "tên cũ", brand: "thương hiệu", popular: "tên thường gọi", short: "tên rút gọn" };

renderChrome("company");
document.querySelectorAll("[data-icon]").forEach((el) => el.replaceWith(icon(el.dataset.icon)));

let state = readState(SCHEMA);
let meta = null;
let company = null;
let summary = null;
const signals = { company: latest(), summary: latest(), series: latest(), list: latest(), pulse: latest(), notable: latest() };
let pickSearch = null;
if (state.symbol) showLoading();

const sentimentOn = () => Boolean(meta?.features.sentiment);
const sourceInfo = (key) => meta.sources.find((s) => s.key === key || s.short_key === key) || null;
// Chia cột (tham số group_by của API): 5 mức (mặc định), 3 nhãn (link cũ có group=label) hoặc theo nguồn.
const groupBy = () => {
  if (!sentimentOn() || state.group === "source") return "source";
  return state.group === "label" ? "label" : "level";
};
// Cách vẽ: ngoài 3 kiểu trên còn "tone" = cột tích cực / tiêu cực quanh trục 0 (dùng dữ liệu 5 mức).
const chartView = () => (sentimentOn() && state.group === "tone" ? "tone" : groupBy());

function showLoading() {
  loading($("#cohead"), 1, 62, { pad: false });
  loading($("#cards"), 1, 86, { pad: false });
  loading($("#chart"), 1, 230, { pad: false });
  loading($("#list"), 5, 54);
}

function update(patch, { push = true, listOnly = false, scroll = false } = {}) {
  state = { ...state, ...patch };
  writeState(state, SCHEMA, { replace: !push });
  if (listOnly) {
    if (summary) renderCards();          // cập nhật thẻ đang chọn (lọc theo nhãn)
    loadList({ scroll });
  } else {
    load();
  }
}

// ---------------------------------------------------------------- thanh lọc

function buildFilters() {
  const select = $("#f-source");
  for (const s of meta.sources) select.append(h("option", { value: s.short_key, text: s.name }));
  select.addEventListener("change", () => update({ source: select.value, page: 1 }));

  clear($("#f-presets"), PRESETS.map((p) => h("button", { type: "button", "data-preset": p.key, text: p.text })));
  $("#f-presets").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-preset]");
    if (!btn) return;
    const preset = PRESETS.find((p) => p.key === btn.dataset.preset);
    const end = sourceInfo(state.source)?.max_date || meta.data_through;
    if (preset.key === "3m") update({ from: null, to: null, page: 1 });       // = mặc định của API
    else if (preset.key === "all") update({ from: company?.first_date || "2010-01-01", to: end, page: 1 });
    else update({ from: addDays(end, -(preset.days - 1)), to: end, page: 1 });
  });

  const onDate = () => {
    let from = $("#f-from").value || null;
    let to = $("#f-to").value || null;
    if (from && to && from > to) [from, to] = [to, from];
    update({ from, to, page: 1 });
  };
  $("#f-from").addEventListener("change", onDate);
  $("#f-to").addEventListener("change", onDate);
  $("#f-mentions").addEventListener("change", (e) => update({ mentions: e.target.checked, page: 1 }));
  $("#f-sort").addEventListener("change", (e) => update({ sort: e.target.value, page: 1 }, { listOnly: true }));
  if (sentimentOn()) {
    const seg = $("#f-group");
    seg.replaceChildren(...[["level", "Theo mức"], ["tone", "Positive / negative"], ["source", "Theo nguồn"]].map(([key, text]) =>
      h("button", { type: "button", "data-group": key, text, onclick: () => {
        if (chartView() === key) return;
        state = { ...state, group: key };
        writeState(state, SCHEMA, { replace: true });
        loadSeries();
      } })));
    seg.classList.remove("hidden");
  } else {
    document.querySelectorAll("#f-sort [data-sentiment]").forEach((o) => o.remove());
    $("#side-note").classList.add("hidden");
  }
}

function syncFilters() {
  const src = sourceInfo(state.source);
  $("#f-source").value = src ? src.short_key : "all";
  $("#f-mentions").checked = state.mentions;
  $("#f-sort").value = sentimentOn() || !state.sort.startsWith("score") ? state.sort : "date_desc";
  const from = state.from || summary?.from || "";
  const to = state.to || summary?.to || "";
  $("#f-from").value = from;
  $("#f-to").value = to;
  const end = src?.max_date || meta.data_through;
  const span = from && to ? daysBetween(from, to) + 1 : null;
  document.querySelectorAll("#f-presets [data-preset]").forEach((b) => {
    const preset = PRESETS.find((p) => p.key === b.dataset.preset);
    const active = preset.key === "all"
      ? Boolean(company?.first_date) && from <= company.first_date && to === end
      : (preset.key === "3m" && !state.from && !state.to) || (span === preset.days && to === end);
    b.setAttribute("aria-pressed", String(active));
  });
  document.querySelectorAll("#f-group [data-group]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.group === (chartView() === "label" ? "level" : chartView()))));
}

// ---------------------------------------------------------------- thẻ đầu trang

/** Dòng phụ dưới tên: mã cũ (nếu có), hoặc báo chưa có tin. Không hiện số tin và khoảng ngày nữa. */
function akaLine(company, oldSymbols) {
  const parts = [
    company.n_articles ? null : "Chưa có tin nào về công ty này.",
    oldSymbols.length ? `Mã cũ: ${oldSymbols.join(", ")}` : null,
  ].filter(Boolean);
  return parts.length ? h("div", { class: "aka", text: parts.join(" · ") }) : null;
}

function renderHead() {
  const exchange = exchangeName(company.exchange);
  const display = company.short_name || company.organ_name;
  const oldSymbols = [...new Set(company.symbols.map((s) => s.symbol).filter((s) => s !== company.symbol))];
  clear($("#cohead"), avatar(company.symbol),
    h("div", { class: "info" },
      h("h1", null, display, display !== company.symbol ? h("span", { class: "tk", text: company.symbol }) : null,
        exchange ? h("span", { class: "tag", text: exchange }) : null,
        company.status !== "listed" ? h("span", { class: "tag warn", text: "Đã huỷ niêm yết" }) : null),
      display !== company.organ_name ? h("div", { class: "sub", text: company.organ_name }) : null,
      akaLine(company, oldSymbols),
      h("div", { class: "coact" }, watchButton(company.symbol, { name: display }))),
    h("div", { class: "donut-box hidden", id: "donut" }));
  done($("#cohead"));
  $("#crumb-sym").textContent = company.symbol;
  $("#list-name").textContent = `Tin về ${company.symbol}`;
  document.title = `${company.symbol} · ${display} · FinNews Tracker`;
  renderNames();
}

function renderDonut() {
  const box = $("#donut");
  if (!box) return;
  const s = summary;
  box.classList.toggle("hidden", !s.total);
  if (!s.total) return;
  if (s.sentiment) {
    const { positive, negative, neutral, unscored, levels } = s.sentiment;
    const scored = positive + negative + neutral;
    const negLead = negative > positive;
    // 5 phần: xanh đậm, xanh nhạt, đỏ đậm, đỏ nhạt, xám (+ chưa chấm)
    clear(box, donut(LEVEL_STACK.map((k) => ({ n: k === "unscored" ? unscored : levels[k], color: LABEL_COLORS[k] }))),
    h("div", null,
      h("div", { class: `big num ${negLead ? "ng" : "p"}`,
        text: scored ? `${pct(negLead ? negative : positive, scored)} ${negLead ? "negative" : "positive"}` : "Chưa chấm" }),
      h("div", { class: "cap" }, `${fmtInt(scored)} tin đã chấm trong khoảng đang xem`, h("br"),
        `điểm trung bình ${fmtAvg(s.sentiment.avg_score)}`)));
    return;
  }
  const parts = meta.sources.map((src, i) => ({ n: s.by_source[src.key] || 0, color: sourceColor(src.short_key, i) }));
  clear(box, donut(parts), h("div", null, h("div", { class: "big num", text: `${fmtInt(s.total)} tin` }),
    h("div", { class: "cap", text: "trong khoảng đang xem, chia theo nguồn" })));
}

function renderNames() {
  const items = [];
  const current = company.symbols.filter((s) => s.symbol === company.symbol && !s.valid_to);
  items.push(h("li", null, h("span", { text: company.symbol }), h("span", { class: "ty",
    text: ["mã hiện tại", exchangeName(current[0]?.exchange || company.exchange)].filter(Boolean).join(" · ") })));
  for (const s of company.symbols) {
    if (s.symbol === company.symbol && !s.valid_to) continue;
    items.push(h("li", null, h("span", { text: s.symbol }), h("span", { class: "ty",
      text: [s.symbol === company.symbol ? "mã" : "mã cũ", s.valid_to ? `tới ${fmtDate(s.valid_to)}` : null].filter(Boolean).join(" · ") })));
  }
  for (const n of company.names) {
    items.push(h("li", null, h("span", { text: n.name }), h("span", { class: "ty",
      text: [NAME_TYPES[n.type] || n.type, n.valid_to ? `tới ${fmtDate(n.valid_to)}` : null].filter(Boolean).join(" · ") })));
  }
  $("#names").replaceChildren(...items);
}

// ---------------------------------------------------------------- thẻ số liệu + theo nguồn

function statCard({ cls = "", k, v, small, color, share, pressed, onclick }) {
  return h(onclick ? "button" : "div", {
    class: `card stat ${cls}`, type: onclick ? "button" : null,
    "aria-pressed": onclick ? String(Boolean(pressed)) : null, onclick,
    title: onclick ? (pressed ? "Bấm để bỏ lọc" : "Bấm để chỉ xem các tin này") : null,
  }, h("div", { class: "k" }, h("span", { class: "sdot", style: { background: color } }), k),
  h("div", { class: "v num" }, fmtInt(v), small ? h("small", { text: small }) : null),
  h("div", { class: "tr" }, h("i", { style: { width: `${Math.min(100, share * 100)}%`, background: color } })));
}

function renderCards() {
  const cards = $("#cards");
  const s = summary;
  const list = [];
  if (s.sentiment) {
    // 5 thẻ theo mức (bấm để lọc danh sách), thêm thẻ Chưa chấm khi có
    const toggle = (level) => () => update({ level: state.level === level ? null : level, label: null, page: 1 },
      { listOnly: true });
    const share = (n) => (s.total ? n / s.total : 0);
    const CLS = { positive: "pos", "positive-neutral": "posw", neutral: "neu", "neutral-negative": "negw", negative: "neg",
      unscored: "neu" };
    for (const key of [...LEVELS, "unscored"]) {
      const n = key === "unscored" ? s.sentiment.unscored : s.sentiment.levels[key];
      if (key === "unscored" && !n) continue;
      list.push(statCard({ cls: CLS[key], k: LABEL_NAMES[key], v: n, small: pct(n, s.total), color: LABEL_COLORS[key],
        share: share(n), pressed: state.level === key || (!state.level && state.label === key), onclick: toggle(key) }));
    }
  } else {
    // Chưa có sentiment: Tổng + số tin của từng nguồn (bấm để lọc nguồn).
    list.push(statCard({ k: "Tổng", v: s.total, small: "tin", color: "var(--accent)", share: 1 }));
    const picked = sourceInfo(state.source);
    meta.sources.forEach((src, i) => {
      if (picked && picked.key !== src.key) return;
      const n = s.by_source[src.key] || 0;
      list.push(statCard({ k: src.name, v: n, small: pct(n, s.total), color: sourceColor(src.short_key, i),
        share: s.total ? n / s.total : 0, pressed: Boolean(picked),
        onclick: () => update({ source: picked ? "all" : src.short_key, page: 1 }) }));
    });
  }
  cards.className = `stats${list.length >= 5 ? ` n${Math.min(list.length, 6)}` : ""}`;
  cards.replaceChildren(...list.slice(0, 6));
  done(cards);
}

function renderBySource() {
  const s = summary;
  const rows = meta.sources.map((src, i) => ({ src, i, n: s.by_source[src.key] || 0 })).filter((r) => r.n)
    .sort((a, b) => b.n - a.n);
  const max = Math.max(1, ...rows.map((r) => r.n));
  if (!rows.length) {
    $("#by-source").replaceChildren(h("p", { class: "note", text: "Không có tin trong khoảng đang xem." }));
    return;
  }
  $("#by-source").replaceChildren(...rows.map(({ src, i, n }) => h("div", { class: "srcrow" },
    h("span", { class: "nm" }, h("span", { class: "sdot", style: { background: sourceColor(src.short_key, i) } }), src.name),
    h("span", { class: "ct num", text: fmtInt(n) }),
    h("span", { class: "tr" }, h("i", { style: { width: `${(n / max) * 100}%`, background: sourceColor(src.short_key, i) } })))));
}

// ---------------------------------------------------------------- nhịp tin 7 ngày + tin nổi bật (API /companies/{symbol}/insights)

const PULSE_DAYS = 7;
const NOTABLE_DAYS = 30;
const SPARK_DAYS = PULSE_DAYS + BASE_DAYS;       // biểu đồ nhỏ: 7 ngày đang xem + 30 ngày nền

function pulseCell(label, value, sub, extra = null) {
  return h("div", { class: "pcell" }, h("div", { class: "k", text: label }), h("div", { class: "v num" }, value), extra,
    h("div", { class: "s" }, sub));
}

/** Mức đưa tin của ngày cuối / 3 ngày / 7 ngày so với nền 30 ngày (server tính status). */
function coverageLine(ins) {
  const NAMES = { 1: "Ngày cuối", 3: "3 ngày", 7: "7 ngày" };
  const STATUS = { spike: "dồn dập", quiet: "ít tin", new: "mới xuất hiện", none: "không có tin", normal: "bình thường" };
  return h("span", { class: "covline" }, ins.coverage.map((c) => h("span", { class: `cv ${c.status}`,
    title: `${NAMES[c.days]}: ${c.n} tin (${fmtDec(c.daily_avg)}/ngày) so với nền ${c.baseline_days} ngày trước ${fmtDec(c.baseline_daily_avg)}/ngày${c.low_n ? "; nền ít tin nên tỉ lệ dễ nhảy" : ""}` },
  `${NAMES[c.days]}: `, h("b", { text: c.ratio !== null ? fmtRatio(c.ratio) : STATUS[c.status] }))));
}

function renderPulse(ins, series) {
  const box = $("#pulse");
  const cur = ins.current;
  const prev = ins.previous;
  const toneCls = (x) => (x > 0 ? "p" : x < 0 ? "ng" : "");
  const week = ins.coverage.find((c) => c.days === PULSE_DAYS);
  const cells = [
    pulseCell(`Số tin · ${PULSE_DAYS} ngày`, [fmtInt(cur.n), coverageBadge(week) || h("span", { class: "bdg", text: "bình thường" })],
      [`Thường ~${fmtDec(week.baseline_daily_avg * PULSE_DAYS)} tin / ${PULSE_DAYS} ngày (${BASE_DAYS} ngày trước có ${fmtInt(week.baseline_n)} tin); ${PULSE_DAYS} ngày trước đó: ${fmtInt(prev.n)} tin`,
        h("br"), coverageLine(ins)]),
  ];
  const d = ins.delta.avg_score;
  cells.push(pulseCell(`Sắc thái · ${PULSE_DAYS} ngày`,
    cur.avg_score === null ? ["–", h("small", { text: `n = ${fmtInt(cur.n_scored)}, chưa có tin đã chấm` })]
      : [h("span", { class: toneCls(cur.avg_score), text: fmtSignedScore(cur.avg_score) }),
        h("small", { text: `n = ${fmtInt(cur.n_scored)} tin đã chấm${cur.low_n ? " (mẫu nhỏ)" : ""}` }),
        d !== null ? h("small", { class: d >= SHIFT_MIN ? "p" : d <= -SHIFT_MIN ? "ng" : "faint",
          title: ins.delta.low_n ? "Một trong hai kỳ dưới 5 tin đã chấm: chênh lệch chưa đáng tin" : null,
          text: `${d > 0 ? "▲" : d < 0 ? "▼" : "●"} ${fmtSignedScore(d)}${ins.delta.low_n ? " (mẫu nhỏ)" : ""}` }) : null],
    prev.avg_score === null ? `${PULSE_DAYS} ngày trước: n = ${fmtInt(prev.n_scored)}, chưa có tin đã chấm`
      : `${PULSE_DAYS} ngày trước: ${fmtSignedScore(prev.avg_score)} (n = ${fmtInt(prev.n_scored)})`,
    cur.n_scored ? distBar({ levels: cur.levels }) : null));
  if (series) {
    cells.push(pulseCell(`Nhịp tin · ${SPARK_DAYS} ngày`, [fmtInt(series.reduce((a, p) => a + p.total, 0)), h("small", { text: "tin" })],
      `${fmtShortDate(series[0].period)} – ${fmtShortDate(series[series.length - 1].period)}; ${PULSE_DAYS} ngày cuối tô đậm`,
      sparkBars(series.map((p) => ({ date: p.period, total: p.total })), PULSE_DAYS,
        `Số tin mỗi ngày trong ${series.length} ngày, ${PULSE_DAYS} ngày cuối tô đậm`)));
  }
  clear(box,
    h("div", { class: "card-h" }, h("h2", { id: "pulse-title" }, "Nhịp tin gần đây"),
      h("span", { class: "sub", text: `${PULSE_DAYS} ngày tới ${fmtDate(ins.as_of)}, so với ${PULSE_DAYS} ngày liền trước` })),
    h("div", { class: `pulse-grid c${cells.length}` }, cells),
    h("div", { class: "card-f", text: "Mọi nguồn, chỉ tin có công ty là chủ thể; không phụ thuộc bộ lọc bên dưới. "
      + "Điểm sắc thái = trung bình điểm từng tin đã chấm, từ −1 đến +1; dưới 5 tin đã chấm thì điểm còn nhiễu (mẫu nhỏ). "
      + `Mức đưa tin = số tin/ngày so với trung bình của ${BASE_DAYS} ngày liền trước kỳ đó; dồn dập khi từ ${SPIKE_RATIO} lần trở lên và có ít nhất ${SPIKE_MIN_N} tin. ` +
      "Ngày cuối có thể chưa đủ ngày nên dễ bị đánh giá thấp." }));
  box.classList.remove("hidden");
}

async function loadPulseCard() {
  const box = $("#pulse");
  box.classList.add("hidden");
  const symbol = company.symbol;
  if (!sentimentOn() || !company.n_articles) return;
  try {
    const signal = signals.pulse();               // 1 signal cho cả 2 call (mỗi lần gọi signals.pulse() huỷ call trước)
    const [ins, ts] = await Promise.all([
      companyInsights(symbol, { window: PULSE_DAYS, top: 0, signal }),
      api(`/companies/${encodeURIComponent(symbol)}/timeseries`, { bucket: "day", group_by: "source",
        from: addDays(meta.data_through, -(SPARK_DAYS - 1)), to: meta.data_through }, { signal }).catch((err) => {
        if (isAbort(err)) throw err;
        return null;
      }),
    ]);
    if (!company || company.symbol !== symbol) return;
    renderPulse(ins, ts?.items || null);
  } catch (err) {
    if (!isAbort(err)) box.classList.add("hidden");           // chỉ là phần thêm: lỗi thì không hiện
  }
}

/** 3 tin tích cực mạnh nhất và 3 tin tiêu cực mạnh nhất (theo điểm của mô hình) trong 30 ngày tới ngày cuối có dữ liệu. */
async function loadNotable() {
  const card = $("#notable");
  card.classList.add("hidden");
  if (!sentimentOn() || !company?.n_articles) return;
  const symbol = company.symbol;
  try {
    const ins = await companyInsights(symbol, { window: NOTABLE_DAYS, top: 3, signal: signals.notable() });
    if (!company || company.symbol !== symbol || !(ins.top_positive.length || ins.top_negative.length)) return;
    const group = (title, color, items) => items.length ? [
      h("div", { class: "xsub" }, h("span", { class: "ldot", style: { background: color } }), title),
      h("ul", { class: "xlist" }, items.map((a) => h("li", null, externalLink(a.link, a.title, "t", false),
        h("div", { class: "m" }, labelPill(null, a.level), h("b", { text: fmtSignedScore(a.score) }), sourceTag(a),
          h("span", { class: "num", text: fmtShortDate(a.publication_date) })))))] : null;
    clear($("#notable-body"), group("Positive nhất", "var(--pos)", ins.top_positive), group("Negative nhất", "var(--neg)", ins.top_negative),
      h("p", { class: "note", style: { marginTop: "0.5rem" },
        text: `Xếp theo điểm của mô hình (−1 đến +1) trong ${NOTABLE_DAYS} ngày tới ${fmtDate(ins.as_of)}; tối đa 3 tin mỗi bên. Bấm tiêu đề để đọc bài gốc.` }));
    card.classList.remove("hidden");
  } catch (err) {
    if (!isAbort(err)) card.classList.add("hidden");
  }
}

// ---------------------------------------------------------------- biểu đồ

function renderSeries(ts) {
  const tone = chartView() === "tone" && ts.group_by === "level";
  $("#chart-title").textContent = tone ? `Tin positive và negative theo ${BUCKET_NAMES[ts.bucket]}` : `Số tin theo ${BUCKET_NAMES[ts.bucket]}`;
  let series;
  if (tone) {
    series = [{ key: "pos", name: "Positive (gồm neutral-positive)", color: "var(--pos)" },
      { key: "neg", name: "Negative (gồm neutral-negative)", color: "var(--neg)" }];
  } else if (ts.group_by === "label" || ts.group_by === "level") {
    series = (ts.group_by === "level" ? LEVEL_STACK : LABEL_STACK).filter((k) => ts.keys.includes(k))
      .filter((k) => k !== "unscored" || ts.items.some((p) => p.values.unscored))
      .map((k) => ({ key: k, name: LABEL_NAMES[k], color: LABEL_COLORS[k] }));
  } else {
    series = ts.keys.map((key, i) => {
      const src = sourceInfo(key);
      return { key, name: src?.name || key, color: sourceColor(src?.short_key || shortSource(key), i) };
    }).filter((s) => ts.items.some((p) => p.values[s.key]));
  }
  if (!ts.items.some((p) => p.total)) {
    emptyState($("#chart"), "Không có tin trong khoảng này", "Thử nới khoảng ngày hoặc chọn Tất cả nguồn.");
  } else {
    (tone ? renderToneBars : renderStackedBars)($("#chart"), { items: ts.items, series, bucket: ts.bucket });
    done($("#chart"));
  }
  $("#legend").replaceChildren(...series.map((s) =>
    h("span", null, h("span", { class: "ldot", style: { background: s.color } }), s.name)));
}

const baseParams = () => ({ from: state.from, to: state.to, source: state.source, mentions: state.mentions });

async function loadSeries() {
  syncFilters();
  loading($("#chart"), 1, 230, { pad: false });
  try {
    const ts = await api(`/companies/${encodeURIComponent(state.symbol)}/timeseries`, { ...baseParams(), group_by: groupBy() },
      { signal: signals.series() });
    renderSeries(ts);
  } catch (err) {
    if (!isAbort(err)) errorState($("#chart"), err, loadSeries);
  }
}

// ---------------------------------------------------------------- danh sách tin

function renderListHead(total) {
  $("#list-count").textContent = total === null ? "" : fmtInt(total);
  const filter = $("#list-filter");
  filter.replaceChildren();
  const picked = state.level || state.label;
  if (picked) {
    filter.append(h("span", { class: "ftag" }, LABEL_NAMES[picked],
      h("button", { type: "button", "aria-label": "Bỏ lọc nhãn", text: "×",
        onclick: () => update({ label: null, level: null, page: 1 }, { listOnly: true }) })));
  }
}

async function loadList({ scroll = false } = {}) {
  const box = $("#list");
  loading(box, 5, 54);
  renderListHead(null);
  const sort = sentimentOn() || !state.sort.startsWith("score") ? state.sort : "date_desc";
  try {
    const data = await api(`/companies/${encodeURIComponent(state.symbol)}/articles`, {
      from: state.from, to: state.to, source: state.source, mentions: state.mentions, label: state.label,
      level: state.level, sort, page: state.page, page_size: PAGE_SIZE,
    }, { signal: signals.list() });
    renderListHead(data.total);
    if (!data.items.length) {
      const picked = state.level || state.label;
      emptyState(box, picked ? `Không có tin ${LABEL_NAMES[picked].toLowerCase()}` : "Không có tin nào",
        "Trong khoảng ngày và nguồn đang chọn.");
      return;
    }
    done(box);
    box.replaceChildren(
      h("ul", { class: `alist${sentimentOn() ? "" : " nolab"}` },
        data.items.map((item) => articleRow(item, { withLabel: sentimentOn(), currentSymbol: company?.symbol }))),
      pager(data.page, data.total, data.page_size, (p) => update({ page: p }, { listOnly: true, scroll: true })));
    if (scroll) $("#list-top").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    if (!isAbort(err)) errorState(box, err, () => loadList());
  }
}

// ---------------------------------------------------------------- tải dữ liệu

function showPicker() {
  $("#company-area").classList.add("hidden");
  $("#no-symbol").classList.remove("hidden");
  if (!pickSearch) {
    pickSearch = mountSearch($("#pick-search"), { placeholder: "Tìm mã hoặc tên công ty, VD: HPG, hoa phat",
      onPick: (hit) => update({ symbol: hit.symbol, label: null, level: null, page: 1 }) });
  }
  pickSearch.input.focus();
}

async function load() {
  syncFilters();
  if (!state.symbol) { showPicker(); return; }
  $("#no-symbol").classList.add("hidden");
  $("#company-area").classList.remove("hidden");
  const params = baseParams();
  $("#company-area").classList.remove("not-found");
  if (company) { loading($("#cards"), 1, 86, { pad: false }); loading($("#chart"), 1, 230, { pad: false }); loading($("#list"), 5, 54); }
  else showLoading();
  try {
    if (!company || ![company.symbol, company.requested_symbol].includes(state.symbol.toUpperCase())) {
      summary = null;
      company = await api(`/companies/${encodeURIComponent(state.symbol)}`, {}, { signal: signals.company() });
      if (company.requested_symbol) {
        $("#notice").replaceChildren(h("p", { class: "notice",
          text: `${company.requested_symbol} là mã cũ của ${company.organ_name}; mã hiện tại là ${company.symbol}.` }));
        state.symbol = company.symbol;
        writeState(state, SCHEMA, { replace: true });
      } else {
        $("#notice").replaceChildren();
      }
      renderHead();
      loadPulseCard();
      loadNotable();
    }
    const base = `/companies/${encodeURIComponent(state.symbol)}`;
    const listPromise = loadList();
    const [sum, ts] = await Promise.all([
      api(`${base}/summary`, params, { signal: signals.summary() }),
      api(`${base}/timeseries`, { ...params, group_by: groupBy() }, { signal: signals.series() }),
    ]);
    summary = sum;
    syncFilters();
    renderCards();
    renderDonut();
    renderBySource();
    renderSeries(ts);
    await listPromise;
  } catch (err) {
    if (isAbort(err)) return;
    if (err.status === 404) {
      company = null;
      $("#company-area").classList.add("not-found");
      clear($("#cohead"), avatar(state.symbol.toUpperCase()), h("div", { class: "info" },
        h("h1", { text: state.symbol.toUpperCase() }),
        h("div", { class: "sub", text: "Không tìm thấy công ty có mã này. Thử tìm theo tên ở ô tìm phía trên." })));
      done($("#cohead"));
      $("#crumb-sym").textContent = state.symbol.toUpperCase();
      ["#cards", "#chart", "#list", "#by-source", "#names", "#legend"].forEach((s) => $(s).replaceChildren());
      renderListHead(null);
      return;
    }
    errorState($("#cards"), err, load);
    $("#chart").replaceChildren();
    $("#list").replaceChildren();
  }
}

window.addEventListener("popstate", () => {
  state = readState(SCHEMA);
  load();
});

getMeta().then((m) => {
  meta = m;
  buildFilters();
  load();
}).catch((err) => errorState($("#cards"), err, () => location.reload()));
