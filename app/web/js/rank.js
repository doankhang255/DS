// Trang Xếp hạng: bảng mã theo tin tích cực / tiêu cực / số tin, chọn số ngày (nút nhanh hoặc tự nhập 1–365), chọn nguồn.

import { api, getMeta, isAbort, latest } from "./api.js";
import { $, h, icon } from "./dom.js";
import { companyName, fmtDate, fmtInt, fmtScore } from "./format.js";
import { done, emptyState, errorState, loading, renderChrome } from "./layout.js";
import { avatar, distBar } from "./list.js";
import { companyUrl, readState, writeState } from "./url.js";

const SCHEMA = {
  window: { default: 30, type: "int" },
  metric: { default: "positive" },
  source: { default: "all" },
};
const METRICS = [
  { key: "positive", text: "Tích cực nhất" },
  { key: "negative", text: "Tiêu cực nhất" },
  { key: "mentions", text: "Nhiều tin nhất" },
];
const PRESETS = [1, 3, 7, 30, 90];
const MAX_WINDOW = 365;
const LIMIT = 30;

renderChrome("rank");
document.querySelectorAll("[data-icon]").forEach((el) => el.replaceWith(icon(el.dataset.icon)));

let state = readState(SCHEMA);
let meta = null;
const nextSignal = latest();
loading($("#rank-body"), 8, 40);

function setState(patch) {
  state = { ...state, ...patch };
  writeState(state, SCHEMA);
  load();
}

function normalize() {
  if (!Number.isInteger(state.window) || state.window < 1 || state.window > MAX_WINDOW) state.window = SCHEMA.window.default;
  if (!METRICS.some((m) => m.key === state.metric)) state.metric = SCHEMA.metric.default;
  if (!meta.features.sentiment) state.metric = "mentions";
}

function buildControls() {
  const sentiment = meta.features.sentiment;
  const tabs = $("#rank-tabs");
  tabs.replaceChildren(...METRICS.map((m) => h("button", {
    type: "button", role: "tab", "data-metric": m.key, text: m.text,
    disabled: !sentiment && m.key !== "mentions",
    title: !sentiment && m.key !== "mentions" ? "Chưa có nhãn tích cực / tiêu cực" : null,
    onclick: () => setState({ metric: m.key }),
  })));
  tabs.addEventListener("keydown", (e) => {
    if (!["ArrowLeft", "ArrowRight"].includes(e.key)) return;
    const buttons = [...tabs.querySelectorAll("[role=tab]:not(:disabled)")];
    const i = buttons.indexOf(document.activeElement);
    if (i < 0) return;
    const next = buttons[(i + (e.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length];
    next.focus();
    next.click();
  });
  $("#r-window").replaceChildren(...PRESETS.map((w) => h("button", {
    type: "button", "data-window": String(w), text: `${w} ngày`, onclick: () => setState({ window: w }),
  })));
  // Ô tự nhập: áp dụng khi Enter hoặc rời ô; số ngoài khoảng kéo về 1 / 365, ô trống hoặc chữ thì trả lại như cũ.
  const days = $("#r-days");
  days.max = String(MAX_WINDOW);
  const apply = () => {
    const n = Math.round(Number(days.value));
    if (!days.value.trim() || !Number.isFinite(n)) { syncControls(); return; }
    const w = Math.min(MAX_WINDOW, Math.max(1, n));
    if (w === state.window) syncControls();
    else setState({ window: w });
  };
  days.addEventListener("change", apply);
  days.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); apply(); } });
  const select = $("#r-source");
  for (const s of meta.sources) select.append(h("option", { value: s.short_key, text: s.name }));
  select.addEventListener("change", () => setState({ source: select.value }));
}

function syncControls() {
  document.querySelectorAll("#rank-tabs [data-metric]").forEach((b) => {
    const selected = b.dataset.metric === state.metric;
    b.setAttribute("aria-selected", String(selected));
    b.tabIndex = selected ? 0 : -1;
  });
  document.querySelectorAll("#r-window [data-window]").forEach((b) =>
    b.setAttribute("aria-pressed", String(Number(b.dataset.window) === state.window)));
  const custom = !PRESETS.includes(state.window);
  $("#r-days").value = custom ? String(state.window) : "";
  $("#r-days-box").classList.toggle("on", custom);
  $("#r-source").value = meta.sources.some((s) => s.short_key === state.source) ? state.source : "all";
}

function change(c) {
  if (c === null) return h("span", { class: "chg new", title: "Kỳ trước chưa có trong bảng", text: "Mới" });
  if (c > 0) return h("span", { class: "chg up", title: `Lên ${c} hạng so với kỳ trước` }, icon("up"), String(c));
  if (c < 0) return h("span", { class: "chg down", title: `Xuống ${-c} hạng so với kỳ trước` }, icon("down"), String(-c));
  return h("span", { class: "chg", title: "Giữ hạng", text: "0" });
}

function renderTable(data) {
  const sentiment = data.items.some((it) => it.positive !== null);
  const scoreCol = data.metric !== "mentions";
  const rows = data.items.map((it) => h("tr", null,
    h("td", { class: "rk num" }, it.rank <= 3 ? h("b", { text: String(it.rank) }) : String(it.rank)),
    h("td", null, h("a", { class: "co", href: companyUrl(it.symbol) }, avatar(it.symbol),
      h("div", { class: "n" }, h("b", { text: it.symbol }), h("span", { text: companyName(it) })))),
    sentiment ? h("td", { class: "dist" }, distBar(it),
      h("div", { class: "lg num" }, h("span", { class: "p", text: fmtInt(it.positive) }), "·",
        h("span", { class: "ng", text: fmtInt(it.negative) }), "·", h("span", { text: fmtInt(it.neutral) }),
        it.unscored ? h("span", { text: `· ${fmtInt(it.unscored)} chưa chấm` }) : null)) : null,
    h("td", { class: `r num${scoreCol ? " hide-m" : ""}`, text: fmtInt(it.total) }),
    scoreCol ? h("td", { class: "r num score", text: fmtScore(it.rank_score) }) : null,
    h("td", { class: "r" }, change(it.rank_change))));
  return h("table", { class: "rank" },
    h("thead", null, h("tr", null,
      h("th", { scope: "col", class: "rk", text: "#" }),
      h("th", { scope: "col", text: "Công ty" }),
      sentiment ? h("th", { scope: "col", class: "dist", text: "Tích cực · tiêu cực · trung lập" }) : null,
      h("th", { scope: "col", class: `r${scoreCol ? " hide-m" : ""}`, text: "Số tin" }),
      scoreCol ? h("th", { scope: "col", class: "r", text: "Điểm" }) : null,
      h("th", { scope: "col", class: "r", text: "Hạng" }))),
    h("tbody", null, rows));
}

/** "ngày 30/11/2026 (ngày cuối có dữ liệu)" hoặc "12 ngày, 19/11/2026 – 30/11/2026". */
function spanText(data) {
  if (data.window === 1) return `ngày ${fmtDate(data.as_of)} (ngày cuối có dữ liệu)`;
  const [y, m, d] = data.as_of.slice(0, 10).split("-").map(Number);
  const from = new Date(Date.UTC(y, m - 1, d - (data.window - 1))).toISOString().slice(0, 10);
  return `${data.window} ngày, ${fmtDate(from)} – ${fmtDate(data.as_of)}`;
}

async function load() {
  normalize();
  syncControls();
  const body = $("#rank-body");
  loading(body, 8, 40);
  try {
    const data = await api("/rankings", { window: state.window, metric: state.metric, source: state.source, limit: LIMIT },
      { signal: nextSignal() });
    done(body);
    const span = spanText(data);
    if (!data.items.length) {
      emptyState(body, "Chưa đủ dữ liệu để xếp hạng",
        data.metric === "mentions" ? "Không có tin nào trong khoảng này."
          : `Chưa có mã nào đủ ${data.min_articles} tin đã chấm trong ${span} với tin `
            + `${data.metric === "positive" ? "tích cực" : "tiêu cực"} trội hơn. Thử chọn nhiều ngày hơn.`);
    } else {
      body.replaceChildren(renderTable(data));
    }
    const prev = data.window === 1 ? "ngày liền trước" : `${data.window} ngày liền trước`;
    $("#rank-note").textContent = data.metric === "mentions"
      ? `Số tin có công ty là chủ thể trong ${span}. Hạng: so với ${prev}.`
      : "Xếp theo nhãn tin do mô hình tự động chấm, chỉ để tham khảo, không phải khuyến nghị đầu tư. "
        + `Điểm = (tích cực − tiêu cực) / (số tin đã chấm + 5); chỉ xếp mã có ít nhất ${data.min_articles} tin đã chấm `
        + `trong ${span}. Hạng: so với ${prev}.`;
  } catch (err) {
    if (isAbort(err)) return;
    if (err.code === "no_sentiment") { setState({ metric: "mentions" }); return; }
    errorState(body, err, load);
  }
}

window.addEventListener("popstate", () => {
  state = readState(SCHEMA);
  load();
});

getMeta().then((m) => {
  meta = m;
  buildControls();
  load();
}).catch((err) => errorState($("#rank-body"), err, () => location.reload()));
