// Trang Xếp hạng (cho người lọc ý tưởng): bảng mã theo tin tích cực / tiêu cực / số tin, và 3 bảng biến động so với kỳ
// trước (tin tăng đột biến, sắc thái cải thiện, sắc thái suy yếu; do server tính, định nghĩa ở js/insight.js).
// Chọn số ngày (nút nhanh hoặc tự nhập 1–365; bảng biến động tối đa 90 ngày), chọn nguồn.

import { api, getMeta, isAbort, latest } from "./api.js";
import { $, h, icon } from "./dom.js";
import { companyName, fmtDate, fmtInt, fmtRatio, fmtScore, fmtSignedScore } from "./format.js";
import { BASE_DAYS, LOW_N, SHIFT_MIN, SPIKE_MIN_N, SPIKE_RATIO, lowNBadge, marketMovers, pickMovers } from "./insight.js";
import { done, emptyState, errorState, loading, renderChrome } from "./layout.js";
import { avatar, distBar, levelCounts, rankChange } from "./list.js";
import { companyUrl, readState, writeState } from "./url.js";

const SCHEMA = {
  window: { default: 30, type: "int" },
  metric: { default: "positive" },
  source: { default: "all" },
};
const METRICS = [
  { key: "positive", text: "Tích cực nhất", sentiment: true },
  { key: "negative", text: "Tiêu cực nhất", sentiment: true },
  { key: "mentions", text: "Nhiều tin nhất" },
  { key: "spike", text: "Tin tăng đột biến", mover: true },
  { key: "up", text: "Sắc thái cải thiện", mover: true, sentiment: true },
  { key: "down", text: "Sắc thái suy yếu", mover: true, sentiment: true },
];
const isMover = (key) => METRICS.find((m) => m.key === key)?.mover === true;
const PRESETS = [1, 3, 7, 30, 90];
const MAX_WINDOW = 365;
const MAX_MOVER_WINDOW = 90;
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
  if (!meta.features.sentiment && METRICS.find((m) => m.key === state.metric).sentiment) state.metric = "mentions";
  if (isMover(state.metric) && state.window > MAX_MOVER_WINDOW) state.window = MAX_MOVER_WINDOW;
}

function buildControls() {
  const sentiment = meta.features.sentiment;
  const tabs = $("#rank-tabs");
  tabs.replaceChildren(...METRICS.map((m) => h("button", {
    type: "button", role: "tab", "data-metric": m.key, text: m.text,
    disabled: !sentiment && m.sentiment,
    title: !sentiment && m.sentiment ? "Chưa có nhãn tích cực / tiêu cực" : null,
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
    const w = Math.min(isMover(state.metric) ? MAX_MOVER_WINDOW : MAX_WINDOW, Math.max(1, n));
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
    if (selected) b.scrollIntoView({ block: "nearest", inline: "nearest" });
  });
  const mover = isMover(state.metric);
  document.querySelectorAll("#r-window [data-window]").forEach((b) => {
    b.setAttribute("aria-pressed", String(Number(b.dataset.window) === state.window));
    b.disabled = mover && Number(b.dataset.window) > MAX_MOVER_WINDOW;
    b.title = b.disabled ? `Bảng biến động so sánh tối đa ${MAX_MOVER_WINDOW} ngày` : "";
  });
  $("#r-days").max = String(mover ? MAX_MOVER_WINDOW : MAX_WINDOW);
  const custom = !PRESETS.includes(state.window);
  $("#r-days").value = custom ? String(state.window) : "";
  $("#r-days-box").classList.toggle("on", custom);
  $("#r-source").value = meta.sources.some((s) => s.short_key === state.source) ? state.source : "all";
}

function renderTable(data) {
  const sentiment = data.items.some((it) => it.positive !== null);
  const scoreCol = data.metric !== "mentions";
  const rows = data.items.map((it) => h("tr", null,
    h("td", { class: "rk num" }, it.rank <= 3 ? h("b", { text: String(it.rank) }) : String(it.rank)),
    h("td", null, h("a", { class: "co", href: companyUrl(it.symbol) }, avatar(it.symbol),
      h("div", { class: "n" }, h("b", { text: it.symbol }), h("span", { text: companyName(it) })))),
    sentiment ? h("td", { class: "dist" }, distBar(it),
      h("div", { class: "lg num" },
        levelCounts(it) || [h("span", { class: "p", text: fmtInt(it.positive) }), "·",
          h("span", { class: "ng", text: fmtInt(it.negative) }), "·", h("span", { text: fmtInt(it.neutral) })],
        it.unscored ? h("span", { text: `· ${fmtInt(it.unscored)} chưa chấm` }) : null)) : null,
    h("td", { class: `r num${scoreCol ? " hide-m" : ""}`, text: fmtInt(it.total) }),
    scoreCol ? h("td", { class: "r num score", title: it.avg_score !== null && it.avg_score !== undefined ? `Điểm TB của từng tin: ${fmtSignedScore(it.avg_score)}` : null },
      fmtSignedScore(it.rank_score),
      h("small", { text: `n = ${fmtInt(it.n_scored ?? ((it.positive || 0) + (it.neutral || 0) + (it.negative || 0)))}` }),
      it.low_n ? lowNBadge() : null) : null,
    scoreCol ? h("td", { class: "r num hide-m", title: it.prev_rank_score === null || it.prev_rank_score === undefined ? "Kỳ trước chưa có điểm" : `Kỳ trước: ${fmtSignedScore(it.prev_rank_score)}` },
      it.score_delta === null || it.score_delta === undefined ? "–"
        : h("span", { class: it.score_delta > 0 ? "p" : it.score_delta < 0 ? "ng" : "faint", text: `${it.score_delta > 0 ? "▲" : it.score_delta < 0 ? "▼" : "●"} ${fmtSignedScore(it.score_delta)}` })) : null,
    h("td", { class: "r" }, rankChange(it.rank_change))));
  return h("table", { class: "rank" },
    h("thead", null, h("tr", null,
      h("th", { scope: "col", class: "rk", text: "#" }),
      h("th", { scope: "col", text: "Công ty" }),
      sentiment ? h("th", { scope: "col", class: "dist",
        text: data.items.some((it) => it.levels) ? "Phân bố 5 mức (tích cực → tiêu cực)" : "Tích cực · tiêu cực · trung lập" })
        : null,
      h("th", { scope: "col", class: `r${scoreCol ? " hide-m" : ""}`, text: "Số tin" }),
      scoreCol ? h("th", { scope: "col", class: "r", title: "Điểm sắc thái và số tin đã chấm (n)", text: "Điểm (n)" }) : null,
      scoreCol ? h("th", { scope: "col", class: "r hide-m", title: "Điểm xếp hạng so với kỳ liền trước cùng độ dài", text: "Đổi điểm" }) : null,
      h("th", { scope: "col", class: "r", text: "Hạng" }))),
    h("tbody", null, rows));
}

// ---------------------------------------------------------------- bảng biến động (API /api/market/movers)

function renderMovers(rows, kind, m) {
  const tone = kind !== "spike";
  const trs = rows.map((it, i) => h("tr", null,
    h("td", { class: "rk num" }, i < 3 ? h("b", { text: String(i + 1) }) : String(i + 1)),
    h("td", null, h("a", { class: "co", href: companyUrl(it.symbol) }, avatar(it.symbol),
      h("div", { class: "n" }, h("b", { text: it.symbol }), h("span", { text: companyName(it) })))),
    tone ? [
      h("td", { class: "r num score" }, fmtSignedScore(it.avg_score),
        h("small", { text: `n = ${fmtInt(it.n_scored)}` }), it.low_n ? lowNBadge() : null),
      h("td", { class: "r num hide-m" }, fmtSignedScore(it.prev_avg_score), h("small", { text: `n = ${fmtInt(it.prev_n_scored)}` })),
      h("td", { class: "r num score" }, h("span", { class: it.score_delta > 0 ? "p" : "ng", text: `${it.score_delta > 0 ? "▲" : "▼"} ${fmtSignedScore(it.score_delta)}` })),
      h("td", { class: "r num hide-m" }, fmtInt(it.n), h("small", { text: `trước ${fmtInt(it.prev_n)}` })),
    ] : [
      h("td", { class: "r num ratio-cell" }, h("b", { text: fmtInt(it.n_recent) }),
        h("small", { text: it.baseline_daily_avg * m.window < 1 ? "thường <1" : `thường ~${fmtInt(Math.round(it.baseline_daily_avg * m.window))}` })),
      h("td", { class: "r num ratio-cell" }, h("b", { text: fmtRatio(it.ratio) }),
        h("small", { class: "hide-m", text: it.new_coverage ? "mới xuất hiện" : `nền ${fmtInt(it.baseline_n)} tin` })),
      h("td", { class: "r num score" }, it.avg_score === null ? "–" : fmtSignedScore(it.avg_score), it.low_n ? lowNBadge() : null),
    ]));
  return h("table", { class: "rank" },
    h("thead", null, h("tr", null,
      h("th", { scope: "col", class: "rk", text: "#" }),
      h("th", { scope: "col", text: "Công ty" }),
      tone ? [
        h("th", { scope: "col", class: "r", title: "Điểm sắc thái TB của kỳ và số tin đã chấm", text: "Điểm (n)" }),
        h("th", { scope: "col", class: "r hide-m", title: "Điểm TB của kỳ liền trước cùng độ dài", text: "Kỳ trước" }),
        h("th", { scope: "col", class: "r", text: "Đổi" }),
        h("th", { scope: "col", class: "r hide-m", text: "Số tin" }),
      ] : [
        h("th", { scope: "col", class: "r", title: "Số tin trong kỳ và mức thường thấy trong cùng số ngày", text: "Số tin" }),
        h("th", { scope: "col", class: "r", title: `So với trung bình ${BASE_DAYS} ngày liền trước`, text: "Gấp" }),
        h("th", { scope: "col", class: "r", title: "Điểm sắc thái TB của các tin trong kỳ", text: "Điểm TB" }),
      ])),
    h("tbody", null, trs));
}

const MOVER_TEXT = {
  spike: { empty: () => `Chưa có mã nào có số tin/ngày gấp ${SPIKE_RATIO} lần mức ${BASE_DAYS} ngày trước (tối thiểu ${SPIKE_MIN_N} tin trong kỳ).`,
    note: (d) => `Tăng đột biến: số tin/ngày trong ${d} ngày từ ${SPIKE_RATIO} lần mức thường ngày (trung bình ${BASE_DAYS} ngày liền trước kỳ) trở lên, `
      + `ít nhất ${SPIKE_MIN_N} tin; "mới xuất hiện" = ${BASE_DAYS} ngày trước không có tin. Xếp theo số tin vượt mức thường (để mã chỉ vài tin không đứng đầu vì nền bằng 0). Điểm TB: trung bình điểm từng tin đã chấm trong kỳ (−1 đến +1). ` },
  up: { empty: () => `Chưa có mã nào đủ tin đã chấm và điểm tăng từ ${fmtScore(SHIFT_MIN)} so với kỳ trước.`,
    note: (d) => `Điểm sắc thái TB của ${d} ngày tăng từ ${fmtScore(SHIFT_MIN)} trở lên so với ${d} ngày liền trước; cần ít nhất ${SPIKE_MIN_N} tin đã chấm ở cả hai kỳ; mã đủ mẫu xếp trước mã mẫu nhỏ. ` },
  down: { empty: () => `Chưa có mã nào đủ tin đã chấm và điểm giảm từ ${fmtScore(SHIFT_MIN)} so với kỳ trước.`,
    note: (d) => `Điểm sắc thái TB của ${d} ngày giảm từ ${fmtScore(SHIFT_MIN)} trở lên so với ${d} ngày liền trước; cần ít nhất ${SPIKE_MIN_N} tin đã chấm ở cả hai kỳ. ` },
};
const TONE_NOTE = `"Mẫu nhỏ" = dưới ${LOW_N} tin đã chấm: điểm dao động mạnh. Nhãn do mô hình tự động chấm, chỉ để tham khảo, không phải khuyến nghị đầu tư.`;

async function loadMoversTab(body) {
  const m = await marketMovers(state.window, { source: state.source, limit: 30, signal: nextSignal() });
  done(body);
  const kind = state.metric;
  const rows = pickMovers(m, kind);
  if (!rows.length) emptyState(body, "Không có mã nào", MOVER_TEXT[kind].empty());
  else body.replaceChildren(renderMovers(rows, kind, m));
  $("#rank-note").textContent = `${state.window} ngày tới ${fmtDate(m.as_of)}. ${MOVER_TEXT[kind].note(state.window)}${TONE_NOTE}`;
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
    if (isMover(state.metric)) { await loadMoversTab(body); return; }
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
