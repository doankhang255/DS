// Trang chủ cho người theo dõi thị trường: (1) thanh trạng thái: dữ liệu tới ngày nào, bao nhiêu tin mới từ lần xem trước;
// (2) 4 chỉ số 7 ngày; (3) sắc thái và độ rộng thị trường 30 ngày; (4) mã đang theo dõi; (5) điểm nóng: mã tin tăng đột biến /
// sắc thái đổi so với kỳ trước; (6) tin tín hiệu mạnh 3 ngày; (7) mã được đánh giá tốt nhất / tệ nhất; (8) dòng tin doanh nghiệp
// theo giờ (lọc theo báo hoặc theo mã theo dõi). Số liệu 2-6 do server tính (routers/insights.py, định nghĩa ở js/insight.js).

import { api, getMeta, isAbort, latest } from "./api.js";
import { $, clear, h, icon } from "./dom.js";
import {
  addDays, companyName, daysBetween, fmtClock, fmtDate, fmtDayTime, fmtInt, fmtRatio, fmtScore, fmtSignedScore, fmtTime, fmtWeekday,
  sourceColor, todayKey,
} from "./format.js";
import {
  BASE_DAYS, LOW_N, SHIFT_MIN, SPIKE_MIN_N, SPIKE_RATIO, companyInsights, coverageBadge, lowNBadge, marketMovers, marketOverview,
  marketSignals, pickMovers,
} from "./insight.js";
import { divBars } from "./chart.js";
import { done, emptyState, errorState, loading, renderChrome } from "./layout.js";
import { avatar, distBar, externalLink, labelPill, levelCounts, rankChange, sourceTag, symChips, withDaySeps } from "./list.js";
import { mountSearch } from "./search.js";
import { companyUrl } from "./url.js";
import { WATCH_MAX, getWatch, nameOf, onWatchChange, removeWatch, rememberName, toggleWatch } from "./watch.js";

const TYPE = "tin_cong_ty";
const PAGE = 30;                // số tin mỗi lần gọi API của dòng tin
const FEED_STEP = 12;           // mỗi lần "Xem thêm tin"
const RANK_WINDOW = 7;          // số ngày của 2 bảng xếp hạng và 4 chỉ số đầu trang
const RANK_LIMIT = 5;
const HOT_LIMIT = 5;
const HOT_WINDOWS = [{ days: 1, text: "Ngày cuối" }, { days: 3, text: "3 ngày" }, { days: 7, text: "7 ngày" }];

renderChrome("home");

let meta = null;
const feed = { source: "all", buffer: [], nextPage: 1, exhausted: false, days: { lastDay: null }, seen: new Set() };
const feedSignal = latest();
let hotDays = RANK_WINDOW;

loading($("#feed"), 6, 54);

// ---------------------------------------------------------------- "mới từ lần xem trước"

const SEEN_KEY = "finnews:seen-through";       // thời điểm bài mới nhất đã hiện ở lần xem trước (localStorage)
const SEEN_SESSION = "finnews:seen-prev";       // giữ nguyên trong 1 phiên: tải lại trang không làm mất dấu "mới"

function previousSeen() {
  try {
    const stored = sessionStorage.getItem(SEEN_SESSION);
    if (stored !== null) return stored || null;
    const prev = localStorage.getItem(SEEN_KEY) || "";
    sessionStorage.setItem(SEEN_SESSION, prev);
    return prev || null;
  } catch {
    return null;
  }
}

function markSeen(iso) {
  try {
    const cur = localStorage.getItem(SEEN_KEY);
    if (!cur || Date.parse(iso) > Date.parse(cur)) localStorage.setItem(SEEN_KEY, iso);
  } catch { /* chế độ riêng tư: bỏ qua */ }
}

const seenBefore = previousSeen();
const isNew = (a) => Boolean(seenBefore) && Date.parse(a.publication_date) > Date.parse(seenBefore);

// ---------------------------------------------------------------- thanh trạng thái

const chip = (cls, ...kids) => h("span", { class: `chip ${cls}` }, ...kids);
const statusState = { fresh: null, news: null };

function renderStatus() {
  const chips = [];
  if (statusState.fresh) chips.push(statusState.fresh);
  if (statusState.news) chips.push(statusState.news);
  clear($("#statuschips"), chips);
}

function setFreshness() {
  const lag = daysBetween(meta.data_through, todayKey());
  const stale = lag >= 3;
  statusState.fresh = chip(stale ? "warn" : "", "Dữ liệu tới ", h("b", { text: fmtDate(meta.data_through) }),
    stale ? ` · trễ ${lag} ngày` : null);
  if (stale) statusState.fresh.title = "Tin mới nhất trong kho là của ngày này: chỉ số bên dưới tính tới ngày đó, không phải tới hôm nay.";
  else if (meta.last_load?.finished_at) statusState.fresh.title = `Nạp dữ liệu lần cuối: ${fmtDayTime(meta.last_load.finished_at)}`;
  renderStatus();
}

/** items: các tin mới nhất (chưa lọc báo). Tính số tin mới từ lần xem trước, số mã, mã đang theo dõi có tin mới. */
function setNewChip(items, complete) {
  if (!seenBefore) return;
  const fresh = items.filter(isNew);
  const when = fmtDayTime(seenBefore);
  if (!fresh.length) {
    statusState.news = chip("", icon("check"), `Chưa có tin mới từ lần xem trước (${when})`);
  } else {
    const symbols = new Set(fresh.flatMap((a) => a.subjects));
    const mine = getWatch().filter((s) => symbols.has(s));
    const more = complete ? "" : "+";
    statusState.news = chip("new", h("b", { text: `${fmtInt(fresh.length)}${more}` }), ` tin mới từ lần xem trước (${when})`,
      symbols.size ? ` · ${fmtInt(symbols.size)}${more} mã` : null,
      mine.length ? ` · có tin về ${mine.slice(0, 4).join(", ")}${mine.length > 4 ? "…" : ""}` : null);
  }
  renderStatus();
}

function startClock() {
  const day = h("span");
  const time = h("span", { class: "clock num" });
  clear($("#dateline"), day, time);
  const tick = () => {
    const now = new Date();
    day.textContent = fmtWeekday(now.toISOString());
    time.textContent = fmtClock(now);
  };
  tick();
  setInterval(tick, 1000);
}

// ---------------------------------------------------------------- 4 chỉ số 7 ngày + thị trường 30 ngày

const pctText = (x) => `${Math.round(x * 100)}%`;
const moversCache = new Map();
/** Mỗi số ngày chỉ gọi 1 lần (bảng điểm nóng và chỉ số "mã tăng đột biến" dùng chung). */
function movers(days) {
  if (!moversCache.has(days)) {
    moversCache.set(days, marketMovers(days, { limit: 30 }).catch((err) => { moversCache.delete(days); throw err; }));
  }
  return moversCache.get(days);
}

const countArticles = (from, to) => api("/articles", { type: TYPE, from, to, page_size: 1 }).then((d) => d.total);

function kpi(label, value, sub, extra = null, tip = null) {
  return h("div", { class: "kpi", title: tip }, h("div", { class: "k", text: label }), h("div", { class: "v num" }, value),
    extra, h("div", { class: "s" }, sub));
}

function volumeDelta(cur, prev) {
  if (!prev) return null;
  const d = Math.round(((cur - prev) / prev) * 100);
  return h("small", { class: `dl ${d > 0 ? "vol" : "flat"}`, text: `${d > 0 ? "+" : ""}${d}%` });
}

/** Tin doanh nghiệp 7 ngày: từ /api/market/overview; lỗi thì tự đếm bằng /api/articles (không có so sánh kỳ trước). */
async function volumeTile(o) {
  if (o) {
    return kpi("Tin doanh nghiệp · 7 ngày", [fmtInt(o.n_articles), volumeDelta(o.n_articles, o.prev_n_articles)],
      `${fmtInt(o.prev_n_articles)} bài ở 7 ngày trước · ${fmtInt(o.n_tickers_covered)} mã có tin`, null,
      "Số bài loại Tin doanh nghiệp (mỗi bài đếm 1 lần) trong 7 ngày tới ngày cuối có dữ liệu, so với 7 ngày liền trước.");
  }
  try {
    const end = meta.data_through;
    const n = await countArticles(addDays(end, -(RANK_WINDOW - 1)), end);
    return kpi("Tin doanh nghiệp · 7 ngày", fmtInt(n), "Chưa so sánh được với kỳ trước.");
  } catch {
    return kpi("Tin doanh nghiệp · 7 ngày", "–", "Chưa tải được số liệu.");
  }
}

function toneTile(o) {
  const c = o.current;
  if (!c.n_scored) return kpi("Sắc thái · 7 ngày", "–", "Chưa có tin đã chấm.");
  const pos = c.positive / c.n_scored;
  const neg = c.negative / c.n_scored;
  const prev = o.previous.avg_score;
  return kpi("Sắc thái · 7 ngày", [pctText(pos), h("small", { class: "dl up", text: "positive" }),
    h("small", { class: "dl down", text: `${pctText(neg)} negative` })],
  [`n = ${fmtInt(c.n_scored)} tin đã chấm · điểm TB ${fmtSignedScore(c.avg_score)}`,
    prev !== null ? ` (kỳ trước ${fmtSignedScore(prev)})` : null, c.low_n ? " · mẫu nhỏ" : null],
  distBar({ levels: c.levels }),
  "Tỉ lệ tin ở mức positive và negative (không gồm neutral-positive / neutral-negative, hai mức này nằm trong thanh 5 màu bên dưới) trong số tin đã chấm của 7 ngày. Điểm TB: trung bình điểm từng tin, từ −1 đến +1.");
}

function breadthTile(o) {
  const b = o.breadth;
  if (b.share_positive === null) return kpi("Độ rộng · 7 ngày", "–", "Chưa đủ mã có tin đã chấm.");
  return kpi("Độ rộng · 7 ngày", [pctText(b.share_positive), h("small", { class: "dl up", text: "mã positive" }),
    h("small", { class: "dl down", text: `${pctText(b.share_negative)} negative` })],
  `Trong ${fmtInt(b.n_tickers)} mã có ≥ ${b.min_scored} tin đã chấm${b.low_n ? " (mẫu nhỏ)" : ""}`, null,
  `Mã nghiêng positive / negative = điểm TB trong 7 ngày từ +${fmtScore(b.lean_threshold)} / −${fmtScore(b.lean_threshold)}. Chỉ tính mã đủ ${b.min_scored} tin đã chấm.`);
}

function spikeTile(m) {
  const n = m.spikes.length;
  return kpi("Mã tin tăng đột biến", [n >= 30 ? "30+" : fmtInt(n), h("small", { class: "dl flat", text: "mã" })],
    n ? m.spikes.slice(0, 4).map((it) => it.symbol).join(", ") : "Chưa có mã nào gấp 2 lần mức thường ngày", null,
    "Số mã có số tin/ngày trong 7 ngày gấp từ 2 lần mức trung bình 30 ngày liền trước (tối thiểu 3 tin).");
}

async function loadKpis() {
  const box = $("#kpis");
  const [o, m] = await Promise.all([
    marketOverview(RANK_WINDOW).catch(() => null),
    movers(RANK_WINDOW).catch(() => null),
  ]);
  const tiles = [await volumeTile(o)];
  if (o) { tiles.push(toneTile(o), breadthTile(o)); }
  if (m) tiles.push(spikeTile(m));
  clear(box, tiles);
  done(box);
}

function kpiSkeleton() {
  const box = $("#kpis");
  box.replaceChildren(...[0, 1, 2, 3].map(() => h("div", { class: "kpi" }, h("div", { class: "skel", style: { height: "4.25rem" } }))));
}

const dayTitle = (iso) => fmtDate(iso).slice(0, 5);

/** 30 ngày: điểm sắc thái TB mỗi ngày và độ rộng mã nghiêng tích cực / tiêu cực mỗi ngày (ngày ít mẫu vẽ mờ). */
async function loadMarket() {
  const box = $("#market");
  let o;
  try {
    o = await marketOverview(30);
  } catch {
    return;                                       // chỉ là phần thêm: lỗi thì không hiện
  }
  const s = o.series;
  const c = o.current;
  const b = o.breadth;
  const tone = divBars(s.map((d) => ({ up: Math.max(d.avg_score || 0, 0), down: Math.max(-(d.avg_score || 0), 0), dim: d.n_scored < LOW_N,
    title: d.n_scored ? `${dayTitle(d.date)}: điểm ${fmtSignedScore(d.avg_score)} (n = ${d.n_scored} tin đã chấm)` : `${dayTitle(d.date)}: chưa có tin đã chấm` })),
  "Điểm sắc thái trung bình theo ngày trong 30 ngày", { max: 0.6 });
  const breadth = divBars(s.map((d) => ({ up: d.share_positive || 0, down: d.share_negative || 0, dim: d.low_n,
    title: d.n_tickers ? `${dayTitle(d.date)}: ${pctText(d.share_positive)} mã positive, ${pctText(d.share_negative)} negative (${d.n_tickers} mã)` : `${dayTitle(d.date)}: chưa có mã có tin đã chấm` })),
  "Tỉ lệ mã nghiêng positive và negative theo ngày trong 30 ngày", { max: 1 });
  const d = o.delta.avg_score;
  clear(box,
    h("div", { class: "card-h" }, h("h2", { id: "market-title" }, "Thị trường 30 ngày"),
      h("span", { class: "sub", text: `tới ${fmtDate(o.as_of)} · ${fmtInt(o.n_articles)} bài tin doanh nghiệp, ${fmtInt(o.n_tickers_covered)} mã` })),
    h("div", { class: "marketgrid" },
      h("div", { class: "mpanel" }, h("div", { class: "k", text: "Điểm sắc thái trung bình mỗi ngày" }),
        h("div", { class: "mv2 num" }, c.avg_score === null ? "–" : h("span", { class: c.avg_score > 0 ? "p" : c.avg_score < 0 ? "ng" : "", text: fmtSignedScore(c.avg_score) }),
          h("small", { text: `n = ${fmtInt(c.n_scored)} tin đã chấm` }),
          d !== null && !o.delta.low_n ? h("small", { class: d > 0 ? "p" : d < 0 ? "ng" : "faint", text: `${d > 0 ? "▲" : d < 0 ? "▼" : "●"} ${fmtSignedScore(d)} so với 30 ngày trước` }) : null),
        tone, h("div", { class: "axis2" }, h("span", { text: dayTitle(s[0].date) }), h("span", { text: dayTitle(s[s.length - 1].date) }))),
      h("div", { class: "mpanel" }, h("div", { class: "k", text: "Độ rộng: mã nghiêng positive (xanh) / negative (đỏ)" }),
        h("div", { class: "mv2 num" }, b.share_positive === null ? "–" : [h("span", { class: "p", text: pctText(b.share_positive) }), h("span", { class: "ng", text: pctText(b.share_negative) })],
          h("small", { text: `${fmtInt(b.n_tickers)} mã đủ ≥ ${b.min_scored} tin đã chấm` })),
        breadth, h("div", { class: "axis2" }, h("span", { text: dayTitle(s[0].date) }), h("span", { text: dayTitle(s[s.length - 1].date) })))),
    h("div", { class: "card-f", text: "Điểm sắc thái = trung bình điểm từng tin (−1 đến +1); cột xanh là ngày điểm dương, đỏ là điểm âm. Mã nghiêng positive / negative = điểm TB của mã "
      + `trong ngày từ +${fmtScore(b.lean_threshold)} / −${fmtScore(b.lean_threshold)}. Cột mờ: ngày ít tin (dưới ${LOW_N} tin đã chấm hoặc dưới ${LOW_N} mã, VD cuối tuần). Tin gắn mã chủ thể, số liệu của mô hình tự động, chỉ để tham khảo.` }));
  box.classList.remove("hidden");
}

// ---------------------------------------------------------------- tin tín hiệu mạnh (3 ngày)

async function loadSignals() {
  const box = $("#signals");
  let neg;
  let pos;
  try {
    [neg, pos] = await Promise.all([marketSignals("negative", { window: 3, limit: 5 }), marketSignals("positive", { window: 3, limit: 5 })]);
  } catch {
    return;
  }
  if (!neg.items.length && !pos.items.length) return;
  const card = (title, color, data) => h("section", { class: "card", "aria-labelledby": `sig-${data.direction}` },
    h("div", { class: "card-h" }, h("h2", { id: `sig-${data.direction}` }, h("span", { class: "ldot", style: { background: color } }), title)),
    h("ul", { class: "xlist sig" }, data.items.length ? data.items.map((a) => h("li", null, externalLink(a.link, a.title, "t", false),
      h("div", { class: "m" }, labelPill(null, a.level), h("b", { class: "num", text: fmtSignedScore(a.score) }),
        symChips([a.symbol], null, { [a.symbol]: a.level }), sourceTag(a), h("span", { class: "num", text: fmtDayTime(a.publication_date) }))))
      : h("li", { class: "faint", text: "Không có tin nào." })));
  clear(box,
    h("div", { class: "sechead" }, h("h2", { id: "signals-title", text: "Tin tín hiệu mạnh" }),
      h("span", { class: "sub", text: `3 ngày tới ${fmtDate(neg.as_of)}, xếp theo điểm của mô hình (−1 đến +1), mỗi bài 1 dòng` })),
    h("div", { class: "toprank" }, card("Negative nhất", "var(--neg)", neg), card("Positive nhất", "var(--pos)", pos)));
  box.classList.remove("hidden");
}

// ---------------------------------------------------------------- điểm nóng

const nameBlock = (it, badges) => h("div", { class: "n" }, h("b", null, it.symbol, badges), h("span", { text: companyName(it) }));

function spikeRow(it, days) {
  const exp = it.baseline_daily_avg * days;
  const expText = exp < 1 ? "<1" : `~${fmtInt(Math.round(exp))}`;
  return h("li", null, h("a", { class: "mv", href: companyUrl(it.symbol) }, avatar(it.symbol),
    nameBlock(it, [it.new_coverage ? h("span", { class: "bdg hot", title: "30 ngày trước không có tin nào", text: "mới" }) : null,
      it.low_n ? lowNBadge() : null]),
    h("div", { class: "val" }, h("b", { text: `${fmtInt(it.n_recent)} tin` }),
      h("span", { text: `thường ${expText} · ${fmtRatio(it.ratio)}` }),
      it.avg_score !== null ? h("span", { class: `tone ${it.avg_score > 0 ? "p" : it.avg_score < 0 ? "ng" : ""}`, text: `điểm ${fmtSignedScore(it.avg_score)}` }) : null)));
}

function toneRow(it) {
  const up = it.score_delta > 0;
  return h("li", null, h("a", { class: "mv", href: companyUrl(it.symbol) }, avatar(it.symbol),
    nameBlock(it, it.low_n ? lowNBadge() : null),
    h("div", { class: "val" },
      h("b", { class: up ? "p" : "ng", text: `${fmtSignedScore(it.prev_avg_score)} → ${fmtSignedScore(it.avg_score)}` }),
      h("span", { text: `n = ${fmtInt(it.n_scored)} (trước ${fmtInt(it.prev_n_scored)})` }))));
}

const HOT_CARDS = [
  { id: "spike", title: "Tin tăng đột biến", color: "var(--accent)", row: spikeRow, pick: (m) => pickMovers(m, "spike"),
    empty: () => `Chưa có mã nào có số tin/ngày gấp ${SPIKE_RATIO} lần mức ${BASE_DAYS} ngày trước (tối thiểu ${SPIKE_MIN_N} tin).` },
  { id: "up", title: "Sắc thái cải thiện", color: "var(--pos)", row: toneRow, sentiment: true,
    pick: (m) => pickMovers(m, "up"),
    empty: () => `Chưa có mã nào đủ tin đã chấm và điểm tăng từ ${fmtScore(SHIFT_MIN)} so với kỳ trước.` },
  { id: "down", title: "Sắc thái suy yếu", color: "var(--neg)", row: toneRow, sentiment: true,
    pick: (m) => pickMovers(m, "down"),
    empty: () => `Chưa có mã nào đủ tin đã chấm và điểm giảm từ ${fmtScore(SHIFT_MIN)} so với kỳ trước.` },
];

function buildHot() {
  const box = $("#hot");
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Kỳ so sánh" }, HOT_WINDOWS.map((w) =>
    h("button", { type: "button", "data-days": w.days, text: w.text, "aria-pressed": String(w.days === hotDays),
      onclick: () => { hotDays = w.days; syncHotSeg(); loadHot(); } })));
  box.replaceChildren(
    h("div", { class: "sechead" }, h("h2", { id: "hot-title", text: "Điểm nóng" }),
      h("span", { class: "sub", id: "hot-sub" }), h("div", { class: "r" }, seg)),
    h("div", { class: "hotgrid c3" }, HOT_CARDS.map((c) => h("section", { class: "card hotcard", "aria-labelledby": `hot-${c.id}-t` },
      h("div", { class: "card-h" }, h("h2", { id: `hot-${c.id}-t` }, h("span", { class: "ldot", style: { background: c.color } }), c.title)),
      h("ol", { class: "mv-list", id: `hot-${c.id}`, "aria-live": "polite" })))),
    h("details", { class: "how" }, h("summary", { text: "Cách tính" }),
      h("ul", null,
        h("li", { text: `Mức thường ngày của một mã = số tin có mã đó là chủ thể trong ${BASE_DAYS} ngày liền trước kỳ đang chọn, chia ${BASE_DAYS}.` }),
        h("li", { text: `Tăng đột biến: số tin/ngày trong kỳ từ ${SPIKE_RATIO} lần mức thường ngày trở lên, có ít nhất ${SPIKE_MIN_N} tin. Nếu ${BASE_DAYS} ngày trước không có tin nào, mã được gắn "mới". Xếp theo số tin vượt mức thường.` }),
        h("li", { text: `Điểm sắc thái = trung bình điểm của từng tin đã chấm, từ −1 đến +1. Cải thiện / suy yếu: điểm của kỳ chênh từ ${fmtScore(SHIFT_MIN)} so với kỳ liền trước cùng độ dài (VD 7 ngày so với 7 ngày trước đó); cần ít nhất ${SPIKE_MIN_N} tin đã chấm ở cả hai kỳ; mã đủ mẫu xếp trước mã mẫu nhỏ.` }),
        h("li", { text: `"Mẫu nhỏ" = dưới ${LOW_N} tin đã chấm (hoặc nền ít tin): điểm dao động mạnh, đừng đọc quá nhiều vào một mã chỉ có vài tin. Số tin n luôn hiển thị kèm.` }))));
  box.classList.remove("hidden");
}

function syncHotSeg() {
  document.querySelectorAll("#hot [data-days]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.days) === hotDays)));
}

async function loadHot() {
  const lists = HOT_CARDS.map((c) => $(`#hot-${c.id}`));
  lists.forEach((l) => loading(l, HOT_LIMIT, 40));
  const days = hotDays;
  try {
    const m = await movers(days);
    if (days !== hotDays) return;
    $("#hot-sub").textContent = `${days === 1 ? "ngày" : `${days} ngày tới`} ${fmtDate(m.as_of)}, so với ${days === 1 ? "ngày liền trước" : `${days} ngày liền trước`} (tin đột biến: so với ${BASE_DAYS} ngày)`;
    HOT_CARDS.forEach((c, i) => {
      const rows = c.pick(m).slice(0, HOT_LIMIT);
      if (!rows.length) { emptyState(lists[i], "Không có mã nào", c.empty()); return; }
      done(lists[i]);
      lists[i].replaceChildren(...rows.map((it) => c.row(it, days)));
    });
  } catch (err) {
    if (isAbort(err)) return;
    if (err.code === "no_sentiment") { $("#hot").classList.add("hidden"); return; }
    lists.forEach((l) => errorState(l, err, () => loadHot()));
  }
}

// ---------------------------------------------------------------- tốt nhất / tệ nhất 7 ngày

const BOARDS = [
  { metric: "positive", title: "Được đánh giá tốt nhất", color: "var(--pos)" },
  { metric: "negative", title: "Bị đánh giá tệ nhất", color: "var(--neg)" },
];

function boardRow(r) {
  const scored = (r.positive || 0) + (r.neutral || 0) + (r.negative || 0);
  return h("li", null, h("a", { href: companyUrl(r.symbol) },
    h("span", { class: "no num", text: String(r.rank) }), avatar(r.symbol),
    h("div", { class: "n" }, h("b", { text: r.symbol }), h("span", { text: companyName(r) })),
    h("span", { class: "tot num", title: `${fmtInt(scored)} tin đã chấm` }, h("b", { text: fmtInt(r.total) }), " tin"),
    h("div", { class: "rt", title: `Điểm ${fmtSignedScore(r.rank_score)} trên ${fmtInt(scored)} tin đã chấm` },
      distBar(r),
      levelCounts(r, "cnts lvc") || h("span", { class: "cnts num" },
        h("b", { class: "p", title: "positive", text: fmtInt(r.positive) }), " · ",
        h("b", { class: "ng", title: "negative", text: fmtInt(r.negative) }), " · ",
        h("span", { title: "neutral", text: fmtInt(r.neutral) }))),
    rankChange(r.rank_change)));
}

function buildBoards() {
  const box = $("#toprank");
  box.replaceChildren(...BOARDS.map((b) => h("section", { class: "card board", "aria-labelledby": `board-${b.metric}` },
    h("div", { class: "card-h" },
      h("h2", { id: `board-${b.metric}` }, h("span", { class: "ldot", style: { background: b.color } }), b.title),
      h("span", { class: "sub", id: `board-${b.metric}-sub` }),
      h("div", { class: "r" }, h("a", { class: "more", href: `xep-hang.html?metric=${b.metric}&window=${RANK_WINDOW}` },
        "Bảng đầy đủ", icon("arrow")))),
    h("ol", { class: "board-list", id: `board-${b.metric}-list` }))));
  box.classList.remove("hidden");
}

async function loadBoards() {
  const lists = BOARDS.map((b) => $(`#board-${b.metric}-list`));
  lists.forEach((l) => loading(l, RANK_LIMIT, 34));
  try {
    const all = await Promise.all(BOARDS.map((b) => api("/rankings", { metric: b.metric, window: RANK_WINDOW, limit: RANK_LIMIT })));
    all.forEach((data, i) => {
      const { metric } = BOARDS[i];
      $(`#board-${metric}-sub`).textContent = `${data.window} ngày tới ${fmtDate(data.as_of)}`;
      if (!data.items.length) {
        emptyState(lists[i], "Chưa đủ tin đã chấm", `Chưa có mã nào đủ ${data.min_articles} tin đã chấm trong ${data.window} ngày`
          + ` với tin ${metric === "positive" ? "positive" : "negative"} trội hơn.`);
        return;
      }
      done(lists[i]);
      lists[i].replaceChildren(...data.items.map(boardRow));
    });
  } catch (err) {
    lists.forEach((l) => errorState(l, err, () => loadBoards()));
  }
}

// ---------------------------------------------------------------- mã theo dõi

/** Chạy tối đa `limit` việc cùng lúc (mỗi mã theo dõi gọi 2-3 API, tránh dồn hết 1 lúc). */
async function runLimited(tasks, limit = 3) {
  let next = 0;
  const worker = async () => { while (next < tasks.length) { const task = tasks[next]; next += 1; await task(); } };
  await Promise.all(Array.from({ length: Math.min(limit, tasks.length) }, worker));
}

/** Nhãn mức đưa tin nổi bật nhất: ưu tiên kỳ ngắn đang đột biến (ngày cuối, 3 ngày), không thì 7 ngày. */
function volumeNote(ins) {
  if (!ins.current.n) return h("span", { class: "bdg", text: "không có tin" });
  const hot = ins.coverage.find((c) => c.status === "spike" || c.status === "new");
  const c = hot || ins.coverage[ins.coverage.length - 1];
  const badge = coverageBadge(c);
  if (badge && hot && c.days < 7) badge.textContent += c.days === 1 ? " · ngày cuối" : ` · ${c.days} ngày`;
  return badge;
}

function toneLine(ins) {
  const cur = ins.current;
  if (cur.avg_score === null) return h("div", { class: "wsc" }, `Điểm sắc thái: chưa có tin đã chấm (n = ${fmtInt(cur.n_scored)})`);
  const d = ins.delta.avg_score;
  return h("div", { class: "wsc" }, "Điểm ", h("b", { class: cur.avg_score > 0 ? "p" : cur.avg_score < 0 ? "ng" : "", text: fmtSignedScore(cur.avg_score) }),
    ` (n = ${fmtInt(cur.n_scored)}${cur.low_n ? ", mẫu nhỏ" : ""})`,
    d !== null ? [" · ", h("span", { class: d >= SHIFT_MIN ? "p" : d <= -SHIFT_MIN ? "ng" : "faint",
      title: `7 ngày trước: ${fmtSignedScore(ins.previous.avg_score)} (n = ${fmtInt(ins.previous.n_scored)})`,
      text: `${d > 0 ? "▲" : d < 0 ? "▼" : "●"} ${fmtSignedScore(d)} so với 7 ngày trước` })] : null);
}

function fillTile(tile, ins, latestArticle) {
  const cur = ins.current;
  clear($(".wbody", tile),
    h("div", { class: "wstat" }, h("span", null, h("b", { class: "num", text: fmtInt(cur.n) }), ` tin · ${ins.window} ngày`), volumeNote(ins)),
    cur.n_scored ? distBar({ levels: cur.levels }) : null,
    toneLine(ins));
  const hl = $(".whl", tile);
  if (latestArticle) {
    clear(hl, h("span", { class: "tm num", text: fmtDayTime(latestArticle.publication_date) }),
      externalLink(latestArticle.link, latestArticle.title, "t", false));
  } else {
    clear(hl, h("span", { class: "faint", text: "Chưa có tin nào." }));
  }
}

function watchTile(symbol) {
  const name = nameOf(symbol);
  return h("div", { class: "wtile", "data-symbol": symbol },
    h("a", { class: "wlink", href: companyUrl(symbol) }, h("div", { class: "wh" }, avatar(symbol),
      h("div", { class: "n" }, h("b", { text: symbol }), h("span", { text: name || " " }))),
    h("div", { class: "wbody" }, h("div", { class: "skel", style: { height: "3.5rem" }, "aria-hidden": "true" }))),
    h("div", { class: "whl" }),
    h("button", { class: "wrm", type: "button", title: `Bỏ ${symbol} khỏi danh sách theo dõi`, "aria-label": `Bỏ theo dõi ${symbol}`,
      onclick: () => removeWatch(symbol) }, icon("close")));
}

let watchRun = 0;
async function renderWatch() {
  const box = $("#watch");
  const list = getWatch();
  const run = (watchRun += 1);
  const addBox = h("div", { class: "wadd" });
  const addMsg = h("span", { class: "wmsg", role: "status" });
  box.replaceChildren(
    h("div", { class: "card-h" }, h("h2", { id: "watch-title" }, h("span", { class: "ldot", style: { background: "var(--warn-text)" } }), "Mã theo dõi",
      list.length ? h("span", { class: "c num", text: `${list.length}/${WATCH_MAX}` }) : null),
    h("span", { class: "sub", text: list.length ? "7 ngày so với 7 ngày trước; mức đưa tin so với 30 ngày" : "" }),
    h("div", { class: "r" }, addMsg, addBox)));
  mountSearch(addBox, { label: "Thêm mã theo dõi", placeholder: "Thêm mã: gõ HPG, hoa phat…", onPick: (hit) => {
    rememberName(hit.symbol, hit.short_name || hit.organ_name);
    const ok = toggleWatch(hit.symbol);
    if (ok === null) addMsg.textContent = `Tối đa ${WATCH_MAX} mã: bỏ bớt một mã trước.`;
  } });
  if (!list.length) {
    box.append(h("div", { class: "state compact" },
      h("p", null, "Chưa theo dõi mã nào. Thêm mã ở ô trên (hoặc bấm ", icon("star"), " Theo dõi ở trang công ty) để thấy ngay: tin dồn dập, đổi sắc thái "
        + "và tin mới nhất của những mã bạn quan tâm. Danh sách chỉ lưu trong trình duyệt này.")));
    return;
  }
  const grid = h("div", { class: "wgrid" }, list.map(watchTile));
  box.append(grid);
  const tasks = list.map((symbol) => async () => {
    const tile = $(`[data-symbol="${symbol}"]`, grid);
    try {
      const [ins, arts, company] = await Promise.all([
        companyInsights(symbol, { window: RANK_WINDOW, top: 0 }),
        api(`/companies/${encodeURIComponent(symbol)}/articles`, { page_size: 1 }).catch(() => null),
        nameOf(symbol) ? null : api(`/companies/${encodeURIComponent(symbol)}`).catch(() => null),
      ]);
      if (run !== watchRun || !tile) return;
      if (company) {
        rememberName(symbol, company.short_name || company.organ_name);
        $(".n span", tile).textContent = company.short_name || company.organ_name;
      }
      fillTile(tile, ins, arts?.items?.[0] || null);
    } catch (err) {
      if (run !== watchRun || !tile) return;
      clear($(".wbody", tile), h("p", { class: "note", text: err.status === 404 ? "Không tìm thấy mã này." : "Chưa tải được số liệu." }));
    }
  });
  runLimited(tasks);
}

// ---------------------------------------------------------------- dòng tin doanh nghiệp

function feedRow(a) {
  const fresh = isNew(a);
  return h("li", { class: fresh ? "isnew" : null },
    h("span", { class: "tm num", text: fmtTime(a.publication_date) }),
    externalLink(a.link, a.title, "t", false),
    h("div", { class: "m" }, fresh ? h("span", { class: "newtag", text: "Mới" }) : null,
      symChips(a.subjects.slice(0, 3), null, a.subject_levels), sourceTag(a),
      a.category_label ? h("span", { text: a.category_label }) : null));
}

/** Dòng ngăn "từ lần xem trước" chèn trước tin cũ đầu tiên (chỉ khi xem tất cả báo và có tin mới). */
function rowWithDivider(a) {
  if (feed.source !== "all" || !seenBefore || feed.dividerDone) return feedRow(a);
  if (isNew(a)) return feedRow(a);
  feed.dividerDone = true;
  return [h("li", { class: "daysep newsep", role: "presentation", text: `Đã xem từ ${fmtDayTime(seenBefore)} trở về trước` }), feedRow(a)];
}

function resetFeed(source) {
  Object.assign(feed, { source, buffer: [], nextPage: 1, exhausted: false, days: { lastDay: null }, seen: new Set(), dividerDone: false, started: false });
  $("#feed").replaceChildren();
  $("#feed-sources").querySelectorAll("[data-source]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.source === source)));
}

/** Tin mới nhất của các mã đang theo dõi (mỗi mã 1 lần gọi, gộp lại theo giờ). */
async function fillWatchBuffer(signal) {
  const lists = await Promise.all(getWatch().map((s) =>
    api(`/companies/${encodeURIComponent(s)}/articles`, { page_size: 8 }, { signal }).then((d) => d.items).catch((err) => {
      if (isAbort(err)) throw err;
      return [];
    })));
  const merged = new Map();
  for (const a of lists.flat()) if (!merged.has(a.article_id)) merged.set(a.article_id, a);
  feed.buffer = [...merged.values()].sort((x, y) => Date.parse(y.publication_date) - Date.parse(x.publication_date)).slice(0, 36);
  feed.exhausted = true;
}

async function feedMore() {
  const more = $("#feed-more");
  const box = $("#feed");
  more.disabled = true;
  more.textContent = "Đang tải…";
  const first = !feed.started;
  feed.started = true;
  if (first) loading(box, 6, 54);
  let loadedFirstPage = null;
  try {
    if (feed.source === "watch") {
      if (first) await fillWatchBuffer(feedSignal());
    } else {
      while (feed.buffer.length < FEED_STEP && !feed.exhausted) {
        const data = await api("/articles", { type: TYPE, source: feed.source, sort: "date_desc", page: feed.nextPage,
          page_size: PAGE }, { signal: feedSignal() });
        if (feed.nextPage === 1) loadedFirstPage = data;
        feed.nextPage += 1;
        for (const a of data.items) {
          if (!feed.seen.has(a.article_id)) { feed.seen.add(a.article_id); feed.buffer.push(a); }
        }
        if (!data.items.length || data.page * data.page_size >= data.total) feed.exhausted = true;
      }
    }
  } catch (err) {
    if (isAbort(err)) return;
    if (first) { feed.started = false; errorState(box, err, () => feedMore()); }
    more.disabled = false;
    clear(more, "Thử tải lại", icon("arrow"));
    return;
  }
  if (first) { box.replaceChildren(); done(box); }
  if (loadedFirstPage && feed.source === "all") {
    const items = loadedFirstPage.items;
    if (items.length) {
      setNewChip(items, items.length < PAGE || !isNew(items[items.length - 1]));
      markSeen(items[0].publication_date);
    }
  }
  const batch = feed.buffer.splice(0, FEED_STEP);
  if (first && !batch.length) {
    emptyState(box, "Không có tin nào", feed.source === "watch" ? "Các mã đang theo dõi chưa có tin." : "Báo này chưa có tin doanh nghiệp.");
  } else {
    box.append(...withDaySeps(batch, rowWithDivider, feed.days));
  }
  const left = feed.buffer.length || !feed.exhausted;
  more.classList.toggle("hidden", !left);
  more.disabled = false;
  clear(more, "Xem thêm tin", icon("arrow"));
}

function buildFeedChips() {
  const chipsBox = $("#feed-sources");
  const draw = () => {
    const watching = getWatch().length > 0;
    if (!watching && feed.source === "watch") { resetFeed("all"); feedMore(); }
    clear(chipsBox,
      h("button", { class: "fchip", type: "button", "data-source": "all", "aria-pressed": String(feed.source === "all"), text: "Tất cả" }),
      watching ? h("button", { class: "fchip", type: "button", "data-source": "watch", "aria-pressed": String(feed.source === "watch") },
        icon("star", "icon fill"), "Mã theo dõi") : null,
      meta.sources.map((s, i) => h("button", { class: "fchip", type: "button", "data-source": s.short_key,
        "aria-pressed": String(feed.source === s.short_key) },
      h("span", { class: "sdot", style: { background: sourceColor(s.short_key, i) } }), s.name)));
  };
  draw();
  chipsBox.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-source]");
    if (!btn || btn.dataset.source === feed.source) return;
    resetFeed(btn.dataset.source);
    feedMore();
  });
  $("#feed-more").addEventListener("click", () => feedMore());
  return draw;
}

// ---------------------------------------------------------------- khởi động

startClock();
kpiSkeleton();

getMeta().then((m) => {
  meta = m;
  setFreshness();
  const redrawChips = buildFeedChips();
  renderWatch();
  onWatchChange(() => { renderWatch(); redrawChips(); });
  loadKpis();
  if (meta.features.sentiment) {
    loadMarket();
    buildBoards();
    loadBoards();
    buildHot();
    loadHot();
    loadSignals();
  }
  feedMore();
}).catch((err) => {
  errorState($("#feed"), err, () => location.reload());
  $("#feed-more").classList.add("hidden");
  $("#kpis").replaceChildren();
});
