// Trang chủ: hàng đầu là mã được đánh giá tốt nhất / tệ nhất 7 ngày qua (theo sắc thái tin), bên dưới là dòng
// tin doanh nghiệp mới nhất theo giờ (lọc theo báo, xem thêm).

import { api, getMeta, isAbort, latest } from "./api.js";
import { $, clear, h, icon } from "./dom.js";
import { companyName, fmtClock, fmtDate, fmtInt, fmtTime, fmtWeekday, sourceColor } from "./format.js";
import { done, emptyState, errorState, loading, renderChrome } from "./layout.js";
import { avatar, distBar, externalLink, rankChange, sourceTag, symChips, withDaySeps } from "./list.js";
import { companyUrl } from "./url.js";

const TYPE = "tin_cong_ty";
const PAGE = 30;                // số tin mỗi lần gọi API của dòng tin
const FEED_STEP = 12;           // mỗi lần "Xem thêm tin"
const RANK_WINDOW = 7;          // số ngày của 2 bảng đầu trang
const RANK_LIMIT = 5;

renderChrome("home");

let meta = null;
const feed = { source: "all", buffer: [], nextPage: 1, exhausted: false, days: { lastDay: null }, seen: new Set() };
const feedSignal = latest();

loading($("#feed"), 6, 54);

// ---------------------------------------------------------------- tốt nhất / tệ nhất 7 ngày

const BOARDS = [
  { metric: "positive", title: "Được đánh giá tốt nhất", color: "var(--pos)" },
  { metric: "negative", title: "Bị đánh giá tệ nhất", color: "var(--neg)" },
];

function boardRow(r) {
  return h("li", null, h("a", { href: companyUrl(r.symbol) },
    h("span", { class: "no num", text: String(r.rank) }), avatar(r.symbol),
    h("div", { class: "n" }, h("b", { text: r.symbol }), h("span", { text: companyName(r) })),
    h("span", { class: "tot num" }, h("b", { text: fmtInt(r.total) }), " tin"),
    h("div", { class: "rt", title: `Điểm ${r.rank_score > 0 ? "+" : ""}${r.rank_score?.toFixed(2) ?? "–"}` },
      distBar(r),
      h("span", { class: "cnts num" },
        h("b", { class: "p", title: "tích cực", text: fmtInt(r.positive) }), " · ",
        h("b", { class: "ng", title: "tiêu cực", text: fmtInt(r.negative) }), " · ",
        h("span", { title: "trung lập", text: fmtInt(r.neutral) }))),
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
          + ` với tin ${metric === "positive" ? "tích cực" : "tiêu cực"} trội hơn.`);
        return;
      }
      done(lists[i]);
      lists[i].replaceChildren(...data.items.map(boardRow));
    });
  } catch (err) {
    lists.forEach((l) => errorState(l, err, () => loadBoards()));
  }
}

// ---------------------------------------------------------------- dòng tin doanh nghiệp

function feedRow(a) {
  return h("li", null, h("span", { class: "tm num", text: fmtTime(a.publication_date) }),
    externalLink(a.link, a.title, "t", false),
    h("div", { class: "m" }, symChips(a.subjects.slice(0, 3), null, a.subject_levels), sourceTag(a),
      a.category_label ? h("span", { text: a.category_label }) : null));
}

function resetFeed(source) {
  Object.assign(feed, { source, buffer: [], nextPage: 1, exhausted: false, days: { lastDay: null }, seen: new Set() });
  $("#feed").replaceChildren();
  $("#feed-sources").querySelectorAll("[data-source]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.source === source)));
}

async function feedMore() {
  const more = $("#feed-more");
  const box = $("#feed");
  more.disabled = true;
  more.textContent = "Đang tải…";
  const first = !box.children.length;
  if (first) loading(box, 6, 54);
  try {
    while (feed.buffer.length < FEED_STEP && !feed.exhausted) {
      const data = await api("/articles", { type: TYPE, source: feed.source, sort: "date_desc", page: feed.nextPage,
        page_size: PAGE }, { signal: feedSignal() });
      feed.nextPage += 1;
      for (const a of data.items) {
        if (!feed.seen.has(a.article_id)) { feed.seen.add(a.article_id); feed.buffer.push(a); }
      }
      if (!data.items.length || data.page * data.page_size >= data.total) feed.exhausted = true;
    }
  } catch (err) {
    if (isAbort(err)) return;
    if (first) { errorState(box, err, () => { box.replaceChildren(); feedMore(); }); }
    more.disabled = false;
    clear(more, "Thử tải lại", icon("arrow"));
    return;
  }
  if (first) { box.replaceChildren(); done(box); }
  const batch = feed.buffer.splice(0, FEED_STEP);
  if (first && !batch.length) emptyState(box, "Không có tin nào", "Báo này chưa có tin doanh nghiệp.");
  else box.append(...withDaySeps(batch, feedRow, feed.days));
  const left = feed.buffer.length || !feed.exhausted;
  more.classList.toggle("hidden", !left);
  more.disabled = false;
  clear(more, "Xem thêm tin", icon("arrow"));
}

function buildFeedChips() {
  clear($("#feed-sources"),
    h("button", { class: "fchip", type: "button", "data-source": "all", "aria-pressed": "true", text: "Tất cả" }),
    meta.sources.map((s, i) => h("button", { class: "fchip", type: "button", "data-source": s.short_key, "aria-pressed": "false" },
      h("span", { class: "sdot", style: { background: sourceColor(s.short_key, i) } }), s.name)));
  $("#feed-sources").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-source]");
    if (!btn || btn.dataset.source === feed.source) return;
    resetFeed(btn.dataset.source);
    feedMore();
  });
  $("#feed-more").addEventListener("click", () => feedMore());
}

// ---------------------------------------------------------------- ngày giờ hiện tại (giờ Việt Nam, chạy từng giây)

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

// ---------------------------------------------------------------- khởi động

startClock();

getMeta().then((m) => {
  meta = m;
  if (meta.features.sentiment) { buildBoards(); loadBoards(); }
  buildFeedChips();
  feedMore();
}).catch((err) => {
  errorState($("#feed"), err, () => location.reload());
  $("#feed-more").classList.add("hidden");
});
