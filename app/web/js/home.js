// Trang chủ kiểu trang báo: tin tâm điểm (tin doanh nghiệp mới nhất có sapo) kèm biểu đồ nhỏ của mã, 5 tin mới nhất,
// 6 mã được nhắc nhiều, dòng tin doanh nghiệp theo giờ (lọc theo báo, xem thêm), top tích cực / tiêu cực.

import { api, getMeta, isAbort, latest } from "./api.js";
import { $, clear, h, icon } from "./dom.js";
import {
  LABEL_COLORS, LABEL_NAMES, LABEL_STACK, companyName, fmtDate, fmtDay, fmtInt, fmtShortDate, fmtTime, fmtWeekday,
  shortSource, sourceColor,
} from "./format.js";
import { done, emptyState, errorState, loading, mentionsRanking, renderChrome } from "./layout.js";
import { avatar, distBar, externalLink, sourceTag, symChips, toneOf, withDaySeps } from "./list.js";
import { renderSpark } from "./chart.js";
import { companyUrl } from "./url.js";

const TYPE = "tin_cong_ty";
const FIRST_PAGE = 30;          // trang đầu: tin tâm điểm + 5 tin mới nhất + phần đầu dòng tin
const FEED_STEP = 12;           // mỗi lần "Xem thêm tin"
const LEAD_TRIES = 5;           // thử tối đa 5 tin mới nhất để tìm tin có sapo
const WINDOWS = [1, 7, 30, 90];   // số ngày khác: trang Xếp hạng có ô tự nhập

renderChrome("home");

let meta = null;
const pinned = new Set();       // tin đã lên tâm điểm / tin mới nhất: dòng tin không lặp lại
const feed = { source: "all", buffer: [], nextPage: 1, exhausted: false, days: { lastDay: null }, seen: new Set() };
const feedSignal = latest();
const rankSignal = latest();
let rankWindow = 30;
let negCap = null;

loading($("#lead"), 5, 44, { pad: false });
loading($("#hot"), 5, 52);
loading($("#movers"), 1, 132, { pad: false });
loading($("#feed"), 6, 54);

// ---------------------------------------------------------------- tin tâm điểm + tin mới nhất

async function pickLead(items) {
  if (!meta.features.snippet) return { item: items[0], detail: null };
  for (const item of items.slice(0, LEAD_TRIES)) {
    try {
      const detail = await api(`/articles/${item.article_id}`);
      if (detail.snippet_status === "ok" && detail.snippet) return { item, detail };
    } catch { /* thử tin kế tiếp */ }
  }
  return { item: items[0], detail: null };
}

function renderLead(item, detail) {
  const sapo = detail?.snippet;
  clear($("#lead"),
    h("div", { class: "kicker" }, h("span", { class: "live", "aria-hidden": "true" }), "Tâm điểm · Doanh nghiệp"),
    h("h2", { class: "serif", id: "lead-title" }, externalLink(item.link, item.title, null, false)),
    sapo ? h("p", { class: "sapo", text: sapo }) : null,
    h("div", { class: "meta" }, symChips(item.subjects), sourceTag(item),
      h("span", { class: "num", text: `${fmtTime(item.publication_date)} · ${fmtDay(item.publication_date)}` }),
      h("a", { class: "btn sm", href: item.link, target: "_blank", rel: "noopener noreferrer" },
        `Đọc bài trên ${item.source_name}`, icon("external"))),
    h("ul", { class: "related hidden", id: "related", "aria-label": "Tin khác cùng mã" }),
    h("div", { class: "lead-chart hidden", id: "lead-chart" }));
  done($("#lead"));
  if (item.subjects.length) loadLeadCompany(item.subjects[0], item.article_id);
}

async function loadLeadCompany(symbol, leadId) {
  const base = `/companies/${encodeURIComponent(symbol)}`;
  try {
    const [sum, ts, arts] = await Promise.all([
      api(`${base}/summary`), api(`${base}/timeseries`), api(`${base}/articles`, { page_size: 4 }),
    ]);
    const related = arts.items.filter((a) => a.article_id !== leadId).slice(0, 2);
    if (related.length) {
      clear($("#related"), related.map((a) => h("li", null, h("div", null,
        externalLink(a.link, a.title, null, false),
        h("span", { text: `· ${a.source_name} ${fmtShortDate(a.publication_date)}` })))));
      $("#related").classList.remove("hidden");
    }
    if (!sum.total) return;
    let series;
    let counts;
    if (ts.group_by === "label") {
      series = LABEL_STACK.map((k) => ({ key: k, color: LABEL_COLORS[k] }));
      const s = sum.sentiment;
      counts = [h("b", { class: "p", text: `${fmtInt(s.positive)} tích cực` }), " · ",
        h("b", { class: "ng", text: `${fmtInt(s.negative)} tiêu cực` }), ` · ${fmtInt(s.neutral)} trung lập`];
    } else {
      series = ts.keys.map((key, i) => ({ key, color: sourceColor(shortSource(key), i) }));
      counts = [h("b", { text: `${fmtInt(sum.total)} tin` }), " từ ", `${Object.keys(sum.by_source).length} báo`];
    }
    const spark = h("div", { class: "spark", "aria-hidden": "true" });
    renderSpark(spark, { items: ts.items, series });
    clear($("#lead-chart"),
      h("div", null, h("div", { class: "cap" }, "Tin về ", h("b", { text: symbol }), " 3 tháng qua"),
        h("div", { class: "cnt" }, counts),
        h("a", { class: "more", href: companyUrl(symbol) }, `Xem diễn biến ${symbol}`, icon("arrow"))),
      spark);
    $("#lead-chart").classList.remove("hidden");
  } catch { /* phần thêm của tin tâm điểm: lỗi thì bỏ qua */ }
}

function renderHot(items) {
  clear($("#hot"), items.map((a) => h("li", null,
    externalLink(a.link, a.title, "t serif", false),
    h("div", { class: "m" }, symChips(a.subjects.slice(0, 2)),
      h("span", { class: "sdot", style: { background: sourceColor(shortSource(a.source)) } }),
      `${a.source_name} · ${fmtTime(a.publication_date)}`))));
  done($("#hot"));
}

async function loadFront() {
  try {
    const data = await api("/articles", { type: TYPE, sort: "date_desc", page: 1, page_size: FIRST_PAGE });
    if (!data.items.length) {
      emptyState($("#lead"), "Chưa có tin doanh nghiệp", "Kho tin chưa có bài nào được gắn mã công ty.");
      $("#hot").replaceChildren();
      emptyState($("#feed"), "Chưa có tin", null);
      $("#feed-more").classList.add("hidden");
      return;
    }
    const { item, detail } = await pickLead(data.items);
    pinned.add(item.article_id);
    renderLead(item, detail);
    const rest = data.items.filter((a) => a.article_id !== item.article_id);
    const hot = rest.slice(0, 5);
    hot.forEach((a) => pinned.add(a.article_id));
    renderHot(hot);
    // Dòng tin "Tất cả báo" nối tiếp ngay sau các tin trên.
    resetFeed("all", rest.slice(5), data.total <= FIRST_PAGE);
    feedMore();
  } catch (err) {
    errorState($("#lead"), err, () => location.reload());
    $("#hot").replaceChildren();
    $("#feed").replaceChildren();
    $("#feed-more").classList.add("hidden");
  }
}

// ---------------------------------------------------------------- dòng tin doanh nghiệp

function feedRow(a) {
  return h("li", null, h("span", { class: "tm num", text: fmtTime(a.publication_date) }),
    externalLink(a.link, a.title, "t", false),
    h("div", { class: "m" }, symChips(a.subjects.slice(0, 3)), sourceTag(a),
      a.category_label ? h("span", { text: a.category_label }) : null));
}

function resetFeed(source, buffer = [], exhausted = false) {
  Object.assign(feed, { source, buffer: [], nextPage: buffer.length ? 2 : 1, exhausted, days: { lastDay: null },
    seen: new Set(pinned) });
  for (const a of buffer) { feed.seen.add(a.article_id); feed.buffer.push(a); }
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
        page_size: FIRST_PAGE }, { signal: feedSignal() });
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

// ---------------------------------------------------------------- mã được nhắc nhiều

async function loadMovers() {
  try {
    const data = await mentionsRanking();
    $("#movers-sub").textContent = `7 ngày tới ${fmtDate(data.as_of)} · số tin${data.items.some((r) => r.positive !== null)
      ? " và sắc thái tin" : ""}`;
    if (!data.items.length) {
      emptyState($("#movers"), "Chưa có mã nào có tin trong 7 ngày", null);
      return;
    }
    $("#movers").replaceChildren(...data.items.slice(0, 6).map((r) => {
      const tone = toneOf(r);
      return h("a", { class: "card mv", href: companyUrl(r.symbol) },
        h("div", { class: "top" }, avatar(r.symbol), h("div", null, h("b", { text: r.symbol }), h("span", { text: companyName(r) }))),
        h("div", { class: "cnt num" }, fmtInt(r.total), h("small", { text: "tin" })),
        tone ? distBar(r) : null,
        tone ? h("span", { class: `tone ${tone.cls}`, text: `${tone.mark} ${tone.text}` })
          : h("span", { class: "tone", text: "trong 7 ngày" }));
    }));
    done($("#movers"));
  } catch (err) {
    errorState($("#movers"), err, () => loadMovers());
  }
}

// ---------------------------------------------------------------- cột phải: tích cực / tiêu cực nhất, hoặc nguồn tin

function miniRankRows(items, signed) {
  return items.map((r, i) => h("li", null, h("a", { href: companyUrl(r.symbol) },
    h("span", { class: "no", text: String(i + 1) }), avatar(r.symbol),
    h("div", { class: "n" }, h("b", { text: r.symbol }), h("span", { text: companyName(r) })),
    h("div", { class: "rt", title: `Điểm ${signed && r.rank_score > 0 ? "+" : ""}${r.rank_score?.toFixed(2) ?? "–"}` },
      distBar(r),
      h("span", { class: "cnts" }, h("b", { class: "p", text: fmtInt(r.positive) }), " · ",
        h("b", { class: "ng", text: fmtInt(r.negative) }), ` · ${fmtInt(r.neutral)}`)))));
}

function buildSide() {
  const side = $("#side");
  if (!meta.features.sentiment) {
    const max = Math.max(1, ...meta.sources.map((s) => s.n_articles));
    side.replaceChildren(h("section", { class: "card" },
      h("div", { class: "card-h" }, h("h2", { text: "Nguồn tin" })),
      h("div", { class: "card-b" }, meta.sources.map((s, i) => h("a", { class: "srcrow", href: `bai-bao.html?source=${s.short_key}` },
        h("span", { class: "nm" }, h("span", { class: "sdot", style: { background: sourceColor(s.short_key, i) } }), s.name),
        h("span", { class: "ct num", text: fmtInt(s.n_articles) }),
        h("span", { class: "tr" }, h("i", { style: { width: `${(s.n_articles / max) * 100}%`, background: sourceColor(s.short_key, i) } })),
        h("span", { class: "dt", text: `${fmtDate(s.min_date)} – ${fmtDate(s.max_date)}` }))))));
    return;
  }
  const seg = h("div", { class: "seg", role: "group", "aria-label": "Số ngày" }, WINDOWS.map((w) => h("button", {
    type: "button", "data-window": String(w), "aria-pressed": String(w === rankWindow), text: `${w}N`,
    "aria-label": `${w} ngày`, onclick: () => { rankWindow = w; loadRanks(); },
  })));
  negCap = h("span", { class: "faint", style: { fontSize: "12.5px" } });
  side.replaceChildren(
    h("section", { class: "card", "aria-labelledby": "pos-title" },
      h("div", { class: "card-h" }, h("h2", { id: "pos-title" }, h("span", { class: "ldot", style: { background: "var(--pos)" } }),
        "Tin tích cực nhất"), h("div", { class: "r" }, seg)),
      h("ol", { class: "mini-rank", id: "rank-pos" })),
    h("section", { class: "card", "aria-labelledby": "neg-title" },
      h("div", { class: "card-h" }, h("h2", { id: "neg-title" }, h("span", { class: "ldot", style: { background: "var(--neg)" } }),
        "Tin tiêu cực nhất"), h("div", { class: "r" }, negCap)),
      h("ol", { class: "mini-rank", id: "rank-neg" }),
      h("a", { class: "morelink", id: "rank-more", href: "xep-hang.html" }, "Bảng xếp hạng đầy đủ", icon("arrow"))),
    h("p", { class: "note", style: { margin: "0 4px" },
      text: "Nhãn tin do mô hình tự động chấm, chỉ để tham khảo, không phải khuyến nghị đầu tư." }));
}

async function loadRanks() {
  const side = $("#side");
  side.querySelectorAll("[data-window]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.window) === rankWindow)));
  negCap.textContent = `${rankWindow} ngày`;
  $("#rank-more").href = `xep-hang.html?window=${rankWindow}`;
  const boxes = { positive: $("#rank-pos"), negative: $("#rank-neg") };
  Object.values(boxes).forEach((b) => loading(b, 5, 30));
  const signal = rankSignal();
  try {
    const [pos, neg] = await Promise.all(["positive", "negative"].map((metric) =>
      api("/rankings", { metric, window: rankWindow, limit: 5 }, { signal })));
    for (const [data, key] of [[pos, "positive"], [neg, "negative"]]) {
      const box = boxes[key];
      if (!data.items.length) {
        emptyState(box, "Chưa đủ tin đã chấm",
          `Chưa có mã nào đủ ${data.min_articles} tin đã chấm trong ${data.window} ngày với tin ${LABEL_NAMES[key].toLowerCase()} trội hơn.`);
      } else {
        done(box);
        box.replaceChildren(...miniRankRows(data.items, key === "negative"));
      }
    }
  } catch (err) {
    if (isAbort(err)) return;
    Object.values(boxes).forEach((b) => errorState(b, err, () => loadRanks()));
  }
}

// ---------------------------------------------------------------- khởi động

getMeta().then((m) => {
  meta = m;
  clear($("#dateline"), h("span", { text: fmtWeekday(meta.data_through) }),
    h("span", { class: "faint", text: `· Tin từ ${meta.sources.map((s) => s.name).join(", ")}` }));
  buildFeedChips();
  buildSide();
  loadFront();
  loadMovers();
  if (meta.features.sentiment) loadRanks();
}).catch((err) => {
  errorState($("#lead"), err, () => location.reload());
  ["#hot", "#movers", "#feed"].forEach((s) => $(s).replaceChildren());
  $("#feed-more").classList.add("hidden");
});
