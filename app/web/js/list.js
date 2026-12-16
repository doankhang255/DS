// Mảnh giao diện dùng chung: ô màu của mã, chip mã, nguồn, thanh 3 màu, dòng tin (mở chi tiết tại chỗ), phân trang.

import { api } from "./api.js";
import { clear, h, icon } from "./dom.js";
import {
  LABEL_COLORS, LABEL_NAMES, LEVELS, avatarColor, dayKey, fmtDay, fmtDayTime, fmtTime, fmtWeekday, shortSource, sourceColor,
} from "./format.js";
import { companyUrl } from "./url.js";

export function avatar(symbol, cls = "ava") {
  const color = avatarColor(symbol);
  return h("span", { class: cls, "aria-hidden": "true", style: { background: `linear-gradient(135deg, ${color}, ${color}cc)` },
    text: symbol });
}

/** Nhãn của bài: 5 mức nếu API trả level, không thì 3 nhãn. */
export function labelPill(label, level = null) {
  const key = level || label || "unscored";
  return h("span", { class: `lab-pill ${key}`, text: LABEL_NAMES[key] });
}

/** Chip mã; levels = {mã: mức} (subject_levels của API) thì thêm chấm màu theo 5 mức. */
export function symChips(symbols, prefix = null, levels = null) {
  if (!symbols || !symbols.length) return null;
  return h("span", { class: "syms" }, prefix, symbols.map((s) => {
    const lv = levels?.[s];
    return h("a", { class: "sym", href: companyUrl(s), title: lv ? `${s}: ${LABEL_NAMES[lv]}` : null },
      lv ? h("i", { class: "lvdot", style: { background: LABEL_COLORS[lv] }, "aria-hidden": "true" }) : null, s,
      lv ? h("span", { class: "sr-only", text: ` (${LABEL_NAMES[lv]})` }) : null);
  }));
}

/** item có source (domain) và source_name. */
export function sourceTag(item, cls = "src") {
  return h("span", { class: cls }, h("span", { class: "sdot", style: { background: sourceColor(shortSource(item.source)) } }),
    item.source_name);
}

export function externalLink(href, text, cls = "t", withIcon = true) {
  return h("a", { class: cls, href, target: "_blank", rel: "noopener noreferrer" }, text, withIcon ? icon("external") : null);
}

/**
 * Thanh phân bố sắc thái, bỏ qua khi chưa có điểm. Có counts.levels (API trả 5 mức) thì 5 đoạn từ tích cực tới tiêu cực
 * (xanh đậm, xanh nhạt, xám, đỏ nhạt, đỏ đậm); không thì 3 đoạn như cũ.
 */
export function distBar(counts, cls = "mbar") {
  const fine = Boolean(counts.levels);
  const parts = fine ? LEVELS.map((k) => [k, LABEL_COLORS[k]])
    : [["positive", "var(--pos)"], ["negative", "var(--neg)"], ["neutral", "var(--neu)"]];
  const value = (k) => (fine ? counts.levels[k] : counts[k]) || 0;
  const sum = parts.reduce((acc, [k]) => acc + value(k), 0);
  if (!sum) return null;
  const title = parts.filter(([k]) => value(k)).map(([k]) => `${LABEL_NAMES[k]} ${value(k)}`).join(" · ");
  return h("span", { class: cls, title, "aria-hidden": "true" }, parts.filter(([k]) => value(k)).map(([k, color]) =>
    h("i", { style: { width: `${(value(k) / sum) * 100}%`, background: color } })));
}

/** Số tin theo 5 mức, mỗi mức 1 chấm màu + số (0 thì mờ); không có levels thì null. */
export function levelCounts(counts, cls = "lvc") {
  if (!counts.levels) return null;
  return h("span", { class: cls }, LEVELS.map((k) => h("span", { class: counts.levels[k] ? "" : "zero", title: LABEL_NAMES[k] },
    h("i", { class: "lvdot", style: { background: LABEL_COLORS[k] }, "aria-hidden": "true" }),
    h("span", { class: "num", text: new Intl.NumberFormat("vi-VN").format(counts.levels[k]) }),
    h("span", { class: "sr-only", text: ` ${LABEL_NAMES[k]}` }))));
}

/** Chip đổi hạng so với kỳ liền trước cùng độ dài (rank_change của /api/rankings). */
export function rankChange(c) {
  if (c === null || c === undefined) return h("span", { class: "chg new", title: "Kỳ trước chưa có trong bảng", text: "Mới" });
  if (c > 0) return h("span", { class: "chg up", title: `Lên ${c} hạng so với kỳ trước` }, icon("up"), String(c));
  if (c < 0) return h("span", { class: "chg down", title: `Xuống ${-c} hạng so với kỳ trước` }, icon("down"), String(-c));
  return h("span", { class: "chg", title: "Giữ hạng", text: "0" });
}

/** Nghiêng tích cực / tiêu cực theo số tin; null khi chưa có điểm. */
export function toneOf(counts) {
  if (counts.positive === null || counts.positive === undefined) return null;
  if (counts.positive > counts.negative) return { cls: "p", arrow: "up", mark: "▲", text: "Nghiêng positive" };
  if (counts.negative > counts.positive) return { cls: "n", arrow: "dn", mark: "▼", text: "Nghiêng negative" };
  return { cls: "", arrow: "eq", mark: "●", text: "Trung tính" };
}

/**
 * Dòng tin. opts.withLabel: nhãn bên trái (trang công ty); opts.currentSymbol: không lặp lại mã đang xem;
 * opts.timeOnly: chỉ ghi giờ (danh sách đã chia theo ngày).
 */
export function articleRow(item, { withLabel = false, currentSymbol = null, timeOnly = false } = {}) {
  const others = (item.subjects || []).filter((s) => s !== currentSymbol);
  const detail = h("div", { class: "detail hidden" });
  const toggle = h("button", { class: "lnk", type: "button", "aria-expanded": "false", text: "Chi tiết" });
  toggle.addEventListener("click", () => toggleDetail(item, detail, toggle));
  return h("li", null,
    withLabel ? labelPill(item.label, item.level) : null,
    externalLink(item.link, item.title),
    h("div", { class: "m" },
      symChips(others, currentSymbol ? "Cùng bài:" : null, item.subject_levels),
      item.is_subject === false ? h("span", { class: "tag", text: "nhắc qua" }) : null,
      sourceTag(item),
      h("span", { class: "num", title: fmtDayTime(item.publication_date),
        text: timeOnly ? fmtTime(item.publication_date) : fmtDay(item.publication_date) }),
      item.category_label ? h("span", { text: item.category_label }) : null,
      toggle),
    detail);
}

const SNIPPET_TEXT = {
  empty: "Bài không có tóm tắt.",
  disabled: "Chưa đọc được tóm tắt của bài.",
  unavailable: "Chưa đọc được tóm tắt lúc này, thử lại sau.",
};

async function toggleDetail(item, detail, toggle) {
  const open = detail.classList.toggle("hidden") === false;
  toggle.setAttribute("aria-expanded", String(open));
  toggle.textContent = open ? "Thu gọn" : "Chi tiết";
  if (!open || detail.dataset.loaded) return;
  detail.replaceChildren(h("p", { class: "sapo muted", text: "Đang tải…" }));
  try {
    const d = await api(`/articles/${item.article_id}`);
    detail.dataset.loaded = "1";
    const ok = d.snippet_status === "ok" && d.snippet;
    clear(detail,
      h("p", { class: ok ? "sapo" : "sapo muted", text: ok ? d.snippet : SNIPPET_TEXT[d.snippet_status] || SNIPPET_TEXT.empty }),
      d.companies.length ? h("table", null, h("tbody", null, d.companies.map((c) => h("tr", null,
        h("td", null, h("a", { class: "sym", href: companyUrl(c.symbol), text: c.symbol })),
        h("td", { class: "nm", text: c.organ_name }),
        h("td", { class: "faint", text: c.is_subject ? "chủ thể" : "nhắc qua" }),
        h("td", null, c.label ? labelPill(c.label, c.level) : null))))) : null);
  } catch (err) {
    detail.replaceChildren(h("p", { class: "sapo muted", text: err.message }));
  }
}

/**
 * Chèn dòng "Thứ Hai, 30/11/2026" trước tin đầu tiên của mỗi ngày. state.lastDay giữ ngày của dòng trước
 * (để nối thêm tin vào danh sách đang có). rowFn trả 1 phần tử hoặc 1 mảng phần tử.
 */
export function withDaySeps(items, rowFn, state = { lastDay: null }) {
  const out = [];
  for (const item of items) {
    const day = dayKey(item.publication_date);
    if (day !== state.lastDay) {
      out.push(h("li", { class: "daysep", role: "presentation", text: fmtWeekday(item.publication_date) }));
      state.lastDay = day;
    }
    out.push(...[rowFn(item)].flat());
  }
  return out;
}

/** 1 2 3 … 7; onPage(n) khi bấm. */
export function pager(page, total, pageSize, onPage, maxPage = 10000) {
  const last = Math.max(1, Math.min(Math.ceil(total / pageSize), maxPage));
  if (last <= 1) return h("nav", { class: "pager hidden" });
  const pages = new Set([1, last, page - 1, page, page + 1]);
  if (page <= 3) [2, 3, 4].forEach((p) => pages.add(p));
  if (page >= last - 2) [last - 3, last - 2, last - 1].forEach((p) => pages.add(p));
  const sorted = [...pages].filter((p) => p >= 1 && p <= last).sort((a, b) => a - b);
  const nav = h("nav", { class: "pager", "aria-label": "Phân trang" });
  nav.append(h("button", { type: "button", "aria-label": "Trang trước", disabled: page <= 1,
    onclick: () => onPage(page - 1) }, "‹"));
  let prev = 0;
  for (const p of sorted) {
    if (p - prev > 1) nav.append(h("span", { class: "gap", text: "…" }));
    nav.append(h("button", { type: "button", class: "num", text: new Intl.NumberFormat("vi-VN").format(p),
      "aria-current": p === page ? "page" : null, onclick: () => onPage(p) }));
    prev = p;
  }
  nav.append(h("button", { type: "button", "aria-label": "Trang sau", disabled: page >= last,
    onclick: () => onPage(page + 1) }, "›"));
  return nav;
}
