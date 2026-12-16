// Trang Tin tức: cột lọc trái (loại tin kèm số tin, nguồn, khoảng ngày, công ty), ô tìm trong tiêu đề, danh sách có
// phân trang và chia theo ngày. "Quảng cáo", "Nội dung rỗng" và "Tất cả" chỉ hiện khi mở web trên máy chạy backend.

import { api, getMeta, isAbort, latest } from "./api.js";
import { $, debounce, h, icon } from "./dom.js";
import { LABEL_COLORS, LABEL_NAMES, LEVELS, TECH_TYPES, TYPE_NAMES, addDays, fmtInt, sourceColor } from "./format.js";
import { done, emptyState, errorState, loading, renderChrome } from "./layout.js";
import { articleRow, pager, withDaySeps } from "./list.js";
import { mountSearch } from "./search.js";
import { readState, writeState } from "./url.js";

const SCHEMA = {
  type: { default: "tin_cong_ty" },
  source: { default: "all" },
  from: { default: null },
  to: { default: null },
  q: { default: null },
  symbol: { default: null },
  level: { default: null },
  sort: { default: "date_desc" },
  page: { default: 1, type: "int" },
};
const PAGE_SIZE = 20;
const QUICK = [{ days: 1, text: "Ngày cuối" }, { days: 3, text: "3 ngày" }, { days: 7, text: "7 ngày" }, { days: 30, text: "30 ngày" }];

renderChrome("articles");
document.querySelectorAll("[data-icon]").forEach((el) => el.replaceWith(icon(el.dataset.icon)));

let state = readState(SCHEMA);
let meta = null;
let types = [];                 // loại tin hiện cho người xem này
const signals = { list: latest() };
const symbolSearch = mountSearch($("#f-symbol-slot"), {
  label: "Chỉ tin về công ty", placeholder: "Mã hoặc tên công ty",
  onPick: (hit) => { symbolSearch.setValue(""); update({ symbol: hit.symbol, page: 1 }); },
});
loading($("#list"), 6, 54);

function update(patch, { scroll = false } = {}) {
  state = { ...state, ...patch };
  writeState(state, SCHEMA);
  load({ scroll });
}

function filterParams() {
  return { source: state.source, from: state.from, to: state.to, q: state.q, symbol: state.symbol,
    level: meta?.features.sentiment && LEVELS.includes(state.level) ? state.level : null };
}

// ---------------------------------------------------------------- cột lọc

function option(group, key, label, { dot = null, tech = false } = {}) {
  return h("button", { type: "button", role: "radio", class: `opt${tech ? " tech" : ""}`, "data-group": group, "data-key": key,
    "aria-checked": "false" }, h("span", { class: "radio", "aria-hidden": "true" }),
  dot ? h("span", { class: "sdot", style: { background: dot } }) : null, label);
}

const TYPE_ORDER = Object.keys(TYPE_NAMES);
const order = (key) => (TYPE_ORDER.includes(key) ? TYPE_ORDER.indexOf(key) : TYPE_ORDER.length);

function buildFilters() {
  const canSeeTech = Boolean(meta.local_view);
  types = meta.article_types.filter((t) => canSeeTech || !TECH_TYPES.has(t.key))
    .map((t) => ({ key: t.key, name: TYPE_NAMES[t.key] || t.name, tech: TECH_TYPES.has(t.key) }))
    .sort((x, y) => order(x.key) - order(y.key));
  if (canSeeTech) types.push({ key: "all", name: "Tất cả loại", tech: true });
  $("#f-types").replaceChildren(...types.map((t) => option("type", t.key, t.name, { tech: t.tech })));
  $("#f-sources").replaceChildren(option("source", "all", "Tất cả nguồn"),
    ...meta.sources.map((s, i) => option("source", s.short_key, s.name, { dot: sourceColor(s.short_key, i) })));
  // 5 mức sắc thái: chỉ khi đã có điểm sentiment. Tin có ít nhất 1 mã chủ thể ở mức đó (lọc mã thì xét mã đó).
  const groups = ["#f-types", "#f-sources"];
  if (meta.features.sentiment) {
    $("#f-levels").replaceChildren(option("level", "all", "Tất cả sắc thái"),
      ...LEVELS.map((k) => option("level", k, LABEL_NAMES[k], { dot: LABEL_COLORS[k] })));
    $("#f-level-group").classList.remove("hidden");
    groups.push("#f-levels");
  }
  const patchFor = (group, key) => {
    if (group === "type") return { type: key, page: 1 };
    if (group === "level") return { level: key === "all" ? null : key, page: 1 };
    return { source: key, page: 1 };
  };
  for (const group of groups) {
    const box = $(group);
    box.addEventListener("click", (e) => {
      const btn = e.target.closest("[data-key]");
      if (!btn) return;
      update(patchFor(btn.dataset.group, btn.dataset.key));
    });
    box.addEventListener("keydown", (e) => {
      if (!["ArrowUp", "ArrowDown"].includes(e.key)) return;
      e.preventDefault();
      const buttons = [...box.querySelectorAll("[data-key]")];
      const i = buttons.indexOf(document.activeElement);
      const next = buttons[(Math.max(i, 0) + (e.key === "ArrowDown" ? 1 : buttons.length - 1)) % buttons.length];
      next.focus();
      next.click();
    });
  }

  const q = $("#f-q");
  q.addEventListener("input", debounce(() => {
    const value = q.value.trim();
    if (value.length === 1) return;                       // API cần ít nhất 2 ký tự
    if ((value || null) !== state.q) update({ q: value || null, page: 1 });
  }, 400));

  // Nút ngày nhanh tính tới ngày cuối có dữ liệu (không phải hôm nay, vì dữ liệu có thể trễ vài ngày).
  const end = () => (meta.sources.find((x) => x.short_key === state.source)?.max_date || meta.data_through);
  $("#f-quick").replaceChildren(...QUICK.map((d) => h("button", { type: "button", "data-days": d.days, text: d.text,
    onclick: () => update({ from: addDays(end(), -(d.days - 1)), to: end(), page: 1 }) })));
  const onDate = () => {
    let from = $("#f-from").value || null;
    let to = $("#f-to").value || null;
    if (from && to && from > to) [from, to] = [to, from];
    update({ from, to, page: 1 });
  };
  $("#f-from").addEventListener("change", onDate);
  $("#f-to").addEventListener("change", onDate);
  $("#f-sort").addEventListener("change", (e) => update({ sort: e.target.value, page: 1 }));
  $("#f-reset").addEventListener("click", () => {
    q.value = "";
    update({ source: "all", from: null, to: null, q: null, symbol: null, level: null, sort: "date_desc", page: 1 });
  });
  $("#f-toggle").addEventListener("click", () => {
    const open = $("#filters").classList.toggle("closed") === false;
    $("#f-toggle").setAttribute("aria-expanded", String(open));
  });
}

function activeFilterCount() {
  return [state.source !== "all", state.from, state.to, state.q, state.symbol, state.level].filter(Boolean).length;
}

function syncFilters() {
  const level = LEVELS.includes(state.level) ? state.level : "all";
  const source = meta.sources.some((s) => s.short_key === state.source) ? state.source : "all";
  document.querySelectorAll("#filters [data-key]").forEach((b) => {
    const { group, key } = b.dataset;
    const on = key === (group === "type" ? state.type : group === "level" ? level : source);
    b.setAttribute("aria-checked", String(on));
    b.tabIndex = on ? 0 : -1;
  });
  if (document.activeElement !== $("#f-q")) $("#f-q").value = state.q || "";
  $("#f-from").value = state.from || "";
  $("#f-to").value = state.to || "";
  $("#f-sort").value = state.sort;
  const end = meta.sources.find((x) => x.short_key === state.source)?.max_date || meta.data_through;
  document.querySelectorAll("#f-quick [data-days]").forEach((b) =>
    b.setAttribute("aria-pressed", String(state.to === end && state.from === addDays(end, -(Number(b.dataset.days) - 1)))));
  $("#f-symbol-tag").replaceChildren(state.symbol ? h("span", { class: "ftag" }, `Mã ${state.symbol}`,
    h("button", { type: "button", "aria-label": `Bỏ lọc mã ${state.symbol}`, text: "×",
      onclick: () => update({ symbol: null, page: 1 }) })) : "");
  const n = activeFilterCount();
  $("#f-toggle").replaceChildren(icon("filter"), n ? `Bộ lọc (${n})` : "Bộ lọc");
  const t = types.find((x) => x.key === state.type);
  document.title = `${t ? t.name : "Tin tức"} · FinNews Tracker`;
}

// ---------------------------------------------------------------- danh sách

async function load({ scroll = false } = {}) {
  syncFilters();
  const box = $("#list");
  loading(box, 6, 54);
  $("#list-count").textContent = "";
  try {
    const data = await api("/articles", {
      ...filterParams(), type: state.type, sort: state.sort, page: state.page, page_size: PAGE_SIZE,
    }, { signal: signals.list() });
    $("#list-count").replaceChildren(h("b", { text: fmtInt(data.total) }), " tin");
    if (!data.items.length) {
      emptyState(box, "Không có tin nào", "Thử bỏ bớt bộ lọc hoặc chọn loại tin khác.");
      return;
    }
    done(box);
    box.replaceChildren(
      h("ul", { class: "alist nolab" }, withDaySeps(data.items, (item) => articleRow(item, { timeOnly: true }))),
      pager(data.page, data.total, data.page_size, (p) => update({ page: p }, { scroll: true })));
    if (scroll) $("#list-top").scrollIntoView({ behavior: "smooth", block: "start" });
  } catch (err) {
    if (!isAbort(err)) errorState(box, err, () => load());
  }
}

window.addEventListener("popstate", () => {
  state = readState(SCHEMA);
  if (!types.some((t) => t.key === state.type)) state.type = SCHEMA.type.default;
  load();
});

getMeta().then((m) => {
  meta = m;
  buildFilters();
  if (!types.some((t) => t.key === state.type)) state.type = SCHEMA.type.default;
  load();
}).catch((err) => errorState($("#list"), err, () => location.reload()));
