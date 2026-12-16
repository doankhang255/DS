// Danh sách mã theo dõi, lưu ở trình duyệt (localStorage, không gửi đi đâu): tối đa 12 mã.

import { h, icon } from "./dom.js";

const KEY = "finnews:watchlist";
export const WATCH_MAX = 12;

export function getWatch() {
  try {
    const list = JSON.parse(localStorage.getItem(KEY) || "[]");
    return Array.isArray(list) ? list.filter((s) => typeof s === "string").slice(0, WATCH_MAX) : [];
  } catch {
    return [];
  }
}

function save(list) {
  try { localStorage.setItem(KEY, JSON.stringify(list)); } catch { /* chế độ riêng tư: bỏ qua */ }
  window.dispatchEvent(new Event("finnews:watch"));
}

// Tên công ty nhớ kèm để hiện ở trang chủ mà khỏi gọi API lại.
const NAMES_KEY = "finnews:watch-names";

export function rememberName(symbol, name) {
  if (!name) return;
  try {
    const names = JSON.parse(localStorage.getItem(NAMES_KEY) || "{}");
    if (names[symbol] === name) return;
    const keep = new Set(getWatch());
    const next = Object.fromEntries(Object.entries(names).filter(([s]) => keep.has(s)));
    next[symbol] = name;
    localStorage.setItem(NAMES_KEY, JSON.stringify(next));
  } catch { /* chế độ riêng tư: bỏ qua */ }
}

export function nameOf(symbol) {
  try { return JSON.parse(localStorage.getItem(NAMES_KEY) || "{}")[symbol] || null; } catch { return null; }
}

export const isWatched = (symbol) => getWatch().includes(symbol);

/** Thêm / bỏ 1 mã; trả true nếu sau đó mã đang được theo dõi. Quá WATCH_MAX thì trả null (không thêm). */
export function toggleWatch(symbol) {
  const list = getWatch();
  if (list.includes(symbol)) { save(list.filter((s) => s !== symbol)); return false; }
  if (list.length >= WATCH_MAX) return null;
  save([...list, symbol]);
  return true;
}

export function removeWatch(symbol) {
  save(getWatch().filter((s) => s !== symbol));
}

/** Gọi fn mỗi khi danh sách đổi (cả khi đổi ở tab khác). */
export function onWatchChange(fn) {
  window.addEventListener("finnews:watch", fn);
  window.addEventListener("storage", (e) => { if (e.key === KEY) fn(); });
}

/** Nút ngôi sao thêm / bỏ theo dõi. */
export function watchButton(symbol, { label = true, name = null } = {}) {
  const btn = h("button", { class: "btn watchbtn", type: "button", "aria-pressed": "false" });
  const sync = () => {
    const on = isWatched(symbol);
    btn.setAttribute("aria-pressed", String(on));
    btn.title = on ? `Bỏ ${symbol} khỏi danh sách theo dõi` : `Theo dõi ${symbol}: hiện ở đầu trang chủ`;
    btn.replaceChildren(icon("star"), label ? (on ? "Đang theo dõi" : "Theo dõi") : null);
    btn.setAttribute("aria-label", on ? `Bỏ theo dõi ${symbol}` : `Theo dõi ${symbol}`);
  };
  btn.addEventListener("click", () => {
    if (name) rememberName(symbol, name);
    if (toggleWatch(symbol) === null) btn.title = `Tối đa ${WATCH_MAX} mã theo dõi: bỏ bớt một mã trước.`;
    sync();
  });
  onWatchChange(sync);
  sync();
  return btn;
}
