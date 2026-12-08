// Phần dùng chung: thanh menu (ô tìm, "Dữ liệu tới", chỗ cho nút Cập nhật), dải mã được nhắc nhiều, chân trang,
// trạng thái đang tải / rỗng / lỗi.

import { checkSession, getToken } from "./admin-auth.js";
import { api, getMeta } from "./api.js";
import { $, h, icon } from "./dom.js";
import { fmtDate, fmtInt } from "./format.js";
import { distBar, toneOf } from "./list.js";
import { mountSearch } from "./search.js";
import { companyUrl } from "./url.js";

const NAV = [
  { href: "index.html", text: "Trang chủ", page: "home" },
  { href: "bai-bao.html", text: "Tin tức", page: "articles" },
  { href: "xep-hang.html", text: "Xếp hạng", page: "rank" },
];

let mentionsPromise = null;
/** 12 mã nhiều tin nhất 7 ngày (dải mã + thẻ mã ở trang chủ dùng chung 1 lần gọi). */
export function mentionsRanking() {
  if (!mentionsPromise) {
    mentionsPromise = api("/rankings", { metric: "mentions", window: 7, limit: 12 })
      .catch((err) => { mentionsPromise = null; throw err; });
  }
  return mentionsPromise;
}

const brand = () => h("a", { class: "brand", href: "index.html", "aria-label": "FinNews Tracker – trang chủ" },
  h("span", { class: "mark" }, icon("mark")), h("span", { class: "txt", text: "FinNews Tracker" }));

const navLinks = (page) => NAV.map((item) =>
  h("a", { href: item.href, text: item.text, "aria-current": item.page === page ? "page" : null }));

export function renderChrome(page) {
  const header = $("#site-header");
  header.className = "topbar";
  const searchSlot = h("div", { class: "tsearch" });
  const freshDate = h("b", { text: "…" });
  const updSlot = h("div", { class: "upd-wrap" });
  const msearch = h("div", { class: "msearch hidden" });
  const searchBtn = h("button", { class: "iconbtn m-only", type: "button", "aria-label": "Tìm công ty",
    "aria-expanded": "false" }, icon("search"));
  header.replaceChildren(
    h("div", { class: "wrap" }, brand(),
      h("nav", { class: "nav", "aria-label": "Chính" }, navLinks(page)),
      searchSlot,
      h("div", { class: "tright" }, h("div", { class: "fresh" }, "Dữ liệu tới", freshDate), searchBtn, updSlot)),
    msearch);
  const desktop = mountSearch(searchSlot, { placeholder: "Tìm mã hoặc tên công ty…", hint: "/" });

  let mobile = null;
  const toggleMobile = (force) => {
    const open = force ?? msearch.classList.contains("hidden");
    msearch.classList.toggle("hidden", !open);
    searchBtn.setAttribute("aria-expanded", String(open));
    if (!open) return;
    if (!mobile) mobile = mountSearch(msearch, { placeholder: "Mã hoặc tên công ty, VD: HPG, hoa phat" });
    mobile.input.focus();
  };
  searchBtn.addEventListener("click", () => toggleMobile());

  // Phím "/" nhảy vào ô tìm (trừ khi đang gõ trong ô khác).
  document.addEventListener("keydown", (e) => {
    if (e.key !== "/" || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.closest?.("input, textarea, select, [contenteditable]")) return;
    e.preventDefault();
    if (searchSlot.offsetParent) desktop.input.focus();
    else toggleMobile(true);
  });

  const tape = h("div", { class: "tape hidden" });
  // Neon ngủ sau 5 phút không dùng: lần đầu gọi có thể 503, api.js thử lại và báo ở đây.
  const banner = h("div", { class: "wrap wake hidden", role: "status" },
    h("p", { class: "notice", text: "Đang khởi động database (tự ngủ khi lâu không dùng), chờ vài giây…" }));
  header.after(h("nav", { class: "mnav m-only", "aria-label": "Chính" }, navLinks(page)), tape, banner);
  window.addEventListener("finnews:waking", () => banner.classList.remove("hidden"));
  for (const ev of ["finnews:ok", "finnews:failed"]) window.addEventListener(ev, () => banner.classList.add("hidden"));
  renderTape(tape);

  const footer = $("#site-footer");
  footer.className = "foot";
  footer.replaceChildren(h("div", { class: "wrap" },
    h("div", null, brand(),
      h("p", { text: "Tin tức về các công ty niêm yết Việt Nam, gom từ nhiều báo và gắn theo mã cổ phiếu." }),
      h("div", { class: "links" }, navLinks(null))),
    h("div", null, h("b", { text: "Lưu ý" }),
      h("p", { text: "Nhãn tích cực / tiêu cực do mô hình tự động chấm, chỉ để tham khảo, không phải khuyến nghị đầu tư." }))));

  getMeta().then((meta) => {
    freshDate.textContent = fmtDate(meta.data_through);
    // Nút Cập nhật: tải code riêng khi server có bật nút.
    // - local: backend chạy trên máy có dữ liệu (ENABLE_UPDATE=1), web mở từ localhost;
    // - github: ai cũng thấy (update_public); có token quản trị còn hạn (quan-tri.html) thì thêm phần cho admin.
    //   update_public = false: chỉ admin thấy nút.
    if (meta.can_update) import("./update.js").then((m) => m.mountUpdate(updSlot, meta, header));
    else if (meta.update_mode === "github") {
      (getToken() ? checkSession() : Promise.resolve({ admin: false })).then((s) => {
        if (!s.admin && !meta.update_public) return;
        import("./update.js").then((m) => m.mountUpdate(updSlot, meta, header, { mode: "github", admin: !!s.admin }));
      });
    }
  }).catch(() => { freshDate.textContent = "–"; });
}

async function renderTape(tape) {
  let data;
  try {
    data = await mentionsRanking();
  } catch {
    return;                                   // dải mã chỉ là phần thêm: lỗi thì không hiện
  }
  if (!data.items.length) return;
  const group = (hidden) => h("div", hidden ? { "aria-hidden": "true" } : null, data.items.map((r) => {
    const tone = toneOf(r);
    return h("a", { class: "tk", href: companyUrl(r.symbol), tabindex: hidden ? "-1" : null,
      title: `${r.organ_name}${tone ? ` · ${tone.text.toLowerCase()}` : ""}` },
    tone ? h("span", { class: tone.arrow, text: tone.mark }) : null,
    h("b", { text: r.symbol }), `${fmtInt(r.total)} tin`, distBar(r));
  }));
  tape.replaceChildren(h("div", { class: "wrap" },
    h("span", { class: "lbl", text: "Được nhắc nhiều · 7 ngày" }),
    h("div", { class: "items" }, h("div", { class: "track" }, group(false), group(true)))));
  tape.setAttribute("aria-label", "Mã được nhắc nhiều trong 7 ngày");
  tape.classList.remove("hidden");
}

export function loading(container, rows = 4, height = 46, { pad = true } = {}) {
  const skels = Array.from({ length: rows }, () =>
    h("div", { class: "skel", style: { height: `${height}px`, margin: "10px 0" }, "aria-hidden": "true" }));
  container.replaceChildren(pad ? h("div", { class: "skel-pad" }, skels) : h("div", null, skels));
  container.setAttribute("aria-busy", "true");
}

export function done(container) {
  container.removeAttribute("aria-busy");
}

export function emptyState(container, title, text, ...extra) {
  done(container);
  container.replaceChildren(h("div", { class: "state" }, h("h3", { text: title }), text ? h("p", { text }) : null, extra));
}

export function errorState(container, err, retry) {
  const messages = {
    db_unavailable: "Chưa kết nối được dữ liệu. Database có thể đang khởi động: thử lại sau vài giây.",
    db_timeout: "Truy vấn chạy quá lâu. Thử thu hẹp khoảng ngày hoặc chọn 1 nguồn.",
    db_empty: "Database chưa có dữ liệu.",
    network: "Không kết nối được tới server.",
    rate_limited: "Bạn gửi quá nhiều yêu cầu. Đợi một chút rồi thử lại.",
  };
  emptyState(container, err.status === 404 ? "Không tìm thấy" : "Không tải được dữ liệu",
    messages[err.code] || err.message,
    retry ? h("button", { class: "btn", type: "button", text: "Thử lại", onclick: retry }) : null);
}
