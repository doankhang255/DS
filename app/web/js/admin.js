// Trang quản trị (không có trên menu), chế độ nút Cập nhật chạy trên GitHub (meta.update_mode = "github").
// Ai cũng bấm được nút (update_public); đăng nhập để chọn trang, chạy thử, huỷ mọi lần chạy, không phải chờ giữa 2 lần.
// Mật khẩu chỉ gửi tới /api/admin/login; server trả token, giữ trong localStorage (xem admin-auth.js).

import { buildUrl, getMeta } from "./api.js";
import { $, h } from "./dom.js";
import { checkSession, clearToken, setToken } from "./admin-auth.js";
import { fmtDayTime } from "./format.js";
import { errorState, renderChrome } from "./layout.js";

renderChrome("admin");
const body = $("#login-body");

function info(text, ...extra) {
  body.replaceChildren(h("p", { text }), ...extra);
}

const homeLink = () => h("a", { class: "btn", href: "index.html", text: "Về trang chủ" });

function loggedIn(expires) {
  info(`Đã đăng nhập quản trị${expires ? `, hết hạn lúc ${fmtDayTime(expires)}` : ""}. Nút Cập nhật nằm trên thanh menu; `
    + "bạn chọn được từng trang, chạy thử và huỷ mọi lần chạy.",
    h("div", { class: "login-actions" }, homeLink(),
      h("button", { type: "button", class: "btn", text: "Đăng xuất", onclick: () => { clearToken(); location.reload(); } })));
}

function loginForm(isPublic) {
  const input = h("input", { type: "password", id: "admin-password", autocomplete: "current-password", required: true,
    maxlength: "200" });
  const msg = h("p", { class: "up-msg", role: "alert" });
  const submit = h("button", { type: "submit", class: "btn primary block", text: "Đăng nhập" });
  const form = h("form", { class: "login-form", onsubmit: async (e) => {
    e.preventDefault();
    if (!input.value) return;
    submit.disabled = true;
    msg.textContent = "";
    try {
      const response = await fetch(buildUrl("/admin/login"), {
        method: "POST", cache: "no-store",
        headers: { "Content-Type": "application/json", Accept: "application/json" },
        body: JSON.stringify({ password: input.value }),
      });
      const data = await response.json().catch(() => null);
      if (!response.ok) throw new Error(data?.detail?.message || `Lỗi ${response.status}`);
      setToken(data.token);
      location.href = "index.html";
    } catch (err) {
      msg.textContent = err.message === "Failed to fetch" ? "Không kết nối được tới server." : err.message;
      input.select();
      submit.disabled = false;
    }
  } },
  h("label", { class: "lbl-top", for: "admin-password", text: "Mật khẩu quản trị" }),
  h("label", { class: "inp" }, input), submit, msg);
  body.replaceChildren(h("p", { class: "faint", text: isPublic
    ? "Ai cũng bấm được nút Cập nhật (cả 4 trang). Đăng nhập quản trị để chọn từng trang, chạy thử, huỷ mọi lần chạy "
      + "và không phải chờ giữa hai lần."
    : "Đăng nhập để bấm Cập nhật dữ liệu (chạy trên GitHub Actions)." }), form);
  input.focus();
}

getMeta().then(async (meta) => {
  if (meta.can_update) {
    info("Bạn đang mở web trên máy chạy backend: nút Cập nhật đã có trên thanh menu, không cần đăng nhập.", homeLink());
    return;
  }
  if (meta.update_mode !== "github") {
    info("Server này chưa bật cập nhật trên mạng (cần UPDATE_GH_TOKEN và UPDATE_GH_REPO).", homeLink());
    return;
  }
  const session = await checkSession({ force: true });
  if (session.admin) loggedIn(session.expires_at);
  else if (session.login === false) {
    info("Ai cũng bấm được nút Cập nhật trên thanh menu. Server chưa đặt mật khẩu quản trị (ADMIN_PASSWORD_HASH) "
      + "nên chưa đăng nhập được.", homeLink());
  } else loginForm(meta.update_public);
}).catch((err) => errorState(body, err, () => location.reload()));
