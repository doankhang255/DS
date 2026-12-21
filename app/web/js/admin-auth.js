// Token quản trị cho nút Cập nhật chạy trên GitHub (meta.update_mode = "github").
// Đăng nhập ở quan-tri.html; token giữ trong localStorage, gửi qua header Authorization (không dùng cookie).
// Khách không cần token: bấm được cập nhật cả 4 trang; admin chọn trang, chạy thử, huỷ mọi lần chạy, không phải chờ.

import { buildUrl } from "./api.js";

const KEY = "finnews:admin-token";

export function getToken() {
  try { return localStorage.getItem(KEY); } catch { return null; }
}

export function setToken(token) {
  try { localStorage.setItem(KEY, token); } catch { /* chế độ riêng tư: chỉ đăng nhập được trong phiên này */ }
}

export function clearToken() {
  try { localStorage.removeItem(KEY); } catch { /* bỏ qua */ }
}

export function authHeaders() {
  const token = getToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

/** {admin, public, login, expires_at} theo token hiện tại; token hết hạn / sai thì xoá luôn. Lỗi mạng: admin = false.
 *  force: hỏi server cả khi chưa có token (trang quản trị cần biết public / login). */
export async function checkSession({ force = false } = {}) {
  if (!getToken() && !force) return { admin: false };
  try {
    const response = await fetch(buildUrl("/update/session"), { cache: "no-store", headers: { Accept: "application/json", ...authHeaders() } });
    if (!response.ok) return { admin: false };
    const data = await response.json();
    if (!data.admin && getToken()) clearToken();
    return data;
  } catch {
    return { admin: false };
  }
}
