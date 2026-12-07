// Gọi API: bỏ tham số rỗng, đọc lỗi {"detail":{"code","message"}}, thử lại khi 503 (Neon đang thức dậy).

const META_BASE = document.querySelector('meta[name="api-base"]')?.content || "";
export const API_BASE = META_BASE.replace(/\/$/, "");

export class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

const sleep = (ms, signal) => new Promise((resolve, reject) => {
  const timer = setTimeout(resolve, ms);
  signal?.addEventListener("abort", () => { clearTimeout(timer); reject(signal.reason); }, { once: true });
});

// Sau mỗi lần cập nhật dữ liệu (nút Cập nhật) thêm ?v=<run_id> vào URL API: trình duyệt đang giữ kết quả cũ
// (Cache-Control max-age=60) sẽ không dùng lại. Server bỏ qua tham số này.
const VERSION_KEY = "finnews:data-version";

function dataVersion() {
  try { return localStorage.getItem(VERSION_KEY); } catch { return null; }
}

export function setDataVersion(version) {
  try { localStorage.setItem(VERSION_KEY, version); } catch { /* chế độ riêng tư: bỏ qua */ }
}

export function buildUrl(path, params = {}) {
  const qs = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) {
    if (value === null || value === undefined || value === "" || value === false) continue;
    qs.set(key, String(value));
  }
  const version = dataVersion();
  if (version) qs.set("v", version);
  const query = qs.toString();
  return `${API_BASE}/api${path}${query ? `?${query}` : ""}`;
}

// 1 lần thử lại: server đã chờ DB tới 10 giây trước khi trả 503, thử thêm nhiều lần chỉ làm người dùng chờ lâu.
export async function api(path, params = {}, { signal, retries = 1 } = {}) {
  const url = buildUrl(path, params);
  for (let attempt = 0; ; attempt += 1) {
    let response;
    try {
      response = await fetch(url, { signal, headers: { Accept: "application/json" } });
    } catch (err) {
      if (err.name === "AbortError") throw err;
      if (attempt < retries) { await sleep(1500 * (attempt + 1), signal); continue; }
      window.dispatchEvent(new Event("finnews:failed"));
      throw new ApiError(0, "network", "Không kết nối được tới server.");
    }
    if (response.ok) {
      window.dispatchEvent(new Event("finnews:ok"));
      return response.json();
    }
    let body = null;
    try { body = await response.json(); } catch { /* không phải JSON */ }
    const detail = body?.detail || {};
    if (response.status === 503 && attempt < retries) {
      if (detail.code === "db_unavailable") window.dispatchEvent(new Event("finnews:waking"));
      const wait = Math.min(Number(response.headers.get("Retry-After")) || 2, 10);
      await sleep(wait * 1000, signal);
      continue;
    }
    window.dispatchEvent(new Event("finnews:failed"));
    throw new ApiError(response.status, detail.code || "http_error",
      detail.message || `Lỗi ${response.status} khi gọi ${path}`);
  }
}

/** Mỗi lần gọi trả signal mới và huỷ request trước đó cùng chỗ (khi người dùng đổi bộ lọc liên tục). */
export function latest() {
  let controller = null;
  return () => {
    controller?.abort();
    controller = new AbortController();
    return controller.signal;
  };
}

export const isAbort = (err) => err?.name === "AbortError";

let metaPromise = null;
export function getMeta() {
  if (!metaPromise) {
    metaPromise = api("/meta").catch((err) => { metaPromise = null; throw err; });
  }
  return metaPromise;
}
