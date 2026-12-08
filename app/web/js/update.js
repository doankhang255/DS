// Nút "Cập nhật" trên thanh menu, 2 chế độ (meta.update_mode):
// - "local": backend chạy trên máy có dữ liệu (ENABLE_UPDATE=1), web mở từ localhost; pipeline chạy trên máy đó.
// - "github": backend gọi GitHub Actions, tiến độ đọc từ Neon. Ai cũng bấm được (cả 4 trang, chạy thật; mỗi lần cách
//   nhau ít nhất 30 phút, server báo next_at); người bấm giữ khoá huỷ (X-Update-Key). Admin (đăng nhập ở quan-tri.html)
//   thêm chọn trang, chạy thử, huỷ mọi lần chạy.
// Bấm nút: khung thả xuống (điện thoại: trượt từ dưới lên) gồm tiến độ các bước và phần chạy mới.
// POST /api/admin/update -> hỏi tiến độ mỗi 3 giây. Đang chạy: nút ghi "x/n", thanh mảnh dưới menu.

import { authHeaders, clearToken } from "./admin-auth.js";
import { buildUrl, setDataVersion } from "./api.js";
import { clear, h, icon } from "./dom.js";
import { fmtDayTime, fmtInt, fmtTime, sourceColor } from "./format.js";

const SITES = ["vietstock", "stockbiz", "baodautu", "dantri"];
const POLL_MS = 3000;
const ACTIVE = new Set(["queued", "starting", "running"]);
const STEP_TEXT = { pending: "chờ", running: "đang chạy", done: "xong", skipped: "bỏ qua", failed: "lỗi" };
const STEP_ICON = { done: "✓", failed: "✕", skipped: "–" };
const RELOADED_KEY = "finnews:update-reloaded";     // run_id vừa tải lại trang sau khi xong: mở lại khung cho xem kết quả
const SEEN_KEY = "finnews:update-seen";             // run_id đã mở khung xem kết quả: nút về trạng thái nghỉ
const RECENT_MS = 12 * 3600 * 1000;                 // kết quả cũ hơn 12 giờ không tô màu nút nữa
const CANCEL_KEY = "finnews:update-key";            // khoá huỷ của lần mình bấm (chế độ github)

function duration(ms) {
  const s = Math.max(0, Math.round(ms / 1000));
  const hours = Math.floor(s / 3600);
  const minutes = Math.floor((s % 3600) / 60);
  if (hours) return `${hours} giờ ${minutes} phút`;
  if (minutes) return `${minutes} phút ${s % 60} giây`;
  return `${s} giây`;
}

const since = (start, end) => (start ? duration((end ? new Date(end) : new Date()) - new Date(start)) : "");

function storage(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch { /* chế độ riêng tư */ }
  return null;
}

async function call(path, { method = "GET", body } = {}) {
  let response;
  const key = storage(CANCEL_KEY);
  try {
    response = await fetch(buildUrl(path), {
      method, cache: "no-store",
      headers: { Accept: "application/json", ...(body ? { "Content-Type": "application/json" } : {}), ...authHeaders(),
        ...(key ? { "X-Update-Key": key } : {}) },
      body: body ? JSON.stringify(body) : undefined,
    });
  } catch {
    throw Object.assign(new Error("Không kết nối được tới server."), { code: "network" });
  }
  let data = null;
  try { data = await response.json(); } catch { /* không phải JSON */ }
  if (!response.ok) {
    const detail = data?.detail || {};
    throw Object.assign(new Error(detail.message || `Lỗi ${response.status}`), { code: detail.code, status: response.status });
  }
  return data;
}

export function mountUpdate(slot, meta, header, { mode = "local", admin = mode === "local" } = {}) {
  const github = mode === "github";
  const guest = !admin;           // khách (chế độ github, chưa đăng nhập): cả 4 trang, chạy thật, không chọn
  const siteName = Object.fromEntries(meta.sources.map((s) => [s.short_key, s.name]));
  let status = { state: "idle" };
  let pollTimer = null;
  let tickTimer = null;
  let watchedRunId = null;        // lần chạy đã thấy đang chạy trên trang này: xong thật thì tải lại trang

  // ------------------------------------------------------------ nút trên menu + thanh tiến độ dưới menu
  const button = h("button", { type: "button", class: "upd", "aria-haspopup": "dialog", "aria-expanded": "false",
    "aria-controls": "upd-pop", onclick: () => (isOpen() ? close() : open(true)) });
  const progressFill = h("i", { style: { width: "0%" } });
  const progress = h("div", { class: "upd-progress hidden", "aria-hidden": "true" }, progressFill);
  header.append(progress);

  // ------------------------------------------------------------ khung
  const chip = h("span", { class: "state-chip" });
  const dryChip = h("span", { class: "state-chip dry hidden", text: "Chạy thử" });
  const timeText = h("span", { class: "t" });
  const cancelBtn = h("button", { type: "button", class: "btn sm cancel hidden", text: "Huỷ", onclick: () => cancel() });
  const barFill = h("i", { style: { width: "0%" } });
  const steps = h("ol", { class: "steps" });
  const warnings = h("ul", { class: "up-warn hidden" });
  const error = h("p", { class: "up-error hidden", role: "alert" });
  const newArticles = h("p", { class: "up-new hidden" });
  const logSummary = h("summary", { title: "Bấm để xem 40 dòng cuối của nhật ký" });
  const logPre = h("pre");
  const log = h("details", { class: "logbox hidden" }, logSummary, logPre);
  const runLink = h("a", { class: "up-link hidden", target: "_blank", rel: "noopener noreferrer" },
    "Xem nhật ký đầy đủ trên GitHub", icon("external"));
  const live = h("span", { class: "sr-only", "aria-live": "polite" });
  const runBox = h("div", { class: "pop-b hidden" },
    h("div", { class: "run-head" }, chip, dryChip, timeText, cancelBtn),
    h("div", { class: "bar-prog", "aria-hidden": "true" }, barFill), steps, warnings, error, newArticles, log, runLink, live);

  const siteBoxes = SITES.map((key) => h("input", { type: "checkbox", name: "site", value: key, checked: true }));
  const dryRun = h("input", { type: "checkbox", class: "switch", name: "dry_run" });
  const startBtn = h("button", { type: "submit", class: "btn primary block" }, icon("refresh"), "Bắt đầu cập nhật");
  const hint = h("p", { class: "up-hint" });
  const formMsg = h("p", { class: "up-msg", role: "alert" });
  const siteDot = (key) => h("span", { class: "sdot", style: { background: sourceColor(key) } });
  const form = h("form", { class: "pop-f", onsubmit: (e) => { e.preventDefault(); start(); } },
    guest
      ? [h("div", { class: "lab", text: "Lấy bài mới của" }),
        h("div", { class: "sites" }, SITES.map((key) => h("span", { class: "sitechk ro" }, siteName[key] || key, siteDot(key))))]
      : [h("fieldset", null, h("legend", { text: "Lần chạy mới" }),
        h("div", { class: "sites" }, SITES.map((key, i) => h("label", { class: "sitechk" }, siteBoxes[i], siteName[key] || key,
          siteDot(key))))),
      h("label", { class: "switch-row" }, dryRun, "Chạy thử (không ghi dữ liệu)")],
    startBtn, hint, formMsg,
    github && admin ? h("p", { class: "up-admin" }, "Đang đăng nhập quản trị · ",
      h("button", { type: "button", class: "linkbtn", text: "Đăng xuất", onclick: () => { clearToken(); location.reload(); } }))
      : null);
  for (const box of siteBoxes) box.addEventListener("change", () => renderForm());

  const closeBtn = h("button", { type: "button", class: "x", "aria-label": "Đóng", text: "×", onclick: () => close() });
  const pop = h("section", { id: "upd-pop", class: "pop hidden", role: "dialog", "aria-labelledby": "upd-title" },
    h("div", { class: "grab", "aria-hidden": "true" }),
    h("div", { class: "pop-h" }, h("div", null, h("h2", { id: "upd-title", text: "Cập nhật dữ liệu" }),
      h("p", { text: guest ? "Lấy bài mới từ 4 trang báo · chạy trên GitHub Actions"
        : github ? "Chạy trên GitHub Actions · crawl → làm sạch → gắn mã → chấm → R2 → Neon"
          : "Crawl → làm sạch → gắn mã → R2 → Neon" })), closeBtn),
    runBox, form);
  const scrim = h("div", { class: "scrim", "aria-hidden": "true" });
  slot.append(button, pop);
  document.body.append(scrim);

  const isOpen = () => !pop.classList.contains("hidden");
  document.addEventListener("pointerdown", (e) => { if (isOpen() && !slot.contains(e.target)) close(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && isOpen()) close(); });

  function open(focus = false) {
    pop.classList.remove("hidden");
    scrim.classList.add("on");
    button.setAttribute("aria-expanded", "true");
    const first = guest ? startBtn : siteBoxes[0];
    if (focus) (status.state === "idle" && !first.disabled ? first : closeBtn).focus({ preventScroll: true });
  }

  function close(returnFocus = true) {
    pop.classList.add("hidden");
    scrim.classList.remove("on");
    button.setAttribute("aria-expanded", "false");
    // Đã xem kết quả (xong / lỗi): nút về trạng thái nghỉ.
    if ((status.state === "done" || status.state === "failed") && status.run_id) storage(SEEN_KEY, status.run_id);
    renderButton();
    if (returnFocus) button.focus();
  }

  // ------------------------------------------------------------ vẽ theo status
  const stepList = () => (Array.isArray(status.steps) ? status.steps : []);

  function stepProgress() {
    const list = stepList();
    const total = list.length || (github ? 7 : 6);
    const finished = list.filter((s) => s.state === "done" || s.state === "skipped").length;
    const running = list.some((s) => s.state === "running");
    return { total, finished, frac: status.state === "done" ? 1 : (finished + (running ? 0.5 : 0)) / total };
  }

  const newTotal = () => (status.new_articles && typeof status.new_articles === "object"
    ? Object.values(status.new_articles).reduce((acc, n) => acc + (Number(n) || 0), 0) : 0);
  const cancelled = () => status.state === "failed" && /hu[ỷy]/i.test(String(status.error || ""));

  function buttonMode() {
    if (ACTIVE.has(status.state)) return "running";
    if (status.state === "done" || status.state === "failed") {
      const recent = status.finished_at && Date.now() - new Date(status.finished_at) < RECENT_MS;
      if (recent && storage(SEEN_KEY) !== status.run_id) return status.state;
    }
    return "idle";
  }

  function renderButton() {
    const mode = buttonMode();
    const { total, finished, frac } = stepProgress();
    const added = newTotal();
    const label = {
      idle: "Cập nhật",
      running: status.state === "queued" ? "Đang chờ GitHub" : "Đang cập nhật",
      done: status.dry_run ? "Đã chạy thử" : "Đã cập nhật",
      failed: cancelled() ? "Đã huỷ cập nhật" : "Cập nhật lỗi",
    }[mode];
    button.className = mode === "idle" ? "upd" : `upd ${mode}`;
    clear(button,
      mode === "running" ? icon("refresh", "icon spin") : mode === "done" ? icon("check")
        : mode === "failed" ? h("span", { class: "reddot" }) : icon("refresh"),
      h("span", { class: "lbl", text: label }),
      mode === "running" && status.state !== "queued"
        ? h("span", { class: "step", text: `${Math.min(finished + 1, total)}/${total}` }) : null,
      mode === "done" && added > 0 ? h("span", { class: "step", text: `+${fmtInt(added)}` }) : null);
    button.setAttribute("aria-label", mode === "running" ? `${label}, bước ${Math.min(finished + 1, total)}/${total}` : label);
    progress.classList.toggle("hidden", mode !== "running");
    progressFill.style.width = `${Math.max(4, frac * 100)}%`;
  }

  // Khách: server báo next_at = lúc bấm lại được (mỗi lần cập nhật cách nhau ít nhất 30 phút).
  const waitUntil = () => (status.next_at && new Date(status.next_at) > Date.now() ? status.next_at : null);

  function renderForm() {
    const active = ACTIVE.has(status.state);
    const wait = waitUntil();
    startBtn.disabled = active || !!wait || (!guest && !siteBoxes.some((b) => b.checked));
    hint.textContent = active ? "Đang có lần chạy · nút bật lại khi chạy xong"
      : wait ? `Dữ liệu vừa được cập nhật · bấm lại được lúc ${fmtTime(wait)}`
        : github ? "Chạy trên máy GitHub, thường 10–20 phút. Đóng trang vẫn chạy tiếp; mở lại là thấy tiến độ."
          : "Chạy trên máy này: crawl bài mới → làm sạch → gắn mã + phân loại → đẩy content lên R2 → nạp Neon.";
  }

  function renderTimes() {
    if (status.state === "queued") {
      timeText.textContent = status.requested_at ? `gửi lệnh ${fmtTime(status.requested_at)} · ${since(status.requested_at)}` : "";
    } else if (ACTIVE.has(status.state)) {
      timeText.textContent = status.started_at ? `bắt đầu ${fmtTime(status.started_at)} · ${since(status.started_at)}` : "";
    } else if (status.finished_at) {
      timeText.textContent = `lúc ${fmtDayTime(status.finished_at)} · mất ${since(status.started_at, status.finished_at)}`;
    } else {
      timeText.textContent = "";
    }
    steps.querySelectorAll("[data-started]").forEach((el) => {
      el.textContent = `${STEP_TEXT.running} · ${since(el.dataset.started)}`;
    });
  }

  function render() {
    renderButton();
    renderForm();
    const active = ACTIVE.has(status.state);
    runBox.classList.toggle("hidden", status.state === "idle");
    if (status.state === "idle") return;

    const chipInfo = {
      queued: ["run", "Đang chờ máy GitHub"], starting: ["run", "Đang khởi động"], running: ["run", "Đang chạy"], done: ["ok", "Xong"],
      failed: ["fail", cancelled() ? "Đã huỷ" : "Lỗi"],
    }[status.state] || ["dry", status.state];
    chip.className = `state-chip ${chipInfo[0]}`;
    chip.textContent = chipInfo[1];
    dryChip.classList.toggle("hidden", !status.dry_run);
    cancelBtn.classList.toggle("hidden", !active || status.can_cancel === false);   // khách chỉ huỷ được lần mình bấm
    if (!active) { cancelBtn.disabled = false; cancelBtn.textContent = "Huỷ"; }
    barFill.style.width = `${stepProgress().frac * 100}%`;

    const list = stepList();
    clear(steps, list.map((step) => {
      const state = STEP_TEXT[step.state] ? step.state : "pending";
      const d = h("span", { class: "d" });
      if (state === "running" && step.started_at) d.dataset.started = step.started_at;
      else if (state === "done" && step.started_at && step.finished_at) {
        d.textContent = `${STEP_TEXT.done} · ${since(step.started_at, step.finished_at)}`;
      } else d.textContent = STEP_TEXT[state];
      return h("li", { class: `is-${state}` },
        h("span", { class: "ic", "aria-hidden": "true", text: STEP_ICON[state] || "" }),
        h("span", { text: step.name || step.key }), d,
        step.detail ? h("span", { class: "detail-line", text: step.detail }) : null);
    }));

    const warnList = Array.isArray(status.warnings) ? status.warnings : [];
    warnings.classList.toggle("hidden", !warnList.length);
    clear(warnings, warnList.map((w) => h("li", { text: String(w) })));

    error.classList.toggle("hidden", !status.error);
    error.textContent = status.error || "";

    const counts = status.new_articles && typeof status.new_articles === "object" ? Object.entries(status.new_articles) : [];
    newArticles.classList.toggle("hidden", !counts.length);
    clear(newArticles, counts.length ? ["Bài mới: ", counts.map(([key, n], i) => [i ? " · " : "", `${siteName[key] || key} `,
      h("b", { text: `${n > 0 ? "+" : ""}${fmtInt(n)}` })])] : null);

    const lines = Array.isArray(status.log_tail) ? status.log_tail.filter((l) => String(l).trim()) : [];
    log.classList.toggle("hidden", !lines.length);
    logSummary.textContent = lines.length ? String(lines[lines.length - 1]) : "";
    const atBottom = logPre.scrollTop + logPre.clientHeight >= logPre.scrollHeight - 4;
    logPre.textContent = lines.join("\n");
    if (atBottom) logPre.scrollTop = logPre.scrollHeight;
    runLink.classList.toggle("hidden", !status.run_url);
    if (status.run_url) runLink.href = status.run_url;

    const current = list.find((s) => s.state === "running");
    const said = status.state === "queued" ? chip.textContent
      : active ? `Đang chạy: ${current ? current.name : "khởi động"}` : chip.textContent;
    if (live.textContent !== said) live.textContent = said;
    renderTimes();
  }

  // ------------------------------------------------------------ hỏi tiến độ
  async function poll() {
    clearTimeout(pollTimer);
    try {
      status = await call("/admin/update/status");
    } catch (err) {
      if (err.status === 401) clearToken();               // phiên quản trị hết hạn: ẩn nút, đăng nhập lại ở quan-tri.html
      if (err.status === 401 || err.status === 403 || err.status === 404) {
        button.remove(); pop.remove(); progress.remove(); scrim.remove(); return;
      }
      pollTimer = setTimeout(poll, POLL_MS * 2);         // server đang khởi động lại (--reload): thử lại sau
      return;
    }
    if (github && admin && status.admin === false) {      // phiên quản trị hết hạn: tải lại, hiện nút như khách
      clearToken(); location.reload(); return;
    }
    const active = ACTIVE.has(status.state);
    if (active) watchedRunId = status.run_id;
    render();
    clearInterval(tickTimer);
    const wait = waitUntil();
    if (active) {
      tickTimer = setInterval(renderTimes, 1000);
      pollTimer = setTimeout(poll, POLL_MS);
    } else if (wait && !(status.state === "done" && !status.dry_run && watchedRunId === status.run_id)) {
      pollTimer = setTimeout(poll, Math.min(new Date(wait) - Date.now() + 1000, 3600 * 1000));   // hết giờ chờ: bật lại nút
    } else if (status.state === "done" && !status.dry_run && watchedRunId === status.run_id) {
      // Xong thật: server đã xoá cache; đổi phiên bản dữ liệu để trình duyệt không dùng số cũ, rồi tải lại trang.
      watchedRunId = null;
      setDataVersion(status.run_id);
      chip.textContent = "Xong, đang tải lại trang…";
      try { sessionStorage.setItem(RELOADED_KEY, status.run_id); } catch { /* chế độ riêng tư */ }
      setTimeout(() => location.reload(), 1500);
    }
  }

  async function cancel() {
    if (!confirm("Huỷ lần cập nhật đang chạy? Bước đang chạy sẽ dừng giữa chừng.")) return;
    cancelBtn.disabled = true;
    cancelBtn.textContent = "Đang huỷ…";
    try {
      await call("/admin/update/cancel", { method: "POST", body: { run_id: status.run_id } });
    } catch (err) {
      cancelBtn.disabled = false;
      cancelBtn.textContent = "Huỷ";
      if (err.code !== "not_running") { error.textContent = err.message; error.classList.remove("hidden"); }
    }
    poll();
  }

  async function start() {
    const sites = siteBoxes.filter((b) => b.checked).map((b) => b.value);
    if (!sites.length) return;
    const ask = guest
      ? "Cập nhật bài mới của cả 4 trang báo?\nChạy trên máy GitHub, thường 10–20 phút; xong trang sẽ tự tải lại."
      : `Chạy cập nhật thật cho ${sites.map((k) => siteName[k] || k).join(", ")}?\n`
        + (github ? "Máy GitHub sẽ crawl bài mới và ghi dữ liệu lên R2 và Neon."
          : "Sẽ crawl bài mới và ghi dữ liệu (file trên máy, R2, Neon).");
    if (!dryRun.checked && !confirm(ask)) return;
    startBtn.disabled = true;
    formMsg.textContent = "";
    try {
      const started = await call("/admin/update", { method: "POST", body: guest ? {} : { sites, dry_run: dryRun.checked } });
      if (started.cancel_key) storage(CANCEL_KEY, started.cancel_key);
      watchedRunId = started.run_id;
      status = { state: started.state || "starting", run_id: started.run_id, dry_run: dryRun.checked, steps: [],
        requested_at: started.requested_at, can_cancel: true };
    } catch (err) {
      formMsg.textContent = err.message;
      renderForm();
      // Đang có lần chạy khác / vừa chạy xong: hỏi lại server để hiện tiến độ hoặc giờ bấm lại được.
      if (err.code !== "update_running" && err.code !== "update_cooldown") return;
    }
    render();
    poll();
  }

  renderButton();
  renderForm();
  poll().then(() => {
    let reloaded = null;
    try { reloaded = sessionStorage.getItem(RELOADED_KEY); sessionStorage.removeItem(RELOADED_KEY); } catch { /* bỏ qua */ }
    if (reloaded && reloaded === status.run_id) open();
  });
}
