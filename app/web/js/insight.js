// Gọi các API thông tin giao dịch của server (routers/insights.py) và vài hàm hiển thị dùng chung.
// Định nghĩa (do server tính, giao diện chỉ hiển thị):
//  - Điểm sắc thái = trung bình điểm từng tin đã chấm, từ −1 đến +1 (avg_score). "So với kỳ trước" = kỳ liền trước cùng độ dài.
//  - Mức thường ngày = số tin trung bình mỗi ngày của 30 ngày liền TRƯỚC kỳ đang xem.
//  - Tăng đột biến = số tin/ngày trong kỳ ≥ 2 lần mức thường ngày và có ít nhất 3 tin.
//  - low_n = true khi dưới 5 tin đã chấm (điểm còn nhiễu); luôn hiển thị kèm số tin n.
// Thống kê tin tức, không phải khuyến nghị đầu tư.

import { api } from "./api.js";
import { h } from "./dom.js";
import { fmtDec, fmtRatio } from "./format.js";

export const BASE_DAYS = 30;
export const SPIKE_RATIO = 2;
export const SPIKE_MIN_N = 3;
export const LOW_N = 5;
export const SHIFT_MIN = 0.15;       // chênh điểm tối thiểu để coi là "đổi sắc thái" khi hiện danh sách

export const marketOverview = (window, { source = "all", signal } = {}) => api("/market/overview", { window, source }, { signal });
export const marketMovers = (window, { source = "all", limit = 10, minN = SPIKE_MIN_N, signal } = {}) =>
  api("/market/movers", { window, source, limit, min_n: minN }, { signal });
export const marketSignals = (direction, { window = 3, limit = 5, source = "all", signal } = {}) =>
  api("/market/signals", { direction, window, limit, source }, { signal });
export const companyInsights = (symbol, { window = 7, top = 0, signal } = {}) =>
  api(`/companies/${encodeURIComponent(symbol)}/insights`, { window, top }, { signal });

/** Nhãn "mẫu nhỏ" cạnh các điểm dưới 5 tin đã chấm. */
export const lowNBadge = () => h("span", { class: "bdg", title: `Dưới ${LOW_N} tin đã chấm: điểm còn nhiễu`, text: "mẫu nhỏ" });

/** Nhãn mức đưa tin từ 1 dòng coverage của /companies/{symbol}/insights; null khi bình thường. */
export function coverageBadge(c) {
  if (!c) return null;
  const title = `${c.days} ngày: ${c.n} tin, trung bình ${fmtDec(c.daily_avg)}/ngày; nền ${c.baseline_days} ngày trước: `
    + `${fmtDec(c.baseline_daily_avg)}/ngày${c.low_n ? " (nền ít tin, tỉ lệ dễ nhảy)" : ""}`;
  if (c.status === "spike") return h("span", { class: "bdg hot", title, text: `dồn dập ${fmtRatio(c.ratio)}` });
  if (c.status === "new") return h("span", { class: "bdg hot", title, text: "tin mới xuất hiện" });
  if (c.status === "quiet") return h("span", { class: "bdg", title, text: "ít tin hơn thường" });
  if (c.status === "none") return h("span", { class: "bdg", title, text: "không có tin" });
  return null;
}

/**
 * Hàng của bảng biến động từ /api/market/movers. spike: xếp theo số tin vượt mức thường (n − thường × số ngày) để mã vài tin không
 * chiếm đầu bảng chỉ vì nền bằng 0; up / down: chỉ lấy chênh điểm từ SHIFT_MIN, mẫu đủ (không low_n) xếp trước, rồi theo độ chênh.
 */
export function pickMovers(m, kind) {
  if (kind === "spike") {
    const excess = (it) => it.n_recent - it.baseline_daily_avg * m.window;
    return m.spikes.slice().sort((a, b) => excess(b) - excess(a) || b.ratio - a.ratio);
  }
  const sign = kind === "up" ? 1 : -1;
  return m[kind].filter((it) => it.score_delta * sign >= SHIFT_MIN)
    .sort((a, b) => Number(a.low_n) - Number(b.low_n) || (b.score_delta - a.score_delta) * sign);
}
