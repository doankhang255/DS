// Định dạng số, ngày, tên nhãn, tên sàn.

const TZ = "Asia/Ho_Chi_Minh";
const intFmt = new Intl.NumberFormat("vi-VN");
const dayFmt = new Intl.DateTimeFormat("vi-VN", { timeZone: TZ, day: "2-digit", month: "2-digit", year: "numeric" });
const timeFmt = new Intl.DateTimeFormat("vi-VN", { timeZone: TZ, hour: "2-digit", minute: "2-digit", hour12: false });
const weekdayFmt = new Intl.DateTimeFormat("vi-VN", { timeZone: TZ, weekday: "long", day: "2-digit", month: "2-digit", year: "numeric" });
const keyFmt = new Intl.DateTimeFormat("en-CA", { timeZone: TZ, year: "numeric", month: "2-digit", day: "2-digit" });

export const LABEL_NAMES = {
  positive: "Tích cực", negative: "Tiêu cực", neutral: "Trung lập", unscored: "Chưa chấm",
  // 2 mức nghiêng của 5 mức: giữ tên neutral-positive / neutral-negative (khoá nội bộ của mức đầu vẫn là positive-neutral)
  "positive-neutral": "neutral-positive", "neutral-negative": "neutral-negative",
};
// Thứ tự xếp cột từ dưới lên, như mockup: xanh, đỏ, xám.
export const LABEL_STACK = ["positive", "negative", "neutral", "unscored"];
export const LABEL_COLORS = {
  positive: "var(--pos)", negative: "var(--neg)", neutral: "var(--neu)", unscored: "var(--unscored)",
  "positive-neutral": "var(--pos-weak)", "neutral-negative": "var(--neg-weak)",
};
/** 5 mức, từ tích cực tới tiêu cực (thứ tự thẻ, bộ lọc, chú thích). */
export const LEVELS = ["positive", "positive-neutral", "neutral", "neutral-negative", "negative"];
/** Thứ tự xếp cột theo mức từ dưới lên: xanh đậm, xanh nhạt, đỏ đậm, đỏ nhạt, xám. */
export const LEVEL_STACK = ["positive", "positive-neutral", "negative", "neutral-negative", "neutral", "unscored"];

const SOURCE_COLORS = ["var(--src-vietstock)", "var(--src-stockbiz)", "var(--src-dantri)", "var(--src-baodautu)"];
const KNOWN_SOURCE_COLOR = {
  vietstock: "var(--src-vietstock)", stockbiz: "var(--src-stockbiz)",
  dantri: "var(--src-dantri)", baodautu: "var(--src-baodautu)",
};

export function sourceColor(shortKey, index = 0) {
  return KNOWN_SOURCE_COLOR[shortKey] || SOURCE_COLORS[index % SOURCE_COLORS.length];
}

export const fmtInt = (n) => (n === null || n === undefined ? "–" : intFmt.format(n));

export function pct(n, total) {
  if (!total) return "0%";
  return `${Math.round((n / total) * 100)}%`;
}

/** 'YYYY-MM-DD' -> 'dd/mm/yyyy' (không qua Date để khỏi lệch múi giờ). */
export function fmtDate(iso) {
  if (!iso) return "–";
  const [y, m, d] = iso.slice(0, 10).split("-");
  return `${d}/${m}/${y}`;
}

export function fmtShortDate(iso) {
  const [, m, d] = iso.slice(0, 10).split("-");
  return `${d}/${m}`;
}

/** Thời điểm ISO có múi giờ -> ngày giờ Việt Nam. */
export function fmtDay(isoDateTime) {
  return dayFmt.format(new Date(isoDateTime));
}

export function fmtDayTime(isoDateTime) {
  const d = new Date(isoDateTime);
  return `${timeFmt.format(d)} ${dayFmt.format(d)}`;
}

export function fmtPeriod(iso, bucket) {
  if (bucket === "month") {
    const [y, m] = iso.split("-");
    return `${m}/${y}`;
  }
  return fmtShortDate(iso);
}

export function fmtPeriodLong(iso, bucket) {
  if (bucket === "month") return `Tháng ${fmtPeriod(iso, bucket)}`;
  if (bucket === "week") return `Tuần từ ${fmtDate(iso)}`;
  return fmtDate(iso);
}

const scoreFmt = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const signedScoreFmt = new Intl.NumberFormat("vi-VN", { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero" });
const ratioFmt = new Intl.NumberFormat("vi-VN", { maximumFractionDigits: 1 });

/** Điểm sắc thái, dạng 0,42 (dấu phẩy thập phân kiểu Việt Nam). */
export function fmtScore(x) {
  return x === null || x === undefined ? "–" : scoreFmt.format(x);
}

/** Có dấu: +0,42 / −0,18 / 0,00. */
export function fmtSignedScore(x) {
  return x === null || x === undefined ? "–" : signedScoreFmt.format(x).replace("-", "\u2212");
}

/** Gấp bao nhiêu lần: ×2,4. */
export const fmtRatio = (r) => `×${ratioFmt.format(r)}`;

/** Số lẻ 1 chữ số theo kiểu Việt Nam: 4,3. */
export const fmtDec = (n) => ratioFmt.format(n);

/** HSX hiển thị là HOSE. Giá trị có thể là "HSX, UPCOM". */
export function exchangeName(x) {
  if (!x) return null;
  return x.split(",").map((s) => (s.trim() === "HSX" ? "HOSE" : s.trim())).join(", ");
}

/** Cộng ngày trên chuỗi 'YYYY-MM-DD' (tính theo UTC nên không lệch). */
export function addDays(iso, days) {
  const d = new Date(`${iso}T00:00:00Z`);
  d.setUTCDate(d.getUTCDate() + days);
  return d.toISOString().slice(0, 10);
}

export function daysBetween(a, b) {
  return Math.round((new Date(`${b}T00:00:00Z`) - new Date(`${a}T00:00:00Z`)) / 86400000);
}

export function companyName(c) {
  return c.short_name || c.organ_name;
}

/** Tên loại tin cho người đọc (khoá trong /api/meta.article_types). */
export const TYPE_NAMES = {
  tin_cong_ty: "Tin doanh nghiệp",
  tong_hop_thi_truong: "Thị trường & tổng hợp",
  khong_co_cong_ty: "Kinh tế chung",
  tin_khac: "Tin khác",
  quang_cao: "Quảng cáo",
  noi_dung_rong: "Nội dung rỗng",
};
/** 2 loại chỉ người làm dữ liệu cần: chỉ hiện khi mở web trên máy chạy backend (meta.local_view). */
export const TECH_TYPES = new Set(["quang_cao", "noi_dung_rong"]);

const clockFmt = new Intl.DateTimeFormat("vi-VN", { timeZone: TZ, hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false });
/** Giờ:phút:giây theo giờ Việt Nam của 1 thời điểm (Date). */
export const fmtClock = (d) => clockFmt.format(d);

export function fmtTime(isoDateTime) {
  return timeFmt.format(new Date(isoDateTime));
}

/** "Thứ Hai, 30/11/2026"; nhận ngày 'YYYY-MM-DD' hoặc thời điểm ISO. */
export function fmtWeekday(iso) {
  const d = iso.length === 10 ? new Date(`${iso}T12:00:00+07:00`) : new Date(iso);
  return weekdayFmt.format(d);
}

/** Ngày (giờ Việt Nam) của 1 thời điểm, dạng 'YYYY-MM-DD': dùng để chia tin theo ngày. */
export function dayKey(isoDateTime) {
  return keyFmt.format(new Date(isoDateTime));
}

/** vietstock.vn -> vietstock. */
export const shortSource = (key) => (key || "").split(".")[0];

export const fmtAvg = fmtSignedScore;

/** Ngày hôm nay (giờ Việt Nam) dạng 'YYYY-MM-DD'. */
export const todayKey = () => keyFmt.format(new Date());

// Màu ô vuông của mã: cố định theo mã (không phải màu tốt / xấu).
const AVATAR_COLORS = ["#2459d6", "#0e9384", "#7a5af8", "#dd6b20", "#d6336c", "#1570ef", "#039855", "#c4320a", "#6941c6", "#0086c9"];
export function avatarColor(symbol) {
  let sum = 0;
  for (const ch of symbol || "") sum += ch.charCodeAt(0);
  return AVATAR_COLORS[sum % AVATAR_COLORS.length];
}
