// Áp chủ đề sáng / tối người xem đã chọn (nút trên menu) trước khi trình duyệt vẽ trang, để khỏi nháy màu.
// Chưa chọn thì CSS theo cài đặt của máy (prefers-color-scheme). Nạp bằng <script> thường trong <head>.
try {
  const saved = localStorage.getItem("finnews:theme");
  if (saved === "dark" || saved === "light") document.documentElement.dataset.theme = saved;
} catch { /* chế độ riêng tư: dùng chủ đề của máy */ }
