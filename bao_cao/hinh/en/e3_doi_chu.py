"""English labels for the two E3 sweep charts (data not available on this machine, so the curves are kept
as they are and only the Vietnamese text is replaced). Reads bao_cao/hinh/e3_*.png, writes bao_cao/hinh/en/.
Each Vietnamese text is located automatically, covered (grid lines underneath are restored) and redrawn in
English in DejaVu Sans (the matplotlib font of the originals), sized so the original string has the original width.
Run: .venv/Scripts/python.exe bao_cao/hinh/en/e3_doi_chu.py"""
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
FONT = str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf")


def dark_mask(a, thr=450):
    """Tìm các điểm ảnh tối (chữ)."""
    return a[:, :, :3].astype(int).sum(axis=2) < thr


def bbox(a, box):
    """Tìm khung bao quanh chữ trong một vùng."""
    x0, y0, x1, y1 = box
    ys, xs = np.where(dark_mask(a[y0:y1, x0:x1]))
    return x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1


def fit_size(text, width):
    """Tìm cỡ chữ để chuỗi có độ rộng mong muốn."""
    lo, hi = 6.0, 80.0
    for _ in range(30):
        mid = (lo + hi) / 2
        w = ImageFont.truetype(FONT, mid).getlength(text)
        lo, hi = (mid, hi) if w < width else (lo, mid)
    return lo


def text_color(a, box):
    """Lấy màu chữ gốc."""
    x0, y0, x1, y1 = box
    region = a[y0:y1, x0:x1, :3].reshape(-1, 3).astype(int)
    return tuple(region[region.sum(axis=1).argmin()])


def cover(a, box, pad=3):
    """Xóa chữ cũ, giữ đường kẻ ngang phía sau."""
    x0, y0, x1, y1 = box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad
    ref_x = x0 - 2 if x0 > 2 else x1 + 2
    for y in range(y0, y1):
        a[y, x0:x1, :3] = a[y, ref_x, :3]


def replace(img, a, box, old, new, rotate=False, size=None):
    """Xóa chữ tiếng Việt và vẽ chữ tiếng Anh vào đúng chỗ."""
    b = bbox(a, box)
    color = text_color(a, b)
    length = (b[3] - b[1]) if rotate else (b[2] - b[0])
    size = size or fit_size(old, length)
    cover(a, b)
    img.paste(Image.fromarray(a))
    font = ImageFont.truetype(FONT, size)
    if not rotate:
        ImageDraw.Draw(img).text((b[0], b[1] + (b[3] - b[1]) / 2), new, font=font, fill=color, anchor="lm")
    else:
        w = int(font.getlength(new)) + 8
        h = int(size * 1.4)
        layer = Image.new("RGBA", (w, h), (255, 255, 255, 0))
        ImageDraw.Draw(layer).text((4, h / 2), new, font=font, fill=color + (255,), anchor="lm")
        layer = layer.rotate(90, expand=True)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        img.paste(layer, (int(cx - layer.width / 2), int(cy - layer.height / 2)), layer)
    a[:] = np.asarray(img)
    return size


def legend_lines(a, box):
    """Tách chú giải thành từng dòng."""
    x0, y0, x1, y1 = box
    rows = np.where(dark_mask(a[y0:y1, x0:x1]).any(axis=1))[0] + y0
    groups, start = [], rows[0]
    for r0, r1 in zip(rows[:-1], rows[1:]):
        if r1 - r0 > 4:
            groups.append((start, r0 + 1))
            start = r1
    groups.append((start, rows[-1] + 1))
    return [(x0, g0, x1, g1) for g0, g1 in groups]


def f1_chart():
    """Đổi chữ cho biểu đồ macro-F1 theo epoch."""
    img = Image.open(SRC / "e3_f1_theo_epoch.png").convert("RGB")
    a = np.array(img)
    replace(img, a, (0, 0, a.shape[1], 55),
            "Macro-F1 theo epoch - 5-fold CV trên Tune (dải: ±1 độ lệch chuẩn giữa các fold)",
            "Macro-F1 per epoch - 5-fold CV on Tune (band: ±1 standard deviation across folds)")
    s = replace(img, a, (100, 65, 1000, 105), "Xuất phát từ DAPT", "Starting from DAPT")
    replace(img, a, (1040, 65, 1980, 105), "Xuất phát từ PhoBERT-base-v2", "Starting from PhoBERT-base-v2", size=s)
    replace(img, a, (0, 150, 50, 540), "Macro-F1 ngoài fold (Tune, 5 lớp)", "Out-of-fold macro-F1 (Tune, 5 classes)",
            rotate=True)
    legends = {
        (660, 440, 1015, 566): [("lr 5e-6  (tốt nhất 0.662 ở epoch 9)", "lr 5e-6  (best 0.662 at epoch 9)"),
                                ("lr 1e-5  (tốt nhất 0.661 ở epoch 8)", "lr 1e-5  (best 0.661 at epoch 8)"),
                                ("lr 2e-5  (tốt nhất 0.650 ở epoch 7)", "lr 2e-5  (best 0.650 at epoch 7)"),
                                ("lr 5e-5  (tốt nhất 0.635 ở epoch 3)", "lr 5e-5  (best 0.635 at epoch 3)")],
        (1585, 440, 1960, 566): [("lr 5e-6  (tốt nhất 0.647 ở epoch 13)", "lr 5e-6  (best 0.647 at epoch 13)"),
                                 ("lr 1e-5  (tốt nhất 0.644 ở epoch 10)", "lr 1e-5  (best 0.644 at epoch 10)"),
                                 ("lr 2e-5  (tốt nhất 0.643 ở epoch 3)", "lr 2e-5  (best 0.643 at epoch 3)"),
                                 ("lr 5e-5  (tốt nhất 0.639 ở epoch 3)", "lr 5e-5  (best 0.639 at epoch 3)")],
    }
    for box, pairs in legends.items():
        lines = legend_lines(a, box)
        assert len(lines) == 4, lines
        for line, (old, new) in zip(lines, pairs):
            replace(img, a, line, old, new)
    img.save(HERE / "e3_f1_theo_epoch.png")
    print(HERE / "e3_f1_theo_epoch.png")


def loss_chart():
    """Đổi chữ cho biểu đồ loss theo epoch."""
    img = Image.open(SRC / "e3_loss_theo_epoch.png").convert("RGB")
    a = np.array(img)
    replace(img, a, (0, 0, a.shape[1], 55),
            "Train loss và val loss (trung bình 5 fold; vạch đứt = epoch val loss thấp nhất)",
            "Train loss and val loss (mean of 5 folds; dashed line = epoch with the lowest val loss)")
    for y in ((130, 470), (600, 940)):
        replace(img, a, (0, y[0], 52, y[1]), "Cross-entropy có trọng số", "Weighted cross-entropy", rotate=True)
    lines = legend_lines(a, (542, 120, 760, 180))
    assert len(lines) == 2, lines
    replace(img, a, lines[1], "Val loss (cuối epoch)", "Val loss (end of epoch)")
    lrs = ["5e-6", "1e-5", "2e-5", "5e-5"]
    size = None
    for (y0, y1), start in (((70, 105), "DAPT"), ((546, 582), "PhoBERT-base-v2")):
        for x, lr in zip([110, 787, 1464, 2140], lrs):
            size = replace(img, a, (x, y0, x + 660, y1), f"Xuất phát từ {start} · lr {lr}",
                           f"Starting from {start} · lr {lr}", size=size)
    img.save(HERE / "e3_loss_theo_epoch.png")
    print(HERE / "e3_loss_theo_epoch.png")


if __name__ == "__main__":
    f1_chart()
    loss_chart()
