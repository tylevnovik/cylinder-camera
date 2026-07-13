"""Analyze the current panorama.jpg to find concrete issues.

Reads samples/offline_stitch/panorama.jpg and reports:
- Row brightness profile (find background bands at top/bottom = "上下截取位置错误")
- Column discontinuity score (find seam locations = "拼接线明显")
- Per-row variance (find blurry regions = "模糊")

Run:
    uv run --with numpy --with pillow python tools/analyze_panorama.py
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PANO = ROOT / "samples" / "offline_stitch" / "panorama.jpg"
OUT = ROOT / "samples" / "offline_stitch" / "analysis"


def main():
    img = np.asarray(Image.open(PANO).convert("RGB"), dtype=np.float32)
    h, w, _ = img.shape
    print(f"Panorama: {w}x{h}")
    OUT.mkdir(parents=True, exist_ok=True)

    # === Row brightness profile (detect background bands) ===
    # Background is usually near-uniform (cap, table surface). Label has texture.
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    row_mean = gray.mean(axis=1)  # avg brightness per row
    row_std = gray.std(axis=1)    # texture per row (low = background)

    # Find background bands at top and bottom (low texture = std < threshold)
    std_threshold = row_std.max() * 0.3
    is_background = row_std < std_threshold

    # Find first/last non-background row
    label_rows = np.where(~is_background)[0]
    if len(label_rows) > 0:
        first_label = int(label_rows[0])
        last_label = int(label_rows[-1])
        bg_top = first_label
        bg_bottom = h - 1 - last_label
        print(f"\n=== 上下截取分析 ===")
        print(f"  图高 {h}px")
        print(f"  顶部背景: {bg_top}px ({bg_top*100//h}%)")
        print(f"  底部背景: {bg_bottom}px ({bg_bottom*100//h}%)")
        print(f"  标签区域: row {first_label}..{last_label} ({last_label-first_label}px)")
        print(f"  → 如果顶部/底部背景 > 10%，说明 topY/bottomY 设得太宽，包含了大量背景")
    else:
        print("  无法识别背景")

    # === Seam analysis (find vertical discontinuities) ===
    # Compute per-column horizontal gradient (difference between adjacent columns).
    # High gradient = potential seam.
    col_diff = np.abs(np.diff(gray, axis=1)).mean(axis=0)  # avg diff per column boundary
    # Smooth to find regions
    kernel = np.ones(21) / 21
    col_diff_smooth = np.convolve(col_diff, kernel, mode="same")
    threshold = col_diff_smooth.mean() + 2 * col_diff_smooth.std()

    seam_cols = []
    i = 0
    while i < len(col_diff_smooth):
        if col_diff_smooth[i] > threshold:
            # Find peak of this region
            start = i
            while i < len(col_diff_smooth) and col_diff_smooth[i] > threshold:
                i += 1
            peak = start + int(np.argmax(col_diff_smooth[start:i]))
            seam_cols.append(peak)
        else:
            i += 1

    print(f"\n=== 拼接线分析 ===")
    print(f"  图宽 {w}px")
    print(f"  发现 {len(seam_cols)} 个明显拼接线（列差异 > 2σ）:")
    for idx, sc in enumerate(seam_cols[:15]):
        print(f"    seam {idx+1}: column {sc} ({sc*100//w}%)")
    if len(seam_cols) > 15:
        print(f"    ... 还有 {len(seam_cols)-15} 个")

    # === Vertical content discontinuity (per-pair offset analysis) ===
    # Look at vertical strips of width ~180 (one strip width) and check
    # if content jumps at boundaries.
    print(f"\n=== 拼贴失效分析 ===")
    strip_w = 180
    n_strips = w // strip_w
    print(f"  按 strip 宽 {strip_w}px 分析 {n_strips} 个区段:")
    for i in range(n_strips):
        x0 = i * strip_w
        x1 = min((i+1) * strip_w, w)
        region = gray[:, x0:x1]
        # Check vertical content position: where is the brightest row?
        col_max_row = region.argmax(axis=0).mean()
        region_std = region.std()
        print(f"    strip {i+1:2d} (col {x0:4d}-{x1:4d}): "
              f"亮度峰行={col_max_row:6.0f}/{h} 纹理={region_std:5.1f}")

    # === Save annotated panorama ===
    annotated = Image.open(PANO).convert("RGB")
    from PIL import ImageDraw
    draw = ImageDraw.Draw(annotated)
    # Mark label band boundaries (green)
    if len(label_rows) > 0:
        draw.line([(0, first_label), (w, first_label)], fill=(0, 255, 0), width=3)
        draw.line([(0, last_label), (w, last_label)], fill=(0, 255, 0), width=3)
        draw.text((10, first_label - 20), f"label top: row {first_label}", fill=(0, 255, 0))
        draw.text((10, last_label + 5), f"label bot: row {last_label}", fill=(0, 255, 0))
    # Mark seams (red)
    for sc in seam_cols[:15]:
        draw.line([(sc, 0), (sc, h)], fill=(255, 0, 0), width=2)
    annotated.save(OUT / "panorama_annotated.jpg", quality=92)
    print(f"\n保存标注图: {OUT / 'panorama_annotated.jpg'}")

    # === Save row profile ===
    profile_img = Image.new("RGB", (w, 200), (20, 20, 20))
    from PIL import ImageDraw
    draw = ImageDraw.Draw(profile_img)
    max_std = row_std.max()
    for x in range(w):
        s = row_std[x]
        bar_h = int(s / max_std * 180) if max_std > 0 else 0
        draw.line([(x, 190), (x, 190 - bar_h)], fill=(100, 200, 100))
    # Threshold line
    th_y = 190 - int(std_threshold / max_std * 180)
    draw.line([(0, th_y), (w, th_y)], fill=(255, 100, 100))
    profile_img.save(OUT / "row_texture_profile.jpg", quality=92)
    print(f"保存行纹理分布: {OUT / 'row_texture_profile.jpg'}")


if __name__ == "__main__":
    main()
