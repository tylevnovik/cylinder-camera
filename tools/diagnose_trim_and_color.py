"""Diagnose two specific issues reported by user:
1. "右侧错误变蓝" — RGB gain compensation accumulating blue tint
2. "左右少东西" — closure trim cutting off content

Run:
    uv run --with numpy --with pillow python tools/diagnose_trim_and_color.py
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "offline_stitch" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    # === Issue 1: Color drift (blue tint on right) ===
    pano = np.asarray(Image.open(ROOT / "samples" / "offline_stitch" / "panorama.jpg").convert("RGB"), dtype=np.float32)
    h, w, _ = pano.shape
    print(f"=== 颜色漂移分析 (panorama {w}x{h}) ===")

    # Sample left/middle/right columns (each 100px wide band), compute mean RGB.
    bands = [
        ("最左 100px", pano[:, :100, :]),
        ("左 1/4", pano[:, w//4-50:w//4+50, :]),
        ("中间", pano[:, w//2-50:w//2+50, :]),
        ("右 1/4", pano[:, 3*w//4-50:3*w//4+50, :]),
        ("最右 100px", pano[:, -100:, :]),
    ]
    print(f"{'位置':>12} {'R':>6} {'G':>6} {'B':>6} {'B-R':>6} {'B-G':>6}")
    r_means, g_means, b_means = [], [], []
    for name, band in bands:
        r = band[:, :, 0].mean()
        g = band[:, :, 1].mean()
        b = band[:, :, 2].mean()
        r_means.append(r)
        g_means.append(g)
        b_means.append(b)
        print(f"{name:>12} {r:6.1f} {g:6.1f} {b:6.1f} {b-r:+6.1f} {b-g:+6.1f}")

    # Per-column mean RGB profile (find where blue starts dominating)
    col_r = pano[:, :, 0].mean(axis=0)
    col_g = pano[:, :, 1].mean(axis=0)
    col_b = pano[:, :, 2].mean(axis=0)
    br_diff = col_b - col_r  # positive = bluer than red

    # Save color profile
    profile_h = 200
    profile = Image.new("RGB", (w, profile_h), (20, 20, 20))
    draw = ImageDraw.Draw(profile)
    max_val = max(col_r.max(), col_g.max(), col_b.max())
    for x in range(w):
        # R
        draw.line([(x, profile_h-5), (x, profile_h-5 - int(col_r[x]/max_val*(profile_h-20)))], fill=(255, 80, 80))
        # G
        draw.line([(x, profile_h-5), (x, profile_h-5 - int(col_g[x]/max_val*(profile_h-20)))], fill=(80, 255, 80))
        # B
        draw.line([(x, profile_h-5), (x, profile_h-5 - int(col_b[x]/max_val*(profile_h-20)))], fill=(80, 80, 255))
    profile.save(OUT / "color_profile.jpg", quality=92)
    print(f"\n保存颜色分布图: {OUT / 'color_profile.jpg'}")

    # === Issue 2: Content cut off by trim ===
    print(f"\n=== 内容截断分析 ===")
    # accumulated 391.7°, target_w = round(2π * 180) = 1131
    # actual content width if no trim: 391.7/360 * 1131 = 1229
    # So ~98px of right content is being cut.
    acc_deg = 391.7
    radius = 180
    target_w = round(2 * np.pi * radius)
    actual_w = round(acc_deg / 360 * target_w)
    cut = actual_w - target_w
    print(f"  累积角度: {acc_deg}°")
    print(f"  trim 目标宽度 (2π*r): {target_w}px")
    print(f"  实际内容宽度 ({acc_deg}°/360°×2πr): {actual_w}px")
    print(f"  右侧被切掉: ~{cut}px")
    print(f"  → 这就是'右边少东西'的原因：过冲 31° 但强行 trim 到 360°")

    # Visualize: show panorama with the cut region marked.
    # Reload the FULL pre-trim panorama by re-running just the stitching without trim.
    # Actually we already have panorama.jpg which is the trimmed one.
    # Let's just annotate it.
    annotated = Image.open(ROOT / "samples" / "offline_stitch" / "panorama.jpg").convert("RGB")
    draw = ImageDraw.Draw(annotated)
    # Mark right edge (where content was cut)
    draw.line([(w-1, 0), (w-1, h)], fill=(255, 0, 0), width=4)
    draw.text((w-100, 20), f"切掉 ~{cut}px", fill=(255, 0, 0))
    # Mark left edge
    draw.line([(0, 0), (0, h)], fill=(255, 255, 0), width=4)
    draw.text((10, 20), "左边缘", fill=(255, 255, 0))
    annotated.save(OUT / "panorama_trim_annotated.jpg", quality=92)
    print(f"保存标注图: {OUT / 'panorama_trim_annotated.jpg'}")

    # === Check stitch code for gain compensation ===
    print(f"\n=== 增益补偿检查 ===")
    print(f"StripCore.stitchWithOffsets 里有 RGB gain compensation，")
    print(f"每帧累积 gainR/G/B，clamp 到 0.7-1.4。如果某些帧 B 通道 gain 持续偏高，")
    print(f"累积下来右侧会偏蓝。")


if __name__ == "__main__":
    main()
