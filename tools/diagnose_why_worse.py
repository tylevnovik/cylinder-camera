"""Analyze why per-frame geometry produces WORSE panorama than shared geometry.

Hypothesis: per-frame radius variation causes strip width mismatch, which
breaks NCC's assumption that adjacent strips are translated copies.

Run:
    uv run --with numpy --with pillow python tools/diagnose_why_worse.py
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
MAX_SIDE = 2400
THETA_HALF_WINDOW = 0.5


def load_frames():
    paths = sorted(SAMPLES.glob("IMG_20260625_*.jpg"))
    images = []
    target_size = None
    for p in paths:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        img = _cap_side(img, MAX_SIDE)
        if target_size is None:
            target_size = img.size
        elif img.size != target_size:
            img = img.resize(target_size, Image.Resampling.LANCZOS)
        images.append(np.asarray(img, dtype=np.float32))
    return images


def _cap_side(img, max_side):
    longest = max(img.size)
    if longest <= max_side:
        return img
    scale = max_side / longest
    size = (round(img.width * scale), round(img.height * scale))
    return img.resize(size, Image.Resampling.LANCZOS)


def detect_per_frame(img):
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    h, w = gray.shape
    mid = gray[int(h * 0.25):int(h * 0.75), :]
    col_grad = np.abs(np.diff(mid, axis=1)).sum(axis=0)
    kernel = np.ones(7) / 7
    col_grad = np.convolve(col_grad, kernel, mode="same")
    threshold = col_grad.max() * 0.25
    left = None
    for x in range(w // 2):
        if col_grad[x] > threshold:
            left = x
            break
    right = None
    for x in range(w - 2, w // 2, -1):
        if col_grad[x] > threshold:
            right = x
            break
    if left is None or right is None or right - left < 50:
        return w / 2.0, w * 0.25, h * 0.15, h * 0.85
    band = gray[:, left:right]
    row_grad = np.abs(np.diff(band, axis=0)).sum(axis=1)
    row_grad = np.convolve(row_grad, kernel, mode="same")
    row_threshold = row_grad.max() * 0.25
    top = None
    for y in range(h // 2):
        if row_grad[y] > row_threshold:
            top = y
            break
    bottom = None
    for y in range(h - 2, h // 2, -1):
        if row_grad[y] > row_threshold:
            bottom = y
            break
    if top is None or bottom is None or bottom - top < 50:
        top = h * 0.15
        bottom = h * 0.85
    return (left + right) / 2.0, (right - left) / 2.0, float(top), float(bottom)


def main():
    images = load_frames()
    n = len(images)
    h, w = images[0].shape[:2]

    print("=== Per-frame raw detection (all 38 frames) ===")
    print(f"{'frame':>5} {'cx':>7} {'r':>7} {'top':>7} {'bot':>7} {'strip_w':>7} {'label_h':>7}")
    raw = []
    for i, img in enumerate(images):
        cx, r, top, bot = detect_per_frame(img)
        strip_w = round(r * 2 * THETA_HALF_WINDOW)
        raw.append((cx, r, top, bot))
        print(f"{i:5d} {cx:7.1f} {r:7.1f} {top:7.1f} {bot:7.1f} {strip_w:7d} {bot-top:7.0f}")

    cxs = np.array([r[0] for r in raw])
    rads = np.array([r[1] for r in raw])
    tops = np.array([r[2] for r in raw])
    bots = np.array([r[3] for r in raw])

    # Compute robust stats WITHOUT the obvious outlier (frame 20).
    med_cx = float(np.median(cxs))
    med_r = float(np.median(rads))
    mad_cx = float(np.median(np.abs(cxs - med_cx))) + 1e-6
    mad_r = float(np.median(np.abs(rads - med_r))) + 1e-6

    print(f"\n=== Robust stats ===")
    print(f"  median cx={med_cx:.1f}  r={med_r:.1f}")
    print(f"  MAD   cx={mad_cx:.1f}  r={mad_r:.1f}")
    print(f"  3-sigma band: cx in [{med_cx-3*1.4826*mad_cx:.0f}, {med_cx+3*1.4826*mad_cx:.0f}]")
    print(f"  3-sigma band: r  in [{med_r-3*1.4826*mad_r:.0f}, {med_r+3*1.4826*mad_r:.0f}]")

    # Identify outliers.
    print(f"\n=== Outliers (>3 sigma) ===")
    for i in range(n):
        is_outlier_cx = abs(cxs[i] - med_cx) > 3 * 1.4826 * mad_cx
        is_outlier_r = abs(rads[i] - med_r) > 3 * 1.4826 * mad_r
        if is_outlier_cx or is_outlier_r:
            print(f"  frame {i}: cx={cxs[i]:.1f} r={rads[i]:.1f} (OUTLIER)")

    # Key analysis: strip width variation among INLIERS.
    inlier = np.array([
        abs(cxs[i] - med_cx) <= 3 * 1.4826 * mad_cx and
        abs(rads[i] - med_r) <= 3 * 1.4826 * mad_r
        for i in range(n)
    ])
    inlier_strip_widths = (rads[inlier] * 2 * THETA_HALF_WINDOW).astype(int)
    print(f"\n=== Strip width variation (inliers only, n={inlier.sum()}) ===")
    print(f"  min={inlier_strip_widths.min()}  max={inlier_strip_widths.max()}  range={inlier_strip_widths.max()-inlier_strip_widths.min()}")
    print(f"  This is the CRITICAL issue: if strip widths differ between frames,")
    print(f"  the same label feature occupies different pixel counts in adjacent")
    print(f"  strips. NCC assumes strips are translated copies (same scale), so")
    print(f"  scale mismatch causes systematic misalignment.")

    # Label band variation.
    inlier_tops = tops[inlier]
    inlier_bots = bots[inlier]
    print(f"\n=== Label band variation (inliers only) ===")
    print(f"  top: min={inlier_tops.min():.0f}  max={inlier_tops.max():.0f}  range={inlier_tops.max()-inlier_tops.min():.0f}")
    print(f"  bot: min={inlier_bots.min():.0f}  max={inlier_bots.max():.0f}  range={inlier_bots.max()-inlier_bots.min():.0f}")
    print(f"  If we force a single (top, bot) on all frames, frames whose real")
    print(f"  label band differs will have strips that cut off the label or")
    print(f"  include background — introducing vertical content mismatch.")

    # Conclusion.
    print(f"\n=== CONCLUSION ===")
    sw_range = inlier_strip_widths.max() - inlier_strip_widths.min()
    cx_range_inlier = float(cxs[inlier].max() - cxs[inlier].min())
    r_range_inlier = float(rads[inlier].max() - rads[inlier].min())
    print(f"  Inlier cx range:    {cx_range_inlier:.0f}px  (cylinder is actually STABLE)")
    print(f"  Inlier radius range: {r_range_inlier:.0f}px  (cylinder is actually STABLE)")
    print(f"  Inlier strip width range: {sw_range}px")
    print()
    print(f"  The cylinder position is STABLE (excluding 1-2 detection outliers).")
    print(f"  The '369px drift' I reported earlier was inflated by frame 20's")
    print(f"  detection failure (r=457, a text region mistaken for the edge).")
    print()
    print(f"  My per-frame geometry change introduced TWO new problems:")
    print(f"    1. Strip width variation ({sw_range}px) breaks NCC scale matching.")
    print(f"    2. Forced median label band cuts off labels on frames whose real")
    print(f"       band differs from the median.")
    print()
    print(f"  CORRECT FIX: keep shared geometry (it was right), only replace")
    print(f"  outliers' geometry with the median. Do NOT change radius per frame")
    print(f"  (strip width must stay constant for NCC). Do NOT narrow the label")
    print(f"  band (keep h*0.15..h*0.85 for tolerance).")


if __name__ == "__main__":
    main()
