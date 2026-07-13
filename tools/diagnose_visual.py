"""Visualize geometry detection, strip extraction, and overlap quality.

Saves:
  - frame_with_geometry.jpg: source frame with detected cylinder edges + sampling arc overlaid
  - strip_pair_N.jpg: two adjacent strips side by side, with the detected overlap region highlighted
  - overlap_diff_N.jpg: pixel difference in the overlap region (should be near-zero if alignment is correct)
  - pair_quality.json: per-pair overlap SSIM and mean absolute difference
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "diag_visual"
MAX_SIDE = 2400
THETA_HALF = 0.5


def load():
    paths = sorted(SAMPLES.glob("IMG_20260625_*.jpg"))
    imgs = []
    target = None
    for p in paths:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        longest = max(img.size)
        if longest > MAX_SIDE:
            s = MAX_SIDE / longest
            img = img.resize((round(img.width * s), round(img.height * s)),
                             Image.Resampling.LANCZOS)
        if target is None:
            target = img.size
        elif img.size != target:
            img = img.resize(target, Image.Resampling.LANCZOS)
        imgs.append(np.asarray(img, dtype=np.float32))
    return imgs


def luminance(img):
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def detect_cylinder(images):
    lefts, rights = [], []
    for i in range(0, len(images), 5):
        img = images[i]
        gray = luminance(img)
        h, w = gray.shape
        mid = gray[int(h * 0.25):int(h * 0.75), :]
        grad = np.abs(np.diff(mid, axis=1)).sum(axis=0)
        kernel = np.ones(7) / 7
        grad = np.convolve(grad, kernel, mode="same")
        threshold = grad.max() * 0.25
        left = right = None
        for x in range(w // 2):
            if grad[x] > threshold:
                left = x
                break
        for x in range(w - 2, w // 2, -1):
            if grad[x] > threshold:
                right = x
                break
        if left and right and right - left > 50:
            lefts.append(left)
            rights.append(right)
    if not lefts:
        w = images[0].shape[1]
        return w / 2.0, w * 0.25
    left = float(np.median(lefts))
    right = float(np.median(rights))
    return (left + right) / 2.0, (right - left) / 2.0


def arc_strip(image, cx, radius, top_y, bot_y, theta_half):
    span = theta_half * 2
    ow = max(round(radius * span), 1)
    oh = max(round(bot_y - top_y), 1)
    us = np.linspace(0, 1, ow, dtype=np.float32)
    vs = np.linspace(0, 1, oh, dtype=np.float32)
    theta = -theta_half + us * span
    sx = cx + radius * np.sin(theta)
    sy = top_y + (bot_y - top_y) * vs
    return bilinear(image, sx, sy), sx, sy


def bilinear(image, sx, sy):
    h, w = image.shape[:2]
    sx = np.clip(sx, 0, w - 1)
    sy = np.clip(sy, 0, h - 1)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    ow = len(sx)
    oh = len(sy)
    x0g = np.broadcast_to(x0[None, :], (oh, ow))
    y0g = np.broadcast_to(y0[:, None], (oh, ow))
    x1g = np.broadcast_to(x1[None, :], (oh, ow))
    y1g = np.broadcast_to(y1[:, None], (oh, ow))
    dx = (sx - x0)[None, :, None]
    dy = (sy - y0)[:, None, None]
    tl = image[y0g, x0g]
    tr = image[y0g, x1g]
    bl = image[y1g, x0g]
    br = image[y1g, x1g]
    top = tl * (1 - dx) + tr * dx
    bot = bl * (1 - dx) + br * dx
    return top * (1 - dy) + bot * dy


def ncc_2d(a, b, dx, dy):
    ha, wa = a.shape
    hb, wb = b.shape
    if dx >= 0:
        a_x0, a_x1 = dx, min(wa, wb + dx)
        b_x0 = 0
    else:
        a_x0, a_x1 = 0, min(wa, wb + dx)
        b_x0 = -dx
    ow = min(a_x1 - a_x0, wb - b_x0)
    if dy >= 0:
        a_y0, a_y1 = dy, min(ha, hb + dy)
        b_y0 = 0
    else:
        a_y0, a_y1 = 0, min(ha, hb + dy)
        b_y0 = -dy
    oh = min(a_y1 - a_y0, hb - b_y0)
    min_overlap = max(3, int(min(wa, wb) * 0.25))
    if ow < min_overlap or oh < 10:
        return 0.0
    a_roi = a[a_y0:a_y0 + oh, a_x0:a_x0 + ow]
    b_roi = b[b_y0:b_y0 + oh, b_x0:b_x0 + ow]
    da = a_roi - a_roi.mean()
    db = b_roi - b_roi.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    if denom < 1e-6:
        return 0.0
    return float((da * db).sum() / denom)


def align_2d(a, b, search_x, search_y=20):
    best_dx, best_dy, best_score = 0, 0, -1.0
    for dy in range(-search_y, search_y + 1):
        for dx in range(0, search_x + 1):
            score = ncc_2d(a, b, dx, dy)
            if score > best_score and score > 0:
                best_score = score
                best_dx = dx
                best_dy = dy
    return best_dx, best_dy, max(best_score, 0.0)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    imgs = load()
    cx, radius = detect_cylinder(imgs)
    h, w = imgs[0].shape[:2]
    top_y, bot_y = h * 0.15, h * 0.85
    print(f"Geometry: cx={cx:.0f} radius={radius:.0f} topY={top_y:.0f} botY={bot_y:.0f}")
    print(f"Image size: {w}x{h}")

    # --- 1. Visualize geometry on frame 0 ---
    frame0 = imgs[0].copy()
    vis = Image.fromarray(np.clip(frame0, 0, 255).astype(np.uint8), "RGB")
    draw = ImageDraw.Draw(vis)
    # Draw cylinder edges
    left_x = int(cx - radius)
    right_x = int(cx + radius)
    draw.line([(left_x, 0), (left_x, h)], fill=(0, 255, 0), width=3)
    draw.line([(right_x, 0), (right_x, h)], fill=(0, 255, 0), width=3)
    draw.line([(int(cx), 0), (int(cx), h)], fill=(255, 0, 0), width=2)
    # Draw sampling arc
    for theta in np.linspace(-THETA_HALF, THETA_HALF, 30):
        sx = cx + radius * np.sin(theta)
        for y_frac in [0.15, 0.5, 0.85]:
            sy = h * y_frac
            draw.ellipse([sx-3, sy-3, sx+3, sy+3], fill=(255, 255, 0))
    # Draw top/bottom
    draw.line([(0, int(top_y)), (w, int(top_y))], fill=(0, 255, 255), width=2)
    draw.line([(0, int(bot_y)), (w, int(bot_y))], fill=(0, 255, 255), width=2)
    vis.save(OUT / "frame_with_geometry.jpg", quality=95)
    print(f"Saved frame_with_geometry.jpg")

    # --- 2. Extract strips and check overlap quality ---
    strips = []
    for img in imgs:
        strip, _, _ = arc_strip(img, cx, radius, top_y, bot_y, THETA_HALF)
        strips.append(strip)
    sw = strips[0].shape[1]
    sh = strips[0].shape[0]
    print(f"Strip size: {sw}x{sh}")

    # Check several pairs: 1, 5, 10, 15, 20, 25, 30, 35
    check_pairs = [1, 5, 10, 15, 20, 25, 30, 35]
    pair_results = []

    for i in check_pairs:
        if i >= len(strips):
            continue
        prev_lum = luminance(strips[i - 1])
        curr_lum = luminance(strips[i])
        dx, dy, conf = align_2d(prev_lum, curr_lum, sw)
        step_deg = math.degrees(dx / radius) if radius > 0 else 0

        # Compute overlap region
        ow = sw - dx
        oh = sh - abs(dy)
        if ow <= 0 or oh <= 0:
            print(f"pair {i}: NO OVERLAP dx={dx} dy={dy}")
            continue

        # Extract overlap from both
        if dy >= 0:
            prev_ov = strips[i - 1][dy:dy + oh, dx:dx + ow]
            curr_ov = strips[i][:oh, :ow]
        else:
            prev_ov = strips[i - 1][:oh, dx:dx + ow]
            curr_ov = strips[i][-dy:-dy + oh, :ow]

        # Mean absolute difference in overlap
        diff = np.abs(prev_ov - curr_ov)
        mad = diff.mean()
        # Percentage of pixels with large diff (>30)
        bad_pixels = (diff > 30).mean() * 100

        pair_results.append({
            "pair": i,
            "dx": dx, "dy": dy, "conf": round(conf, 3),
            "step_deg": round(step_deg, 1),
            "overlap_w": ow,
            "overlap_pct": round(ow / sw * 100, 1),
            "mad": round(float(mad), 1),
            "bad_pixel_pct": round(float(bad_pixels), 1),
        })

        # Save side-by-side strips with overlap highlighted
        side_by_side = np.zeros((sh, sw * 2 + 10, 3), dtype=np.float32)
        side_by_side[:, :sw] = strips[i - 1]
        side_by_side[:, sw + 10:] = strips[i]
        # Highlight overlap in prev (red tint)
        if dy >= 0:
            side_by_side[dy:dy + oh, dx:dx + ow, 0] = 255
        else:
            side_by_side[:oh, dx:dx + ow, 0] = 255
        # Highlight overlap in curr (red tint)
        side_by_side[:oh, sw + 10:sw + 10 + ow, 0] = 255
        Image.fromarray(np.clip(side_by_side, 0, 255).astype(np.uint8), "RGB").save(
            OUT / f"strip_pair_{i:02d}.jpg", quality=90
        )

        # Save overlap difference (amplify 3x for visibility)
        diff_img = np.clip(diff * 3, 0, 255).astype(np.uint8)
        Image.fromarray(diff_img, "RGB").save(
            OUT / f"overlap_diff_{i:02d}.jpg", quality=90
        )

        print(f"pair {i:2d}: dx={dx:3d} dy={dy:3d} conf={conf:.3f} "
              f"ov={ow}px({ow/sw*100:.0f}%) MAD={mad:.1f} bad={bad_pixels:.1f}%")

    (OUT / "pair_quality.json").write_text(
        json.dumps(pair_results, indent=2), encoding="utf-8"
    )

    # --- 3. Check if radius is correct by measuring strip content variance ---
    # If radius is too large, strips include background -> high variance at edges
    # If radius is correct, strip content is uniform label
    print("\n--- Strip edge variance check ---")
    mid_strip = strips[len(strips) // 2]
    left_edge_var = mid_strip[:, :10, :].std()
    center_var = mid_strip[:, sw//2-5:sw//2+5, :].std()
    right_edge_var = mid_strip[:, -10:, :].std()
    print(f"  left edge std: {left_edge_var:.1f}")
    print(f"  center std:    {center_var:.1f}")
    print(f"  right edge std: {right_edge_var:.1f}")
    print(f"  (if edges >> center, radius too large → sampling background)")


if __name__ == "__main__":
    main()
