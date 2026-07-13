"""Quick diagnostic: detect real cylinder geometry and verify closure.

Checks three things:
1. Auto-detects cylinder left/right edges via gradient analysis -> real radius
2. Re-runs NCC with corrected geometry
3. Aligns first vs last frame to verify the user really did a full 360
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
MAX_SIDE = 2400
THETA_HALF = 0.25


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


def detect_cylinder_edges(image):
    """Detect cylinder left/right edges via column gradient sum.

    Cylinder edges show up as strong horizontal-gradient peaks because the
    background-to-surface transition is a sharp brightness change.
    """
    gray = luminance(image)
    h, w = gray.shape

    # Use middle 50% of rows to avoid top/bottom noise.
    mid = gray[int(h * 0.25):int(h * 0.75), :]

    # Horizontal gradient: |I(x+1) - I(x)| summed over rows.
    grad = np.abs(np.diff(mid, axis=1)).sum(axis=0)  # shape (w-1,)

    # Smooth to avoid noise spikes.
    kernel = np.ones(7) / 7
    grad = np.convolve(grad, kernel, mode="same")

    threshold = grad.max() * 0.25

    # Left edge: first strong gradient from the left half.
    left = None
    for x in range(w // 2):
        if grad[x] > threshold:
            left = x
            break

    # Right edge: first strong gradient from the right half.
    right = None
    for x in range(w - 2, w // 2, -1):
        if grad[x] > threshold:
            right = x
            break

    return left, right, grad


def arc_strip(image, cx, radius, top_y, bot_y, theta_half):
    span = theta_half * 2
    ow = max(round(radius * span), 1)
    oh = max(round(bot_y - top_y), 1)
    us = np.linspace(0, 1, ow, dtype=np.float32)
    vs = np.linspace(0, 1, oh, dtype=np.float32)
    theta = -theta_half + us * span
    sx = cx + radius * np.sin(theta)
    sy = top_y + (bot_y - top_y) * vs
    return bilinear(image, sx, sy)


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


def ncc(a, b, offset):
    wa, wb = a.shape[1], b.shape[1]
    if offset >= 0:
        a_start = offset
        a_end = min(wa, wb + offset)
        b_start = 0
    else:
        a_start = 0
        a_end = min(wa, wb + offset)
        b_start = -offset
    ow = min(a_end - a_start, wb - b_start)
    min_ov = max(3, int(min(wa, wb) * 0.25))
    if ow < min_ov:
        return 0.0
    ar = a[:, a_start:a_start + ow]
    br = b[:, b_start:b_start + ow]
    da = ar - ar.mean()
    db = br - br.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    if denom < 1e-6:
        return 0.0
    return float((da * db).sum() / denom)


def align(a, b, search_range):
    best_off = 0
    best_score = -1.0
    for d in range(0, search_range + 1):
        s = ncc(a, b, d)
        if s > best_score and s > 0:
            best_score = s
            best_off = d
    return best_off, max(best_score, 0.0)


def main():
    imgs = load()
    print(f"Loaded {len(imgs)} frames, size {imgs[0].shape[1]}x{imgs[0].shape[0]}")

    # --- 1. Detect cylinder edges ---
    print("\n=== Cylinder edge detection ===")
    # Average over several frames for robustness.
    lefts, rights = [], []
    for i in range(0, len(imgs), 5):
        left, right, grad = detect_cylinder_edges(imgs[i])
        if left and right:
            lefts.append(left)
            rights.append(right)
            print(f"  frame {i:2d}: left={left:4d}  right={right:4d}  width={right-left:4d}")

    left = int(np.median(lefts))
    right = int(np.median(rights))
    detected_cx = (left + right) / 2
    detected_radius = (right - left) / 2
    print(f"\n  DETECTED: left={left}  right={right}")
    print(f"  centerX={detected_cx:.0f}  radius={detected_radius:.0f}")
    print(f"  (old default was centerX={imgs[0].shape[1]//2}  radius={imgs[0].shape[1]*0.25:.0f})")

    h, w = imgs[0].shape[:2]
    top_y = h * 0.15
    bot_y = h * 0.85

    # --- 2. Re-run with corrected geometry ---
    print(f"\n=== Re-alignment with detected geometry (radius={detected_radius:.0f}) ===")
    strips = [arc_strip(im, detected_cx, detected_radius, top_y, bot_y, THETA_HALF)
              for im in imgs]
    sw = strips[0].shape[1]
    print(f"  strip width: {sw}px (was 203 with wrong radius)")

    search_range = sw
    offsets = []
    total_angle = 0
    for i in range(1, len(strips)):
        off, conf = align(strips[i - 1], strips[i], search_range)
        offsets.append(off)
        step_rad = off / detected_radius if detected_radius > 0 else 0
        step_deg = math.degrees(step_rad)
        total_angle += step_deg
        if i <= 5 or i >= len(strips) - 3 or i % 10 == 0:
            print(f"  pair {i:2d}: off={off:3d}px  conf={conf:.3f}  step={step_deg:5.1f}°  acc={total_angle:6.1f}°")

    print(f"\n  TOTAL: {total_angle:.1f}° over {len(offsets)} pairs")
    print(f"  Mean step: {total_angle / len(offsets):.1f}°/frame")

    # --- 3. Closure check: first vs last ---
    print(f"\n=== Closure check: first vs last frame ===")
    off, conf = align(strips[0], strips[-1], search_range)
    step_rad = off / detected_radius if detected_radius > 0 else 0
    print(f"  first-vs-last: offset={off}px  conf={conf:.3f}")
    print(f"  If closed (360°), last frame should overlap first by some amount.")
    print(f"  Offset {off}px = {math.degrees(step_rad):.1f}° of overlap with first frame.")

    # --- 4. Also try with wider theta window ---
    print(f"\n=== Try wider window (0.5 rad = 28.6° half) ===")
    strips_wide = [arc_strip(im, detected_cx, detected_radius, top_y, bot_y, 0.5)
                   for im in imgs]
    sw2 = strips_wide[0].shape[1]
    print(f"  strip width: {sw2}px")
    total2 = 0
    for i in range(1, len(strips_wide)):
        off, conf = align(strips_wide[i - 1], strips_wide[i], sw2)
        total2 += math.degrees(off / detected_radius) if detected_radius > 0 else 0
    print(f"  TOTAL with wide window: {total2:.1f}°")


if __name__ == "__main__":
    main()
