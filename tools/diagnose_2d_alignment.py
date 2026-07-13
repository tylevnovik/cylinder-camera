"""Diagnose 2D misalignment between adjacent strips.

The current NCC aligner only searches the X axis (arc-length direction).
If frames have even a few pixels of vertical drift (hand shake, bottle tilt),
the stitched strips will be vertically offset, producing the "错位模糊" effect
even when horizontal alignment is perfect.

This script runs full 2D NCC on every adjacent pair and reports both X and Y
offsets, so we can see how much vertical drift there actually is.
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


def ncc_2d(a, b, dx, dy):
    """NCC score for 2D offset (dx, dy). a, b are 2D luminance arrays."""
    ha, wa = a.shape
    hb, wb = b.shape

    # Compute overlap region in both images.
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


def align_2d(a, b, search_x, search_y):
    """Full 2D NCC search. Returns (dx, dy, confidence)."""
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
    imgs = load()
    cx, radius = detect_cylinder(imgs)
    h, w = imgs[0].shape[:2]
    top_y, bot_y = h * 0.15, h * 0.85
    print(f"Geometry: cx={cx:.0f} radius={radius:.0f} topY={top_y:.0f} botY={bot_y:.0f}")

    strips = [arc_strip(im, cx, radius, top_y, bot_y, THETA_HALF) for im in imgs]
    strips_lum = [luminance(s) for s in strips]
    sw = strips[0].shape[1]
    sh = strips[0].shape[0]
    print(f"Strip size: {sw}x{sh}")
    print(f"\n2D NCC alignment (searchX={sw}, searchY=±20):")
    print(f"{'pair':>4}  {'dx':>4}  {'dy':>4}  {'conf':>6}  {'step°':>6}  {'acc°':>6}")

    search_x = sw
    search_y = 20  # ±20px vertical search
    total_angle = 0
    dy_values = []

    for i in range(1, len(strips)):
        dx, dy, conf = align_2d(strips_lum[i - 1], strips_lum[i], search_x, search_y)
        step_deg = math.degrees(dx / radius) if radius > 0 else 0
        total_angle += step_deg
        dy_values.append(dy)
        marker = " ***" if abs(dy) > 5 else ""
        print(f"{i:4d}  {dx:4d}  {dy:4d}  {conf:6.3f}  {step_deg:6.1f}  {total_angle:6.1f}{marker}")

    print(f"\n--- Summary ---")
    print(f"Total angle: {total_angle:.1f}°")
    print(f"Y-offset stats:")
    print(f"  mean |dy|: {np.mean(np.abs(dy_values)):.1f}px")
    print(f"  max  |dy|: {np.max(np.abs(dy_values)):.1f}px")
    print(f"  dy > 5px: {sum(1 for d in dy_values if abs(d) > 5)}/{len(dy_values)} pairs")
    print(f"  dy > 10px: {sum(1 for d in dy_values if abs(d) > 10)}/{len(dy_values)} pairs")

    # Cumulative Y drift (if all dy are same sign, drift accumulates)
    cum_dy = np.cumsum(dy_values)
    print(f"  cumulative Y drift: min={cum_dy.min():.0f} max={cum_dy.max():.0f} range={cum_dy.max()-cum_dy.min():.0f}px")


if __name__ == "__main__":
    main()
