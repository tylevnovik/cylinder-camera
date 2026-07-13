"""Test closure blending: instead of trimming the overshoot, blend the
head/tail overlap region so the panorama wraps smoothly.

When accumulated angle > 360°, the tail strips overlap with the head strips.
Simple trim causes a hard cut (content disappears). Blending the overlap
produces a smooth wrap and avoids the "double exposure blur" from naive
feathering across the full overlap.

Run:
    uv run --with numpy --with pillow python tools/test_closure_blend.py
"""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "offline_stitch"
MAX_SIDE = 2400
THETA_HALF_WINDOW = 0.5


def load_frames():
    paths = sorted(SAMPLES.glob("IMG_20260625_*.jpg"))
    images = []
    target_size = None
    for p in paths:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        longest = max(img.size)
        if longest > MAX_SIDE:
            scale = MAX_SIDE / longest
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.LANCZOS)
        if target_size is None:
            target_size = img.size
        elif img.size != target_size:
            img = img.resize(target_size, Image.Resampling.LANCZOS)
        images.append(np.asarray(img, dtype=np.float32))
    return images


def detect_cylinder_geometry(images):
    lefts, rights = [], []
    for i in range(0, len(images), 5):
        img = images[i]
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        h, w = gray.shape
        mid = gray[int(h * 0.25):int(h * 0.75), :]
        grad = np.abs(np.diff(mid, axis=1)).sum(axis=0)
        kernel = np.ones(7) / 7
        grad = np.convolve(grad, kernel, mode="same")
        threshold = grad.max() * 0.25
        left = None
        for x in range(w // 2):
            if grad[x] > threshold:
                left = x
                break
        right = None
        for x in range(w - 2, w // 2, -1):
            if grad[x] > threshold:
                right = x
                break
        if left is not None and right is not None and right - left > 50:
            lefts.append(left)
            rights.append(right)
    if not lefts:
        w = images[0].shape[1]
        return w / 2.0, w * 0.25
    left = float(np.median(lefts))
    right = float(np.median(rights))
    return (left + right) / 2.0, (right - left) / 2.0


def arc_strip_extract(image, center_x, radius, top_y, bottom_y, theta_half):
    span = theta_half * 2.0
    out_w = max(round(radius * span), 1)
    out_h = max(round(bottom_y - top_y), 1)
    us = np.linspace(0.0, 1.0, out_w, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, out_h, dtype=np.float32)
    theta = -theta_half + us * span
    src_x = center_x + radius * np.sin(theta)
    src_y = top_y + (bottom_y - top_y) * vs
    return bilinear_sample(image, src_x, src_y)


def bilinear_sample(image, src_x, src_y):
    h, w = image.shape[:2]
    sx = np.clip(src_x, 0, w - 1)
    sy = np.clip(src_y, 0, h - 1)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    out_w = len(src_x)
    out_h = len(src_y)
    x0g = np.broadcast_to(x0[None, :], (out_h, out_w))
    y0g = np.broadcast_to(y0[:, None], (out_h, out_w))
    x1g = np.broadcast_to(x1[None, :], (out_h, out_w))
    y1g = np.broadcast_to(y1[:, None], (out_h, out_w))
    top_left = image[y0g, x0g]
    top_right = image[y0g, x1g]
    bot_left = image[y1g, x0g]
    bot_right = image[y1g, x1g]
    dx = (sx - x0)[None, :, None]
    dy = (sy - y0)[:, None, None]
    top = top_left * (1 - dx) + top_right * dx
    bottom = bot_left * (1 - dx) + bot_right * dx
    return top * (1 - dy) + bottom * dy


def ncc_align(prev, curr, search_range, search_range_y=20):
    prev_lum = 0.299 * prev[:, :, 0] + 0.587 * prev[:, :, 1] + 0.114 * prev[:, :, 2]
    curr_lum = 0.299 * curr[:, :, 0] + 0.587 * curr[:, :, 1] + 0.114 * curr[:, :, 2]

    def downsample(img, f):
        h, w = img.shape
        nh, nw = h // f, w // f
        if nh == 0 or nw == 0:
            return img
        return img[:nh*f, :nw*f].reshape(nh, f, nw, f).mean(axis=(1, 3))

    coarse_prev = downsample(prev_lum, 4)
    coarse_curr = downsample(curr_lum, 4)
    min_sw = min(coarse_prev.shape[1], coarse_curr.shape[1])
    crx = min(search_range // 4, int(min_sw * 0.75))
    cry = max(search_range_y // 4, 3)

    def ncc_2d(a, b, dx, dy):
        ha, wa = a.shape
        hb, wb = b.shape
        if dx >= 0:
            ax0, ax1, bx0 = dx, min(wa, wb+dx), 0
        else:
            ax0, ax1, bx0 = 0, min(wa, wb+dx), -dx
        if dy >= 0:
            ay0, ay1, by0 = dy, min(ha, hb+dy), 0
        else:
            ay0, ay1, by0 = 0, min(ha, hb+dy), -dy
        ow = min(ax1-ax0, wb-bx0)
        oh = min(ay1-ay0, hb-by0)
        min_ov = max(3, int(min(wa, wb)*0.25))
        if ow < min_ov or oh < 10:
            return 0.0
        ar = a[ay0:ay0+oh, ax0:ax0+ow]
        br = b[by0:by0+oh, bx0:bx0+ow]
        da = ar - ar.mean()
        db = br - br.mean()
        denom = math.sqrt(float((da*da).sum()) * float((db*db).sum()))
        if denom < 1e-6:
            return 0.0
        return float((da*db).sum() / denom)

    # Coarse
    best_dx, best_dy, best_score = 0, 0, -1.0
    for dy in range(-cry, cry+1):
        for dx in range(0, crx+1):
            s = ncc_2d(coarse_prev, coarse_curr, dx, dy)
            if s > best_score and s > 0:
                best_score = s
                best_dx, best_dy = dx, dy
    # Fine
    cdx, cdy = best_dx * 4, best_dy * 4
    best_dx, best_dy, best_score = cdx, cdy, -1.0
    for dy in range(cdy-4, cdy+5):
        for dx in range(max(0, cdx-4), cdx+5):
            s = ncc_2d(prev_lum, curr_lum, dx, dy)
            if s > best_score and s > 0:
                best_score = s
                best_dx, best_dy = dx, dy
    return best_dx, best_dy, max(best_score, 0.0)


def stitch_and_blend_closure(strips, offsets_x, offsets_y, radius):
    """Stitch strips, then blend the head/tail overlap when the panorama
    closes (accumulated angle > 360°).

    Instead of trimming the overshoot (hard cut) or leaving it (duplicated
    content), we blend the overlapping region so the panorama wraps smoothly.
    """
    height = min(s.shape[0] for s in strips)
    left_edges = [0]
    for ox in offsets_x:
        left_edges.append(left_edges[-1] + ox)
    cum_y = [0]
    for oy in offsets_y:
        cum_y.append(cum_y[-1] + oy)

    # Loop vertical drift correction
    total_drift = cum_y[-1]
    n = len(strips)
    for i in range(n):
        cum_y[i] = cum_y[i] - round(i * total_drift / (n - 1))

    raw_w = left_edges[-1] + strips[-1].shape[1]
    target_w = round(2 * math.pi * radius)
    overlap_w = raw_w - target_w  # >0 means overshoot

    min_cy = min(cum_y)
    max_cy = max(cum_y)
    out_h = height + max_cy - min_cy
    y_bases = [cy - min_cy for cy in cum_y]

    # First pass: stitch all strips onto a canvas of width raw_w
    canvas = np.zeros((out_h, raw_w, 3), dtype=np.float32)

    # Place first strip
    s0 = strips[0][:height]
    canvas[y_bases[0]:y_bases[0]+s0.shape[0], :s0.shape[1]] = s0

    for i in range(1, n):
        strip = strips[i][:height]
        left = left_edges[i]
        y_base = y_bases[i]
        dx = offsets_x[i - 1]
        sw = strip.shape[1]
        sh = strip.shape[0]
        ov = sw - dx
        for y in range(sh):
            outY = y + y_base
            if outY < 0 or outY >= out_h:
                continue
            for x in range(sw):
                outX = left + x
                if outX < 0 or outX >= raw_w:
                    continue
                incoming = strip[y, x]
                if ov > 0 and x < ov:
                    t = (x + 1) / (ov + 1)
                    canvas[outY, outX] = canvas[outY, outX] * (1 - t) + incoming * t
                else:
                    canvas[outY, outX] = incoming

    # Second pass: blend head/tail overlap
    if overlap_w > 5:
        print(f"  Closure blend: overlap={overlap_w}px (raw_w={raw_w}, target_w={target_w})")
        out = np.zeros((out_h, target_w, 3), dtype=np.float32)
        # Non-overlap region: direct copy [overlap_w, target_w]
        out[:, overlap_w:target_w] = canvas[:, overlap_w:target_w]
        # Overlap region [0, overlap_w]: blend head (canvas[:, 0:overlap_w])
        # with tail (canvas[:, target_w:raw_w])
        for x in range(overlap_w):
            t = (x + 1) / (overlap_w + 1)  # 0..1, smooth
            head = canvas[:, x]
            tail = canvas[:, target_w + x]
            out[:, x] = head * (1 - t) + tail * t
    else:
        # No overshoot or undershoot — just use canvas as-is (trimmed)
        out = canvas[:, :target_w]

    return out


def main():
    images = load_frames()
    h, w = images[0].shape[:2]
    center_x, radius = detect_cylinder_geometry(images)
    top_y, bottom_y = h * 0.15, h * 0.85
    print(f"Geometry: cx={center_x:.0f} r={radius:.0f}")

    strips = [arc_strip_extract(img, center_x, radius, top_y, bottom_y, THETA_HALF_WINDOW) for img in images]
    strip_w = strips[0].shape[1]
    search_range = strip_w

    # NCC alignment
    offsets_x, offsets_y, confidences = [], [], []
    recent_good = []
    for i in range(1, len(strips)):
        dx, dy, conf = ncc_align(strips[i-1], strips[i], search_range)
        dx = max(dx, 0)
        overlap_ratio = (strip_w - dx) / strip_w if strip_w > 0 else 0
        is_bad = conf < 0.3 or overlap_ratio < 0.25
        if is_bad and recent_good:
            avg_dx = int(sum(recent_good[-3:]) / min(len(recent_good[-3:]), 3))
            offsets_x.append(avg_dx)
            offsets_y.append(0)
            confidences.append(conf)
            continue
        if dx < 2:
            offsets_x.append(0)
            offsets_y.append(0)
            confidences.append(conf)
            continue
        offsets_x.append(dx)
        offsets_y.append(dy)
        confidences.append(conf)
        recent_good.append(dx)

    acc_deg = math.degrees(sum(offsets_x) / radius)
    print(f"Accumulated: {acc_deg:.1f}° (raw)")

    # Method A: simple trim (current approach)
    target_w = round(2 * math.pi * radius)
    raw_w = sum(offsets_x) + strips[-1].shape[1]
    # Build raw panorama (reuse stitch without closure blend)
    # For comparison, just save the trimmed version
    print(f"\nMethod A: simple trim to {target_w}px (cuts {raw_w - target_w}px from right)")

    # Method B: closure blend
    print(f"\nMethod B: closure blend (blend {raw_w - target_w}px overlap)")
    pano_b = stitch_and_blend_closure(strips, offsets_x, offsets_y, radius)
    Image.fromarray(np.clip(pano_b, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama_closure_blend.jpg", quality=92
    )
    print(f"  Saved: panorama_closure_blend.jpg ({pano_b.shape[1]}x{pano_b.shape[0]})")


if __name__ == "__main__":
    main()
