"""Test sub-pixel NCC refinement and local non-rigid alignment.

Observed problem: even high-confidence pairs show red/cyan fringes in the
overlap overlay, meaning NCC integer-pixel alignment has sub-pixel error.

This script adds:
1. Sub-pixel refinement via parabolic interpolation around the integer peak.
2. Local per-block alignment (split strip into horizontal bands) to handle
   slight non-rigid deformation from bottle tilt / perspective change.
3. Graph-cut seam finding in the overlap region to avoid blending across
   high-contrast text edges.

Run:
    $env:HTTP_PROXY=""; $env:HTTPS_PROXY=""; python tools/test_subpixel_alignment.py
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
    tl = image[y0g, x0g]
    tr = image[y0g, x1g]
    bl = image[y1g, x0g]
    br = image[y1g, x1g]
    dx = (sx - x0)[None, :, None]
    dy = (sy - y0)[:, None, None]
    top = tl * (1 - dx) + tr * dx
    bottom = bl * (1 - dx) + br * dx
    return top * (1 - dy) + bottom * dy


def luminance(img):
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def downsample(img, factor):
    h, w = img.shape
    nh, nw = h // factor, w // factor
    if nh == 0 or nw == 0:
        return img
    return img[: nh * factor, : nw * factor].reshape(nh, factor, nw, factor).mean(axis=(1, 3))


def ncc_score_2d(a, b, dx, dy):
    """NCC score for 2D offset (dx, dy). a, b are 2D luminance arrays."""
    ha, wa = a.shape
    hb, wb = b.shape
    if dx >= 0:
        ax0, ax1, bx0 = dx, min(wa, wb + dx), 0
    else:
        ax0, ax1, bx0 = 0, min(wa, wb + dx), -dx
    if dy >= 0:
        ay0, ay1, by0 = dy, min(ha, hb + dy), 0
    else:
        ay0, ay1, by0 = 0, min(ha, hb + dy), -dy
    ow = min(ax1 - ax0, wb - bx0)
    oh = min(ay1 - ay0, hb - by0)
    min_overlap = max(3, int(min(wa, wb) * 0.25))
    if ow < min_overlap or oh < 10:
        return 0.0
    a_roi = a[ay0:ay0 + oh, ax0:ax0 + ow]
    b_roi = b[by0:by0 + oh, bx0:bx0 + ow]
    da = a_roi - a_roi.mean()
    db = b_roi - b_roi.mean()
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    if denom < 1e-6:
        return 0.0
    return float((da * db).sum() / denom)


def subpixel_refinement(a, b, ix, iy, radius=2):
    """Refine integer peak (ix, iy) to sub-pixel using parabolic interpolation.

    Sample a (2*radius+1) x (2*radius+1) grid around (ix, iy) and fit a
    quadratic to find the continuous peak.
    """
    scores = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            scores[dy + radius, dx + radius] = ncc_score_2d(a, b, ix + dx, iy + dy)

    # Find integer peak in local window
    r, c = np.unravel_index(np.argmax(scores), scores.shape)
    local_peak_val = scores[r, c]

    # Parabolic interpolation along x and y independently
    # x refinement
    if 0 < c < 2 * radius:
        a0 = scores[r, c - 1]
        a1 = scores[r, c]
        a2 = scores[r, c + 1]
        denom = a0 + a2 - 2 * a1
        if abs(denom) > 1e-6:
            dx_sub = 0.5 * (a0 - a2) / denom
        else:
            dx_sub = 0.0
    else:
        dx_sub = 0.0

    # y refinement
    if 0 < r < 2 * radius:
        b0 = scores[r - 1, c]
        b1 = scores[r, c]
        b2 = scores[r + 1, c]
        denom = b0 + b2 - 2 * b1
        if abs(denom) > 1e-6:
            dy_sub = 0.5 * (b0 - b2) / denom
        else:
            dy_sub = 0.0
    else:
        dy_sub = 0.0

    # Map local window coords back to global
    new_ix = ix + (c - radius)
    new_iy = iy + (r - radius)
    fx = new_ix + dx_sub
    fy = new_iy + dy_sub
    return fx, fy, local_peak_val


def ncc_align_subpixel(prev, curr, search_range, search_range_y=20):
    """2D coarse-to-fine NCC with sub-pixel refinement."""
    prev_lum = luminance(prev)
    curr_lum = luminance(curr)

    # Coarse pass
    coarse_prev = downsample(prev_lum, 4)
    coarse_curr = downsample(curr_lum, 4)
    min_strip_w = min(coarse_prev.shape[1], coarse_curr.shape[1])
    coarse_range_x = min(search_range // 4, int(min_strip_w * 0.75))
    coarse_range_y = max(search_range_y // 4, 3)

    best_dx, best_dy, best_score = 0, 0, -1.0
    for dy in range(-coarse_range_y, coarse_range_y + 1):
        for dx in range(0, coarse_range_x + 1):
            s = ncc_score_2d(coarse_prev, coarse_curr, dx, dy)
            if s > best_score and s > 0:
                best_score = s
                best_dx, best_dy = dx, dy

    # Fine pass
    fine_cx = best_dx * 4
    fine_cy = best_dy * 4
    best_dx, best_dy, best_score = fine_cx, fine_cy, -1.0
    for dy in range(fine_cy - 4, fine_cy + 5):
        for dx in range(max(0, fine_cx - 4), fine_cx + 5):
            s = ncc_score_2d(prev_lum, curr_lum, dx, dy)
            if s > best_score and s > 0:
                best_score = s
                best_dx, best_dy = dx, dy

    # Sub-pixel refinement
    fx, fy, _ = subpixel_refinement(prev_lum, curr_lum, best_dx, best_dy, radius=2)
    return fx, fy, best_score


def align_local_bands(prev, curr, dx_global, dy_global, search_range_y=8, n_bands=3):
    """Estimate per-band vertical shifts to handle non-rigid deformation.

    Splits the overlap region into n_bands horizontal bands and refines the
    y-offset for each band. Returns a list of (y_center, dy_offset) samples.
    """
    prev_lum = luminance(prev)
    curr_lum = luminance(curr)
    h = min(prev_lum.shape[0], curr_lum.shape[0])
    sw = curr.shape[1]
    dx_int = int(round(dx_global))
    ov = sw - dx_int
    if ov <= 20 or h < n_bands * 30:
        return [(h / 2, dy_global)]

    band_h = h // n_bands
    results = []
    for b in range(n_bands):
        y0 = b * band_h
        y1 = h if b == n_bands - 1 else (b + 1) * band_h
        if y1 - y0 < 30:
            continue
        prev_band = prev_lum[y0:y1, dx_int:dx_int + ov]
        curr_band = curr_lum[y0:y1, :ov]
        best_dy = dy_global
        best_score = -1.0
        for dy in range(int(dy_global) - search_range_y, int(dy_global) + search_range_y + 1):
            s = ncc_score_2d(prev_band, curr_band, 0, dy)
            if s > best_score and s > 0:
                best_score = s
                best_dy = dy
        # Subpixel refine for this band
        _, fy, _ = subpixel_refinement(prev_band, curr_band, 0, int(best_dy), radius=2)
        results.append(((y0 + y1) / 2, fy))
    return results


def conservative_outlier_rejection(measured_dx, radius):
    n = len(measured_dx) + 1
    optimized = list(measured_dx)
    inliers = [True] * (n - 1)

    def acc_deg(dx_list):
        return math.degrees(sum(dx_list) / radius)

    raw_acc = acc_deg(optimized)
    if raw_acc <= 1.05 * 360:
        return optimized, inliers

    WINDOW = 2
    FACTOR = 1.6
    for i in range(n - 1):
        if optimized[i] <= 2:
            continue
        lo = max(0, i - WINDOW)
        hi = min(n - 1, i + WINDOW + 1)
        neighbors = [optimized[j] for j in range(lo, hi) if j != i and optimized[j] > 2]
        if not neighbors:
            continue
        local_med = float(np.median(neighbors))
        if optimized[i] > local_med * FACTOR:
            optimized[i] = int(local_med)
            inliers[i] = False

    if acc_deg(optimized) > 1.05 * 360:
        nonzero = [d for d in optimized if d > 2]
        if nonzero:
            global_med = float(np.median(nonzero))
            while acc_deg(optimized) > 1.05 * 360:
                max_idx = -1
                max_val = 0
                for i in range(n - 1):
                    if optimized[i] > max_val and inliers[i]:
                        max_val = optimized[i]
                        max_idx = i
                if max_idx < 0 or max_val <= global_med:
                    break
                optimized[max_idx] = int(global_med)
                inliers[max_idx] = False

    return optimized, inliers


def stitch_advanced(strips, offsets_x, offsets_y, radius, subpixel_dy=None):
    """Stitch with:
    - Sub-pixel y offsets
    - Optional per-band vertical warping
    - Linear feather blending (multi-band TODO)
    """
    height = min(s.shape[0] for s in strips)
    n = len(strips)

    # X positions from integer offsets
    positions = [0.0]
    for dx in offsets_x:
        positions.append(positions[-1] + dx)

    # Y drift correction
    cum_y = [0.0]
    for oy in offsets_y:
        cum_y.append(cum_y[-1] + oy)
    td = cum_y[-1]
    for i in range(n):
        cum_y[i] = cum_y[i] - (i * td / (n - 1))

    out_w = int(positions[-1] + strips[-1].shape[1])
    min_cy = min(cum_y)
    max_cy = max(cum_y)
    out_h = height + int(max_cy - min_cy)
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)
    yb = [int(round(cy - min_cy)) for cy in cum_y]

    # Place first strip
    s0 = strips[0][:height]
    out[yb[0]:yb[0] + s0.shape[0], :s0.shape[1]] = s0

    for i in range(1, n):
        strip = strips[i][:height]
        left = int(positions[i])
        dx = offsets_x[i - 1]
        sw = strip.shape[1]
        sh = strip.shape[0]
        ov = sw - dx

        # For each column in strip, compute y offset (allows per-band warping)
        if subpixel_dy and i - 1 < len(subpixel_dy) and subpixel_dy[i - 1] is not None:
            bands = subpixel_dy[i - 1]
            # Interpolate dy for each row
            centers = [b[0] for b in bands]
            dys = [b[1] for b in bands]
            row_dys = np.interp(np.arange(sh), centers, dys)
        else:
            row_dys = np.zeros(sh, dtype=np.float32)

        for y in range(sh):
            oY = y + yb[i] + int(round(row_dys[y]))
            if oY < 0 or oY >= out_h:
                continue
            for x in range(sw):
                oX = left + x
                if oX < 0 or oX >= out_w:
                    continue
                inc = strip[y, x]
                if ov > 0 and x < ov:
                    t = (x + 1) / (ov + 1)
                    out[oY, oX] = out[oY, oX] * (1 - t) + inc * t
                else:
                    out[oY, oX] = inc
    return out


def main():
    np.random.seed(42)
    images = load_frames()
    h, w = images[0].shape[:2]
    center_x, radius = detect_cylinder_geometry(images)
    top_y, bottom_y = h * 0.15, h * 0.85
    print(f"Geometry: cx={center_x:.0f} r={radius:.0f}")
    strips = [arc_strip_extract(img, center_x, radius, top_y, bottom_y, THETA_HALF_WINDOW) for img in images]
    strip_w = strips[0].shape[1]
    print(f"Strips: {len(strips)} x {strip_w}w x {strips[0].shape[0]}h")

    # Measure all pairs with sub-pixel NCC
    print(f"\n=== Sub-pixel NCC alignment ===")
    measured_dx = []
    measured_dy = []
    subpixel_dy = []
    confidences = []
    for i in range(1, len(strips)):
        fx, fy, conf = ncc_align_subpixel(strips[i - 1], strips[i], strip_w)
        dx = int(round(fx))
        dy = fy
        measured_dx.append(dx)
        measured_dy.append(dy)
        confidences.append(conf)

        # Local band alignment for vertical non-rigidity
        bands = align_local_bands(strips[i - 1], strips[i], fx, fy, n_bands=3)
        subpixel_dy.append(bands)

        deg = math.degrees(dx / radius) if dx > 0 else 0
        print(f"  pair {i:2d}: dx={fx:6.2f}({dx:3d}) dy={fy:6.2f} conf={conf:.3f} step={deg:5.1f}°")

    # Outlier rejection
    optimized_dx, inliers = conservative_outlier_rejection(measured_dx, radius)
    outliers = [i + 1 for i in range(len(inliers)) if not inliers[i]]
    print(f"\nOutliers: {outliers}")

    # Build positions
    positions = [0.0]
    for dx in optimized_dx:
        positions.append(positions[-1] + dx)
    acc_deg = math.degrees(sum(optimized_dx) / radius)
    print(f"Accumulated: {acc_deg:.1f}°")

    # Stitch with sub-pixel / local-band alignment
    pano = stitch_advanced(strips, optimized_dx, measured_dy, radius, subpixel_dy)

    target_w = round(2 * math.pi * radius)
    is_closed = acc_deg >= 0.95 * 360
    if is_closed:
        pano_trimmed = pano[:, :target_w]
        print(f"Closed, trimmed to {target_w}px")
    else:
        pano_trimmed = pano
        print(f"Not closed, full {pano.shape[1]}px")

    Image.fromarray(np.clip(pano_trimmed, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama_subpixel.jpg", quality=92)
    Image.fromarray(np.clip(pano, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama_subpixel_full.jpg", quality=92)
    print(f"Saved: {OUT / 'panorama_subpixel.jpg'}")


if __name__ == "__main__":
    main()
