"""Improved cylindrical panorama stitching (v2).

Lessons learned from visual review:
- Per-band vertical warping creates severe horizontal ghosting; keep X rigid.
- Integer-pixel global X positions are more stable than sub-pixel X refinement.
- Sub-pixel Y refinement helps reduce vertical drift when used conservatively.
- Linear feather blending smears high-frequency text edges.
- Multi-band blending (wide blend for low freq, narrow for high freq) preserves
  sharp text while avoiding seams.

This script:
1. Extracts arc strips with per-frame cylinder geometry.
2. Measures integer X offsets with coarse-to-fine 2D NCC.
3. Refines Y offset to sub-pixel precision.
4. Rejects low-confidence / outlier pairs.
5. Smooths Y drift with a 5-frame median filter.
6. Stitches with rigid X + sub-pixel Y + multi-band frequency blending.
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
MIN_CONFIDENCE = 0.5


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


def _detect_single_geometry(gray):
    """Detect geometry from one grayscale frame. Returns tuple or None."""
    h, w = gray.shape

    # Left / right edges from vertical gradient, restricted to central band.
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
    if left is None or right is None or right - left < 50:
        return None

    # Top / bottom edges from horizontal gradient. Use a lower threshold and
    # favor the outermost strong peak to avoid clipping label content.
    gy = np.abs(np.diff(gray, axis=0)).sum(axis=1)
    gy = np.convolve(gy, np.ones(11) / 11, mode="same")
    max_val = gy.max()
    threshold = max_val * 0.10

    # Top edge: first strong peak scanning downward from the top.
    top_peak = None
    for y in range(0, h // 2):
        if gy[y] > threshold:
            top_peak = y
            break
    # Bottom edge: first strong peak scanning upward from the bottom.
    bot_peak = None
    for y in range(h - 2, h // 2, -1):
        if gy[y] > threshold:
            bot_peak = y
            break
    if top_peak is None or bot_peak is None or bot_peak <= top_peak:
        return None

    return left, right, top_peak, bot_peak


def detect_cylinder_geometry(images):
    """Detect robust shared geometry with temporal outlier rejection."""
    raw = []
    for i in range(0, len(images), 5):
        img = images[i]
        gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
        det = _detect_single_geometry(gray)
        if det is not None:
            raw.append(det)

    if not raw:
        w, h = images[0].shape[1], images[0].shape[0]
        return w / 2.0, w * 0.25, h * 0.15, h * 0.85

    raw = np.array(raw, dtype=np.float32)  # [left, right, top, bottom]
    # Temporal consistency: reject samples whose center/radius deviate strongly.
    centers = (raw[:, 0] + raw[:, 1]) / 2.0
    radii = (raw[:, 1] - raw[:, 0]) / 2.0
    med_c = float(np.median(centers))
    med_r = float(np.median(radii))
    inlier = (np.abs(centers - med_c) < med_r * 0.5) & (np.abs(radii - med_r) < med_r * 0.4)
    clean = raw[inlier] if inlier.any() else raw

    left = float(np.median(clean[:, 0]))
    right = float(np.median(clean[:, 1]))
    top_y = float(np.median(clean[:, 2]))
    bottom_y = float(np.median(clean[:, 3]))

    cx = (left + right) / 2.0
    r = (right - left) / 2.0
    # Keep a very small safety margin so we do not clip actual label content.
    margin = (bottom_y - top_y) * 0.01
    top_y += margin
    bottom_y -= margin
    return cx, r, top_y, bottom_y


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


def subpixel_refinement_y(a, b, ix, iy, radius=2):
    """Refine only Y offset to sub-pixel; keep X integer."""
    scores = np.zeros(2 * radius + 1, dtype=np.float32)
    for dy in range(-radius, radius + 1):
        scores[dy + radius] = ncc_score_2d(a, b, ix, iy + dy)
    r = int(np.argmax(scores))
    peak = scores[r]
    if 0 < r < 2 * radius:
        a0 = scores[r - 1]
        a1 = scores[r]
        a2 = scores[r + 1]
        denom = a0 + a2 - 2 * a1
        if abs(denom) > 1e-6:
            dy_sub = 0.5 * (a0 - a2) / denom
        else:
            dy_sub = 0.0
    else:
        dy_sub = 0.0
    return iy + (r - radius) + dy_sub, peak


def ncc_align_integer_x(images, i, j, strip_w, search_range_y=40):
    """Integer X + sub-pixel Y alignment between strips i and j."""
    prev = images[i]
    curr = images[j]
    prev_lum = luminance(prev)
    curr_lum = luminance(curr)

    # Coarse pass at 1/4 resolution
    cp = downsample(prev_lum, 4)
    cc = downsample(curr_lum, 4)
    msw = min(cp.shape[1], cc.shape[1])
    crx = min(strip_w // 4, int(msw * 0.75))
    cry = max(search_range_y // 4, 3)

    best_dx, best_dy, best_score = 0, 0, -1.0
    for dy in range(-cry, cry + 1):
        for dx in range(0, crx + 1):
            s = ncc_score_2d(cp, cc, dx, dy)
            if s > best_score and s > 0:
                best_score = s
                best_dx, best_dy = dx, dy

    # Fine pass at full resolution
    fdx, fdy = best_dx * 4, best_dy * 4
    best_dx, best_dy, best_score = fdx, fdy, -1.0
    for dy in range(fdy - 4, fdy + 5):
        for dx in range(max(0, fdx - 4), min(fdx + 5, strip_w + 1)):
            s = ncc_score_2d(prev_lum, curr_lum, dx, dy)
            if s > best_score and s > 0:
                best_score = s
                best_dx, best_dy = dx, dy

    # Sub-pixel Y refinement only
    fy, peak = subpixel_refinement_y(prev_lum, curr_lum, best_dx, best_dy, radius=2)
    return int(best_dx), fy, best_score


def reject_outliers_and_low_confidence(measured_dx, measured_dy, confidences, radius):
    """Conservative outlier rejection: only fix overshoot using local median.

    Strategy:
    - If raw accumulated angle is within 5% of 360°, keep all measurements.
    - Otherwise replace pairs whose step is >1.6x their local median (window ±2).
    - If still overshooting, iteratively replace the largest remaining step with
      the global high-confidence median.

    This preserves natural rotation-speed variation and only fixes NCC false
    matches that produce abnormally large steps.
    """
    n = len(measured_dx) + 1
    optimized_dx = list(measured_dx)
    optimized_dy = list(measured_dy)

    def acc_deg(dx_list):
        return math.degrees(sum(dx_list) / radius)

    raw_acc = acc_deg(optimized_dx)
    print(f"  Raw accumulated: {raw_acc:.1f}°")
    inliers = [True] * (n - 1)

    # High-confidence global median step (fallback reference).
    good_steps = [
        optimized_dx[i]
        for i in range(n - 1)
        if confidences[i] >= MIN_CONFIDENCE and optimized_dx[i] > 2
    ]
    robust_step = int(np.median(good_steps)) if good_steps else 30
    print(f"  Robust step (high-conf median): {robust_step}px")

    def local_median_dx_dy(i, exclude_self=True):
        lo = max(0, i - WINDOW)
        hi = min(n - 1, i + WINDOW + 1)
        idx = [j for j in range(lo, hi) if not (exclude_self and j == i) and optimized_dx[j] > 2]
        if not idx:
            return None, None
        return float(np.median([optimized_dx[j] for j in idx])), float(np.median([optimized_dy[j] for j in idx]))

    WINDOW = 4
    FACTOR = 1.6
    # First pass: replace stuck/duplicate frames (dx <= 2) with local median.
    # These usually mean the user paused or NCC latched onto repeated texture.
    for i in range(n - 1):
        if optimized_dx[i] > 2:
            continue
        local_med_x, local_med_y = local_median_dx_dy(i, exclude_self=True)
        if local_med_x is None:
            continue
        print(f"  pair {i+1}: dx={optimized_dx[i]} stuck/duplicate → replaced with {local_med_x:.0f}")
        optimized_dx[i] = int(local_med_x)
        optimized_dy[i] = local_med_y
        inliers[i] = False

    # Second pass: replace abnormally large steps that overshoot local trend.
    for i in range(n - 1):
        if optimized_dx[i] <= 2:
            continue
        local_med_x, local_med_y = local_median_dx_dy(i, exclude_self=True)
        if local_med_x is None:
            continue
        if optimized_dx[i] > local_med_x * FACTOR:
            print(
                f"  pair {i+1}: dx={optimized_dx[i]} > {FACTOR:.1f}x local_med={local_med_x:.0f} "
                f"→ replaced with {local_med_x:.0f}"
            )
            optimized_dx[i] = int(local_med_x)
            optimized_dy[i] = local_med_y
            inliers[i] = False

    # Iterative overshoot clipping as a last resort.
    if acc_deg(optimized_dx) > 1.05 * 360:
        print(f"  Still overshooting ({acc_deg(optimized_dx):.1f}°), clipping largest steps")
        while acc_deg(optimized_dx) > 1.05 * 360:
            max_idx = -1
            max_val = -1
            for i in range(n - 1):
                if inliers[i] and optimized_dx[i] > max_val:
                    max_val = optimized_dx[i]
                    max_idx = i
            if max_idx < 0 or max_val <= robust_step:
                break
            optimized_dx[max_idx] = robust_step
            inliers[max_idx] = False

    # Normalize to exactly 360° when the capture clearly closed the circle.
    # This small per-step stretch (< few %) fixes head/tail mismatch without
    # visible distortion.
    current_acc = acc_deg(optimized_dx)
    if current_acc >= 0.95 * 360:
        scale = 360.0 / current_acc
        optimized_dx = [max(1, int(round(dx * scale))) for dx in optimized_dx]
        print(f"  Normalized to 360° (scale={scale:.4f})")

    print(f"  Final accumulated: {acc_deg(optimized_dx):.1f}°")
    return optimized_dx, optimized_dy, inliers


def reject_y_outliers(offsets_y, window=5, threshold=3.0):
    """Replace Y offsets that deviate wildly from their local median."""
    arr = np.array(offsets_y, dtype=np.float32)
    out = arr.copy()
    n = len(arr)
    for i in range(n):
        lo = max(0, i - window // 2)
        hi = min(n, i + window // 2 + 1)
        local = np.median(arr[lo:hi])
        mad = np.median(np.abs(arr[lo:hi] - local))
        if mad < 1e-3:
            continue
        if abs(arr[i] - local) > threshold * mad:
            out[i] = local
    return out


def smooth_y_drift(offsets_y, window=5):
    """Median smooth per-pair Y offsets to reduce jitter."""
    arr = np.array(offsets_y, dtype=np.float32)
    out = np.zeros_like(arr)
    n = len(arr)
    for i in range(n):
        lo = max(0, i - window // 2)
        hi = min(n, i + window // 2 + 1)
        out[i] = np.median(arr[lo:hi])
    return out


def vertical_shift(img, dy):
    """Shift image vertically by fractional dy using bilinear interpolation."""
    h, w = img.shape[:2]
    rows = np.arange(h, dtype=np.float32) - dy
    rows0 = np.floor(rows).astype(np.int32)
    rows1 = rows0 + 1
    frac = rows - rows0
    rows0 = np.clip(rows0, 0, h - 1)
    rows1 = np.clip(rows1, 0, h - 1)
    if img.ndim == 3:
        frac = frac[:, None, None]
    return img[rows0] * (1 - frac) + img[rows1] * frac


def minimum_error_seam_alpha(prev_ov, curr_ov, feather=8):
    """Find a smooth vertical seam in the overlap via dynamic programming.

    Returns an alpha mask of shape (H, ov): alpha=0 means keep prev, alpha=1
    means keep curr, with a linear transition of `feather` pixels around the seam.
    """
    diff = np.abs(prev_ov.astype(np.float32) - curr_ov.astype(np.float32))
    if diff.ndim == 3:
        diff = diff.mean(axis=2)

    h, w = diff.shape
    if w < 3:
        return np.linspace(0, 1, w)[None, :].repeat(h, axis=0)

    # Dynamic programming: find path of minimum cumulative error
    cost = diff.copy()
    # Forward pass
    for y in range(1, h):
        for x in range(w):
            x0 = max(0, x - 1)
            x1 = min(w - 1, x + 1)
            cost[y, x] += cost[y - 1, x0:x1 + 1].min()

    # Backtrack
    seam = np.zeros(h, dtype=np.int32)
    seam[-1] = int(np.argmin(cost[-1]))
    for y in range(h - 2, -1, -1):
        x = seam[y + 1]
        x0 = max(0, x - 1)
        x1 = min(w - 1, x + 1)
        seam[y] = x0 + int(np.argmin(cost[y, x0:x1 + 1]))

    # Clamp seam away from edges
    seam = np.clip(seam, feather, w - feather - 1)

    # Build alpha mask with per-row seam
    alpha = np.zeros((h, w), dtype=np.float32)
    xs = np.arange(w)
    for y in range(h):
        s = seam[y]
        ramp = np.clip((xs - (s - feather)) / (2 * feather + 1), 0.0, 1.0)
        alpha[y, :] = ramp
    return alpha


def find_best_closure_offset(pano, radius, search_range=60):
    """Find the X offset around target_w=2pi*r where head/tail align best.

    Returns the offset (in px) relative to target_w such that the seam at
    target_w + offset minimizes NCC error between the head beginning and the
    tail end. This fixes the "cut at exactly 2pi*r" mismatch when the true
    physical closure is a few pixels earlier/later.
    """
    h, w = pano.shape[:2]
    target_w = round(2 * math.pi * radius)
    if w <= target_w + search_range:
        return 0

    lum = 0.299 * pano[:, :, 0] + 0.587 * pano[:, :, 1] + 0.114 * pano[:, :, 2]
    # Use a generous overlap width around the expected closure
    ov = min(search_range, target_w // 4, w - target_w)
    if ov < 10:
        return 0

    head = lum[:, :ov]  # beginning of panorama
    best_score = -1.0
    best_offset = 0
    for off in range(-search_range, search_range + 1):
        tail_x0 = target_w + off
        tail_x1 = tail_x0 + ov
        if tail_x0 < 0 or tail_x1 > w:
            continue
        tail = lum[:, tail_x0:tail_x1]
        # NCC between head and tail (same orientation)
        da = head - head.mean()
        db = tail - tail.mean()
        denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
        if denom < 1e-6:
            continue
        score = float((da * db).sum() / denom)
        if score > best_score:
            best_score = score
            best_offset = off
    return best_offset


def closure_blend_with_seam(pano, radius, feather=16):
    """Trim closed panorama to best 360° seam using DP minimum-error seam.

    Instead of blending the whole head/tail overlap (which smears text), we:
    1. Find the best closure offset by NCC.
    2. Build a temporary canvas that concatenates head and shifted tail.
    3. Run DP seam on the overlap to decide per-row which source to keep.
    """
    h, w = pano.shape[:2]
    target_w = round(2 * math.pi * radius)
    offset = find_best_closure_offset(pano, radius)
    seam_x = target_w + offset
    if seam_x <= 0 or seam_x >= w:
        return pano[:, :target_w]

    overlap_w = w - seam_x
    if overlap_w < 3:
        return pano[:, :seam_x]

    # Overlap: head = pano[:, seam_x - overlap_w : seam_x]
    #          tail = pano[:, seam_x :]
    head_ov = pano[:, seam_x - overlap_w:seam_x].copy()
    tail_ov = pano[:, seam_x:].copy()
    alpha = minimum_error_seam_alpha(head_ov, tail_ov, feather=feather)
    if alpha.ndim == 2:
        alpha = alpha[:, :, None]

    blended_ov = head_ov * (1 - alpha) + tail_ov * alpha

    out = np.zeros((h, seam_x, 3), dtype=np.float32)
    out[:, :seam_x - overlap_w] = pano[:, :seam_x - overlap_w]
    out[:, seam_x - overlap_w:] = blended_ov
    return out


def stitch_seam_feather(strips, offsets_x, offsets_y, radius, closure_blend=40):
    """Rigid X + sub-pixel Y drift + minimum-error seam blending + closure blend."""
    height = min(s.shape[0] for s in strips)
    n = len(strips)

    # X positions
    positions = [0.0]
    for dx in offsets_x:
        positions.append(positions[-1] + dx)

    # Y drift correction: reject outliers, smooth, cumulative, linear detrend
    clean_dy = reject_y_outliers(offsets_y, window=5, threshold=3.0)
    smooth_dy = smooth_y_drift(clean_dy, window=5)
    cum_y = [0.0]
    for oy in smooth_dy:
        cum_y.append(cum_y[-1] + oy)
    td = cum_y[-1]
    for i in range(n):
        cum_y[i] = cum_y[i] - (i * td / (n - 1))

    out_w = int(positions[-1] + strips[-1].shape[1])
    min_cy = min(cum_y)
    yb = [int(round(cy - min_cy)) for cy in cum_y]
    frac_y = [(cy - min_cy) - round(cy - min_cy) for cy in cum_y]
    out_h = height + max(yb) - min(yb)
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)

    # Place first strip (sub-pixel shifted)
    s0 = vertical_shift(strips[0][:height], frac_y[0])
    out[yb[0]:yb[0] + s0.shape[0], :s0.shape[1]] = s0

    for i in range(1, n):
        strip_raw = strips[i][:height]
        strip = vertical_shift(strip_raw, frac_y[i])
        left = int(positions[i])
        dx = offsets_x[i - 1]
        sw = strip.shape[1]
        sh = strip.shape[0]
        ov = sw - dx
        y_base = yb[i]

        if left >= out_w or y_base < 0 or y_base >= out_h:
            continue

        if ov <= 0:
            x1 = min(left + sw, out_w)
            out[y_base:y_base + sh, left:x1] = strip[:, :(x1 - left)]
            continue

        ov = min(ov, sw, out_w - left)
        if ov <= 0:
            x1 = min(left + sw, out_w)
            out[y_base:y_base + sh, left:x1] = strip[:, :(x1 - left)]
            continue

        prev_overlap = out[y_base:y_base + sh, left:left + ov].copy()
        curr_overlap = strip[:, :ov]

        if prev_overlap.shape != curr_overlap.shape:
            x1 = min(left + sw, out_w)
            out[y_base:y_base + sh, left:x1] = strip[:, :(x1 - left)]
            continue

        alpha = minimum_error_seam_alpha(prev_overlap, curr_overlap, feather=8)
        if alpha.ndim == 2:
            alpha = alpha[:, :, None]

        blended = prev_overlap * (1 - alpha) + curr_overlap * alpha

        if left + ov < out_w:
            out[y_base:y_base + sh, left + ov:left + sw] = strip[:, ov:]
        out[y_base:y_base + sh, left:left + ov] = blended

    # Closure blend: blend tail back onto head if panorama wraps around
    target_w = round(2 * math.pi * radius)
    acc_deg = math.degrees(sum(offsets_x) / radius)
    if acc_deg >= 0.95 * 360 and out_w > target_w + closure_blend:
        tail = out[:, target_w:target_w + closure_blend].copy()
        head = out[:, :closure_blend].copy()
        if tail.shape == head.shape:
            alpha_cb = np.linspace(0, 1, closure_blend)[None, :, None].astype(np.float32)
            out[:, :closure_blend] = head * (1 - alpha_cb) + tail * alpha_cb

    return out


def main():
    np.random.seed(42)
    images = load_frames()
    h, w = images[0].shape[:2]
    center_x, radius, top_y, bottom_y = detect_cylinder_geometry(images)
    print(f"Geometry: cx={center_x:.0f} r={radius:.0f} top={top_y:.0f} bottom={bottom_y:.0f}")
    strips = [arc_strip_extract(img, center_x, radius, top_y, bottom_y, THETA_HALF_WINDOW) for img in images]
    strip_w = strips[0].shape[1]
    print(f"Strips: {len(strips)} x {strip_w}w x {strips[0].shape[0]}h")

    print("\n=== Integer X + sub-pixel Y alignment ===")
    measured_dx = []
    measured_dy = []
    confidences = []
    for i in range(1, len(strips)):
        dx, dy, conf = ncc_align_integer_x(strips, i - 1, i, strip_w)
        measured_dx.append(dx)
        measured_dy.append(dy)
        confidences.append(conf)
        deg = math.degrees(dx / radius) if dx > 0 else 0
        flag = "" if conf >= MIN_CONFIDENCE else " LOW_CONF"
        print(f"  pair {i:2d}: dx={dx:3d} dy={dy:6.2f} conf={conf:.3f} step={deg:5.1f}°{flag}")

    print("\n=== Outlier / low-confidence rejection ===")
    optimized_dx, optimized_dy, inliers = reject_outliers_and_low_confidence(
        measured_dx, measured_dy, confidences, radius)
    outliers = [i + 1 for i in range(len(inliers)) if not inliers[i]]
    print(f"  Outliers: {outliers}")

    acc_deg = math.degrees(sum(optimized_dx) / radius)
    print(f"\nAccumulated angle: {acc_deg:.1f}°")

    print("\n=== Minimum-error seam stitching ===")
    pano = stitch_seam_feather(strips, optimized_dx, optimized_dy, radius)

    target_w = round(2 * math.pi * radius)
    is_closed = acc_deg >= 0.95 * 360
    if is_closed:
        pano_trimmed = closure_blend_with_seam(pano, radius, feather=16)
        print(f"Closed, best seam at {pano_trimmed.shape[1]}px (target {target_w}px)")
    else:
        pano_trimmed = pano
        print(f"Not closed, full {pano.shape[1]}px")

    Image.fromarray(np.clip(pano_trimmed, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama_v2.jpg", quality=92)
    Image.fromarray(np.clip(pano, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama_v2_full.jpg", quality=92)
    print(f"Saved: {OUT / 'panorama_v2.jpg'}")


if __name__ == "__main__":
    main()
