"""Test step-consistency constraint to fix NCC false matches on repetitive textures.

The idea: NCC on repetitive labels can match to the wrong period, producing
step sizes that are ~2x the normal step. We detect these by comparing each
step to the median step and replacing outliers.

Run:
    uv run --with numpy --with pillow python tools/test_step_consistency.py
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
    prev_lum = _luminance(prev)
    curr_lum = _luminance(curr)
    coarse_prev = _downsample(prev_lum, 4)
    coarse_curr = _downsample(curr_lum, 4)
    min_strip_w = min(coarse_prev.shape[1], coarse_curr.shape[1])
    coarse_range_x = min(search_range // 4, int(min_strip_w * 0.75))
    coarse_range_y = max(search_range_y // 4, 3)
    coarse_dx, coarse_dy = _ncc_search_best_2d(
        coarse_prev, coarse_curr, coarse_range_x, coarse_range_y,
    )
    fine_dx, fine_dy, confidence = _ncc_search_best_2d(
        prev_lum, curr_lum,
        search_range_x=4, search_range_y=4,
        center_x=coarse_dx * 4, center_y=coarse_dy * 4,
        return_confidence=True,
    )
    return fine_dx, fine_dy, confidence


def _ncc_search_best_2d(a, b, search_range_x, search_range_y, center_x=0, center_y=0, return_confidence=False):
    best_dx = center_x
    best_dy = center_y
    best_score = -1.0
    for dy in range(center_y - search_range_y, center_y + search_range_y + 1):
        for dx in range(center_x - search_range_x, center_x + search_range_x + 1):
            if dx < 0:
                continue
            score = _ncc_score_2d(a, b, dx, dy)
            if score > best_score and score > 0:
                best_score = score
                best_dx = dx
                best_dy = dy
    if return_confidence:
        return best_dx, best_dy, max(best_score, 0.0)
    return best_dx, best_dy


def _ncc_score_2d(a, b, dx, dy):
    ha, wa = a.shape
    hb, wb = b.shape
    if dx >= 0:
        a_x0, a_x1, b_x0 = dx, min(wa, wb + dx), 0
    else:
        a_x0, a_x1, b_x0 = 0, min(wa, wb + dx), -dx
    if dy >= 0:
        a_y0, a_y1, b_y0 = dy, min(ha, hb + dy), 0
    else:
        a_y0, a_y1, b_y0 = 0, min(ha, hb + dy), -dy
    ow = min(a_x1 - a_x0, wb - b_x0)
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


def _luminance(img):
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def _downsample(img, factor):
    h, w = img.shape
    nh, nw = h // factor, w // factor
    if nh == 0 or nw == 0:
        return img
    return img[: nh * factor, : nw * factor].reshape(nh, factor, nw, factor).mean(axis=(1, 3))


def stitch_with_offsets(strips, offsets_x, offsets_y, is_closed=False):
    height = min(s.shape[0] for s in strips)
    left_edges = [0]
    for ox in offsets_x:
        left_edges.append(left_edges[-1] + ox)
    cum_y = [0]
    for oy in offsets_y:
        cum_y.append(cum_y[-1] + oy)
    if is_closed and len(strips) > 1:
        total_drift_y = cum_y[-1]
        for i in range(len(cum_y)):
            cum_y[i] = cum_y[i] - round(i * total_drift_y / (len(strips) - 1))
    out_w = left_edges[-1] + strips[-1].shape[1]
    min_cy = min(cum_y)
    max_cy = max(cum_y)
    out_h = height + max_cy - min_cy
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)
    y_bases = [cy - min_cy for cy in cum_y]
    s0 = strips[0][:height]
    out[y_bases[0]:y_bases[0] + s0.shape[0], : s0.shape[1]] = s0
    for i in range(1, len(strips)):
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
                if outX < 0 or outX >= out_w:
                    continue
                incoming = strip[y, x]
                if ov > 0 and x < ov:
                    t = (x + 1) / (ov + 1)
                    out[outY, outX] = out[outY, outX] * (1 - t) + incoming * t
                else:
                    out[outY, outX] = incoming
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

    # === Pass 1: raw NCC alignment ===
    raw_results = []
    for i in range(1, len(strips)):
        dx, dy, conf = ncc_align(strips[i - 1], strips[i], search_range)
        dx = max(dx, 0)
        raw_results.append((dx, dy, conf))

    raw_dxs = [r[0] for r in raw_results]
    # Compute median of non-zero steps (zero = duplicate frame)
    nonzero_dxs = [d for d in raw_dxs if d >= 2]
    median_dx = float(np.median(nonzero_dxs)) if nonzero_dxs else 0.0
    print(f"\nRaw NCC results (37 pairs):")
    print(f"  median step (non-zero): {median_dx:.1f}px = {math.degrees(median_dx/radius):.1f}°")
    print(f"  raw sum: {sum(raw_dxs)}px = {math.degrees(sum(raw_dxs)/radius):.1f}°")

    # === Pass 2: local step-consistency constraint ===
    # Only detect ABNORMALLY LARGE steps (NCC false match to next period on
    # repetitive texture). Do NOT touch small steps — user may have rotated
    # slowly, and those have high confidence.
    #
    # Method: for each step, compute local median from a window of ±2 neighbors.
    # If step > 1.4×local_median, it's a false match — replace with local median.
    WINDOW = 2
    FACTOR = 1.4
    corrected = []
    replaced = []
    for i, (dx, dy, conf) in enumerate(raw_results):
        if dx < 2:
            corrected.append((dx, dy, conf))
            continue
        # Local window: neighbors (exclude self)
        lo = max(0, i - WINDOW)
        hi = min(len(raw_results), i + WINDOW + 1)
        neighbors = [raw_results[j][0] for j in range(lo, hi) if j != i and raw_results[j][0] >= 2]
        if not neighbors:
            corrected.append((dx, dy, conf))
            continue
        local_med = float(np.median(neighbors))
        if dx > local_med * FACTOR:
            print(f"  pair {i+1}: dx={dx} ({math.degrees(dx/radius):.1f}°) conf={conf:.3f} "
                  f"local_med={local_med:.0f} → REPLACED with {local_med:.0f} "
                  f"({math.degrees(local_med/radius):.1f}°)")
            corrected.append((int(local_med), 0, conf))
            replaced.append(i + 1)
        else:
            corrected.append((dx, dy, conf))

    corr_dxs = [c[0] for c in corrected]
    corr_sum = sum(corr_dxs)
    corr_angle = math.degrees(corr_sum / radius)
    print(f"\nCorrected: sum={corr_sum}px = {corr_angle:.1f}° (replaced {len(replaced)} pairs: {replaced})")

    # === Build both versions for comparison ===
    # Version A: raw (with overshoot)
    offsets_x_a = [r[0] for r in raw_results]
    offsets_y_a = [r[1] for r in raw_results]
    acc_a = math.degrees(sum(offsets_x_a) / radius)
    is_closed_a = acc_a >= 0.95 * 360
    pano_a = stitch_with_offsets(strips, offsets_x_a, offsets_y_a, is_closed=is_closed_a)
    # Trim raw to 2π if closed (cuts off overshoot content)
    if is_closed_a:
        target_w = round(2 * math.pi * radius)
        pano_a = pano_a[:, :target_w]
    Image.fromarray(np.clip(pano_a, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama_raw.jpg", quality=92
    )

    # Version B: corrected (step consistency)
    offsets_x_b = [c[0] for c in corrected]
    offsets_y_b = [c[1] for c in corrected]
    acc_b = math.degrees(sum(offsets_x_b) / radius)
    is_closed_b = acc_b >= 0.95 * 360
    pano_b = stitch_with_offsets(strips, offsets_x_b, offsets_y_b, is_closed=is_closed_b)
    if is_closed_b and acc_b <= 1.05 * 360:
        target_w = round(2 * math.pi * radius)
        pano_b = pano_b[:, :target_w]
    Image.fromarray(np.clip(pano_b, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama_corrected.jpg", quality=92
    )

    print(f"\n=== Comparison ===")
    print(f"  Raw:        acc={acc_a:.1f}°  size={pano_a.shape[1]}x{pano_a.shape[0]}  closed={is_closed_a}")
    print(f"  Corrected:  acc={acc_b:.1f}°  size={pano_b.shape[1]}x{pano_b.shape[0]}  closed={is_closed_b}")


if __name__ == "__main__":
    main()
