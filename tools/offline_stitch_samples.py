"""Offline multi-frame arc synthesis regression harness.

Python port of ArcStripCore + StripAlignerCore + StripCore.stitchWithOffsets
+ PanoramaBuilder, for device-free validation against the sample photos.

Run:
    uv run --with numpy --with pillow \\
        python tools/offline_stitch_samples.py

Outputs land in samples/offline_stitch/:
  - panorama.jpg           multi-frame stitched result
  - single_frame_mid.jpg   single-frame wide-arc unwrap of the middle frame
                           (for comparison: shows the thin-cylinder blur)
  - strips_contact.jpg     thumbnails of all extracted arc strips in order
  - metrics.json           per-pair offsets, confidences, accumulated angle
  - summary.txt            human-readable summary
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "offline_stitch"
MAX_SIDE = 2400

# --- Algorithm parameters (mirror app defaults) ---

THETA_HALF_WINDOW = 0.5  # radians (~28.6 deg), per-frame arc half-window
# Wider window = wider strips (180px vs 90px) = more information for NCC,
# larger overlap between frames, and fewer frames needed for full coverage.
# The arc projection (sin(theta)) ensures geometric correctness regardless.


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------

def load_frames() -> list[np.ndarray]:
    """Load all IMG_20260625_*.jpg frames in timestamp order, capped to MAX_SIDE.

    All frames are resized to match the first frame's dimensions so that the
    shared geometry (centerX/radius/topY/bottomY) is valid for every frame.
    """
    paths = sorted(SAMPLES.glob("IMG_20260625_*.jpg"))
    if not paths:
        raise SystemExit("No IMG_20260625_*.jpg frames found in samples/")
    print(f"Loading {len(paths)} frames...")
    images = []
    target_size: tuple[int, int] | None = None
    for p in paths:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        img = _cap_side(img, MAX_SIDE)
        if target_size is None:
            target_size = img.size
        elif img.size != target_size:
            img = img.resize(target_size, Image.Resampling.LANCZOS)
        images.append(np.asarray(img, dtype=np.float32))
    return images


def _cap_side(img: Image.Image, max_side: int) -> Image.Image:
    longest = max(img.size)
    if longest <= max_side:
        return img
    scale = max_side / longest
    size = (round(img.width * scale), round(img.height * scale))
    return img.resize(size, Image.Resampling.LANCZOS)


def detect_cylinder_geometry(images: list[np.ndarray]) -> tuple[float, float]:
    """Auto-detect cylinder centerX and radius via column gradient analysis.

    Samples every 5th frame, computes horizontal gradient summed over the
    middle 50% of rows, and finds the left/right edges as the strongest
    gradient peaks from each side. Returns the median across sampled frames.
    """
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


def detect_cylinder_per_frame(img: np.ndarray) -> tuple[float, float, float, float]:
    """Detect cylinder (center_x, radius, top_y, bottom_y) in a single frame.

    Uses column gradient for left/right edges and row gradient for top/bottom.
    Returns sane defaults if detection fails.
    """
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    h, w = gray.shape

    # Left/right via column gradient on middle 50% of rows.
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

    # Top/bottom via row gradient in the cylinder's horizontal band.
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

    center_x = (left + right) / 2.0
    radius = (right - left) / 2.0
    return float(center_x), float(radius), float(top), float(bottom)


def detect_geometry_per_frame_robust(
    images: list[np.ndarray],
) -> list[tuple[float, float, float, float]]:
    """Per-frame geometry detection with outlier rejection + temporal smoothing.

    1. Detect (cx, r, top, bottom) for each frame.
    2. Compute robust median + MAD for centerX and radius across all frames.
    3. Replace any per-frame detection that deviates > 3*MAD from the median
       with the median (outlier rejection — fixes detection failures like
       text being mistaken for the cylinder edge).
    4. Temporal smoothing: 5-frame moving median on centerX and radius to
       reduce frame-to-frame jitter while preserving real movement.

    The label band (top_y, bottom_y) is taken from the global median of
    inlier frames, since label texture detection is noisier than edge
    detection and we want a consistent strip height for stitching.
    """
    n = len(images)
    raw = [detect_cylinder_per_frame(img) for img in images]

    cxs = np.array([r[0] for r in raw], dtype=np.float64)
    rads = np.array([r[1] for r in raw], dtype=np.float64)
    tops = np.array([r[2] for r in raw], dtype=np.float64)
    bots = np.array([r[3] for r in raw], dtype=np.float64)

    # Robust outlier rejection on centerX and radius.
    med_cx = float(np.median(cxs))
    med_r = float(np.median(rads))
    mad_cx = float(np.median(np.abs(cxs - med_cx))) + 1e-6
    mad_r = float(np.median(np.abs(rads - med_r))) + 1e-6

    inlier_cx = np.abs(cxs - med_cx) < 3 * 1.4826 * mad_cx
    inlier_r = np.abs(rads - med_r) < 3 * 1.4826 * mad_r
    inlier = inlier_cx & inlier_r

    # Use median of inliers for label band (more stable than per-frame).
    med_top = float(np.median(tops[inlier])) if inlier.any() else float(np.median(tops))
    med_bot = float(np.median(bots[inlier])) if inlier.any() else float(np.median(bots))

    # Replace outliers with median.
    cxs_clean = np.where(inlier, cxs, med_cx)
    rads_clean = np.where(inlier, rads, med_r)

    # 5-frame moving median for temporal smoothing.
    def moving_median(arr: np.ndarray, window: int = 5) -> np.ndarray:
        out = arr.copy()
        half = window // 2
        for i in range(len(arr)):
            lo = max(0, i - half)
            hi = min(len(arr), i + half + 1)
            out[i] = np.median(arr[lo:hi])
        return out

    cxs_smooth = moving_median(cxs_clean, 5)
    rads_smooth = moving_median(rads_clean, 5)

    # Report drift.
    cx_range = float(cxs_smooth.max() - cxs_smooth.min())
    r_range = float(rads_smooth.max() - rads_smooth.min())
    n_outliers = int((~inlier).sum())
    print(
        f"  per-frame geometry: cx range={cx_range:.0f}px, "
        f"r range={r_range:.0f}px, outliers rejected={n_outliers}/{n}"
    )

    return [
        (float(cxs_smooth[i]), float(rads_smooth[i]), med_top, med_bot)
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Arc strip extraction (port of ArcStripCore -> ArcUnwrapCore)
# ---------------------------------------------------------------------------

def arc_strip_extract(
    image: np.ndarray,
    center_x: float,
    radius: float,
    top_y: float,
    bottom_y: float,
    theta_half: float,
) -> np.ndarray:
    """Extract a narrow true-arc-length strip. Mirrors ArcStripCore.extract."""
    span = theta_half * 2.0
    out_w = max(round(radius * span), 1)
    out_h = max(round(bottom_y - top_y), 1)

    us = np.linspace(0.0, 1.0, out_w, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, out_h, dtype=np.float32)

    theta = -theta_half + us * span
    src_x = center_x + radius * np.sin(theta)
    src_y = top_y + (bottom_y - top_y) * vs

    return bilinear_sample(image, src_x, src_y)


def bilinear_sample(
    image: np.ndarray,
    src_x: np.ndarray,
    src_y: np.ndarray,
) -> np.ndarray:
    """Bilinear sample image at (src_x, src_y) grids. Returns [H, W, 3]."""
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


# ---------------------------------------------------------------------------
# NCC alignment (port of StripAlignerCore)
# ---------------------------------------------------------------------------

def ncc_align(
    prev: np.ndarray, curr: np.ndarray, search_range: int, search_range_y: int = 20,
) -> tuple[int, int, float]:
    """2D coarse-to-fine NCC alignment. Returns (offset_x, offset_y, confidence).

    Searches both X (arc-length) and Y (vertical drift) directions. The Y
    search is critical: even a few px of vertical offset between frames
    (from hand shake or bottle tilt) causes visible misalignment in the
    stitched panorama if only X is aligned.
    """
    prev_lum = _luminance(prev)
    curr_lum = _luminance(curr)

    # Coarse pass: 4x downsample, clamped range.
    coarse_prev = _downsample(prev_lum, 4)
    coarse_curr = _downsample(curr_lum, 4)
    min_strip_w = min(coarse_prev.shape[1], coarse_curr.shape[1])
    coarse_range_x = min(search_range // 4, int(min_strip_w * 0.75))
    coarse_range_y = max(search_range_y // 4, 3)
    coarse_dx, coarse_dy = _ncc_search_best_2d(
        coarse_prev, coarse_curr, coarse_range_x, coarse_range_y,
    )

    # Fine pass: full resolution, ±4 px around coarse estimate.
    fine_dx, fine_dy, confidence = _ncc_search_best_2d(
        prev_lum, curr_lum,
        search_range_x=4, search_range_y=4,
        center_x=coarse_dx * 4, center_y=coarse_dy * 4,
        return_confidence=True,
    )
    return fine_dx, fine_dy, confidence


def _ncc_search_best_2d(
    a: np.ndarray, b: np.ndarray,
    search_range_x: int, search_range_y: int,
    center_x: int = 0, center_y: int = 0,
    return_confidence: bool = False,
) -> tuple[int, int] | tuple[int, int, float]:
    """2D NCC search. Returns (best_dx, best_dy) or (best_dx, best_dy, conf)."""
    best_dx = center_x
    best_dy = center_y
    best_score = -1.0
    for dy in range(center_y - search_range_y, center_y + search_range_y + 1):
        for dx in range(center_x - search_range_x, center_x + search_range_x + 1):
            if dx < 0:
                continue  # clamp negative X (matches Kotlin)
            score = _ncc_score_2d(a, b, dx, dy)
            if score > best_score and score > 0:
                best_score = score
                best_dx = dx
                best_dy = dy
    if return_confidence:
        return best_dx, best_dy, max(best_score, 0.0)
    return best_dx, best_dy


def _ncc_score_2d(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> float:
    """NCC score for 2D offset (dx, dy). a, b are 2D luminance arrays."""
    ha, wa = a.shape
    hb, wb = b.shape

    if dx >= 0:
        a_x0 = dx
        a_x1 = min(wa, wb + dx)
        b_x0 = 0
    else:
        a_x0 = 0
        a_x1 = min(wa, wb + dx)
        b_x0 = -dx

    if dy >= 0:
        a_y0 = dy
        a_y1 = min(ha, hb + dy)
        b_y0 = 0
    else:
        a_y0 = 0
        a_y1 = min(ha, hb + dy)
        b_y0 = -dy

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


def _ncc_score(a: np.ndarray, b: np.ndarray, offset: int) -> float:
    wa = a.shape[1]
    wb = b.shape[1]

    if offset >= 0:
        a_start = offset
        a_end = min(wa, wb + offset)
        b_start = 0
    else:
        a_start = 0
        a_end = min(wa, wb + offset)
        b_start = -offset

    # Ensure both ROIs have the same width (handles wa != wb edge cases).
    overlap_w = min(a_end - a_start, wb - b_start)
    # Require at least 25% overlap of the shorter strip to avoid spurious
    # high-correlation matches on tiny overlaps (repetitive label content).
    min_overlap = max(3, int(min(wa, wb) * 0.25))
    if overlap_w < min_overlap:
        return 0.0

    a_roi = a[:, a_start : a_start + overlap_w]
    b_roi = b[:, b_start : b_start + overlap_w]
    n = a_roi.size

    mean_a = a_roi.mean()
    mean_b = b_roi.mean()
    da = a_roi - mean_a
    db = b_roi - mean_b

    num = float((da * db).sum())
    denom = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
    if denom < 1e-6:
        return 0.0
    return num / denom


def _luminance(img: np.ndarray) -> np.ndarray:
    return 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]


def _downsample(img: np.ndarray, factor: int) -> np.ndarray:
    h, w = img.shape
    nh, nw = h // factor, w // factor
    if nh == 0 or nw == 0:
        return img
    return img[: nh * factor, : nw * factor].reshape(nh, factor, nw, factor).mean(axis=(1, 3))


# ---------------------------------------------------------------------------
# Variable-overlap stitching (port of StripCore.stitchWithOffsets)
# ---------------------------------------------------------------------------

def stitch_with_offsets(
    strips: list[np.ndarray], offsets_x: list[int], offsets_y: list[int],
    is_closed: bool = False
) -> np.ndarray:
    """Stitch strips with per-pair 2D offsets (arc-length X + vertical Y).

    The output canvas is tall enough to accommodate cumulative Y drift:
    height = strip_height + max(0, max_cum_y) - min(0, min_cum_y).
    """
    height = min(s.shape[0] for s in strips)
    left_edges = [0]
    for ox in offsets_x:
        left_edges.append(left_edges[-1] + ox)

    # Cumulative Y offset per strip (strip 0 = 0).
    cum_y = [0]
    for oy in offsets_y:
        cum_y.append(cum_y[-1] + oy)

    # Loop vertical drift correction: linearly spread cumulative vertical drift across all frames
    if is_closed and len(strips) > 1:
        total_drift_y = cum_y[-1]
        for i in range(len(cum_y)):
            cum_y[i] = cum_y[i] - round(i * total_drift_y / (len(strips) - 1))

    # Output canvas dimensions.
    out_w = left_edges[-1] + strips[-1].shape[1]
    min_cy = min(cum_y)
    max_cy = max(cum_y)
    out_h = height + max_cy - min_cy
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)

    # Y offset in output coords for each strip.
    y_bases = [cy - min_cy for cy in cum_y]

    # Place first strip.
    s0 = strips[0][:height]
    y0 = y_bases[0]
    out[y0:y0 + s0.shape[0], : s0.shape[1]] = s0

    for i in range(1, len(strips)):
        strip = strips[i][:height]
        left = left_edges[i]
        y_base = y_bases[i]
        dx = offsets_x[i - 1]
        sw = strip.shape[1]
        sh = strip.shape[0]

        # The actual overlap width on canvas is sw - dx
        ov = sw - dx

        if ov > 0 and ov < sw:
            # Feather only over the actual overlap width 'ov'
            xs = np.arange(ov, dtype=np.float32)
            t = ((xs + 1) / (ov + 1))[None, :, None]

            out_region = out[y_base:y_base + sh, left:left + ov]
            strip_region = strip[:, :ov]
            if out_region.shape == strip_region.shape:
                out[y_base:y_base + sh, left:left + ov] = (
                    out_region * (1 - t) + strip_region * t
                )
            else:
                out[y_base:y_base + sh, left:left + ov] = strip_region

            # Non-overlapping new strip content is copied directly
            if sw > ov:
                out[y_base:y_base + sh, left + ov:left + sw] = strip[:, ov:]
        else:
            end = min(left + sw, out_w)
            copy_w = end - left
            out[y_base:y_base + sh, left:end] = strip[:, :copy_w]

    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    images = load_frames()

    h, w = images[0].shape[:2]

    # Shared cylinder geometry across all frames. This is intentional:
    # the cylinder is physically stable across frames (inlier cx range ~46px,
    # radius range ~18px on the test set), and a shared radius guarantees
    # identical strip widths so NCC's translation assumption holds. Per-frame
    # radius variation breaks NCC because the same label feature occupies
    # different pixel counts in adjacent strips.
    center_x, radius = detect_cylinder_geometry(images)
    top_y = h * 0.15
    bottom_y = h * 0.85
    print(f"Geometry: centerX={center_x:.0f} radius={radius:.0f} topY={top_y:.0f} bottomY={bottom_y:.0f}")

    # Extract arc strips.
    print("Extracting arc strips...")
    strips = [
        arc_strip_extract(img, center_x, radius, top_y, bottom_y, THETA_HALF_WINDOW)
        for img in images
    ]
    strip_w = strips[0].shape[1]
    strip_h = strips[0].shape[0]
    print(f"  strip size: {strip_w}x{strip_h}")

    # Align adjacent pairs with 2D NCC (X arc-length + Y vertical drift).
    # Includes match validation: bad matches are replaced with interpolated offsets.
    search_range = strip_w
    search_range_y = 20
    min_overlap_ratio = 0.25  # reject matches with < 25% overlap
    min_confidence = 0.3      # reject matches below this confidence
    print(f"Aligning {len(strips) - 1} pairs (2D: searchX={search_range}, searchY=±{search_range_y})...")
    offsets_x = []
    offsets_y = []
    confidences = []
    low_conf_pairs = []
    skipped_frames = []

    # Track recent good step sizes for interpolation fallback.
    recent_good_steps = []

    for i in range(1, len(strips)):
        dx, dy, conf = ncc_align(strips[i - 1], strips[i], search_range, search_range_y)
        dx = max(dx, 0)  # clamp negative X

        overlap_ratio = (strip_w - dx) / strip_w if strip_w > 0 else 0
        is_bad_match = conf < min_confidence or overlap_ratio < min_overlap_ratio

        if is_bad_match and recent_good_steps:
            # Interpolate from recent good steps.
            avg_dx = int(sum(recent_good_steps[-3:]) / min(len(recent_good_steps[-3:]), 3))
            avg_dy = 0  # assume no vertical drift for interpolated pairs
            print(f"  pair {i:2d}: REJECTED (conf={conf:.3f} ov={overlap_ratio*100:.0f}%) "
                  f"-> interpolated dx={avg_dx}")
            offsets_x.append(avg_dx)
            offsets_y.append(avg_dy)
            confidences.append(conf)
            low_conf_pairs.append(i)
            continue

        if dx < 2:
            # Duplicate frame (no rotation) — keep with zero offset so the
            # strip fully overlaps the previous one. Feathering handles it.
            print(f"  pair {i:2d}: duplicate (dx={dx}), zero offset")
            offsets_x.append(0)
            offsets_y.append(0)
            confidences.append(conf)
            continue

        offsets_x.append(dx)
        offsets_y.append(dy)
        confidences.append(conf)
        recent_good_steps.append(dx)

        step_deg = math.degrees(dx / radius) if radius > 0 else 0
        acc_deg = math.degrees(sum(o / radius for o in offsets_x))
        marker = ""
        if conf < 0.3:
            marker += " *** LOW CONF"
        if abs(dy) > 5:
            marker += f" (dy={dy})"
        print(f"  pair {i:2d}: dx={dx:4d}  dy={dy:4d}  conf={conf:.3f}  step={step_deg:5.1f}°  acc={acc_deg:6.1f}°{marker}")

    # Closure check (based on X offsets only; Y is drift, not rotation).
    acc_angle_rad = sum(o / radius for o in offsets_x)
    acc_angle_deg = math.degrees(acc_angle_rad)
    is_closed = acc_angle_rad >= 0.95 * 2 * math.pi

    # Stitch with 2D offsets.
    print("Stitching with 2D offsets...")
    panorama = stitch_with_offsets(strips, offsets_x, offsets_y, is_closed=is_closed)

    # When closed, trim to exactly 2π. The overshoot is redundant content
    # (user kept shooting past a full rotation).
    if is_closed:
        target_w = round(2 * math.pi * radius)
        panorama = panorama[:, :target_w]
        print(f"Closed! Trimmed to {target_w}px (360°)")

    # --- Save outputs ---

    Image.fromarray(np.clip(panorama, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "panorama.jpg", quality=92
    )

    # Single-frame comparison: middle frame, wide arc window (168° like app default).
    mid = len(images) // 2
    single = arc_strip_extract(images[mid], center_x, radius, top_y, bottom_y, math.radians(84))
    Image.fromarray(np.clip(single, 0, 255).astype(np.uint8), "RGB").save(
        OUT / "single_frame_mid.jpg", quality=92
    )

    # Strips contact sheet (all strips in a row, small thumbnails).
    _save_strips_contact(strips, OUT / "strips_contact.jpg")

    # Metrics JSON.
    metrics = {
        "frame_count": len(images),
        "geometry": {
            "centerX": round(center_x, 1),
            "radius": round(radius, 1),
            "topY": round(top_y, 1),
            "bottomY": round(bottom_y, 1),
        },
        "theta_half_window": THETA_HALF_WINDOW,
        "strip_size": [strip_w, strip_h],
        "search_range": search_range,
        "pairs": [
            {
                "pair": i + 1,
                "offset_x": offsets_x[i],
                "offset_y": offsets_y[i],
                "confidence": round(confidences[i], 4),
                "step_deg": round(math.degrees(offsets_x[i] / radius), 2),
            }
            for i in range(len(offsets_x))
        ],
        "accumulated_angle_deg": round(acc_angle_deg, 2),
        "is_closed": is_closed,
        "panorama_size": [panorama.shape[1], panorama.shape[0]],
        "low_confidence_pairs": low_conf_pairs,
    }
    (OUT / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Summary.
    lines = [
        f"Frames: {len(images)}",
        f"Strip size: {strip_w}x{strip_h}",
        f"Accumulated angle: {acc_angle_deg:.1f}° / 360°",
        f"Closed: {is_closed}",
        f"Panorama: {panorama.shape[1]}x{panorama.shape[0]}",
        f"Low-confidence pairs: {low_conf_pairs or 'none'}",
        f"Mean step: {acc_angle_deg / max(len(offsets_x), 1):.1f}°",
        f"Mean confidence: {sum(confidences) / max(len(confidences), 1):.3f}",
    ]
    summary = "\n".join(lines)
    (OUT / "summary.txt").write_text(summary, encoding="utf-8")

    print(f"\n{'=' * 50}")
    print(summary)
    print(f"\nOutput: {OUT}")


def _save_strips_contact(strips: list[np.ndarray], path: Path) -> None:
    """Save all strips as small thumbnails in a horizontal row."""
    thumb_h = 80
    thumbs = []
    for s in strips:
        sw = s.shape[1]
        tw = max(round(sw * thumb_h / s.shape[0]), 2)
        thumb = Image.fromarray(np.clip(s, 0, 255).astype(np.uint8), "RGB")
        thumb = thumb.resize((tw, thumb_h), Image.Resampling.LANCZOS)
        thumbs.append(thumb)

    total_w = sum(t.width for t in thumbs) + len(thumbs) * 2
    sheet = Image.new("RGB", (total_w, thumb_h + 30), (16, 20, 24))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    x = 0
    for i, t in enumerate(thumbs):
        sheet.paste(t, (x, 30))
        if i % 5 == 0:
            draw.text((x + 2, 8), str(i), fill=(200, 200, 200), font=font)
        x += t.width + 2
    sheet.save(path, quality=90)


if __name__ == "__main__":
    main()
