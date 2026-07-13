"""Diagnose why the panorama is still visually poor.

Hypothesis: cylinder center/radius varies between frames (user rotated the
bottle, or walked around it), but the pipeline uses ONE geometry for all
frames. This causes per-frame strip mis-extraction that no amount of NCC
alignment can fix.

Run:
    uv run --with numpy --with pillow python tools/diagnose_geometry_drift.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "diag_geometry_drift"
OUT.mkdir(exist_ok=True)
MAX_SIDE = 2400


def load_frames() -> list[np.ndarray]:
    paths = sorted(SAMPLES.glob("IMG_20260625_*.jpg"))
    print(f"Loading {len(paths)} frames...")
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


def detect_cylinder_per_frame(img: np.ndarray) -> tuple[float, float, float, float]:
    """Detect cylinder (left, right, top, bottom) in a single frame.

    Returns (left_x, right_x, top_y, bottom_y). Uses column gradient for
    left/right edges and row gradient for top/bottom edges.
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

    if left is None or right is None:
        return w / 2, w / 2, h / 2, h / 2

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

    if top is None or bottom is None:
        top = h * 0.2
        bottom = h * 0.8

    return float(left), float(right), float(top), float(bottom)


def detect_label_band(img: np.ndarray, left: float, right: float) -> tuple[float, float]:
    """Detect the label's vertical band (top_y, bottom_y) within the cylinder.

    The label is the high-texture region on the cylinder. Background above/
    below the label is uniform (cap, surface). We find the label as the
    contiguous band of high row-gradient within [left, right].
    """
    gray = 0.299 * img[:, :, 0] + 0.587 * img[:, :, 1] + 0.114 * img[:, :, 2]
    h = gray.shape[0]
    li = int(left)
    ri = int(right)
    band = gray[:, li:ri]
    row_grad = np.abs(np.diff(band, axis=0)).sum(axis=1)
    kernel = np.ones(15) / 15
    row_grad = np.convolve(row_grad, kernel, mode="same")

    # Threshold: 30% of max. The label has texture, background doesn't.
    threshold = row_grad.max() * 0.30
    is_label = row_grad > threshold

    # Find the longest contiguous run of label rows.
    # is_label has length h-1 (from np.diff). Pad to length h with False.
    is_label_padded = np.zeros(h, dtype=bool)
    is_label_padded[: len(is_label)] = is_label
    best_start, best_end, best_len = 0, 0, 0
    cur_start, cur_len = 0, 0
    for y in range(h):
        if is_label_padded[y]:
            if cur_len == 0:
                cur_start = y
            cur_len += 1
        else:
            if cur_len > best_len:
                best_len = cur_len
                best_start = cur_start
                best_end = y
            cur_len = 0
    if cur_len > best_len:
        best_start, best_end = cur_start, h

    # If nothing found, fall back to 20-80%.
    if best_end - best_start < 50:
        return h * 0.2, h * 0.8
    return float(best_start), float(best_end)


def main():
    frames = load_frames()
    n = len(frames)

    print("\n=== Per-frame cylinder detection ===")
    results = []
    for i, img in enumerate(frames):
        left, right, top, bottom = detect_cylinder_per_frame(img)
        label_top, label_bottom = detect_label_band(img, left, right)
        center_x = (left + right) / 2
        radius = (right - left) / 2
        results.append({
            "frame": i,
            "left": left,
            "right": right,
            "center_x": center_x,
            "radius": radius,
            "cyl_top": top,
            "cyl_bottom": bottom,
            "label_top": label_top,
            "label_bottom": label_bottom,
        })
        if i % 5 == 0 or i == n - 1:
            print(
                f"  frame {i:2d}: cx={center_x:6.1f} r={radius:6.1f} "
                f"cyl_y=[{top:6.1f},{bottom:6.1f}] label_y=[{label_top:6.1f},{label_bottom:6.1f}]"
            )

    # Aggregate stats.
    center_xs = [r["center_x"] for r in results]
    radii = [r["radius"] for r in results]
    label_tops = [r["label_top"] for r in results]
    label_bottoms = [r["label_bottom"] for r in results]
    cyl_tops = [r["cyl_top"] for r in results]
    cyl_bottoms = [r["cyl_bottom"] for r in results]

    print("\n=== Drift summary ===")
    print(f"  center_x:    min={min(center_xs):.1f}  max={max(center_xs):.1f}  "
          f"range={max(center_xs) - min(center_xs):.1f}  std={np.std(center_xs):.1f}")
    print(f"  radius:      min={min(radii):.1f}  max={max(radii):.1f}  "
          f"range={max(radii) - min(radii):.1f}  std={np.std(radii):.1f}")
    print(f"  label_top:   min={min(label_tops):.1f}  max={max(label_tops):.1f}  "
          f"range={max(label_tops) - min(label_tops):.1f}  std={np.std(label_tops):.1f}")
    print(f"  label_bot:   min={min(label_bottoms):.1f}  max={max(label_bottoms):.1f}  "
          f"range={max(label_bottoms) - min(label_bottoms):.1f}  std={np.std(label_bottoms):.1f}")
    print(f"  cyl_top:     min={min(cyl_tops):.1f}  max={max(cyl_tops):.1f}  "
          f"range={max(cyl_tops) - min(cyl_tops):.1f}")
    print(f"  cyl_bottom:  min={min(cyl_bottoms):.1f}  max={max(cyl_bottoms):.1f}  "
          f"range={max(cyl_bottoms) - min(cyl_bottoms):.1f}")

    # Diagnose the dominant issue.
    cx_range = max(center_xs) - min(center_xs)
    r_range = max(radii) - min(radii)
    lt_range = max(label_tops) - min(label_tops)
    lb_range = max(label_bottoms) - min(label_bottoms)

    print("\n=== Diagnosis ===")
    issues = []
    if cx_range > 30:
        issues.append(
            f"CRITICAL: cylinder center_x drifts by {cx_range:.0f}px across frames. "
            "The bottle (or camera) is moving horizontally. Using one shared "
            "geometry produces strip mis-extraction on every frame except the "
            "one the geometry was measured from."
        )
    if r_range > 20:
        issues.append(
            f"CRITICAL: cylinder radius varies by {r_range:.0f}px. Either the "
            "bottle distance changed, or the auto-detected edge is unstable."
        )
    if lt_range > 40 or lb_range > 40:
        issues.append(
            f"MAJOR: label band drifts vertically (top range {lt_range:.0f}px, "
            f"bottom range {lb_range:.0f}px). The bottle is tilting or being "
            "moved up/down. Strips extracted with fixed top_y/bottom_y cut off "
            "the label or include background."
        )
    if not issues:
        print("  No major drift detected. Geometry is stable across frames.")
        print("  The visual issue is elsewhere (NCC, blending, or projection).")
    else:
        for s in issues:
            print(f"  - {s}")

    # Visualize: draw detected geometry on 8 sample frames.
    sample_indices = list(range(0, n, max(1, n // 8)))
    if sample_indices[-1] != n - 1:
        sample_indices.append(n - 1)
    contact_w = 400
    contact_h = 600
    contact = Image.new(
        "RGB",
        (contact_w * len(sample_indices), contact_h),
        (20, 20, 20),
    )
    draw = ImageDraw.Draw(contact)
    for idx_pos, i in enumerate(sample_indices):
        img = Image.fromarray(frames[i].astype(np.uint8))
        img.thumbnail((contact_w, contact_h))
        r = results[i]
        sx = contact_w / (frames[i].shape[1])
        sy = contact_h / (frames[i].shape[0])
        x0 = idx_pos * contact_w
        contact.paste(img, (x0, 0))
        draw = ImageDraw.Draw(contact)
        # Cylinder bounding box (red).
        draw.rectangle(
            [
                x0 + r["left"] * sx,
                r["cyl_top"] * sy,
                x0 + r["right"] * sx,
                r["cyl_bottom"] * sy,
            ],
            outline=(255, 80, 80),
            width=2,
        )
        # Label band (green).
        draw.rectangle(
            [
                x0 + r["left"] * sx,
                r["label_top"] * sy,
                x0 + r["right"] * sx,
                r["label_bottom"] * sy,
            ],
            outline=(80, 255, 80),
            width=2,
        )
        # Center line (yellow).
        cx = x0 + r["center_x"] * sx
        draw.line(
            [(cx, 0), (cx, contact_h)],
            fill=(255, 255, 0),
            width=1,
        )
        draw.text(
            (x0 + 6, 6),
            f"f{i}\ncx={r['center_x']:.0f}\nr={r['radius']:.0f}",
            fill=(255, 255, 255),
        )
    contact.save(OUT / "geometry_per_frame.jpg", quality=85)
    print(f"\nWrote geometry_per_frame.jpg ({len(sample_indices)} samples)")

    # Plot center_x and radius drift over frames.
    drift_img = Image.new("RGB", (800, 400), (20, 20, 20))
    draw = ImageDraw.Draw(drift_img)
    # X axis: frame index, Y axis: pixel value.
    max_cx = max(center_xs)
    min_cx = min(center_xs)
    max_r = max(radii)
    min_r = min(radii)
    y_range_cx = max(1.0, max_cx - min_cx)
    y_range_r = max(1.0, max_r - min_r)
    for i in range(n):
        x = 40 + i * (720 // max(1, n - 1))
        # Center X (red).
        y_cx = 20 + int((center_xs[i] - min_cx) / y_range_cx * 170)
        draw.ellipse([x - 2, y_cx - 2, x + 2, y_cx + 2], fill=(255, 80, 80))
        # Radius (green).
        y_r = 210 + int((radii[i] - min_r) / y_range_r * 170)
        draw.ellipse([x - 2, y_r - 2, x + 2, y_r + 2], fill=(80, 255, 80))
    draw.text((10, 10), f"center_x (red) range={cx_range:.0f}px", fill=(255, 80, 80))
    draw.text((10, 200), f"radius (green) range={r_range:.0f}px", fill=(80, 255, 80))
    drift_img.save(OUT / "drift_plot.jpg", quality=85)
    print("Wrote drift_plot.jpg")

    # Save full per-frame data.
    with open(OUT / "per_frame_geometry.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Wrote per_frame_geometry.json")


if __name__ == "__main__":
    main()
