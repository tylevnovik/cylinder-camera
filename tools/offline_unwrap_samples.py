"""Offline regression harness for the four-corner cylindrical arc unwrap.

This is a Python port of the Kotlin pipeline (ArcEstimator + ArcUnwrapCore
+ LabelDetector) so the algorithm can be validated against the sample photos
without a device. Run:

    uv run --with opencv-python --with numpy --with pillow \\
        python tools/offline_unwrap_samples.py

Outputs land in samples/offline_unwrap/ and include, per sample: the detected
quad overlay, a plain rectangular crop, the arc-unwrap result, a contact sheet,
plus a metrics.json measuring how straight the orange reference bands come out.
If cv2 is unavailable the detector falls back to a default centered rectangle.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:
    import cv2

    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "offline_unwrap"
MAX_SIDE = 2400

# Visible arc half-angle the unwrap inverts. Mirrors the app default (seek bar
# 80% -> ~168 deg).
THETA_SPAN_DEG = 168.0
WORK_SIDE = 800


@dataclass(frozen=True)
class Quad:
    """Four corners in source-image coordinates: tl, tr, br, bl (clockwise)."""

    tl: tuple[float, float]
    tr: tuple[float, float]
    br: tuple[float, float]
    bl: tuple[float, float]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = []
    contact_sheets = []
    for path in sorted(SAMPLES.glob("IMG_*.jpg")):
        source = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        prepared, scale = prepare_for_processing(source)

        corners = detect_quad(prepared)
        if corners is None:
            corners = default_quad(prepared)

        preview = draw_quad(prepared, corners)
        plain = plain_rect(prepared, corners)
        result, estimate = arc_unwrap(prepared, corners)

        stem = path.stem
        preview.save(OUT / f"{stem}_selection.jpg", quality=92)
        plain.save(OUT / f"{stem}_plain_rect.jpg", quality=92)
        result.save(OUT / f"{stem}_arc_formula.jpg", quality=92)

        sheet = make_sheet(
            [
                ("detection", preview),
                ("plain rect", plain),
                ("arc formula", result),
            ],
            title=stem,
        )
        sheet_path = OUT / f"{stem}_contact.jpg"
        sheet.save(sheet_path, quality=92)
        contact_sheets.append((stem, sheet))

        plain_bands = orange_band_metrics(plain)
        arc_bands = orange_band_metrics(result)
        metrics.append(
            {
                "sample": path.name,
                "detection": "cv2" if HAS_CV2 else "fallback",
                "corners": {
                    "tl": [round(corners.tl[0], 2), round(corners.tl[1], 2)],
                    "tr": [round(corners.tr[0], 2), round(corners.tr[1], 2)],
                    "br": [round(corners.br[0], 2), round(corners.br[1], 2)],
                    "bl": [round(corners.bl[0], 2), round(corners.bl[1], 2)],
                },
                "theta_span_deg": THETA_SPAN_DEG,
                "radius": round(estimate["radius"], 2),
                "center_x": round(estimate["center_x"], 2),
                "output": [result.width, result.height],
                "plain_orange_band_curve": plain_bands,
                "arc_orange_band_curve": arc_bands,
            }
        )

    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    make_sheet(contact_sheets, title="all samples").save(OUT / "all_contacts.jpg", quality=92)
    print(json.dumps(metrics, indent=2))


def prepare_for_processing(image: Image.Image) -> tuple[Image.Image, float]:
    max_side = max(image.size)
    if max_side <= MAX_SIDE:
        return image, 1.0
    scale = MAX_SIDE / max_side
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.LANCZOS), scale


def default_quad(image: Image.Image) -> Quad:
    w, h = image.size
    left, right = w * 0.18, w * 0.82
    top, bottom = h * 0.25, h * 0.75
    return Quad(
        tl=(left, top), tr=(right, top), br=(right, bottom), bl=(left, bottom)
    )


def detect_quad(image: Image.Image) -> Quad | None:
    """Port of LabelDetector: Canny -> largest contour -> approxPolyDP quad."""
    if not HAS_CV2:
        print("warning: cv2 not available, using default rectangle")
        return None
    arr = np.asarray(image)
    longest = max(arr.shape[:2])
    if longest > WORK_SIDE:
        s = WORK_SIDE / longest
        small = cv2.resize(arr, (round(arr.shape[1] * s), round(arr.shape[0] * s)))
        scale_x = arr.shape[1] / small.shape[1]
        scale_y = arr.shape[0] / small.shape[0]
    else:
        small = arr
        scale_x = scale_y = 1.0

    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    gray = cv2.blur(gray, (3, 3))
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = small.shape[0] * small.shape[1] * 0.05
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < min_area:
            break
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, peri * 0.02, True)
        if len(approx) != 4:
            continue
        pts = [p[0] for p in approx]
        ordered = order_corners(pts)
        return Quad(
            tl=(ordered[0][0] * scale_x, ordered[0][1] * scale_y),
            tr=(ordered[1][0] * scale_x, ordered[1][1] * scale_y),
            br=(ordered[2][0] * scale_x, ordered[2][1] * scale_y),
            bl=(ordered[3][0] * scale_x, ordered[3][1] * scale_y),
        )
    return None


def order_corners(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Order four points as TL, TR, BR, BL via sum/diff heuristics."""
    by_sum = sorted(pts, key=lambda p: p[0] + p[1])
    by_diff = sorted(pts, key=lambda p: p[1] - p[0])
    tl = by_sum[0]
    br = by_sum[-1]
    bl = by_diff[0]
    tr = by_diff[-1]
    return [tl, tr, br, bl]


def estimate_projection(corners: Quad) -> dict[str, float]:
    """Port of ArcEstimator: radius derived symmetrically from corner span."""
    theta_span = math.radians(THETA_SPAN_DEG)
    half_span = theta_span / 2
    top_cx = (corners.tl[0] + corners.tr[0]) / 2
    bot_cx = (corners.bl[0] + corners.br[0]) / 2
    center_x = (top_cx + bot_cx) / 2
    top_hw = (corners.tr[0] - corners.tl[0]) / 2
    bot_hw = (corners.br[0] - corners.bl[0]) / 2
    half_width = (top_hw + bot_hw) / 2
    radius = max(half_width / math.sin(half_span), 1.0)
    output_width = round(max(min(radius * theta_span, 2400), 480))
    top_h = abs(corners.tr[1] - corners.tl[1])
    bot_h = abs(corners.br[1] - corners.bl[1])
    output_height = round(max(min(max(top_h, bot_h), 1800), 240))
    return {
        "center_x": center_x,
        "radius": radius,
        "theta_start": -half_span,
        "theta_end": half_span,
        "output_width": output_width,
        "output_height": output_height,
    }


def arc_unwrap(image: Image.Image, corners: Quad) -> tuple[Image.Image, dict[str, float]]:
    """Port of ArcUnwrapCore: sin(theta) horizontal, per-corner vertical."""
    est = estimate_projection(corners)
    arr = np.asarray(image).astype(np.float32)
    h, w, _ = arr.shape
    ow, oh = int(est["output_width"]), int(est["output_height"])
    us = np.linspace(0.0, 1.0, ow, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, oh, dtype=np.float32)
    theta = est["theta_start"] + us * (est["theta_end"] - est["theta_start"])
    source_x = est["center_x"] + est["radius"] * np.sin(theta)
    # Vertical bounds interpolated across corners per column u.
    y_top = corners.tl[1] + (corners.tr[1] - corners.tl[1]) * us
    y_bot = corners.bl[1] + (corners.br[1] - corners.bl[1]) * us
    source_y = y_top[None, :] + (y_bot - y_top)[None, :] * vs[:, None]
    source_x_grid = np.broadcast_to(source_x[None, :], source_y.shape)
    sampled = bilinear(arr, source_x_grid, source_y, w, h)
    return Image.fromarray(np.clip(sampled, 0, 255).astype(np.uint8), "RGB"), est


def plain_rect(image: Image.Image, corners: Quad) -> Image.Image:
    xs = [corners.tl[0], corners.tr[0], corners.br[0], corners.bl[0]]
    ys = [corners.tl[1], corners.tr[1], corners.br[1], corners.bl[1]]
    crop = image.crop((round(min(xs)), round(min(ys)), round(max(xs)), round(max(ys))))
    return crop.resize((1200, round(1200 * crop.height / max(crop.width, 1))), Image.Resampling.BICUBIC)


def bilinear(arr: np.ndarray, x: np.ndarray, y: np.ndarray, width: int, height: int) -> np.ndarray:
    x = np.clip(x, 0, width - 1)
    y = np.clip(y, 0, height - 1)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, width - 1)
    y1 = np.clip(y0 + 1, 0, height - 1)
    dx = (x - x0)[..., None]
    dy = (y - y0)[..., None]
    top = arr[y0, x0] * (1 - dx) + arr[y0, x1] * dx
    bottom = arr[y1, x0] * (1 - dx) + arr[y1, x1] * dx
    return top * (1 - dy) + bottom * dy


def draw_quad(image: Image.Image, corners: Quad) -> Image.Image:
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    pts = [corners.tl, corners.tr, corners.br, corners.bl, corners.tl]
    draw.line([(x, y) for x, y in pts], fill=(255, 255, 255), width=5)
    for x, y in [corners.tl, corners.tr, corners.br, corners.bl]:
        r = 16
        draw.ellipse((x - r, y - r, x + r, y + r), fill=(80, 170, 255))
    return preview


def orange_band_metrics(image: Image.Image) -> dict[str, float | int | None]:
    arr = np.asarray(image).astype(np.int16)
    red, green, blue = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mask = (red > 120) & (green > 45) & (green < 150) & (blue < 90) & (red > green + 25)
    components = connected_components(mask)
    bands = []
    for component in components:
        ys, xs = component
        width = int(xs.max() - xs.min() + 1)
        height = int(ys.max() - ys.min() + 1)
        if width < image.width * 0.35 or height > image.height * 0.10:
            continue
        column_curves = []
        for x in np.unique(xs):
            y_values = ys[xs == x]
            if len(y_values) > 0:
                column_curves.append(float(y_values.mean()))
        if len(column_curves) < image.width * 0.20:
            continue
        bands.append(float(np.std(column_curves) / max(image.height, 1)))
    if not bands:
        return {"bands": 0, "avg_curve": None, "max_curve": None}
    return {
        "bands": len(bands),
        "avg_curve": round(float(np.mean(bands)), 5),
        "max_curve": round(float(np.max(bands)), 5),
    }


def connected_components(mask: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    height, width = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    components: list[tuple[np.ndarray, np.ndarray]] = []
    for start_y in range(height):
        for start_x in range(width):
            if seen[start_y, start_x] or not mask[start_y, start_x]:
                continue
            stack = [(start_x, start_y)]
            seen[start_y, start_x] = True
            xs, ys = [], []
            while stack:
                x, y = stack.pop()
                xs.append(x)
                ys.append(y)
                for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if nx < 0 or nx >= width or ny < 0 or ny >= height:
                        continue
                    if seen[ny, nx] or not mask[ny, nx]:
                        continue
                    seen[ny, nx] = True
                    stack.append((nx, ny))
            if len(xs) >= 16:
                components.append((np.asarray(ys), np.asarray(xs)))
    return components


def make_sheet(items: list[tuple[str, Image.Image]], title: str) -> Image.Image:
    thumb_w = 520
    title_h = 42
    gap = 18
    font = ImageFont.load_default()
    thumbs = []
    for label, image in items:
        thumb_h = round(thumb_w * image.height / image.width)
        thumb = image.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        panel = Image.new("RGB", (thumb_w, thumb_h + title_h), (28, 32, 36))
        d = ImageDraw.Draw(panel)
        d.text((12, 12), label, fill=(245, 248, 250), font=font)
        panel.paste(thumb, (0, title_h))
        thumbs.append(panel)
    width = len(thumbs) * thumb_w + (len(thumbs) + 1) * gap
    height = max(t.height for t in thumbs) + title_h + gap * 2
    sheet = Image.new("RGB", (width, height), (16, 20, 24))
    d = ImageDraw.Draw(sheet)
    d.text((gap, 12), title, fill=(245, 248, 250), font=font)
    x = gap
    y = title_h + gap
    for thumb in thumbs:
        sheet.paste(thumb, (x, y))
        x += thumb_w + gap
    return sheet


if __name__ == "__main__":
    main()
