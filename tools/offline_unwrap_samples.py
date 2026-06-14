from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "offline_unwrap"
MAX_SIDE = 2400


@dataclass(frozen=True)
class Selection:
    left: float
    top: float
    right: float
    bottom: float
    center_x: float
    side_coverage: float
    vertical_perspective: float


CONFIGS: dict[str, Selection] = {
    # Front-facing frame. This is the main single-image cylinder unwrap case.
    "IMG_20260614_214204.jpg": Selection(
        left=1040,
        top=570,
        right=2055,
        bottom=3650,
        center_x=1544,
        side_coverage=0.995,
        vertical_perspective=0.12,
    ),
    # Side views are kept in the batch so regression output shows the model's limits.
    "IMG_20260614_214221.jpg": Selection(
        left=1160,
        top=540,
        right=2045,
        bottom=3650,
        center_x=1615,
        side_coverage=0.98,
        vertical_perspective=0.10,
    ),
    "IMG_20260614_214230.jpg": Selection(
        left=1010,
        top=560,
        right=1970,
        bottom=3650,
        center_x=1490,
        side_coverage=0.98,
        vertical_perspective=0.10,
    ),
    "IMG_20260614_214240.jpg": Selection(
        left=1010,
        top=560,
        right=1980,
        bottom=3650,
        center_x=1510,
        side_coverage=0.99,
        vertical_perspective=0.11,
    ),
}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = []
    contact_sheets = []
    for name, selection in CONFIGS.items():
        path = SAMPLES / name
        source = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        prepared, scale = prepare_for_processing(source)
        scaled_selection = scale_selection(selection, scale)

        preview = draw_selection(prepared, scaled_selection)
        plain = plain_rect(prepared, scaled_selection)
        old = old_unwrap(prepared, scaled_selection)
        current, estimate = cylinder_unwrap(prepared, scaled_selection)

        stem = Path(name).stem
        preview.save(OUT / f"{stem}_selection.jpg", quality=92)
        plain.save(OUT / f"{stem}_plain_rect.jpg", quality=92)
        old.save(OUT / f"{stem}_old_formula.jpg", quality=92)
        current.save(OUT / f"{stem}_current_formula.jpg", quality=92)

        sheet = make_sheet(
            [
                ("selection", preview),
                ("plain rect", plain),
                ("old formula", old),
                ("current formula", current),
            ],
            title=stem,
        )
        sheet_path = OUT / f"{stem}_contact.jpg"
        sheet.save(sheet_path, quality=92)
        contact_sheets.append((stem, sheet))

        rect_width = scaled_selection.right - scaled_selection.left
        plain_bands = orange_band_metrics(plain)
        current_bands = orange_band_metrics(current)
        metrics.append(
            {
                "sample": name,
                "scale": scale,
                "rect": [
                    round(scaled_selection.left, 2),
                    round(scaled_selection.top, 2),
                    round(scaled_selection.right, 2),
                    round(scaled_selection.bottom, 2),
                ],
                "center_x": round(scaled_selection.center_x, 2),
                "radius": round(estimate["radius"], 2),
                "theta_span_rad": round(estimate["theta_end"] - estimate["theta_start"], 4),
                "theta_span_deg": round(math.degrees(estimate["theta_end"] - estimate["theta_start"]), 2),
                "output": [current.width, current.height],
                "width_gain": round(current.width / rect_width, 3),
                "vertical_perspective": scaled_selection.vertical_perspective,
                "plain_orange_band_curve": plain_bands,
                "current_orange_band_curve": current_bands,
            },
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


def scale_selection(selection: Selection, scale: float) -> Selection:
    return Selection(
        left=selection.left * scale,
        top=selection.top * scale,
        right=selection.right * scale,
        bottom=selection.bottom * scale,
        center_x=selection.center_x * scale,
        side_coverage=selection.side_coverage,
        vertical_perspective=selection.vertical_perspective,
    )


def plain_rect(image: Image.Image, selection: Selection) -> Image.Image:
    crop = image.crop(
        (
            round(selection.left),
            round(selection.top),
            round(selection.right),
            round(selection.bottom),
        ),
    )
    return crop.resize((1200, round(1200 * crop.height / crop.width)), Image.Resampling.BICUBIC)


def old_unwrap(image: Image.Image, selection: Selection) -> Image.Image:
    half_width = (selection.right - selection.left) / 2
    radius = half_width / math.sin(1.0)
    return unwrap(
        image=image,
        center_x=selection.center_x,
        radius=radius,
        top_y=selection.top,
        bottom_y=selection.bottom,
        theta_start=-1.0,
        theta_end=1.0,
        output_width=1200,
        output_height=round(selection.bottom - selection.top),
        vertical_perspective=0.0,
    )


def estimate_projection(selection: Selection) -> dict[str, float | int]:
    coverage = clamp(selection.side_coverage, 0.5, 1.0)
    left_distance = selection.left - selection.center_x
    right_distance = selection.right - selection.center_x
    max_distance = max(abs(left_distance), abs(right_distance), 1.0)
    radius = max_distance / coverage
    raw_start = math.asin(clamp(left_distance / radius, -coverage, coverage))
    raw_end = math.asin(clamp(right_distance / radius, -coverage, coverage))
    theta_start = min(raw_start, raw_end)
    theta_end = max(raw_start, raw_end)
    output_width = round(radius * (theta_end - theta_start))
    output_width = round(clamp(output_width, 480, 2400))
    output_height = round(clamp(selection.bottom - selection.top, 240, 1800))
    return {
        "radius": radius,
        "theta_start": theta_start,
        "theta_end": theta_end,
        "output_width": output_width,
        "output_height": output_height,
    }


def cylinder_unwrap(image: Image.Image, selection: Selection) -> tuple[Image.Image, dict[str, float | int]]:
    estimate = estimate_projection(selection)
    result = unwrap(
        image=image,
        center_x=selection.center_x,
        radius=float(estimate["radius"]),
        top_y=selection.top,
        bottom_y=selection.bottom,
        theta_start=float(estimate["theta_start"]),
        theta_end=float(estimate["theta_end"]),
        output_width=int(estimate["output_width"]),
        output_height=int(estimate["output_height"]),
        vertical_perspective=selection.vertical_perspective,
    )
    return result, estimate


def unwrap(
    image: Image.Image,
    center_x: float,
    radius: float,
    top_y: float,
    bottom_y: float,
    theta_start: float,
    theta_end: float,
    output_width: int,
    output_height: int,
    vertical_perspective: float,
) -> Image.Image:
    arr = np.asarray(image).astype(np.float32)
    h, w, _ = arr.shape
    ys = np.linspace(0.0, 1.0, output_height, dtype=np.float32)
    us = np.linspace(0.0, 1.0, output_width, dtype=np.float32)
    theta = theta_start + us * (theta_end - theta_start)
    source_x = center_x + radius * np.sin(theta)
    mid_y = (top_y + bottom_y) / 2.0
    height = bottom_y - top_y
    curve = clamp(vertical_perspective, 0.0, 0.6)
    y_scale = 1.0 - curve * (1.0 - np.maximum(np.cos(theta), 0.0))
    source_y = mid_y + (ys[:, None] - 0.5) * height * y_scale[None, :]
    source_x_grid = np.broadcast_to(source_x[None, :], source_y.shape)
    sampled = bilinear(arr, source_x_grid, source_y, w, h)
    return Image.fromarray(np.clip(sampled, 0, 255).astype(np.uint8), "RGB")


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


def draw_selection(image: Image.Image, selection: Selection) -> Image.Image:
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    rect = (selection.left, selection.top, selection.right, selection.bottom)
    draw.rectangle(rect, outline=(255, 255, 255), width=5)
    draw.line((selection.center_x, selection.top, selection.center_x, selection.bottom), fill=(80, 170, 255), width=5)
    return preview


def orange_band_metrics(image: Image.Image) -> dict[str, float | int | None]:
    arr = np.asarray(image).astype(np.int16)
    red = arr[:, :, 0]
    green = arr[:, :, 1]
    blue = arr[:, :, 2]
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
            xs = []
            ys = []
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


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


if __name__ == "__main__":
    main()
