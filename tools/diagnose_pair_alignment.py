"""Generate per-pair alignment overlay diagnostics.

For each pair, create a red-blue anaglyph of the overlap region:
- Left strip = red channel
- Right strip = cyan/blue channel
- Perfect alignment = grayscale
- Misalignment = red/blue fringes

This lets us visually spot which pairs cause the visible seam.

Run:
    uv run --with numpy --with pillow python tools/diagnose_pair_alignment.py
"""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "pair_alignment_diag"
OUT.mkdir(parents=True, exist_ok=True)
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


def ncc_align(prev, curr, search_range, search_range_y=20):
    prev_lum = 0.299 * prev[:, :, 0] + 0.587 * prev[:, :, 1] + 0.114 * prev[:, :, 2]
    curr_lum = 0.299 * curr[:, :, 0] + 0.587 * curr[:, :, 1] + 0.114 * curr[:, :, 2]

    def ds(img, f):
        h, w = img.shape
        nh, nw = h // f, w // f
        if nh == 0 or nw == 0:
            return img
        return img[: nh * f, : nw * f].reshape(nh, f, nw, f).mean(axis=(1, 3))

    cp = ds(prev_lum, 4)
    cc = ds(curr_lum, 4)
    msw = min(cp.shape[1], cc.shape[1])
    crx = min(search_range // 4, int(msw * 0.75))
    cry = max(search_range_y // 4, 3)

    def ncc2d(a, b, dx, dy):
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
        mov = max(3, int(min(wa, wb) * 0.25))
        if ow < mov or oh < 10:
            return 0.0
        ar = a[ay0:ay0 + oh, ax0:ax0 + ow]
        br = b[by0:by0 + oh, bx0:bx0 + ow]
        da = ar - ar.mean()
        db = br - br.mean()
        den = math.sqrt(float((da * da).sum()) * float((db * db).sum()))
        if den < 1e-6:
            return 0.0
        return float((da * db).sum() / den)

    bdx, bdy, bs = 0, 0, -1.0
    for dy in range(-cry, cry + 1):
        for dx in range(0, crx + 1):
            s = ncc2d(cp, cc, dx, dy)
            if s > bs and s > 0:
                bs = s
                bdx, bdy = dx, dy

    cdx, cdy = bdx * 4, bdy * 4
    bdx, bdy, bs = cdx, cdy, -1.0
    for dy in range(cdy - 4, cdy + 5):
        for dx in range(max(0, cdx - 4), cdx + 5):
            s = ncc2d(prev_lum, curr_lum, dx, dy)
            if s > bs and s > 0:
                bs = s
                bdx, bdy = dx, dy
    return bdx, bdy, max(bs, 0.0)


def make_overlay(left, right, dx, dy):
    """Create red-cyan anaglyph of overlap region.

    left: previous strip
    right: current strip
    dx: horizontal offset (right starts at dx from left's left edge)
    dy: vertical offset (right is shifted down by dy)
    """
    h = min(left.shape[0], right.shape[0])
    sw = right.shape[1]
    ov = sw - dx  # overlap width
    if ov <= 0:
        return None

    out_h = h + abs(dy)
    out = np.zeros((out_h, ov, 3), dtype=np.float32)

    # Place left overlap region in red channel (use luminance)
    left_overlap = left[:h, dx:dx + ov]
    if left_overlap.ndim == 3:
        left_overlap = 0.299 * left_overlap[:, :, 0] + 0.587 * left_overlap[:, :, 1] + 0.114 * left_overlap[:, :, 2]
    y0 = max(0, dy)
    out[y0:y0 + h, :, 0] = left_overlap

    # Place right overlap region in cyan (blue+green)
    right_overlap = right[:h, :ov]
    if right_overlap.ndim == 3:
        right_overlap = 0.299 * right_overlap[:, :, 0] + 0.587 * right_overlap[:, :, 1] + 0.114 * right_overlap[:, :, 2]
    y1 = max(0, -dy)
    out[y1:y1 + h, :, 1] = right_overlap
    out[y1:y1 + h, :, 2] = right_overlap

    return out


def main():
    images = load_frames()
    h, w = images[0].shape[:2]
    center_x, radius = detect_cylinder_geometry(images)
    top_y, bottom_y = h * 0.15, h * 0.85
    strips = [arc_strip_extract(img, center_x, radius, top_y, bottom_y, THETA_HALF_WINDOW) for img in images]
    strip_w = strips[0].shape[1]

    print(f"Generating {len(strips) - 1} pair overlays...")
    for i in range(1, len(strips)):
        dx, dy, conf = ncc_align(strips[i - 1], strips[i], strip_w)
        dx = max(dx, 0)
        deg = math.degrees(dx / radius) if dx > 0 else 0
        overlay = make_overlay(strips[i - 1], strips[i], dx, dy)
        if overlay is None:
            print(f"  pair {i}: no overlap")
            continue

        # Save full-size overlay
        arr = np.clip(overlay, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr, "RGB")

        # Add text label
        draw = ImageDraw.Draw(img)
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except Exception:
            font = ImageFont.load_default()
        text = f"pair {i} dx={dx} dy={dy} conf={conf:.3f} step={deg:.1f}deg"
        draw.rectangle([0, 0, img.width, 32], fill="black")
        draw.text((4, 4), text, fill="yellow", font=font)

        img.save(OUT / f"pair_{i:02d}_dx{dx:03d}_conf{conf:.2f}.jpg", quality=90)
        print(f"  pair {i:2d}: dx={dx:3d} dy={dy:3d} conf={conf:.3f} step={deg:5.1f}°")

    # Also create a contact sheet of all overlays (resized to 200px wide)
    print("Creating contact sheet...")
    thumbs = []
    for f in sorted(OUT.glob("pair_*.jpg")):
        img = Image.open(f)
        scale = 200 / img.width
        thumb = img.resize((200, max(1, round(img.height * scale))), Image.Resampling.LANCZOS)
        thumbs.append(thumb)

    if thumbs:
        cols = 5
        rows = math.ceil(len(thumbs) / cols)
        cw, ch = thumbs[0].size
        sheet = Image.new("RGB", (cols * cw, rows * ch), "black")
        for idx, thumb in enumerate(thumbs):
            x = (idx % cols) * cw
            y = (idx // cols) * ch
            sheet.paste(thumb, (x, y))
        sheet.save(OUT / "contact_sheet.jpg", quality=90)
        print(f"Saved contact sheet: {OUT / 'contact_sheet.jpg'}")


if __name__ == "__main__":
    main()
