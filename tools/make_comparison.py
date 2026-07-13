"""Create side-by-side comparison of panorama versions."""

from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "samples" / "offline_stitch"

versions = [
    ("panorama_global_opt.jpg", "A: global opt (integer X + feather)"),
    ("panorama_subpixel.jpg", "B: subpixel X/Y + band warping"),
    ("panorama_v2.jpg", "C: v2 (temporal geometry + local outlier + 360 norm)"),
]

imgs = []
for fname, label in versions:
    p = OUT / fname
    if not p.exists():
        print(f"Missing: {p}")
        continue
    img = Image.open(p)
    # Add label at top
    from PIL import ImageDraw, ImageFont
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 36)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([0, 0, img.width, 50], fill=(0, 0, 0))
    draw.text((10, 8), label, fill=(255, 255, 0), font=font)
    imgs.append(img)

if not imgs:
    raise SystemExit("No images found")

# Resize to common height
h = min(img.height for img in imgs)
imgs = [img.resize((int(img.width * h / img.height), h), Image.Resampling.LANCZOS) for img in imgs]

# Stack horizontally
w_total = sum(img.width for img in imgs)
combined = Image.new("RGB", (w_total, h))
x = 0
for img in imgs:
    combined.paste(img, (x, 0))
    x += img.width

combined.save(OUT / "comparison_v2.jpg", quality=92)
print(f"Saved: {OUT / 'comparison_v2.jpg'}")
