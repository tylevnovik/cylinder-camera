"""Test OpenCV Stitcher on cylinder label photos.

Two approaches:
1. Direct stitch: feed all 38 frames to cv2.Stitcher SCANS mode
2. Arc-strip + stitch: extract arc strips first (our geometry), then stitch
   the strips with OpenCV Stitcher

Run:
    uv run --with numpy --with pillow --with opencv-python-headless \\
        python tools/test_opencv_stitcher.py
"""

from __future__ import annotations
import math
from pathlib import Path

import numpy as np
import cv2
cv2.ocl.setUseOpenCL(False)  # 禁用 OpenCL，避免 AMD GPU 编译问题
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "opencv_stitch"
OUT.mkdir(parents=True, exist_ok=True)
MAX_SIDE = 1200  # 缩小图片加速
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
            img = img.resize((round(img.width*scale), round(img.height*scale)), Image.Resampling.LANCZOS)
        if target_size is None: target_size = img.size
        elif img.size != target_size: img = img.resize(target_size, Image.Resampling.LANCZOS)
        # OpenCV uses BGR
        arr = np.asarray(img, dtype=np.uint8)[:, :, ::-1].copy()
        images.append(arr)
    return images


def detect_cylinder_geometry(images):
    lefts, rights = [], []
    for i in range(0, len(images), 5):
        img = images[i]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        mid = gray[int(h*0.25):int(h*0.75), :]
        grad = np.abs(np.diff(mid, axis=1)).sum(axis=0)
        kernel = np.ones(7)/7
        grad = np.convolve(grad, kernel, mode="same")
        threshold = grad.max()*0.25
        left = None
        for x in range(w//2):
            if grad[x] > threshold: left = x; break
        right = None
        for x in range(w-2, w//2, -1):
            if grad[x] > threshold: right = x; break
        if left is not None and right is not None and right-left > 50:
            lefts.append(left); rights.append(right)
    if not lefts: w = images[0].shape[1]; return w/2.0, w*0.25
    left = float(np.median(lefts)); right = float(np.median(rights))
    return (left+right)/2.0, (right-left)/2.0


def arc_strip_extract(image, center_x, radius, top_y, bottom_y, theta_half):
    span = theta_half*2.0
    out_w = max(round(radius*span), 1)
    out_h = max(round(bottom_y-top_y), 1)
    us = np.linspace(0.0, 1.0, out_w, dtype=np.float32)
    vs = np.linspace(0.0, 1.0, out_h, dtype=np.float32)
    theta = -theta_half + us*span
    src_x = center_x + radius*np.sin(theta)
    src_y = top_y + (bottom_y-top_y)*vs
    map_x, map_y = np.meshgrid(src_x, src_y)
    return cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def try_stitch(images, mode_name, mode):
    """Try stitching with given mode. Returns panorama or None."""
    print(f"\n=== {mode_name} ===")
    stitcher = cv2.Stitcher.create(mode)
    print(f"  OpenCV {cv2.__version__}, mode={mode}")
    print(f"  Input: {len(images)} images, each {images[0].shape[1]}x{images[0].shape[0]}")

    # Configure stitcher for speed
    try:
        stitcher.setRegistrationResol(0.3)  # 低分辨率注册加速
        stitcher.setSeamEstimationResol(0.1)
        stitcher.setCompositingResol(0.6)  # 中等分辨率合成
        stitcher.setPanoConfidenceThresh(0.6)
    except AttributeError:
        print("  (some setter not available)")

    import time
    t0 = time.time()
    try:
        status, pano = stitcher.stitch(images)
        elapsed = time.time() - t0
        if status == cv2.Stitcher_OK:
            print(f"  SUCCESS in {elapsed:.1f}s: pano size = {pano.shape[1]}x{pano.shape[0]}")
            return pano
        else:
            status_names = {
                1: "ERR_NEED_MORE_IMGS",
                2: "ERR_HOMOGRAPHY_EST_FAIL",
                3: "ERR_CAMERA_PARAMS_ADJUST_FAIL",
            }
            print(f"  FAILED in {elapsed:.1f}s: status={status} ({status_names.get(status, 'UNKNOWN')})")
            return None
    except Exception as e:
        elapsed = time.time() - t0
        print(f"  EXCEPTION in {elapsed:.1f}s: {e}")
        return None


def main():
    print(f"OpenCV version: {cv2.__version__}")
    frames = load_frames()
    print(f"Loaded {len(frames)} frames, size {frames[0].shape[1]}x{frames[0].shape[0]}")

    # === Approach 1: Direct stitch all frames ===
    # SCANS mode is for planar/affine scenes (which cylinder surface is, locally)
    # Skip PANORAMA mode — it's slower and tries to estimate camera params
    # which doesn't fit our cylinder scenario.
    pano_direct_scans = try_stitch(frames, "Direct SCANS mode", cv2.Stitcher_SCANS)
    if pano_direct_scans is not None:
        cv2.imwrite(str(OUT / "direct_scans.jpg"), pano_direct_scans, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # === Approach 2: Arc strips + stitch ===
    print(f"\n=== Approach 2: Arc strips + OpenCV stitch ===")
    cx, r = detect_cylinder_geometry(frames)
    h = frames[0].shape[0]
    top_y, bot_y = h*0.15, h*0.85
    print(f"  Geometry: cx={cx:.0f} r={r:.0f} top={top_y:.0f} bot={bot_y:.0f}")

    strips = [arc_strip_extract(f, cx, r, top_y, bot_y, THETA_HALF_WINDOW) for f in frames]
    print(f"  Extracted {len(strips)} strips, each {strips[0].shape[1]}x{strips[0].shape[0]}")

    pano_strips_scans = try_stitch(strips, "Strips SCANS mode", cv2.Stitcher_SCANS)
    if pano_strips_scans is not None:
        cv2.imwrite(str(OUT / "strips_scans.jpg"), pano_strips_scans, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # === Summary ===
    print(f"\n=== Summary ===")
    print(f"Output directory: {OUT}")
    for f in OUT.glob("*.jpg"):
        img = cv2.imread(str(f))
        print(f"  {f.name}: {img.shape[1]}x{img.shape[0]}")


if __name__ == "__main__":
    main()
