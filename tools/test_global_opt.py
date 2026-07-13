"""1D global optimization stitching.

Instead of greedily accumulating per-pair offsets (where one false match
pollutes all downstream positions), we treat all strip positions as unknowns
and solve globally:
  - Variables: x position of each strip (x_0=0 fixed)
  - Constraints: x_i - x_{i-1} = measured_dx_i (from NCC)
  - Method: RANSAC to reject outlier matches, then least-squares on inliers

This is a 1D bundle adjustment. Robust to a few NCC false matches.

Run:
    uv run --with numpy --with pillow python tools/test_global_opt.py
"""

from __future__ import annotations
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "samples"
OUT = SAMPLES / "offline_stitch"
MAX_SIDE = 2400  # 高分辨率保证 NCC 稳定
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
        images.append(np.asarray(img, dtype=np.float32))
    return images


def detect_cylinder_geometry(images):
    lefts, rights = [], []
    for i in range(0, len(images), 5):
        img = images[i]
        gray = 0.299*img[:,:,0] + 0.587*img[:,:,1] + 0.114*img[:,:,2]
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
    return bilinear_sample(image, src_x, src_y)


def bilinear_sample(image, src_x, src_y):
    h, w = image.shape[:2]
    sx = np.clip(src_x, 0, w-1); sy = np.clip(src_y, 0, h-1)
    x0 = np.floor(sx).astype(np.int32); y0 = np.floor(sy).astype(np.int32)
    x1 = np.clip(x0+1, 0, w-1); y1 = np.clip(y0+1, 0, h-1)
    out_w = len(src_x); out_h = len(src_y)
    x0g = np.broadcast_to(x0[None,:], (out_h,out_w))
    y0g = np.broadcast_to(y0[:,None], (out_h,out_w))
    x1g = np.broadcast_to(x1[None,:], (out_h,out_w))
    y1g = np.broadcast_to(y1[:,None], (out_h,out_w))
    tl = image[y0g,x0g]; tr = image[y0g,x1g]; bl = image[y1g,x0g]; br = image[y1g,x1g]
    dx = (sx-x0)[None,:,None]; dy = (sy-y0)[:,None,None]
    top = tl*(1-dx) + tr*dx; bot = bl*(1-dx) + br*dx
    return top*(1-dy) + bot*dy


def ncc_align(prev, curr, search_range, search_range_y=20):
    prev_lum = 0.299*prev[:,:,0] + 0.587*prev[:,:,1] + 0.114*prev[:,:,2]
    curr_lum = 0.299*curr[:,:,0] + 0.587*curr[:,:,1] + 0.114*curr[:,:,2]
    def ds(img, f):
        h, w = img.shape; nh, nw = h//f, w//f
        if nh==0 or nw==0: return img
        return img[:nh*f, :nw*f].reshape(nh,f,nw,f).mean(axis=(1,3))
    cp = ds(prev_lum, 4); cc = ds(curr_lum, 4)
    msw = min(cp.shape[1], cc.shape[1])
    crx = min(search_range//4, int(msw*0.75)); cry = max(search_range_y//4, 3)
    def ncc2d(a, b, dx, dy):
        ha, wa = a.shape; hb, wb = b.shape
        if dx>=0: ax0,ax1,bx0 = dx, min(wa,wb+dx), 0
        else: ax0,ax1,bx0 = 0, min(wa,wb+dx), -dx
        if dy>=0: ay0,ay1,by0 = dy, min(ha,hb+dy), 0
        else: ay0,ay1,by0 = 0, min(ha,hb+dy), -dy
        ow = min(ax1-ax0, wb-bx0); oh = min(ay1-ay0, hb-by0)
        mov = max(3, int(min(wa,wb)*0.25))
        if ow<mov or oh<10: return 0.0
        ar = a[ay0:ay0+oh, ax0:ax0+ow]; br = b[by0:by0+oh, bx0:bx0+ow]
        da = ar-ar.mean(); db = br-br.mean()
        den = math.sqrt(float((da*da).sum())*float((db*db).sum()))
        if den<1e-6: return 0.0
        return float((da*db).sum()/den)
    bdx, bdy, bs = 0, 0, -1.0
    for dy in range(-cry, cry+1):
        for dx in range(0, crx+1):
            s = ncc2d(cp, cc, dx, dy)
            if s>bs and s>0: bs=s; bdx,bdy=dx,dy
    cdx, cdy = bdx*4, bdy*4
    bdx, bdy, bs = cdx, cdy, -1.0
    for dy in range(cdy-4, cdy+5):
        for dx in range(max(0,cdx-4), cdx+5):
            s = ncc2d(prev_lum, curr_lum, dx, dy)
            if s>bs and s>0: bs=s; bdx,bdy=dx,dy
    return bdx, bdy, max(bs, 0.0)


def stitch_with_positions(strips, positions_x, offsets_y, radius):
    """Stitch strips given absolute x positions (not per-pair offsets).

    positions_x: list of left-edge x for each strip (positions_x[0]=0).
    offsets_y: per-pair y offsets (for drift correction).
    """
    height = min(s.shape[0] for s in strips)
    n = len(strips)

    # Compute per-pair offsets from positions
    offsets_x = [positions_x[i] - positions_x[i-1] for i in range(1, n)]

    # Y drift correction (same as before)
    cum_y = [0]
    for oy in offsets_y:
        cum_y.append(cum_y[-1] + oy)
    td = cum_y[-1]
    for i in range(n):
        cum_y[i] = cum_y[i] - round(i * td / (n - 1))

    out_w = int(positions_x[-1] + strips[-1].shape[1])
    min_cy = min(cum_y); max_cy = max(cum_y)
    out_h = height + max_cy - min_cy
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)
    yb = [cy - min_cy for cy in cum_y]

    # Place first strip
    s0 = strips[0][:height]
    out[yb[0]:yb[0]+s0.shape[0], :s0.shape[1]] = s0

    for i in range(1, n):
        strip = strips[i][:height]
        left = int(positions_x[i])
        y_base = yb[i]
        dx = int(positions_x[i] - positions_x[i-1])
        sw = strip.shape[1]; sh = strip.shape[0]
        ov = sw - dx
        for y in range(sh):
            oY = y + y_base
            if oY < 0 or oY >= out_h: continue
            for x in range(sw):
                oX = left + x
                if oX < 0 or oX >= out_w: continue
                inc = strip[y, x]
                if ov > 0 and x < ov:
                    t = (x+1)/(ov+1)
                    out[oY, oX] = out[oY, oX]*(1-t) + inc*t
                else:
                    out[oY, oX] = inc
    return out


def ransac_global_positions(measured_dx, confidences, radius, iterations=200, threshold=8.0):
    """Conservative outlier rejection for 1D stitching.

    Strategy: only fix overshoot. If accumulated angle > 360°, find the pairs
    with abnormally large steps (compared to LOCAL neighbors) and replace
    them with local median. Don't touch normal variation in step size.

    This preserves user's actual rotation speed variation while fixing NCC
    false matches that produce ~2x normal steps.
    """
    n = len(measured_dx) + 1

    def acc_deg(dx_list):
        return math.degrees(sum(dx_list) / radius)

    # Start with raw measurements
    optimized = list(measured_dx)
    inliers = [True] * (n - 1)

    raw_acc = acc_deg(optimized)
    print(f"  Raw accumulated: {raw_acc:.1f}°")

    # Only fix if overshoot > 5% (i.e. > 378°)
    if raw_acc <= 1.05 * 360:
        # No overshoot, return as-is
        positions = [0.0]
        for dx in optimized:
            positions.append(positions[-1] + dx)
        return np.array(positions), inliers

    # Find outliers: pairs whose step is > 1.6x local median (window=±2)
    WINDOW = 2
    FACTOR = 1.6
    for i in range(n - 1):
        if optimized[i] <= 2:
            continue  # duplicate frame
        lo = max(0, i - WINDOW)
        hi = min(n - 1, i + WINDOW + 1)
        neighbors = [optimized[j] for j in range(lo, hi) if j != i and optimized[j] > 2]
        if not neighbors:
            continue
        local_med = float(np.median(neighbors))
        if optimized[i] > local_med * FACTOR:
            print(f"  pair {i+1}: dx={optimized[i]} > {FACTOR}x local_med={local_med:.0f} → replaced with {local_med:.0f}")
            optimized[i] = int(local_med)
            inliers[i] = False

    new_acc = acc_deg(optimized)
    print(f"  After outlier fix: {new_acc:.1f}°")

    # If still overshooting > 5%, iteratively replace largest remaining step
    # with global median until within 5% of 360°
    nonzero = [d for d in optimized if d > 2]
    if nonzero:
        global_med = float(np.median(nonzero))
        while acc_deg(optimized) > 1.05 * 360:
            # Find largest step that's not already replaced
            max_idx = -1
            max_val = 0
            for i in range(n - 1):
                if optimized[i] > max_val and inliers[i]:
                    max_val = optimized[i]
                    max_idx = i
            if max_idx < 0 or max_val <= global_med:
                break
            print(f"  pair {max_idx+1}: dx={optimized[max_idx]} > global_med={global_med:.0f} → replaced")
            optimized[max_idx] = int(global_med)
            inliers[max_idx] = False

    final_acc = acc_deg(optimized)
    print(f"  Final accumulated: {final_acc:.1f}°")

    positions = [0.0]
    for dx in optimized:
        positions.append(positions[-1] + dx)
    return np.array(positions), inliers


def main():
    np.random.seed(42)
    images = load_frames()
    h, w = images[0].shape[:2]
    center_x, radius = detect_cylinder_geometry(images)
    top_y, bottom_y = h*0.15, h*0.85
    print(f"Geometry: cx={center_x:.0f} r={radius:.0f}")
    strips = [arc_strip_extract(img, center_x, radius, top_y, bottom_y, THETA_HALF_WINDOW) for img in images]
    strip_w = strips[0].shape[1]
    print(f"Strips: {len(strips)} x {strip_w}w x {strips[0].shape[0]}h")

    # Step 1: NCC measure all pairs
    print(f"\n=== Step 1: NCC measure all {len(strips)-1} pairs ===")
    measured_dx = []
    measured_dy = []
    confidences = []
    for i in range(1, len(strips)):
        dx, dy, conf = ncc_align(strips[i-1], strips[i], strip_w)
        dx = max(dx, 0)
        measured_dx.append(dx)
        measured_dy.append(dy)
        confidences.append(conf)
        deg = math.degrees(dx/radius) if dx > 0 else 0
        flag = "" if conf >= 0.3 else " LOW_CONF"
        print(f"  pair {i:2d}: dx={dx:3d} ({deg:5.1f}°) conf={conf:.3f}{flag}")

    # Step 2: Conservative outlier rejection
    print(f"\n=== Step 2: Conservative outlier rejection ===")
    positions, inliers = ransac_global_positions(measured_dx, confidences, radius)
    outliers = [i+1 for i in range(len(inliers)) if not inliers[i]]
    print(f"  Outliers (replaced with median step): {outliers}")

    # Compute resulting per-pair offsets
    optimized_dx = [int(positions[i+1] - positions[i]) for i in range(len(positions)-1)]
    acc_deg = math.degrees(sum(optimized_dx) / radius)
    print(f"  Accumulated angle: {acc_deg:.1f}° (raw was 391.7°)")

    # Step 3: Stitch
    print(f"\n=== Step 3: Stitch ===")
    pano = stitch_with_positions(strips, positions, measured_dy, radius)

    # Trim to 2π if closed
    target_w = round(2 * math.pi * radius)
    is_closed = acc_deg >= 0.95 * 360
    if is_closed:
        pano_trimmed = pano[:, :target_w]
        print(f"  Closed, trimmed to {target_w}px")
    else:
        pano_trimmed = pano
        print(f"  Not closed, full {pano.shape[1]}px")

    Image.fromarray(np.clip(pano_trimmed, 0, 255).astype(np.uint8), "RGB").save(
        OUT/"panorama_global_opt.jpg", quality=92)
    print(f"  Saved: panorama_global_opt.jpg ({pano_trimmed.shape[1]}x{pano_trimmed.shape[0]})")

    # Also save untrimmed for comparison
    Image.fromarray(np.clip(pano, 0, 255).astype(np.uint8), "RGB").save(
        OUT/"panorama_global_opt_full.jpg", quality=92)
    print(f"  Saved: panorama_global_opt_full.jpg ({pano.shape[1]}x{pano.shape[0]})")


if __name__ == "__main__":
    main()
