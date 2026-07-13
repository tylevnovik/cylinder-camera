"""Test dynamic searchRange to prevent NCC false matches on repetitive textures.

Root cause: searchRange = strip_w (180px) is too wide. NCC matches to the
wrong period on repetitive labels (pair 2: 65px, pair 20: 60px, etc).

Fix: limit searchRange to ~1.6x recent average step. This adapts to rotation
speed while preventing matches to wrong texture periods.

Run:
    uv run --with numpy --with pillow python tools/test_dynamic_search_range.py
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
        longest = max(img.size)
        if longest > MAX_SIDE:
            scale = MAX_SIDE / longest
            img = img.resize((round(img.width*scale), round(img.height*scale)), Image.Resampling.LANCZOS)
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
        gray = 0.299*img[:,:,0] + 0.587*img[:,:,1] + 0.114*img[:,:,2]
        h, w = gray.shape
        mid = gray[int(h*0.25):int(h*0.75), :]
        grad = np.abs(np.diff(mid, axis=1)).sum(axis=0)
        kernel = np.ones(7)/7
        grad = np.convolve(grad, kernel, mode="same")
        threshold = grad.max()*0.25
        left = None
        for x in range(w//2):
            if grad[x] > threshold:
                left = x; break
        right = None
        for x in range(w-2, w//2, -1):
            if grad[x] > threshold:
                right = x; break
        if left is not None and right is not None and right-left > 50:
            lefts.append(left); rights.append(right)
    if not lefts:
        w = images[0].shape[1]; return w/2.0, w*0.25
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


def stitch_with_offsets(strips, offsets_x, offsets_y, is_closed=False):
    height = min(s.shape[0] for s in strips)
    left_edges = [0]
    for ox in offsets_x: left_edges.append(left_edges[-1]+ox)
    cum_y = [0]
    for oy in offsets_y: cum_y.append(cum_y[-1]+oy)
    if is_closed and len(strips)>1:
        td = cum_y[-1]
        for i in range(len(cum_y)): cum_y[i] = cum_y[i] - round(i*td/(len(strips)-1))
    out_w = left_edges[-1] + strips[-1].shape[1]
    min_cy = min(cum_y); max_cy = max(cum_y)
    out_h = height + max_cy - min_cy
    out = np.zeros((out_h, out_w, 3), dtype=np.float32)
    yb = [cy-min_cy for cy in cum_y]
    s0 = strips[0][:height]
    out[yb[0]:yb[0]+s0.shape[0], :s0.shape[1]] = s0
    for i in range(1, len(strips)):
        strip = strips[i][:height]; left = left_edges[i]; y_base = yb[i]
        dx = offsets_x[i-1]; sw = strip.shape[1]; sh = strip.shape[0]; ov = sw-dx
        for y in range(sh):
            oY = y+y_base
            if oY<0 or oY>=out_h: continue
            for x in range(sw):
                oX = left+x
                if oX<0 or oX>=out_w: continue
                inc = strip[y, x]
                if ov>0 and x<ov:
                    t = (x+1)/(ov+1)
                    out[oY, oX] = out[oY, oX]*(1-t) + inc*t
                else: out[oY, oX] = inc
    return out


def main():
    images = load_frames()
    h, w = images[0].shape[:2]
    center_x, radius = detect_cylinder_geometry(images)
    top_y, bottom_y = h*0.15, h*0.85
    print(f"Geometry: cx={center_x:.0f} r={radius:.0f}")
    strips = [arc_strip_extract(img, center_x, radius, top_y, bottom_y, THETA_HALF_WINDOW) for img in images]
    strip_w = strips[0].shape[1]

    # === Method A: fixed searchRange = strip_w (current) ===
    print(f"\n=== Method A: fixed searchRange = {strip_w}px ===")
    offsets_a, offsets_y_a, confs_a = [], [], []
    recent = []
    for i in range(1, len(strips)):
        dx, dy, conf = ncc_align(strips[i-1], strips[i], strip_w)
        dx = max(dx, 0)
        or_ = (strip_w-dx)/strip_w if strip_w>0 else 0
        if (conf<0.3 or or_<0.25) and recent:
            avg = int(sum(recent[-3:])/min(len(recent[-3:]),3))
            offsets_a.append(avg); offsets_y_a.append(0); confs_a.append(conf); continue
        if dx<2:
            offsets_a.append(0); offsets_y_a.append(0); confs_a.append(conf); continue
        offsets_a.append(dx); offsets_y_a.append(dy); confs_a.append(conf); recent.append(dx)
    acc_a = math.degrees(sum(offsets_a)/radius)
    print(f"  acc={acc_a:.1f}°  mean_conf={sum(confs_a)/len(confs_a):.3f}")

    # === Method B: dynamic searchRange = max(1.8x recent avg, strip_w*0.3) ===
    print(f"\n=== Method B: dynamic searchRange (1.8x recent avg, min {strip_w*0.3:.0f}px) ===")
    offsets_b, offsets_y_b, confs_b = [], [], []
    recent_b = []
    for i in range(1, len(strips)):
        if len(recent_b) >= 2:
            avg_recent = sum(recent_b[-3:]) / min(len(recent_b[-3:]), 3)
            sr = max(int(avg_recent * 1.8), int(strip_w * 0.3))
        else:
            sr = strip_w  # 前几帧用默认
        dx, dy, conf = ncc_align(strips[i-1], strips[i], sr)
        dx = max(dx, 0)
        or_ = (strip_w-dx)/strip_w if strip_w>0 else 0
        print(f"  pair {i:2d}: sr={sr:3d}  dx={dx:3d}  conf={conf:.3f}  step={math.degrees(dx/radius):.1f}°")
        if (conf<0.3 or or_<0.25) and recent_b:
            avg = int(sum(recent_b[-3:])/min(len(recent_b[-3:]),3))
            offsets_b.append(avg); offsets_y_b.append(0); confs_b.append(conf); continue
        if dx<2:
            offsets_b.append(0); offsets_y_b.append(0); confs_b.append(conf); continue
        offsets_b.append(dx); offsets_y_b.append(dy); confs_b.append(conf); recent_b.append(dx)
    acc_b = math.degrees(sum(offsets_b)/radius)
    print(f"  acc={acc_b:.1f}°  mean_conf={sum(confs_b)/len(confs_b):.3f}")

    # Build both panoramas
    is_closed_a = acc_a >= 0.95*360
    pano_a = stitch_with_offsets(strips, offsets_a, offsets_y_a, is_closed=is_closed_a)
    if is_closed_a:
        pano_a = pano_a[:, :round(2*math.pi*radius)]
    Image.fromarray(np.clip(pano_a, 0, 255).astype(np.uint8), "RGB").save(OUT/"panorama_fixed_sr.jpg", quality=92)

    is_closed_b = acc_b >= 0.95*360
    pano_b = stitch_with_offsets(strips, offsets_b, offsets_y_b, is_closed=is_closed_b)
    if is_closed_b:
        pano_b = pano_b[:, :round(2*math.pi*radius)]
    Image.fromarray(np.clip(pano_b, 0, 255).astype(np.uint8), "RGB").save(OUT/"panorama_dynamic_sr.jpg", quality=92)

    print(f"\n=== Result ===")
    print(f"  A (fixed sr):    acc={acc_a:.1f}°  size={pano_a.shape[1]}x{pano_a.shape[0]}  closed={is_closed_a}")
    print(f"  B (dynamic sr):  acc={acc_b:.1f}°  size={pano_b.shape[1]}x{pano_b.shape[0]}  closed={is_closed_b}")


if __name__ == "__main__":
    main()
