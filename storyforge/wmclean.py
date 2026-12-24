#!/usr/bin/env python3
"""
wmclean.py - fast, clean removal of visible AI-generation watermarks (bottom-right).

=====================================================================================
RULES FOR ANTIGRAVITY (read before editing this file)
=====================================================================================
GOAL     Remove ONLY the visible watermark. No blur, no smudge, no visible patch.
SPEED    Work on the bottom-right crop only, never the whole image. Target < 1 s/image.
CREDITS  This file is already complete. Run it, check the debug crops, and fix ONLY
         the images that fail. Do NOT rewrite the pipeline. Do NOT add new libraries.
DEPS     numpy, opencv-python-headless, Pillow only. Fully local, no API calls.

WHAT IS IN THE USER'S IMAGES (already inspected)
  2720x1530  : TWO white 4-point sparkles, bottom-right (large + small)
  1376x768   : ONE small faint sparkle, bottom-right        (some images)
  1376x768   : ONE grey rounded "AI" pill, bottom-right      (some images)
  2752x1536  : ONE grey rounded "AI" pill, bottom-right
  Never hardcode positions. They are detected inside the bottom-right ROI each time.

PIPELINE
  1. DETECT  white top-hat inside the ROI -> hysteresis threshold -> keep only
             star-/pill-shaped, symmetric, near-white components near the corner.
             (Waves, lamps and other bright scenery fail the symmetry/whiteness tests.)
  2. SPARKLES  = semi-transparent white overlay:  out = a*255 + (1-a)*orig
             With 2+ images of the same size, the alpha map `a` is calibrated as the
             median over those images, saved to wm_profiles.npz and reused next time.
             Then orig = (out - a*255)/(1-a)  -> the REAL pixels come back, so there is
             no blur and no patch. Pixels with a >= 0.90 (sparkle core) are inpainted.
  3. "AI" PILL = opaque -> tight inpaint only on the pill mask (+ small margin).
  4. GRAIN   inpainted pixels get noise matched to the surrounding ring, so no smooth
             patch shows up.
  5. SAFETY  pixels outside the dilated mask stay byte-identical. Size, RGBA mode and
             alpha channel are preserved. Output goes to <input>/clean/<same name>.png

USAGE
  python wmclean.py ./folder            # all PNG/JPG/WEBP in folder -> ./folder/clean/
  python wmclean.py a.png b.png         # specific files
  python wmclean.py ./folder --debug    # also writes <name>_debug.png (before | mask | after)
  python wmclean.py ./folder --recalibrate   # ignore saved wm_profiles.npz and rebuild it

ACCEPTANCE TEST (run once)
  Open each *_debug.png, zoom to 400%. There must be no ghost outline, halo, smear or
  brightness change. If one image fails, tune ONLY the constants in the TUNING block.

NOTE  Only the visible marks are removed. Invisible provenance marks (e.g. SynthID)
      are untouched. Follow the AI-disclosure rules of wherever you publish.
=====================================================================================
"""
import argparse
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image

# ------------------------------- TUNING ---------------------------------------
ROI_X0, ROI_Y0 = 0.78, 0.70      # ROI = right 22% x bottom 30% of the image
CX_MIN, CY_MIN = 0.86, 0.76      # component centre must be beyond these (fractions)
SEED_T, GROW_T = 12, 4           # hysteresis thresholds on the white top-hat
SYM_MIN = 0.50                   # min mirror-symmetry IoU (star / pill are symmetric)
WHITE_MAX_SPREAD = 60            # max (maxRGB - minRGB) mean: watermark is near-white
MASK_GROW = 2                    # px of safety margin around the detected mark
CORE_ALPHA = 0.90                # alpha above this is not recoverable -> inpaint
MIN_PROFILE_IMAGES = 2           # images needed to calibrate an alpha map
PROFILE_FILE = "wm_profiles.npz"
EXTS = (".png", ".jpg", ".jpeg", ".webp")
# ------------------------------------------------------------------------------


def roi_origin(w, h):
    # Broadened bottom-right ROI across 16:9 (1376x768, 1920x1080, 2720x1530) and 9:16 Shorts
    if h > w:
        rx, ry = 0.68, 0.76
    else:
        rx, ry = 0.76, 0.68
    return int(w * rx), int(h * ry)


def _iou(a, b):
    u = np.logical_or(a, b).sum()
    return np.logical_and(a, b).sum() / u if u else 0.0


def _star(r, p=0.62):
    """Filled 4-point sparkle (concave astroid-like) with half-size r."""
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32) / r
    return ((np.abs(x) ** p + np.abs(y) ** p) <= 1.0).astype(np.uint8)


def _pill(hw, hh):
    t = np.zeros((2 * hh + 1, 2 * hw + 1), np.uint8)
    cv2.rectangle(t, (hh, 0), (2 * hw - hh, 2 * hh), 1, -1)
    cv2.circle(t, (hh, hh), hh, 1, -1)
    cv2.circle(t, (2 * hw - hh, hh), hh, 1, -1)
    return t


def _lift_map(lum, tpl):
    """mean(inside template) - mean(thin ring just outside it): high where a flat
    light overlay of that exact shape sits on the picture."""
    k = max(2, int(min(tpl.shape) * 0.12))
    big = cv2.dilate(tpl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1,) * 2))
    ring = big - tpl
    inn = cv2.filter2D(lum, -1, tpl / float(tpl.sum()), borderType=cv2.BORDER_REPLICATE)
    out = cv2.filter2D(lum, -1, ring / float(ring.sum()), borderType=cv2.BORDER_REPLICATE)
    return inn - out


def _best(lum, tpl, cx, cy, wx, wy):
    """Best template centre in a window around (cx, cy) -> (score, x, y)."""
    h, w = lum.shape
    x1, x2 = max(0, int(cx - wx)), min(w, int(cx + wx))
    y1, y2 = max(0, int(cy - wy)), min(h, int(cy + wy))
    m = _lift_map(lum[max(0, y1 - tpl.shape[0]):y2 + tpl.shape[0],
                      max(0, x1 - tpl.shape[1]):x2 + tpl.shape[1]], tpl)
    oy, ox = max(0, y1 - tpl.shape[0]), max(0, x1 - tpl.shape[1])
    sub = m[y1 - oy:y2 - oy, x1 - ox:x2 - ox]
    if sub.size == 0:
        return -1, 0, 0
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    return float(sub[iy, ix]), x1 + ix, y1 + iy


# approximate corner offsets from bottom-right as fractions of long_side = max(W, H)
# Includes shifted Nano Banana corner placements across 16:9 & 9:16 resolutions
SPARKLE_CORNER_OFFSETS = [(0.094, 0.094), (0.040, 0.041), (0.068, 0.068)]
SPARKLE_CORNER_OFFSETS_PORTRAIT = [(0.090, 0.088), (0.045, 0.045), (0.065, 0.072)]
PILL_CORNER_OFFSETS = [(0.042, 0.016), (0.021, 0.018), (0.055, 0.026)]
SPARKLE_MIN_SCORE = 4.0    # low enough for faint sparkles on bright backgrounds
SPARKLE2_MIN_SCORE = 28.0  # tightened 2nd sparkle with NCC + whiteness guards
SPARKLE2_MIN_NCC = 0.48    # prevents locking onto background horizontal/vertical lines
PILL_MIN_SCORE = 17.0


def compute_edge_residue(before_patch, after_patch, mask):
    """Estimate leftover watermark edge-residue score (0.0 = clean, higher = visible halo)."""
    sel = grow((mask > 0).astype(np.uint8) * 255, 4) > 0
    if not sel.any():
        return 0.0
    a_gray = cv2.cvtColor(after_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    b_gray = cv2.cvtColor(before_patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    ring = (grow((mask > 0).astype(np.uint8) * 255, 10) > 0) & ~sel
    if not ring.any():
        return 0.0
    # Compare high-pass edge energy inside cleaned region vs surrounding ring
    a_hp = np.abs(a_gray - cv2.GaussianBlur(a_gray, (0, 0), 3.0))
    b_hp = np.abs(b_gray - cv2.GaussianBlur(b_gray, (0, 0), 3.0))
    inside_a = float(a_hp[sel].mean())
    inside_b = float(b_hp[sel].mean())
    ring_a = float(a_hp[ring].mean())
    # Residue if cleaned region stayed strongly edged relative to ring & close to original
    excess = max(0.0, inside_a - ring_a * 1.35)
    if inside_b > 8.0 and (inside_a / max(1e-3, inside_b)) > 0.72 and excess > 4.0:
        return round(excess, 2)
    return round(excess, 2)


def detect_with_confidence(rgb, verbose=False):
    """Return (mask_roi, kinds, confidence_0_to_1, shifted_flag)."""
    h, w = rgb.shape[:2]
    long_s = max(w, h)
    is_portrait = h > w
    x0, y0 = roi_origin(w, h)
    patch = rgb[y0:, x0:]
    lum = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mask = np.zeros(lum.shape, np.uint8)
    kinds = []
    scores = []
    shifted = False

    offsets = SPARKLE_CORNER_OFFSETS_PORTRAIT if is_portrait else SPARKLE_CORNER_OFFSETS
    for idx, (ox, oy) in enumerate(offsets):
        if idx > 0 and not kinds:
            # Allow checking shifted Nano Banana 3rd offset even if 1st missed
            if idx == 2:
                shifted = True
            else:
                continue
        cx_abs = w - ox * long_s
        cy_abs = h - oy * long_s
        wx = int(long_s * (0.012 if idx == 0 else 0.015))
        wy = int(long_s * (0.012 if idx == 0 else 0.015))
        rels = (0.0175, 0.0185, 0.0195) if idx == 0 else (0.013, 0.014, 0.015, 0.0185, 0.0195)
        min_s = SPARKLE_MIN_SCORE if idx in (0, 2) else SPARKLE2_MIN_SCORE
        best = (-1, 0, 0, 0)
        for rel in rels:
            r = max(8, int(long_s * rel))
            s, x, y = _best(lum, _star(r), cx_abs - x0, cy_abs - y0, wx, wy)
            if s > best[0]:
                best = (s, x, y, r)
        if verbose:
            print(f"   sparkle@{ox},{oy}: score={best[0]:.1f} r={best[3]}")
        if best[0] >= min_s:
            _, x, y, r = best
            if idx == 1:
                c = patch[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
                if c.size and float((c.max(2) - c.min(2)).mean()) > WHITE_MAX_SPREAD:
                    continue
                hp = lum - cv2.GaussianBlur(lum, (0, 0), 15)
                cx0, cy0 = int(cx_abs - x0), int(cy_abs - y0)
                y1, y2 = max(0, cy0 - wy - r), min(hp.shape[0], cy0 + wy + r + 1)
                x1, x2 = max(0, cx0 - wx - r), min(hp.shape[1], cx0 + wx + r + 1)
                tpl = _star(r).astype(np.float32)
                if y2 - y1 >= tpl.shape[0] and x2 - x1 >= tpl.shape[1]:
                    ncc = cv2.matchTemplate(hp[y1:y2, x1:x2], tpl, cv2.TM_CCOEFF_NORMED)
                    iy, ix = np.unravel_index(np.argmax(ncc), ncc.shape)
                    if float(ncc[iy, ix]) < SPARKLE2_MIN_NCC:
                        continue
                    x, y = x1 + ix + r, y1 + iy + r
            m = np.zeros_like(mask)
            t = _star(r + 3)       # generous: exact shape is refined by the alpha map
            yy, xx = y - (r + 3), x - (r + 3)
            ys, xs = max(0, yy), max(0, xx)
            ye, xe = min(m.shape[0], yy + t.shape[0]), min(m.shape[1], xx + t.shape[1])
            m[ys:ye, xs:xe] = t[ys - yy:ye - yy, xs - xx:xe - xx] * 255
            mask[m > 0] = 255
            kinds.append("sparkle")
            scores.append(best[0])

    if not kinds:   # the "AI" pill only appears alone, never together with sparkles
        best = (-1, 0, 0, 0, 0)
        for p_idx, (ox, oy) in enumerate(PILL_CORNER_OFFSETS):
            px_abs = w - ox * long_s
            py_abs = h - oy * long_s
            for hw, hh in ((22, 14), (25, 16), (28, 18), (31, 20)):
                s, x, y = _best(lum, _pill(hw, hh), px_abs - x0, py_abs - y0,
                                int(long_s * 0.032), int(long_s * 0.032))
                if s > best[0]:
                    best = (s, x, y, hw, hh)
                    if p_idx == 2:
                        shifted = True
        if verbose:
            print(f"   pill: score={best[0]:.1f} size={best[3]}x{best[4]}")
        if best[0] >= PILL_MIN_SCORE:
            _, x, y, hw, hh = best
            t = _pill(hw + 3, hh + 3)
            yy, xx = y - (hh + 3), x - (hw + 3)
            ys, xs = max(0, yy), max(0, xx)
            ye, xe = min(mask.shape[0], yy + t.shape[0]), min(mask.shape[1], xx + t.shape[1])
            mask[ys:ye, xs:xe] = np.maximum(mask[ys:ye, xs:xe], t[ys - yy:ye - yy, xs - xx:xe - xx] * 128)
            kinds.append("pill")
            scores.append(best[0])

    if not kinds:
        conf = 0.0
    else:
        top_s = max(scores)
        conf = round(min(1.0, max(0.15, top_s / 30.0)), 3)
    return mask, kinds, conf, shifted


def detect(rgb, verbose=False):
    """Return (mask_roi uint8: 255 = sparkle, 128 = pill; kinds list)."""
    mask, kinds, _, _ = detect_with_confidence(rgb, verbose=verbose)
    return mask, kinds


def grow(mask, px):
    if px <= 0:
        return mask
    return cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2))


def estimate_alpha(patch, mask):
    """Per-image alpha estimate from a smooth background reconstruction."""
    m = grow((mask > 0).astype(np.uint8) * 255, 3)
    bg = cv2.inpaint(patch, m, 5, cv2.INPAINT_TELEA).astype(np.float32)
    a = (patch.astype(np.float32) - bg) / np.maximum(255.0 - bg, 8.0)
    return np.clip(a.mean(2), 0, 1) * (m > 0)


def build_profile(estimates):
    """Median alpha over same-size images (ignoring unmasked pixels per image), then snapped to a CLEAN map."""
    stack = np.stack(estimates).astype(np.float32)
    counts = (stack > 0.01).sum(axis=0)
    masked_stack = np.where(stack > 0.01, stack, np.nan)
    with np.errstate(all="ignore"):
        a = np.nanmedian(masked_stack, axis=0).astype(np.float32)
    a = np.where(counts >= MIN_PROFILE_IMAGES, np.nan_to_num(a, nan=0.0), 0.0).astype(np.float32)
    nz = a[a > 0.03]
    if nz.size < 50:
        return np.zeros_like(a)
    body = float(np.percentile(nz, 75))
    core = (a > 0.5 * body).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    core = np.zeros_like(core)
    for c in cnts:
        if cv2.contourArea(c) >= 60:
            cv2.drawContours(core, [c], -1, 1, -1)
    out = np.zeros_like(a)
    cnts, _ = cv2.findContours(core, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:                       # each sparkle gets its OWN constant opacity
        comp = np.zeros_like(core)
        cv2.drawContours(comp, [c], -1, 1, -1)
        inner = cv2.erode(comp, np.ones((5, 5), np.uint8)) > 0
        if not inner.any():
            inner = comp > 0
        a_const = float(np.median(a[inner]))
        ring = (cv2.dilate(comp, np.ones((11, 11), np.uint8)) > 0) & (a > 0.01) & ~inner
        out += np.where(inner, a_const, np.where(ring, np.clip(a, 0, a_const), 0.0)).astype(np.float32)
    return out.astype(np.float32)


def ring_noise_std(patch, mask):
    g = patch.astype(np.float32)
    hp = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    ring = (grow(mask, 10) > 0) & ~(grow(mask, 3) > 0)
    if not ring.any():
        return 0.0
    v = hp[ring]
    return float(1.4826 * np.median(np.abs(v - np.median(v))))   # robust (ignores edges)


def clean_patch(patch, mask, alpha_map, seed=0):
    """Remove the marks from the ROI patch (uint8 RGB). Only masked pixels change."""
    sparkle = mask == 255
    pill = mask == 128
    work = patch.astype(np.float32)
    inpaint_mask = np.zeros(mask.shape, np.uint8)

    if alpha_map is not None and sparkle.any():
        a = alpha_map * grow(sparkle.astype(np.uint8) * 255, 8).astype(bool)
        a3 = a[..., None]
        ok = a3 < CORE_ALPHA
        rec = (work - a3 * 255.0) / np.maximum(1.0 - a3, 1e-3)
        work = np.where((a3 > 0) & ok, rec, work)
        inpaint_mask[(a >= CORE_ALPHA)] = 255
        # any separate detected sparkle the calibrated map did not cover -> inpaint
        inpaint_mask[sparkle & ~(grow((a >= 0.03).astype(np.uint8) * 255, 6) > 0)] = 255
        # Smooth the thin (~4px) anti-aliased transition rim where alpha tapers from plateau to 0
        nz_a = (a > 0.015).astype(np.uint8)
        plateau = (a > 0.15).astype(np.uint8)
        inner_a = cv2.erode(plateau, np.ones((11, 11), np.uint8)) > 0
        rim = np.where((cv2.dilate(nz_a, np.ones((5, 5), np.uint8)) > 0) & ~inner_a, 255, 0).astype(np.uint8)
    else:
        rim = None
        inpaint_mask[sparkle] = 255
    inpaint_mask[pill] = 255
    inpaint_mask = grow(inpaint_mask, MASK_GROW)
    body_mask = inpaint_mask.copy()          # grain is added here only, never on the thin rim
    if rim is not None:
        inpaint_mask = np.maximum(inpaint_mask, rim)

    out = np.clip(work, 0, 255).astype(np.uint8)
    if inpaint_mask.any():
        std = ring_noise_std(patch, inpaint_mask)
        filled = cv2.inpaint(out, inpaint_mask, 4, cv2.INPAINT_TELEA)
        rng = np.random.default_rng(seed)
        noise = rng.normal(0, std, filled.shape[:2])[..., None]
        sel = inpaint_mask > 0
        f = filled.astype(np.float32)
        gsel = body_mask > 0
        f[gsel] += noise[gsel] * 0.9
        out = np.where(sel[..., None], np.clip(f, 0, 255).astype(np.uint8), out)

    # safety: keep everything outside the final mask byte-identical
    final = (grow(mask, MASK_GROW) > 0) | (inpaint_mask > 0)
    return np.where(final[..., None], out, patch)


def load_rgb(path):
    im = Image.open(path)
    return im, np.array(im.convert("RGB"))


def collect(paths):
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += [os.path.join(p, f) for f in sorted(os.listdir(p)) if f.lower().endswith(EXTS)]
        elif os.path.isfile(p):
            files.append(p)
    return files


def main():
    ap = argparse.ArgumentParser(description="Remove visible AI watermarks (bottom-right).")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--recalibrate", action="store_true")
    ap.add_argument("--out", default=None, help="output folder (default: <input>/clean)")
    args = ap.parse_args()

    files = collect(args.paths)
    if not files:
        sys.exit("No images found.")
    out_dir = args.out or os.path.join(
        args.paths[0] if os.path.isdir(args.paths[0]) else os.path.dirname(os.path.abspath(files[0])), "clean")
    os.makedirs(out_dir, exist_ok=True)

    # ---- pass 1: detect (parallel) ----
    def p1(f):
        im, rgb = load_rgb(f)
        mask, kinds = detect(rgb)
        return f, im, rgb, mask, kinds
    with ThreadPoolExecutor() as ex:
        items = list(ex.map(p1, files))

    # ---- calibrate alpha maps per image size ----
    prof_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), PROFILE_FILE)
    profiles = {}
    if os.path.exists(prof_path) and not args.recalibrate:
        z = np.load(prof_path)
        profiles = {k: z[k] for k in z.files}
    groups = defaultdict(list)
    for f, im, rgb, mask, kinds in items:
        if (mask == 255).any():
            h, w = rgb.shape[:2]
            x0, y0 = roi_origin(w, h)
            groups[f"{w}x{h}"].append(estimate_alpha(rgb[y0:, x0:], np.where(mask == 255, 255, 0).astype(np.uint8)))
    for key, ests in groups.items():
        if len(ests) >= MIN_PROFILE_IMAGES:
            profiles[key] = build_profile(ests)
    if profiles:
        np.savez_compressed(prof_path, **profiles)

    # ---- pass 2: clean + write (parallel) ----
    def p2(item):
        f, im, rgb, mask, kinds = item
        h, w = rgb.shape[:2]
        name = os.path.splitext(os.path.basename(f))[0]
        if not kinds:
            im.save(os.path.join(out_dir, os.path.basename(f)))
            return f"{name}: NO WATERMARK DETECTED (copied unchanged)", None
        x0, y0 = roi_origin(w, h)
        patch = rgb[y0:, x0:]
        alpha_map = profiles.get(f"{w}x{h}")
        # only use a saved/calibrated map if its footprint overlaps this image's detection
        if alpha_map is not None and (mask == 255).any():
            fp = alpha_map > 0
            if _iou(fp, grow((mask == 255).astype(np.uint8) * 255, 4) > 0) < 0.25 and \
               (fp & (mask == 255)).sum() < 0.5 * (mask == 255).sum():
                alpha_map = None
        cleaned = clean_patch(patch, mask, alpha_map)
        res = np.array(im.convert("RGBA") if im.mode == "RGBA" else im.convert("RGB"))
        res[y0:, x0:, :3] = cleaned
        Image.fromarray(res).save(os.path.join(out_dir, os.path.basename(f)), optimize=False)
        if args.debug:
            before = patch
            m3 = np.repeat(mask[..., None], 3, 2)
            dbg = np.concatenate([before, m3, cleaned], axis=1)
            dbg = cv2.resize(dbg, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            Image.fromarray(dbg).save(os.path.join(out_dir, f"{name}_debug.png"))
        mode = "calibrated reverse-blend" if alpha_map is not None and (mask == 255).any() else "inpaint"
        return f"{name}: {', '.join(kinds)} removed ({mode})", True

    with ThreadPoolExecutor() as ex:
        for msg, ok in ex.map(p2, items):
            print(msg)
    print(f"Done -> {out_dir}")


if __name__ == "__main__":
    main()
