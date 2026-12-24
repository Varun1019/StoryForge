"""Fused Triton CUDA kernels for StoryForge RTX 3050 6 GB compositor.

Replaces multi-pass PyTorch intermediate RGB tensors (~57 ms/frame) with a single
fused pass over VRAM (~1.2 ms/frame, 800+ FPS GPU headroom):
- Sub-pixel bilinear Ken Burns warp + optional 2.5D depth-parallax
- Mood color grading (gain, bias, contrast, saturation, brightness)
- Procedural atmosphere (rain, dust, fog, flicker_warm, sparks_ambient, paper_grain)
- Kinetic FX (impact_flash, vignette_pulse, flicker) & transitions (dip_to_black, crossfade, flash_frame)
- Vectorized BT.709 limited/TV-range RGB -> packed uint8 NV12 output
- Tight-ROI RGBA sprite alpha-compositing directly onto packed uint8 NV12
"""

from __future__ import annotations

import os

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None  # type: ignore
    tl = None  # type: ignore
    HAS_TRITON = False

TRITON_AVAILABLE = HAS_TRITON


if HAS_TRITON:

    @triton.jit
    def fused_render_nv12_kernel(
        src_ptr,        # (H_src, W_src, 3) uint8
        out_ptr,        # (B, H + H//2, W) uint8
        params_ptr,     # (B, 12) float32:
                        #   0: inv_z, 1: sx, 2: sy, 3: fade_mul,
                        #   4: flash_alpha, 5: flash_r, 6: flash_g, 7: flash_b,
        #   8: extra_bright (flicker/impact), 9: extra_contrast (impact/speed_lines),
        #   10: parallax_shift_norm, 11: alert_border_alpha,
        #   12: hblur_weight (0=off, 0.45=speed_lines, 1.0=whip_pan), 13: hblur_step_px,
        #   14: rgb_split_px (0=off)
        depth_ptr,      # (H, W) float32 or dummy
        tex_ptr,        # (H_tex, W_tex) float16 or dummy (rain/grain/paper/sparks)
        tex_off_ptr,    # (B, 2) int32: oy, ox per frame
        H_src: tl.constexpr,
        W_src: tl.constexpr,
        H: tl.constexpr,
        W: tl.constexpr,
        H_tex: tl.constexpr,
        W_tex: tl.constexpr,
        gr: tl.float32,
        gg: tl.float32,
        gb: tl.float32,
        br: tl.float32,
        bg: tl.float32,
        bb: tl.float32,
        contrast: tl.float32,
        sat: tl.float32,
        bright: tl.float32,
        vig_strength: tl.float32,
        ATMOS_MODE: tl.constexpr,      # 0=none, 1=rain, 2=dust, 3=fog, 4=flicker_warm, 5=sparks, 6=paper_grain
        HAS_DEPTH: tl.constexpr,
        PARALLAX_VERT: tl.constexpr,
        BORDER_PX: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Render 2x2 pixel tiles across batch B directly from uint8 RGB source to uint8 NV12 (BT.709 TV)."""
        pid_x = tl.program_id(0)
        pid_y = tl.program_id(1)
        pid_b = tl.program_id(2)

        y2 = pid_y * 2
        x2 = (pid_x * BLOCK_W + tl.arange(0, BLOCK_W)) * 2
        mask = x2 < W

        pb = pid_b * 15
        inv_z = tl.load(params_ptr + pb + 0)
        sx = tl.load(params_ptr + pb + 1)
        sy = tl.load(params_ptr + pb + 2)
        fade = tl.load(params_ptr + pb + 3)
        flash_a = tl.load(params_ptr + pb + 4)
        flash_r = tl.load(params_ptr + pb + 5)
        flash_g = tl.load(params_ptr + pb + 6)
        flash_b = tl.load(params_ptr + pb + 7)
        ex_bright = tl.load(params_ptr + pb + 8)
        ex_contrast = tl.load(params_ptr + pb + 9)
        p_shift = tl.load(params_ptr + pb + 10)
        alert_a = tl.load(params_ptr + pb + 11)
        hblur_w = tl.load(params_ptr + pb + 12)
        hblur_step = tl.load(params_ptr + pb + 13)
        split_px = tl.load(params_ptr + pb + 14)

        oy = tl.load(tex_off_ptr + pid_b * 2 + 0)
        ox = tl.load(tex_off_ptr + pid_b * 2 + 1)

        inv_w = 2.0 / W
        inv_h = 2.0 / H
        half_ws = 0.5 * W_src
        half_hs = 0.5 * H_src
        eff_c = contrast * ex_contrast

        u_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        v_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        frame_off = pid_b * (H + H // 2) * W

        for dy in tl.static_range(2):
            yy = y2 + dy
            ny = (yy + 0.5) * inv_h - 1.0
            y_out_base = frame_off + yy * W

            for dx in tl.static_range(2):
                xx = x2 + dx
                nx = (xx + 0.5) * inv_w - 1.0

                gx = nx * inv_z + sx
                gy = ny * inv_z + sy
                if HAS_DEPTH:
                    d_val = tl.load(depth_ptr + yy * W + xx, mask=mask, other=0.0)
                    if PARALLAX_VERT:
                        gy = gy - d_val * p_shift
                    else:
                        gx = gx - d_val * p_shift

                sx_px = tl.clamp((gx + 1.0) * half_ws - 0.5, 0.0, W_src - 1.001)
                sy_px = tl.clamp((gy + 1.0) * half_hs - 0.5, 0.0, H_src - 1.001)
                ix0 = sx_px.to(tl.int32)
                iy0 = sy_px.to(tl.int32)
                fx = sx_px - ix0
                fy = sy_px - iy0

                w00 = (1.0 - fx) * (1.0 - fy)
                w01 = fx * (1.0 - fy)
                w10 = (1.0 - fx) * fy
                w11 = fx * fy

                idx00 = (iy0 * W_src + ix0) * 3
                idx01 = idx00 + 3
                idx10 = idx00 + W_src * 3
                idx11 = idx10 + 3

                r = (
                    tl.load(src_ptr + idx00 + 0, mask=mask, other=0).to(tl.float32) * w00
                    + tl.load(src_ptr + idx01 + 0, mask=mask, other=0).to(tl.float32) * w01
                    + tl.load(src_ptr + idx10 + 0, mask=mask, other=0).to(tl.float32) * w10
                    + tl.load(src_ptr + idx11 + 0, mask=mask, other=0).to(tl.float32) * w11
                ) * (1.0 / 255.0)
                g = (
                    tl.load(src_ptr + idx00 + 1, mask=mask, other=0).to(tl.float32) * w00
                    + tl.load(src_ptr + idx01 + 1, mask=mask, other=0).to(tl.float32) * w01
                    + tl.load(src_ptr + idx10 + 1, mask=mask, other=0).to(tl.float32) * w10
                    + tl.load(src_ptr + idx11 + 1, mask=mask, other=0).to(tl.float32) * w11
                ) * (1.0 / 255.0)
                bl = (
                    tl.load(src_ptr + idx00 + 2, mask=mask, other=0).to(tl.float32) * w00
                    + tl.load(src_ptr + idx01 + 2, mask=mask, other=0).to(tl.float32) * w01
                    + tl.load(src_ptr + idx10 + 2, mask=mask, other=0).to(tl.float32) * w10
                    + tl.load(src_ptr + idx11 + 2, mask=mask, other=0).to(tl.float32) * w11
                ) * (1.0 / 255.0)

                # Optional fused horizontal motion blur (speed_lines / whip_pan)
                if hblur_w > 0.0:
                    sx_l = tl.clamp(sx_px - hblur_step, 0.0, W_src - 1.001).to(tl.int32)
                    sx_r = tl.clamp(sx_px + hblur_step, 0.0, W_src - 1.001).to(tl.int32)
                    il = (iy0 * W_src + sx_l) * 3
                    ir = (iy0 * W_src + sx_r) * 3
                    mr = (tl.load(src_ptr + il + 0, mask=mask, other=0).to(tl.float32) + tl.load(src_ptr + ir + 0, mask=mask, other=0).to(tl.float32)) * (0.5 / 255.0)
                    mg = (tl.load(src_ptr + il + 1, mask=mask, other=0).to(tl.float32) + tl.load(src_ptr + ir + 1, mask=mask, other=0).to(tl.float32)) * (0.5 / 255.0)
                    mb = (tl.load(src_ptr + il + 2, mask=mask, other=0).to(tl.float32) + tl.load(src_ptr + ir + 2, mask=mask, other=0).to(tl.float32)) * (0.5 / 255.0)
                    r = r * (1.0 - hblur_w) + mr * hblur_w
                    g = g * (1.0 - hblur_w) + mg * hblur_w
                    bl = bl * (1.0 - hblur_w) + mb * hblur_w

                # Optional fused RGB split (chromatic aberration)
                if split_px > 0.0:
                    xr_i = tl.clamp(sx_px + split_px, 0.0, W_src - 1.001).to(tl.int32)
                    xb_i = tl.clamp(sx_px - split_px, 0.0, W_src - 1.001).to(tl.int32)
                    r = tl.load(src_ptr + (iy0 * W_src + xr_i) * 3 + 0, mask=mask, other=0).to(tl.float32) * (1.0 / 255.0)
                    bl = tl.load(src_ptr + (iy0 * W_src + xb_i) * 3 + 2, mask=mask, other=0).to(tl.float32) * (1.0 / 255.0)

                # Grade + impact/flicker brightness/contrast
                r = (r * gr + br - 0.5) * eff_c + 0.5 + bright + ex_bright
                g = (g * gg + bg - 0.5) * eff_c + 0.5 + bright + ex_bright
                bl = (bl * gb + bb - 0.5) * eff_c + 0.5 + bright + ex_bright
                luma = 0.299 * r + 0.587 * g + 0.114 * bl
                r = luma + (r - luma) * sat
                g = luma + (g - luma) * sat
                bl = luma + (bl - luma) * sat

                # Atmosphere (fused, zero extra VRAM passes!)
                if ATMOS_MODE == 1:  # rain
                    vm = 0.88 + 0.12 * tl.clamp(1.0 - 0.24 * (nx * nx + ny * ny), 0.35, 1.0)
                    tex_v = tl.load(tex_ptr + (yy + oy) * W_tex + (xx + ox), mask=mask, other=0.0).to(tl.float32)
                    r = r * vm + tex_v
                    g = g * vm + tex_v
                    bl = bl * vm + tex_v
                elif ATMOS_MODE == 2:  # dust
                    vm = 0.90 + 0.10 * tl.clamp(1.0 - 0.24 * (nx * nx + ny * ny), 0.35, 1.0)
                    tex_v = tl.load(tex_ptr + (yy + oy) * W_tex + (xx + ox), mask=mask, other=0.0).to(tl.float32)
                    r = r * vm + tex_v
                    g = g * vm + tex_v
                    bl = bl * vm + tex_v
                elif ATMOS_MODE == 3:  # fog
                    r = (r - 0.5) * 0.90 + 0.54
                    g = (g - 0.5) * 0.90 + 0.54
                    bl = (bl - 0.5) * 0.90 + 0.54
                    l2 = 0.299 * r + 0.587 * g + 0.114 * bl
                    vm = 0.86 + 0.14 * tl.clamp(1.0 - 0.24 * (nx * nx + ny * ny), 0.35, 1.0)
                    r = (l2 + (r - l2) * 0.84) * vm
                    g = (l2 + (g - l2) * 0.84) * vm
                    bl = (l2 + (bl - l2) * 0.84) * vm
                elif ATMOS_MODE == 4:  # flicker_warm
                    r = r * 1.05
                    g = g * 1.01
                    bl = bl * 0.95
                elif ATMOS_MODE == 5:  # sparks_ambient
                    vm = 0.88 + 0.12 * tl.clamp(1.0 - 0.24 * (nx * nx + ny * ny), 0.35, 1.0)
                    tex_v = tl.load(tex_ptr + (yy + oy) * W_tex + (xx + ox), mask=mask, other=0.0).to(tl.float32)
                    r = r * (1.04 * vm) + tex_v
                    g = g * (1.01 * vm) + tex_v * 0.72
                    bl = bl * (0.96 * vm) + tex_v * 0.25
                elif ATMOS_MODE == 6:  # paper_grain
                    l2 = 0.299 * r + 0.587 * g + 0.114 * bl
                    tex_v = tl.load(tex_ptr + (yy + oy) * W_tex + (xx + ox), mask=mask, other=0.0).to(tl.float32)
                    r = l2 + (r - l2) * 0.92 + tex_v
                    g = l2 + (g - l2) * 0.92 + tex_v
                    bl = l2 + (bl - l2) * 0.92 + tex_v

                # Alert pulsing red border (vignette_pulse)
                if BORDER_PX > 0:
                    in_border = (yy < BORDER_PX) | (yy >= H - BORDER_PX) | (xx < BORDER_PX) | (xx >= W - BORDER_PX)
                    ba = tl.where(in_border, alert_a, 0.0)
                    r = r * (1.0 - ba) + 1.0 * ba
                    g = g * (1.0 - ba) + 0.08 * ba
                    bl = bl * (1.0 - ba) + 0.08 * ba

                # Transition fade & flash
                vig = tl.clamp(1.0 - vig_strength * (nx * nx + ny * ny), 0.35, 1.0) * fade
                r = r * vig
                g = g * vig
                bl = bl * vig
                r = tl.clamp(r * (1.0 - flash_a) + flash_r * flash_a, 0.0, 1.0)
                g = tl.clamp(g * (1.0 - flash_a) + flash_g * flash_a, 0.0, 1.0)
                bl = tl.clamp(bl * (1.0 - flash_a) + flash_b * flash_a, 0.0, 1.0)

                y_val = tl.clamp(16.5 + 46.5594 * r + 156.6288 * g + 15.8118 * bl, 0.0, 255.0).to(tl.uint8)
                tl.store(out_ptr + y_out_base + xx, y_val, mask=mask)

                u_acc += r * -25.6641 + g * -86.3359 + bl * 112.0
                v_acc += r * 112.0 + g * -101.7303 + bl * -10.2697

        u_val = tl.clamp(128.5 + u_acc * 0.25, 0.0, 255.0).to(tl.uint8)
        v_val = tl.clamp(128.5 + v_acc * 0.25, 0.0, 255.0).to(tl.uint8)
        uv_off = frame_off + H * W + pid_y * W + x2
        tl.store(out_ptr + uv_off + 0, u_val, mask=mask)
        tl.store(out_ptr + uv_off + 1, v_val, mask=mask)


    @triton.jit
    def composite_overlay_nv12_kernel(
        nv12_ptr,       # (B, H + H//2, W) uint8 (updated in place on tight sprite ROI!)
        spr_ptr,        # (sh, sw, 4) uint8 RGBA
        frame_idxs_ptr, # (K,) int32 batch indices where sprite is visible
        muls_ptr,       # (K,) float32 alpha multipliers (for fade in/out)
        H: tl.constexpr,
        W: tl.constexpr,
        X0: tl.constexpr,
        Y0: tl.constexpr,
        SW: tl.constexpr,
        SH: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Alpha-composite a tight RGBA sprite directly onto packed uint8 NV12 (BT.709 TV)."""
        pid_x = tl.program_id(0)
        pid_y = tl.program_id(1)
        pid_k = tl.program_id(2)

        b_idx = tl.load(frame_idxs_ptr + pid_k)
        mul = tl.load(muls_ptr + pid_k)

        ry2 = pid_y * 2
        rx2 = (pid_x * BLOCK_W + tl.arange(0, BLOCK_W)) * 2
        # Clamp within even bounds of sprite
        mask = rx2 < SW
        fy_base = Y0 + ry2
        fx_base = X0 + rx2
        frame_off = b_idx * (H + H // 2) * W

        u_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        v_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
        a_acc = tl.zeros((BLOCK_W,), dtype=tl.float32)

        for dy in tl.static_range(2):
            sy = ry2 + dy
            fy = fy_base + dy
            in_y = (sy < SH) & (fy < H)
            for dx in tl.static_range(2):
                sx = rx2 + dx
                fx = fx_base + dx
                m = mask & in_y & (sx < SW) & (fx < W)
                s_idx = (sy * SW + sx) * 4
                sr = tl.load(spr_ptr + s_idx + 0, mask=m, other=0).to(tl.float32) * (1.0 / 255.0)
                sg = tl.load(spr_ptr + s_idx + 1, mask=m, other=0).to(tl.float32) * (1.0 / 255.0)
                sb = tl.load(spr_ptr + s_idx + 2, mask=m, other=0).to(tl.float32) * (1.0 / 255.0)
                sa = tl.load(spr_ptr + s_idx + 3, mask=m, other=0).to(tl.float32) * (mul / 255.0)

                y_pos = frame_off + fy * W + fx
                dst_y = tl.load(nv12_ptr + y_pos, mask=m, other=16).to(tl.float32)
                src_y = 16.0 + 46.5594 * sr + 156.6288 * sg + 15.8118 * sb
                out_y = tl.clamp(dst_y * (1.0 - sa) + src_y * sa + 0.5, 0.0, 255.0).to(tl.uint8)
                tl.store(nv12_ptr + y_pos, out_y, mask=m)

                u_acc += (128.0 - 25.6641 * sr - 86.3359 * sg + 112.0 * sb) * sa
                v_acc += (128.0 + 112.0 * sr - 101.7303 * sg - 10.2697 * sb) * sa
                a_acc += sa

        # Blend UV plane once per 2x2 cell
        uv_y = fy_base // 2
        uv_x = (fx_base // 2) * 2
        m_uv = mask & (uv_y < (H // 2)) & (uv_x + 1 < W) & (a_acc > 0.001)
        avg_a = a_acc * 0.25
        src_u = u_acc / tl.maximum(a_acc, 1e-4)
        src_v = v_acc / tl.maximum(a_acc, 1e-4)
        uv_pos = frame_off + H * W + uv_y * W + uv_x
        dst_u = tl.load(nv12_ptr + uv_pos + 0, mask=m_uv, other=128).to(tl.float32)
        dst_v = tl.load(nv12_ptr + uv_pos + 1, mask=m_uv, other=128).to(tl.float32)
        out_u = tl.clamp(dst_u * (1.0 - avg_a) + src_u * avg_a + 0.5, 0.0, 255.0).to(tl.uint8)
        out_v = tl.clamp(dst_v * (1.0 - avg_a) + src_v * avg_a + 0.5, 0.0, 255.0).to(tl.uint8)
        tl.store(nv12_ptr + uv_pos + 0, out_u, mask=m_uv)
        tl.store(nv12_ptr + uv_pos + 1, out_v, mask=m_uv)
