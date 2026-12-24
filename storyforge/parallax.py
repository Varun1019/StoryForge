"""Lightweight 2.5D Depth-Parallax Rig (Upgrade #2).

VRAM-safe for 6 GB GPUs:
- Estimates single-channel depth maps cached in ``<tempdir>/sf_work_<slug>/depth/``.
- Uses local ONNX/Torch Depth-Anything-V2-Small or MiDaS-small weights if present.
- Frees GPU memory immediately after depth generation (before Whisper/TTS).
- Gracefully falls back to Eased Ken Burns (returning ``None``) if weights are missing
  or VRAM is insufficient.
"""

from __future__ import annotations

import gc
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from storyforge.vram_guard import (
    build_video_encode_args,
    get_runtime_flags,
    require_gpu,
    unload_gpu_stage,
)

PARALLAX_MODES = ("off", "hero", "all")
HF_DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
HF_DEPTH_BATCH_SIZE = 4

DEFAULT_DEPTH_MODEL_CANDIDATES = (
    Path.home() / ".cache" / "storyforge" / "depth_anything_v2_vits.onnx",
    Path.home() / ".cache" / "storyforge" / "midas_small.onnx",
    Path.home() / ".cache" / "depth" / "depth_anything_v2_vits.onnx",
)


def should_apply_parallax(
    scene: Dict[str, Any],
    index: int,
    mode: str = "hero",
) -> bool:
    """Decide whether a beat should use 2.5D parallax under ``mode`` (off|hero|all)."""
    m = (mode or "hero").strip().lower()
    if m == "off":
        return False
    if scene.get("parallax") is False:
        return False
    if scene.get("parallax") is True:
        return True
    if m == "all":
        return True
    # hero mode: establishing / hero reveal / opening beats
    shot = str(scene.get("shot_type") or "").upper()
    btype = str(scene.get("beat_type") or "").lower()
    if index == 0:
        return True
    if any(k in shot for k in ("WIDE", "ESTABLISH", "HERO", "REVEAL")):
        return True
    if btype in ("establishing", "hero", "reveal", "twist_reveal", "hook"):
        return True
    return False


def _free_gpu_memory() -> None:
    unload_gpu_stage("depth_anything_v2")


def has_hf_depth_model() -> bool:
    """Return True if ``depth-anything/Depth-Anything-V2-Small-hf`` is cached locally."""
    hf_hub = Path.home() / ".cache" / "huggingface" / "hub" / "models--depth-anything--Depth-Anything-V2-Small-hf"
    if not hf_hub.is_dir():
        return False
    return any(hf_hub.rglob("*.safetensors")) or any(hf_hub.rglob("*.bin"))


def find_local_depth_model(explicit_path: Optional[Path] = None) -> Optional[Path]:
    """Return path to a local ONNX depth model if installed, without downloading."""
    env_p = os.environ.get("STORYFORGE_DEPTH_MODEL")
    candidates: List[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if env_p:
        candidates.append(Path(env_p))
    candidates.extend(DEFAULT_DEPTH_MODEL_CANDIDATES)
    for c in candidates:
        if c.is_file() and c.stat().st_size > 1_000_000:
            return c.resolve()
    return None


class ParallaxEngine:
    """Caches depth maps in ``work_depth_dir`` using CUDA FP16 Depth-Anything-V2-Small (batch_size=4)."""

    def __init__(
        self,
        work_depth_dir: Path,
        mode: str = "hero",
        model_path: Optional[Path] = None,
        shift_px: float = 16.0,
        batch_size: int = HF_DEPTH_BATCH_SIZE,
        allow_cpu: Optional[bool] = None,
    ):
        self.work_depth_dir = Path(work_depth_dir)
        self.mode = mode if mode in PARALLAX_MODES else "hero"
        self.model_path = find_local_depth_model(model_path)
        self.hf_available = False if model_path is not None else has_hf_depth_model()
        self.shift_px = float(shift_px)
        self.batch_size = max(1, int(batch_size))
        self.allow_cpu = get_runtime_flags()["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
        self._session = None
        self._hf_model = None
        self._hf_processor = None

    @property
    def available(self) -> bool:
        return self.hf_available or (self.model_path is not None)

    def _load_hf_model(self):
        if self._hf_model is not None and self._hf_processor is not None:
            return self._hf_model, self._hf_processor
        if not self.hf_available:
            return None, None
        require_gpu("depth_anything_v2", allow_cpu=self.allow_cpu, check_vram=False)
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        device = "cpu" if (self.allow_cpu and not torch.cuda.is_available()) else "cuda"
        dtype = torch.float16 if device == "cuda" else torch.float32
        self._hf_processor = AutoImageProcessor.from_pretrained(HF_DEPTH_MODEL_ID, local_files_only=True)
        self._hf_model = AutoModelForDepthEstimation.from_pretrained(
            HF_DEPTH_MODEL_ID,
            local_files_only=True,
            torch_dtype=dtype,
        ).to(device)
        self._hf_model.eval()
        return self._hf_model, self._hf_processor

    def _load_session(self):
        if self._session is not None:
            return self._session
        if self.model_path is None:
            return None
        try:
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"] if self.allow_cpu else ["CUDAExecutionProvider"]
            if not self.allow_cpu and "CUDAExecutionProvider" not in ort.get_available_providers():
                require_gpu("depth_anything_v2_onnx", allow_cpu=False)
                return None
            self._session = ort.InferenceSession(str(self.model_path), providers=providers)
            return self._session
        except Exception as exc:
            print(f"  [!] Parallax ONNX depth model load failed ({exc}).")
            self._session = None
            return None

    def unload(self) -> None:
        """Unload depth estimator and release GPU VRAM immediately."""
        model = self._hf_model
        proc = self._hf_processor
        sess = self._session
        self._hf_model = None
        self._hf_processor = None
        self._session = None
        del model, proc, sess
        unload_gpu_stage("depth_anything_v2")

    def estimate_depth_batch(self, image_paths: List[Path]) -> Dict[Path, Path]:
        """Compute compact 8-bit PNG depth maps in CUDA FP16 batches of ``batch_size=4``."""
        import cv2
        import torch
        from PIL import Image

        self.work_depth_dir.mkdir(parents=True, exist_ok=True)
        results: Dict[Path, Path] = {}
        todo: List[Tuple[Path, Path]] = []
        for p in image_paths:
            ip = Path(p)
            cp = self.work_depth_dir / f"{ip.stem}_depth.png"
            if cp.is_file() and cp.stat().st_size > 100:
                results[ip] = cp
            elif ip.is_file():
                todo.append((ip, cp))
        if not todo:
            return results

        if self.hf_available:
            model, processor = self._load_hf_model()
            if model is not None and processor is not None:
                device = next(model.parameters()).device
                dtype = next(model.parameters()).dtype
                with torch.inference_mode():
                    for start in range(0, len(todo), self.batch_size):
                        batch = todo[start:start + self.batch_size]
                        pil_imgs = []
                        orig_sizes = []
                        valid_pairs = []
                        for ip, cp in batch:
                            try:
                                im = Image.open(ip).convert("RGB")
                                orig_sizes.append((im.height, im.width))
                                pil_imgs.append(im)
                                valid_pairs.append((ip, cp))
                            except Exception:
                                continue
                        if not pil_imgs:
                            continue
                        inputs = processor(images=pil_imgs, return_tensors="pt")
                        pv = inputs["pixel_values"].to(device=device, dtype=dtype, non_blocking=(device.type == "cuda"))
                        pred = model(pixel_values=pv).predicted_depth
                        for i, (ip, cp) in enumerate(valid_pairs):
                            h, w = orig_sizes[i]
                            d = pred[i].float()
                            d = torch.nn.functional.interpolate(
                                d.unsqueeze(0).unsqueeze(0),
                                size=(h, w),
                                mode="bicubic",
                                align_corners=False,
                            ).squeeze()
                            d_np = d.cpu().numpy()
                            dmin, dmax = float(d_np.min()), float(d_np.max())
                            norm_d = (d_np - dmin) / max(1e-6, dmax - dmin)
                            depth_u8 = np.clip(norm_d * 255.0, 0, 255).astype(np.uint8)
                            cv2.imwrite(str(cp), depth_u8)
                            results[ip] = cp
                        del inputs, pv, pred
                return results

        # Fallback: local ONNX model if present
        for ip, _ in todo:
            dp = self.estimate_depth_map(ip)
            if dp is not None:
                results[ip] = dp
        return results

    def estimate_depth_map(self, image_path: Path) -> Optional[Path]:
        """Generate (or reuse cached) single-channel 8-bit depth map PNG."""
        image_path = Path(image_path)
        self.work_depth_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self.work_depth_dir / f"{image_path.stem}_depth.png"
        if cache_path.is_file() and cache_path.stat().st_size > 100:
            return cache_path

        sess = self._load_session()
        if sess is None:
            return None

        try:
            import cv2

            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if bgr is None or bgr.size == 0:
                return None
            h, w = bgr.shape[:2]
            inp_meta = sess.get_inputs()[0]
            inp_name = inp_meta.name
            shape = inp_meta.shape
            in_h = shape[2] if isinstance(shape[2], int) else 518
            in_w = shape[3] if isinstance(shape[3], int) else 518

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (resized - mean) / std
            tensor = np.transpose(norm, (2, 0, 1))[None, ...].astype(np.float32)

            pred = sess.run(None, {inp_name: tensor})[0]
            depth = np.squeeze(pred).astype(np.float32)
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)
            dmin, dmax = float(depth.min()), float(depth.max())
            norm_d = (depth - dmin) / max(1e-6, dmax - dmin)
            depth_u8 = np.clip(norm_d * 255.0, 0, 255).astype(np.uint8)
            cv2.imwrite(str(cache_path), depth_u8)
            return cache_path
        except Exception as exc:
            print(f"  [!] Depth map generation failed for {image_path.name} ({exc}); falling back.")
            return None

    def render_parallax_clip(
        self,
        image_path: Path,
        depth_path: Path,
        out_clip: Path,
        duration: float,
        fps: int = 30,
        width: int = 1920,
        height: int = 1080,
        direction: str = "pan_right",
    ) -> Optional[Path]:
        """Render a subtle foreground/background 2.5D shift clip with edge-safe reflect fill."""
        try:
            import cv2

            bgr = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            dep = cv2.imread(str(depth_path), cv2.IMREAD_GRAYSCALE)
            if bgr is None or dep is None:
                return None

            # Cover-resize image and depth map to target dimensions
            ih, iw = bgr.shape[:2]
            scale = max(width / float(iw), height / float(ih)) * 1.04
            nw, nh = max(width, int(round(iw * scale))), max(height, int(round(ih * scale)))
            bgr = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_CUBIC)
            dep = cv2.resize(dep, (nw, nh), interpolation=cv2.INTER_LINEAR)
            x0, y0 = (nw - width) // 2, (nh - height) // 2
            bgr = bgr[y0:y0 + height, x0:x0 + width]
            dep = dep[y0:y0 + height, x0:x0 + width]

            # Smooth depth to avoid sharp tear artifacts around foreground edges
            dep_f = cv2.GaussianBlur(dep.astype(np.float32) / 255.0, (15, 15), 0)
            dep_centered = dep_f - 0.5  # foreground positive, background negative

            total_frames = max(1, int(round(duration * fps)))
            out_clip.parent.mkdir(parents=True, exist_ok=True)

            grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
            cmd = [
                "ffmpeg", "-y",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", "bgr24",
                "-s", f"{width}x{height}",
                "-r", str(fps),
                "-i", "-",
                *build_video_encode_args(fps=fps, allow_cpu=self.allow_cpu),
                "-an",
                str(out_clip),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            assert proc.stdin is not None

            is_vert = direction in ("tilt_up_rise", "tilt_down_drop")
            sign = -1.0 if direction in ("pan_left", "tilt_up_rise") else 1.0

            for f_idx in range(total_frames):
                p = f_idx / float(max(1, total_frames - 1))
                # Sine ease-in-out centered on 0: -0.5 -> +0.5
                e = 0.5 * (1.0 - np.cos(np.pi * p))
                shift = (e - 0.5) * 2.0 * self.shift_px * sign
                if is_vert:
                    map_x = grid_x
                    map_y = grid_y - dep_centered * shift
                else:
                    map_x = grid_x - dep_centered * shift
                    map_y = grid_y
                warped = cv2.remap(
                    bgr, map_x, map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
                proc.stdin.write(warped.tobytes())

            proc.stdin.close()
            _, stderr = proc.communicate()
            if proc.returncode != 0:
                print(f"  [!] Parallax encode failed: {stderr.decode(errors='ignore')[:200]}")
                return None
            return out_clip
        except Exception as exc:
            print(f"  [!] Parallax render failed ({exc}); falling back to Eased Ken Burns.")
            return None

    def try_render_beat(
        self,
        scene: Dict[str, Any],
        index: int,
        image_path: Path,
        out_clip: Path,
        duration: float,
        fps: int = 30,
        width: int = 1920,
        height: int = 1080,
        direction: str = "pan_right",
    ) -> Optional[Path]:
        """Attempt 2.5D parallax rendering; return ``None`` cleanly to fall back to Ken Burns."""
        if not should_apply_parallax(scene, index, mode=self.mode):
            return None
        if not self.available:
            return None
        depth_path = self.estimate_depth_map(image_path)
        if depth_path is None:
            return None
        return self.render_parallax_clip(
            image_path=image_path,
            depth_path=depth_path,
            out_clip=out_clip,
            duration=duration,
            fps=fps,
            width=width,
            height=height,
            direction=direction,
        )


def batch_generate_depth_maps(
    scenes: List[Dict[str, Any]],
    work_depth_dir: Path,
    mode: str = "hero",
    model_path: Optional[Path] = None,
    batch_size: int = HF_DEPTH_BATCH_SIZE,
    allow_cpu: Optional[bool] = None,
) -> Dict[int, Path]:
    """Pre-compute depth maps in CUDA FP16 batches for eligible beats, then unload VRAM immediately."""
    engine = ParallaxEngine(
        work_depth_dir=work_depth_dir,
        mode=mode,
        model_path=model_path,
        batch_size=batch_size,
        allow_cpu=allow_cpu,
    )
    if mode == "off" or not engine.available:
        return {}
    generated: Dict[int, Path] = {}
    try:
        eligible: List[Tuple[int, Path]] = []
        for idx, sc in enumerate(scenes):
            if not should_apply_parallax(sc, idx, mode=mode):
                continue
            img = sc.get("image_path")
            if img and Path(img).is_file():
                eligible.append((idx, Path(img)))
        if eligible:
            unique_paths = list(dict.fromkeys(p for _, p in eligible))
            depth_map = engine.estimate_depth_batch(unique_paths)
            for idx, p in eligible:
                if p in depth_map:
                    generated[idx] = depth_map[p]
    finally:
        engine.unload()
    return generated
