"""Two-stage pluggable watermark cleaner v2 for StoryForge (Upgrade #8).

Stage 1: Fast Reverse-Alpha pass (`storyforge/wmclean.py`) across multi-res
         16:9 and 9:16 images, keeping pixels outside the watermark ROI byte-identical.
Stage 2: Selective Python LaMa fallback (`flow_clean_v6.py`) ONLY for low-confidence
         detections, shifted badges, or leftover edge-residue frames. Immediately
         unloads LaMa from memory/VRAM when finished.

Rust cleaner remains disabled by default.
Writes a compact summary to ``<work_dir>/clean_report.json`` and stamps ``.cleaned_ok``
inside ``out_dir``.
"""

from __future__ import annotations

import gc
import json
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

from storyforge.flow_clean import list_image_files, write_cleaned_stamp

LOW_CONFIDENCE_THRESHOLD = 0.45
EDGE_RESIDUE_THRESHOLD = 5.0
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}


def _free_vram() -> None:
    from storyforge.vram_guard import unload_gpu_stage

    unload_gpu_stage("watermark_lama")


def _run_selective_lama(
    flagged_src_files: List[Path],
    out_dir: Path,
    work_dir: Optional[Path] = None,
    allow_cpu: Optional[bool] = None,
) -> List[str]:
    """Run ``flow_clean_v6.py`` ONLY on flagged frames, then free GPU/CPU memory immediately."""
    if not flagged_src_files:
        return []
    repo_root = Path(__file__).resolve().parent.parent
    v6_script = repo_root / "flow_clean_v6.py"
    if not v6_script.is_file():
        return []

    # Avoid triggering automatic HuggingFace download when model isn't cached locally
    lama_cache = Path.home() / ".cache" / "flow_clean" / "lama_fp32.onnx"
    if not lama_cache.is_file():
        return []

    from storyforge.vram_guard import get_runtime_flags, require_gpu

    eff_allow_cpu = get_runtime_flags()["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
    if not eff_allow_cpu:
        require_gpu("watermark_lama", allow_cpu=False, check_vram=False)

    stage_out = (Path(work_dir) / "lama_stage") if work_dir else (out_dir / ".lama_stage")
    stage_out.mkdir(parents=True, exist_ok=True)
    processed: List[str] = []
    try:
        cmd = [
            sys.executable,
            str(v6_script),
            *[str(p) for p in flagged_src_files],
            "-o", str(stage_out),
            "--force",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if res.returncode == 0:
            for src in flagged_src_files:
                cand = stage_out / src.name
                if cand.is_file() and cand.stat().st_size > 0:
                    shutil.copy2(cand, out_dir / src.name)
                    processed.append(src.name)
    except Exception as exc:
        if not eff_allow_cpu:
            raise RuntimeError(f"Selective LaMa CUDA fallback failed: {exc}") from exc
        print(f"  [!] Selective LaMa fallback skipped ({exc}); keeping Stage-1 output.")
    finally:
        if stage_out.exists():
            shutil.rmtree(stage_out, ignore_errors=True)
        _free_vram()
    return processed


def _copy_video_passthrough(raw_path: Path, out_path: Path) -> List[str]:
    """Mirror any non-image motion clips (.mp4/.webm/.mov) from raw_dir into out_dir."""
    copied: List[str] = []
    if not raw_path.is_dir():
        return copied
    for p in sorted(raw_path.iterdir()):
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in VIDEO_EXTS:
            shutil.copy2(p, out_path / p.name)
            copied.append(str((out_path / p.name).resolve()))
    return copied


def clean_images(
    raw_dir: str,
    out_dir: str,
    debug: bool = False,
    aspect_ratio: str = "16:9",
    work_dir: Optional[str] = None,
    use_lama_fallback: bool = True,
    allow_cpu: Optional[bool] = None,
) -> Dict[str, Any]:
    """Clean watermarks from all images in ``raw_dir`` and write results to ``out_dir``.

    Returns a compact summary dict with keys:
    ``backend``, ``files``, ``total``, ``stage1_count``, ``lama_fallback_count``,
    ``flagged_frames``, ``debug_sheets``, ``report_path``.
    """
    from storyforge import wmclean

    raw_path = Path(raw_dir).resolve()
    out_path = Path(out_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    work_path = Path(work_dir).resolve() if work_dir else None
    debug_dir = (work_path / "debug") if (debug and work_path) else (out_path if debug else None)
    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    inputs = list_image_files(raw_path)
    video_mirrors = _copy_video_passthrough(raw_path, out_path)

    if not inputs:
        summary = {
            "backend": "wmclean_v2",
            "files": video_mirrors,
            "total": 0,
            "stage1_count": 0,
            "lama_fallback_count": 0,
            "flagged_frames": [],
            "debug_sheets": [],
            "report_path": None,
        }
        write_cleaned_stamp(out_path, backend="wmclean_v2", file_count=len(video_mirrors))
        return summary

    # Load existing calibrated alpha profiles
    prof_path = Path(wmclean.__file__).resolve().parent / wmclean.PROFILE_FILE
    profiles: Dict[str, np.ndarray] = {}
    if prof_path.is_file():
        try:
            with np.load(str(prof_path)) as z:
                profiles = {k: z[k] for k in z.files}
        except Exception:
            profiles = {}

    # Stage 1a: Parallel detect with confidence across all images (bounded threads: 4 default, 2 low-cpu)
    from storyforge.vram_guard import get_ffmpeg_threads

    max_workers = max(1, min(get_ffmpeg_threads(), len(inputs)))

    def _detect_one(f: Path):
        im, rgb = wmclean.load_rgb(str(f))
        mask, kinds, conf, shifted = wmclean.detect_with_confidence(rgb)
        est = None
        key = None
        if (mask == 255).any():
            h, w = rgb.shape[:2]
            x0, y0 = wmclean.roi_origin(w, h)
            est = wmclean.estimate_alpha(
                rgb[y0:, x0:],
                np.where(mask == 255, 255, 0).astype(np.uint8),
            )
            key = f"{w}x{h}"
        return (f, im, rgb, mask, kinds, conf, shifted), key, est

    items = []
    alpha_groups: Dict[str, List[np.ndarray]] = defaultdict(list)
    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            detect_results = list(pool.map(_detect_one, inputs))
    else:
        detect_results = [_detect_one(f) for f in inputs]

    for item, key, est in detect_results:
        items.append(item)
        if key is not None and est is not None:
            alpha_groups[key].append(est)

    # Update size-specific alpha profile if enough images exist
    updated_prof = False
    for key, ests in alpha_groups.items():
        if len(ests) >= wmclean.MIN_PROFILE_IMAGES:
            profiles[key] = wmclean.build_profile(ests)
            updated_prof = True
    if updated_prof and profiles:
        try:
            np.savez_compressed(str(prof_path), **profiles)
        except Exception:
            pass

    # Stage 1b: Parallel ROI-only clean keeping deterministic ordering
    def _clean_one(entry):
        f, im, rgb, mask, kinds, conf, shifted = entry
        h, w = rgb.shape[:2]
        dst = out_path / f.name

        if not kinds:
            shutil.copy2(f, dst)
            return str(dst), True, False, f, None

        x0, y0 = wmclean.roi_origin(w, h)
        patch = rgb[y0:, x0:]
        alpha_map = profiles.get(f"{w}x{h}")
        if alpha_map is not None and (mask == 255).any():
            fp = alpha_map > 0
            if (
                wmclean._iou(fp, wmclean.grow((mask == 255).astype(np.uint8) * 255, 4) > 0) < 0.25
                and (fp & (mask == 255)).sum() < 0.5 * (mask == 255).sum()
            ):
                alpha_map = None

        cleaned_patch = wmclean.clean_patch(patch, mask, alpha_map)
        residue = wmclean.compute_edge_residue(patch, cleaned_patch, mask)

        res = np.array(im.convert("RGBA") if im.mode == "RGBA" else im.convert("RGB"))
        res[y0:, x0:, :3] = cleaned_patch
        Image.fromarray(res).save(str(dst), optimize=False)

        needs_lama = bool(shifted or conf < LOW_CONFIDENCE_THRESHOLD or residue >= EDGE_RESIDUE_THRESHOLD)
        dbg_str = None
        if debug and debug_dir is not None:
            m3 = np.repeat(mask[..., None], 3, axis=2)
            dbg = np.concatenate([patch, m3, cleaned_patch], axis=1)
            dbg = cv2.resize(dbg, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
            dbg_path = debug_dir / f"{f.stem}_debug.png"
            Image.fromarray(dbg).save(str(dbg_path))
            dbg_str = str(dbg_path)
        return str(dst), (not needs_lama), needs_lama, f, dbg_str

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            clean_results = list(pool.map(_clean_one, items))
    else:
        clean_results = [_clean_one(entry) for entry in items]

    cleaned_files: List[str] = []
    flagged_src: List[Path] = []
    flagged_names: List[str] = []
    debug_sheets: List[str] = []
    stage1_clean_count = 0

    for dst_str, is_s1_clean, needs_lama, f, dbg_str in clean_results:
        cleaned_files.append(dst_str)
        if needs_lama:
            flagged_src.append(f)
            flagged_names.append(f.name)
        elif is_s1_clean:
            stage1_clean_count += 1
        if dbg_str is not None:
            debug_sheets.append(dbg_str)

    # Stage 2: Selective Python LaMa fallback ONLY for flagged frames
    lama_done: List[str] = []
    if use_lama_fallback and flagged_src:
        lama_done = _run_selective_lama(flagged_src, out_path, work_dir=work_path, allow_cpu=allow_cpu)

    all_out_files = cleaned_files + video_mirrors
    backend_label = "wmclean_v2+lama" if lama_done else "wmclean_v2"
    write_cleaned_stamp(out_path, backend=backend_label, file_count=len(all_out_files))

    report_path: Optional[str] = None
    summary: Dict[str, Any] = {
        "backend": backend_label,
        "files": all_out_files,
        "total": len(inputs),
        "stage1_count": stage1_clean_count,
        "lama_fallback_count": len(lama_done),
        "flagged_frames": flagged_names,
        "debug_sheets": debug_sheets,
        "report_path": None,
    }
    if work_path is not None:
        work_path.mkdir(parents=True, exist_ok=True)
        rp = work_path / "clean_report.json"
        compact = {
            "backend": backend_label,
            "total": len(inputs),
            "stage1_count": stage1_clean_count,
            "lama_fallback_count": len(lama_done),
            "flagged_frames": flagged_names,
            "debug_count": len(debug_sheets),
        }
        rp.write_text(json.dumps(compact, indent=2), encoding="utf-8")
        report_path = str(rp)
        summary["report_path"] = report_path

    return summary
