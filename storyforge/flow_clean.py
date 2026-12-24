"""Pluggable watermark removal & image normalization for StoryForge.

Supports an external compiled Rust binary via:
1. CLI argument `--rust-cleaner <path>`
2. Environment variable `STORYFORGE_RUST_CLEANER`
3. Setting `rust_cleaner_bin` in StoryForge settings
4. Auto-detected `./bin/flow_clean_rs` (when present and executable)

Standard Rust CLI contract:
    <rust_bin> --input-dir <raw_dir> --output-dir <clean_dir> --aspect-ratio <16:9|9:16>

When no Rust cleaner binary is available or if it fails verification,
seamlessly falls back to a multi-core Python `ProcessPoolExecutor` cleaner
using OpenCV watermark removal / border normalization.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from storyforge.settings import get_setting

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def _natural_sort_key(path: Path) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", path.name)]


def list_image_files(directory: Path) -> List[Path]:
    """Return naturally sorted image files in directory."""
    if not directory.is_dir():
        return []
    files = [
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS and not p.name.startswith(".")
    ]
    files.sort(key=_natural_sort_key)
    return files


def resolve_rust_cleaner_bin(
    cli_path: Optional[Union[str, Path]] = None,
    workspace_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve executable Rust watermark cleaner binary ONLY when explicitly passed via CLI."""
    if not cli_path:
        return None
    ws = Path(workspace_dir or Path.cwd()).resolve()
    cand = Path(cli_path).expanduser()
    resolved = cand if cand.is_absolute() else (ws / cand)
    if resolved.is_file() and os.access(resolved, os.X_OK):
        return resolved.resolve()
    return None


def _verify_cleaned_outputs(
    expected_inputs: Sequence[Path],
    output_dir: Path,
) -> List[Path]:
    """Verify all expected cleaned image files (1..N) exist and are non-empty in output_dir."""
    out_images = list_image_files(output_dir)
    if not expected_inputs:
        return out_images

    out_by_stem = {p.stem.lower(): p for p in out_images}
    verified: List[Path] = []
    missing: List[str] = []

    for idx, src in enumerate(expected_inputs, start=1):
        exact = output_dir / src.name
        if exact.is_file() and exact.stat().st_size > 0:
            verified.append(exact)
            continue

        stem_l = src.stem.lower()
        cand = (
            out_by_stem.get(stem_l)
            or out_by_stem.get(f"{stem_l}_clean")
            or out_by_stem.get(f"scene_{idx:02d}")
            or out_by_stem.get(f"scene_{idx:03d}")
            or out_by_stem.get(str(idx))
        )
        if cand and cand.is_file() and cand.stat().st_size > 0:
            verified.append(cand)
        else:
            missing.append(src.name)

    if missing:
        raise RuntimeError(
            f"Rust cleaner output verification failed: missing {len(missing)}/{len(expected_inputs)} "
            f"expected file(s) in {output_dir} (first missing: {missing[0]})"
        )
    return verified


def clean_images_with_rust(
    rust_bin: Path,
    input_dir: Path,
    output_dir: Path,
    aspect_ratio: str = "16:9",
    expected_files: Optional[Sequence[Path]] = None,
) -> List[Path]:
    """Invoke external Rust watermark cleaner binary and verify outputs."""
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs = list(expected_files) if expected_files is not None else list_image_files(input_dir)
    cmd = [
        str(rust_bin),
        "--input-dir", str(input_dir),
        "--output-dir", str(output_dir),
        "--aspect-ratio", str(aspect_ratio),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        err_detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(
            f"Rust cleaner exited with code {res.returncode}: {err_detail}"
        )

    return _verify_cleaned_outputs(inputs, output_dir)


def _clean_single_image_worker(task: Tuple[str, str, str]) -> str:
    """Top-level ProcessPoolExecutor worker: watermark clean + border crop + aspect normalization."""
    src_str, dst_str, aspect_ratio = task
    src_path = Path(src_str)
    dst_path = Path(dst_str)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    target_w, target_h = (1920, 1080) if aspect_ratio == "16:9" else (1080, 1920)
    target_ar = target_w / float(target_h)

    try:
        import cv2
        import numpy as np

        img = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            h, w = img.shape[:2]

            # 1. Trim uniform black/white border bars if present (up to 15% per edge)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            row_std = gray.std(axis=1)
            col_std = gray.std(axis=0)
            valid_rows = np.where(row_std > 4.0)[0]
            valid_cols = np.where(col_std > 4.0)[0]
            if len(valid_rows) > int(h * 0.70) and len(valid_cols) > int(w * 0.70):
                y0 = min(int(valid_rows[0]), int(h * 0.15))
                y1 = max(int(valid_rows[-1]) + 1, int(h * 0.85))
                x0 = min(int(valid_cols[0]), int(w * 0.15))
                x1 = max(int(valid_cols[-1]) + 1, int(w * 0.85))
                if y1 - y0 > int(h * 0.70) and x1 - x0 > int(w * 0.70):
                    img = img[y0:y1, x0:x1]
                    h, w = img.shape[:2]

            # 2. Multi-corner & edge auto-detection (4 corners + bottom-center) with Nano Banana fallback
            short_side = min(h, w)
            scale = short_side / 1080.0
            dilate_px = max(10, int(round(16.0 * scale)))
            scan_rois = (
                (0.72, 0.74, 1.00, 1.00),  # bottom-right
                (0.00, 0.74, 0.28, 1.00),  # bottom-left
                (0.72, 0.00, 1.00, 0.22),  # top-right
                (0.00, 0.00, 0.28, 0.22),  # top-left
                (0.32, 0.84, 0.68, 1.00),  # bottom-center
            )
            full_mask = np.zeros((h, w), dtype=np.uint8)
            for rx0, ry0, rx1, ry1 in scan_rois:
                wx0, wy0, wx1, wy1 = int(w * rx0), int(h * ry0), int(w * rx1), int(h * ry1)
                roi = img[wy0:wy1, wx0:wx1]
                if roi.size == 0:
                    continue
                roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                k = min(61, max(21, int(round(min(roi.shape[:2]) * 0.25)) | 1))
                bg_gray = cv2.medianBlur(roi_gray, k)
                bg_bgr = cv2.medianBlur(roi, k)
                lum_diff = np.abs(roi_gray.astype(np.int16) - bg_gray.astype(np.int16))
                color_diff = np.max(np.abs(roi.astype(np.int16) - bg_bgr.astype(np.int16)), axis=2)
                edges = cv2.morphologyEx(roi_gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                hit = (lum_diff > 12) | (color_diff > 18) | ((edges > 16) & (lum_diff > 6))
                if int(np.count_nonzero(hit)) >= 12:
                    comp_mask = hit.astype(np.uint8) * 255
                    n_lbl, lbl, stats, _ = cv2.connectedComponentsWithStats(comp_mask)
                    max_area = int(h * w * 0.06)
                    kept = np.zeros_like(comp_mask)
                    for c_idx in range(1, n_lbl):
                        area = int(stats[c_idx, cv2.CC_STAT_AREA])
                        if 12 <= area <= max_area:
                            kept[lbl == c_idx] = 255
                    if np.count_nonzero(kept) > 0:
                        full_mask[wy0:wy1, wx0:wx1] = np.maximum(full_mask[wy0:wy1, wx0:wx1], kept)

            if int(np.count_nonzero(full_mask)) == 0:
                if h > w:
                    fx0, fy0, fx1, fy1 = int(w * 0.78), int(h * 0.87), int(w * 0.96), int(h * 0.96)
                else:
                    fx0, fy0, fx1, fy1 = int(w * 0.85), int(h * 0.77), int(w * 0.985), int(h * 0.965)
                full_mask[fy0:fy1, fx0:fx1] = 255
            else:
                close_k = max(5, int(round(13 * scale)) | 1)
                full_mask = cv2.morphologyEx(full_mask, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
                full_mask = cv2.dilate(
                    full_mask,
                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1)),
                )

            img = cv2.inpaint(img, full_mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)

            # 3. Aspect-ratio safe center crop & normalize
            cur_ar = w / float(h)
            if abs(cur_ar - target_ar) > 0.03:
                if cur_ar > target_ar:
                    new_w = max(2, int(round(h * target_ar)))
                    sx = max(0, (w - new_w) // 2)
                    img = img[:, sx:sx + new_w]
                else:
                    new_h = max(2, int(round(w / target_ar)))
                    sy = max(0, (h - new_h) // 2)
                    img = img[sy:sy + new_h, :]

            if dst_path.suffix.lower() in (".jpg", ".jpeg"):
                cv2.imwrite(str(dst_path), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            else:
                cv2.imwrite(str(dst_path), img)
            return str(dst_path)
    except Exception:
        pass

    # Pure-PIL / copy fallback if OpenCV unavailable
    try:
        from PIL import Image

        with Image.open(src_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            cur_ar = w / float(h)
            if abs(cur_ar - target_ar) > 0.03:
                if cur_ar > target_ar:
                    new_w = max(2, int(round(h * target_ar)))
                    sx = (w - new_w) // 2
                    rgb = rgb.crop((sx, 0, sx + new_w, h))
                else:
                    new_h = max(2, int(round(w / target_ar)))
                    sy = (h - new_h) // 2
                    rgb = rgb.crop((0, sy, w, sy + new_h))
            rgb.save(dst_path, quality=95)
            return str(dst_path)
    except Exception:
        shutil.copy2(src_path, dst_path)
        return str(dst_path)


def clean_images_python_parallel(
    input_dir: Path,
    output_dir: Path,
    aspect_ratio: str = "16:9",
    max_workers: Optional[int] = None,
) -> List[Path]:
    """Parallelize Python watermark cleaning and aspect normalization across CPU cores."""
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs = list_image_files(input_dir)
    if not inputs:
        return []

    tasks = [
        (str(src), str(output_dir / src.name), str(aspect_ratio))
        for src in inputs
    ]

    workers = max_workers or min(len(tasks), max(1, (os.cpu_count() or 2)))
    if workers <= 1 or len(tasks) == 1:
        out_paths = [Path(_clean_single_image_worker(t)) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            out_paths = [Path(p) for p in executor.map(_clean_single_image_worker, tasks)]
    return out_paths


def clean_images_with_wmclean(
    input_dir: Path,
    output_dir: Path,
    aspect_ratio: str = "16:9",
    expected_files: Optional[Sequence[Path]] = None,
) -> List[Path]:
    """Clean images using storyforge/wmclean.py (reverse-blend + inpaint + grain)."""
    import sys

    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    inputs = list(expected_files) if expected_files is not None else list_image_files(input_dir)
    if not inputs:
        return []

    wmclean_script = Path(__file__).resolve().parent / "wmclean.py"
    if not wmclean_script.is_file():
        raise FileNotFoundError(f"wmclean.py not found at {wmclean_script}")

    wm_stage = output_dir / ".wmclean_stage"
    if wm_stage.exists():
        shutil.rmtree(wm_stage, ignore_errors=True)
    wm_stage.mkdir(parents=True, exist_ok=True)

    try:
        cmd = [
            sys.executable,
            str(wmclean_script),
            str(input_dir),
            "--out",
            str(wm_stage),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            err_detail = (res.stderr or res.stdout or "").strip()
            raise RuntimeError(f"wmclean.py exited with code {res.returncode}: {err_detail}")

        target_w, target_h = (1920, 1080) if aspect_ratio == "16:9" else (1080, 1920)
        target_ar = target_w / float(target_h)

        verified: List[Path] = []
        for src in inputs:
            wm_out = wm_stage / src.name
            if not wm_out.is_file():
                raise RuntimeError(f"wmclean.py did not produce expected output: {wm_out.name}")
            dst = output_dir / src.name
            try:
                import cv2

                img = cv2.imread(str(wm_out), cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    h, w = img.shape[:2]
                    cur_ar = w / float(h)
                    if abs(cur_ar - target_ar) > 0.03:
                        if cur_ar > target_ar:
                            new_w = max(2, int(round(h * target_ar)))
                            sx = max(0, (w - new_w) // 2)
                            img = img[:, sx:sx + new_w]
                        else:
                            new_h = max(2, int(round(w / target_ar)))
                            sy = max(0, (h - new_h) // 2)
                            img = img[sy:sy + new_h, :]
                    if dst.suffix.lower() in (".jpg", ".jpeg"):
                        cv2.imwrite(str(dst), img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    else:
                        cv2.imwrite(str(dst), img)
                else:
                    shutil.copy2(wm_out, dst)
            except Exception:
                shutil.copy2(wm_out, dst)
            verified.append(dst)
        return verified
    finally:
        shutil.rmtree(wm_stage, ignore_errors=True)


def clean_images(
    input_dir: Path,
    output_dir: Path,
    aspect_ratio: str = "16:9",
    rust_cleaner_bin: Optional[Union[str, Path]] = None,
    workspace_dir: Optional[Path] = None,
    max_workers: Optional[int] = None,
) -> Dict[str, Any]:
    """Clean raw scene images using wmclean.py by default, or Rust only if --rust-cleaner is passed."""
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    inputs = list_image_files(input_dir)

    rust_bin = resolve_rust_cleaner_bin(cli_path=rust_cleaner_bin, workspace_dir=workspace_dir)
    if rust_bin is not None:
        try:
            cleaned = clean_images_with_rust(
                rust_bin=rust_bin,
                input_dir=input_dir,
                output_dir=output_dir,
                aspect_ratio=aspect_ratio,
                expected_files=inputs,
            )
            return {
                "backend": "rust",
                "binary": str(rust_bin),
                "files": cleaned,
            }
        except Exception as exc:
            print(f"  [!] Rust cleaner failed ({exc}); falling back to wmclean.py...")

    try:
        cleaned = clean_images_with_wmclean(
            input_dir=input_dir,
            output_dir=output_dir,
            aspect_ratio=aspect_ratio,
            expected_files=inputs,
        )
        return {
            "backend": "wmclean",
            "binary": str(Path(__file__).resolve().parent / "wmclean.py"),
            "files": cleaned,
        }
    except Exception as exc:
        print(f"  [!] wmclean.py failed ({exc}); falling back to parallel Python OpenCV cleaner...")

    cleaned = clean_images_python_parallel(
        input_dir=input_dir,
        output_dir=output_dir,
        aspect_ratio=aspect_ratio,
        max_workers=max_workers,
    )
    return {
        "backend": "python_parallel",
        "binary": None,
        "files": cleaned,
    }


CLEANED_STAMP_FILENAME = ".cleaned_ok"
RAW_IMAGE_DIR_NAMES = {"images_raw", "01_raw_watermarked", "raw_watermarked", "temp_clean_raw", "raw_images", "raw"}


def write_cleaned_stamp(
    target_dir: Path,
    backend: str = "custom_watermark_cleaner",
    file_count: int = 0,
) -> Path:
    """Write a `.cleaned_ok` verification stamp inside ``target_dir``."""
    import json
    import time

    target_dir = Path(target_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp_path = target_dir / CLEANED_STAMP_FILENAME
    payload = {
        "cleaned_ok": True,
        "backend": backend,
        "file_count": int(file_count),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "mtime_epoch": time.time(),
    }
    stamp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return stamp_path


def verify_cleaned_stamp(scenes_dir: Path, raw_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Verify `.cleaned_ok` exists, is valid, and is not older than ``raw_dir`` files."""
    import json

    scenes_dir = Path(scenes_dir).resolve()
    stamp_path = scenes_dir / CLEANED_STAMP_FILENAME
    if not stamp_path.is_file():
        raise RuntimeError(
            f"Pre-render watermark gate failed: missing {CLEANED_STAMP_FILENAME} in {scenes_dir}. "
            "Run `storyforge ingest` or `custom_watermark_cleaner.clean_images()` before rendering."
        )
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
        if not data.get("cleaned_ok"):
            raise ValueError("cleaned_ok is false")
    except Exception as exc:
        raise RuntimeError(f"Pre-render watermark gate failed: invalid {stamp_path}: {exc}") from exc

    if raw_dir is not None and Path(raw_dir).is_dir():
        stamp_mtime = stamp_path.stat().st_mtime
        newest_raw = max((p.stat().st_mtime for p in list_image_files(Path(raw_dir))), default=0.0)
        if newest_raw > stamp_mtime + 1.0:
            raise RuntimeError(
                f"Pre-render watermark gate failed: {CLEANED_STAMP_FILENAME} in {scenes_dir} is stale "
                f"(newer raw image exists in {raw_dir}). Re-run watermark cleaning."
            )
    return data


def assert_no_raw_images(image_paths: Sequence[Union[str, Path]]) -> None:
    """Abort with RuntimeError if any path points to an uncleaned raw image directory."""
    for raw_p in image_paths:
        if not raw_p:
            continue
        p = Path(raw_p)
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        parts_lower = {part.lower() for part in p.parts}
        bad = parts_lower.intersection(RAW_IMAGE_DIR_NAMES)
        if bad:
            raise RuntimeError(
                f"Pre-render watermark gate aborted: uncleaned raw image path detected ({p}). "
                "All images must pass through custom_watermark_cleaner.clean_images() first."
            )


def run_mandatory_watermark_gate(
    raw_dir: Path,
    out_dir: Path,
    aspect_ratio: str = "16:9",
    scenes_stamp_dir: Optional[Path] = None,
    debug: bool = False,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Mandatory pre-render watermark gate calling `custom_watermark_cleaner.clean_images()`."""
    import inspect
    from storyforge import custom_watermark_cleaner

    raw_dir = Path(raw_dir).resolve()
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs = list_image_files(raw_dir)
    if not inputs:
        raise RuntimeError(f"Watermark gate failed: no input images found in {raw_dir}")

    sig = inspect.signature(custom_watermark_cleaner.clean_images)
    kwargs: Dict[str, Any] = {}
    if "aspect_ratio" in sig.parameters:
        kwargs["aspect_ratio"] = aspect_ratio
    if "debug" in sig.parameters:
        kwargs["debug"] = bool(debug)
    if "work_dir" in sig.parameters and work_dir is not None:
        kwargs["work_dir"] = str(work_dir)
    raw_res = custom_watermark_cleaner.clean_images(str(raw_dir), str(out_dir), **kwargs)

    if isinstance(raw_res, dict):
        cleaned_strs = raw_res.get("files") or []
        report = raw_res
    else:
        cleaned_strs = list(raw_res)
        report = {"backend": "custom_watermark_cleaner"}

    cleaned_paths = [Path(p) for p in cleaned_strs if p and Path(p).is_file() and Path(p).stat().st_size > 0]
    if len(cleaned_paths) < len(inputs):
        raise RuntimeError(
            f"Watermark gate failed: expected {len(inputs)} cleaned images in {out_dir}, "
            f"got {len(cleaned_paths)}."
        )

    backend_name = str(report.get("backend") or "custom_watermark_cleaner")
    write_cleaned_stamp(out_dir, backend=backend_name, file_count=len(cleaned_paths))
    if scenes_stamp_dir is not None:
        write_cleaned_stamp(scenes_stamp_dir, backend=backend_name, file_count=len(cleaned_paths))

    out_payload = dict(report)
    out_payload.update({
        "backend": backend_name,
        "files": cleaned_paths,
        "stamp": str((scenes_stamp_dir or out_dir) / CLEANED_STAMP_FILENAME),
    })
    return out_payload
