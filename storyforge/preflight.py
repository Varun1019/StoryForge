"""Strict pre-flight sync, corruption, FPS, and duration validator (Upgrade #9)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v"}
MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS


class PreflightError(RuntimeError):
    """Raised when any strict pre-flight check fails before rendering."""


def _natural_key(path: Path) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", path.name)]


def list_media_files(directory: Path) -> List[Path]:
    """Return naturally sorted non-hidden image/video files in ``directory``."""
    d = Path(directory)
    if not d.is_dir():
        return []
    files = [
        p for p in d.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in MEDIA_EXTS
    ]
    files.sort(key=_natural_key)
    return files


def _extract_index(path: Path) -> Optional[int]:
    m = re.search(r"(\d+)", path.stem)
    return int(m.group(1)) if m else None


def check_one_to_one_counts(
    raw_dir: Path,
    clean_dir: Path,
    script_beats: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Verify exact 1:1 count match across 01_raw_watermarked/, 02_clean/, and script beats."""
    raw_files = list_media_files(raw_dir)
    clean_files = list_media_files(clean_dir)
    n_raw, n_clean, n_beats = len(raw_files), len(clean_files), len(script_beats)

    errors: List[str] = []
    if n_raw != n_clean:
        raw_idx = {_extract_index(p) for p in raw_files} - {None}
        clean_idx = {_extract_index(p) for p in clean_files} - {None}
        missing = sorted(raw_idx - clean_idx)
        extra = sorted(clean_idx - raw_idx)
        errors.append(
            f"Raw vs Clean mismatch: {n_raw} raw vs {n_clean} clean"
            + (f", missing in clean: {missing}" if missing else "")
            + (f", extra in clean: {extra}" if extra else "")
        )
    if n_beats > 0 and n_clean != n_beats:
        clean_idx = {_extract_index(p) for p in clean_files} - {None}
        expected = set(range(1, n_beats + 1))
        if n_clean < n_beats:
            missing = sorted(expected - clean_idx) if clean_idx else list(range(n_clean + 1, n_beats + 1))
            errors.append(f"Clean vs Script mismatch: {n_clean} clean vs {n_beats} beats (missing scene(s): {missing})")
        else:
            extra = sorted(clean_idx - expected) if clean_idx else list(range(n_beats + 1, n_clean + 1))
            errors.append(f"Clean vs Script mismatch: {n_clean} clean vs {n_beats} beats (extra scene(s): {extra})")

    if errors:
        raise PreflightError("Pre-flight 1:1 count check FAILED:\n  - " + "\n  - ".join(errors))

    return {"raw_count": n_raw, "clean_count": n_clean, "beat_count": n_beats}


def validate_image_file(path: Path) -> Tuple[bool, str]:
    """Check image is readable, non-truncated, and not pure black/blank."""
    if not path.is_file() or path.stat().st_size == 0:
        return False, "empty or missing file"
    try:
        import numpy as np
        from PIL import Image

        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32)
        if arr.size == 0:
            return False, "zero-sized image"
        mean_luma = float(arr.mean())
        std_luma = float(arr.std())
        if mean_luma < 1.5 and std_luma < 1.0:
            return False, f"pure-black frame (mean={mean_luma:.2f}, std={std_luma:.2f})"
        if mean_luma > 253.5 and std_luma < 1.0:
            return False, f"pure-white blank frame (mean={mean_luma:.2f}, std={std_luma:.2f})"
        return True, "ok"
    except Exception as exc:
        return False, f"corrupted/unreadable image ({exc})"


def probe_video_stream(path: Path) -> Dict[str, Any]:
    """Return FFprobe metadata for a video file, raising PreflightError on corruption."""
    if not path.is_file() or path.stat().st_size == 0:
        raise PreflightError(f"Empty or missing video file: {path}")
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration",
        "-print_format", "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise PreflightError(f"Corrupted video file {path.name}: {res.stderr.strip()}")
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise PreflightError(f"No video stream found in {path.name}")
    s = streams[0]
    dur = float((data.get("format") or {}).get("duration") or 0.0)
    if dur <= 0.0:
        raise PreflightError(f"Zero/invalid duration video file: {path.name}")
    rfr = s.get("r_frame_rate", "0/1")
    num, den = (rfr.split("/") + ["1"])[:2]
    fps = float(num) / max(1.0, float(den))
    return {
        "codec": s.get("codec_name"),
        "width": int(s.get("width", 0)),
        "height": int(s.get("height", 0)),
        "fps": round(fps, 3),
        "duration": dur,
    }


def validate_clean_media(clean_dir: Path) -> Dict[str, Any]:
    """Validate every image and video clip in ``clean_dir`` is intact and non-blank."""
    files = list_media_files(clean_dir)
    if not files:
        raise PreflightError(f"No media files found in {clean_dir}")

    bad: List[str] = []
    videos: List[Dict[str, Any]] = []
    for f in files:
        if f.suffix.lower() in IMAGE_EXTS:
            ok, reason = validate_image_file(f)
            if not ok:
                bad.append(f"{f.name}: {reason}")
        else:
            try:
                info = probe_video_stream(f)
                info["name"] = f.name
                videos.append(info)
            except PreflightError as exc:
                bad.append(str(exc))

    if bad:
        raise PreflightError("Corrupted/blank media detected:\n  - " + "\n  - ".join(bad))
    return {"checked": len(files), "video_clips": videos}


def normalize_video_to_30fps(
    src_video: Path,
    dst_video: Path,
    width: int = 1920,
    height: int = 1080,
    fps: int = 30,
    quality: Optional[str] = None,
    allow_cpu: Optional[bool] = None,
) -> Path:
    """Normalize a motion clip strictly to ``fps`` (30) and target resolution using h264_nvenc."""
    from storyforge.vram_guard import build_video_encode_args

    dst_video.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"fps={fps}"
    )
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src_video),
        "-vf", vf,
        *build_video_encode_args(quality=quality, fps=fps, allow_cpu=allow_cpu),
        "-an",
        str(dst_video),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return dst_video


def check_audio_timeline_sync(
    voiceover_path: Path,
    aligned_scenes: Sequence[Dict[str, Any]],
    tolerance_s: float = 0.15,
) -> Dict[str, float]:
    """Verify voiceover.wav duration matches summed aligned timeline within ``tolerance_s``."""
    from storyforge.narration import get_audio_duration

    vo_dur = get_audio_duration(Path(voiceover_path))
    timeline_dur = sum(float(s.get("duration") or 0.0) for s in aligned_scenes)
    drift = abs(vo_dur - timeline_dur)
    if drift > tolerance_s:
        raise PreflightError(
            f"Audio/timeline drift detected: voiceover={vo_dur:.3f}s vs "
            f"summed_timeline={timeline_dur:.3f}s (drift={drift:.3f}s > tolerance={tolerance_s:.3f}s)."
        )
    return {"voiceover_s": vo_dur, "timeline_s": timeline_dur, "drift_s": drift}


def run_preflight_checks(
    raw_dir: Path,
    clean_dir: Path,
    script_beats: Sequence[Dict[str, Any]],
    expected_width: int = 1920,
    expected_height: int = 1080,
    expected_fps: int = 30,
    voiceover_path: Optional[Path] = None,
    aligned_scenes: Optional[Sequence[Dict[str, Any]]] = None,
    duration_tolerance_s: float = 0.15,
    normalize_videos_in_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run all pre-flight checks before rendering any video frames."""
    counts = check_one_to_one_counts(Path(raw_dir), Path(clean_dir), script_beats)
    media = validate_clean_media(Path(clean_dir))

    fps_warnings: List[str] = []
    normalized_clips: List[str] = []
    for vinfo in media["video_clips"]:
        needs_norm = (
            abs(vinfo["fps"] - expected_fps) > 0.05
            or vinfo["width"] != expected_width
            or vinfo["height"] != expected_height
        )
        if needs_norm:
            fps_warnings.append(
                f"{vinfo['name']}: {vinfo['width']}x{vinfo['height']}@{vinfo['fps']}fps "
                f"(target {expected_width}x{expected_height}@{expected_fps}fps)"
            )
            if normalize_videos_in_dir is not None:
                src = Path(clean_dir) / vinfo["name"]
                dst = Path(normalize_videos_in_dir) / vinfo["name"]
                normalize_video_to_30fps(src, dst, width=expected_width, height=expected_height, fps=expected_fps)
                normalized_clips.append(str(dst))

    sync_info: Optional[Dict[str, float]] = None
    if voiceover_path is not None and aligned_scenes is not None:
        sync_info = check_audio_timeline_sync(
            voiceover_path=Path(voiceover_path),
            aligned_scenes=aligned_scenes,
            tolerance_s=duration_tolerance_s,
        )

    return {
        "passed": True,
        "counts": counts,
        "media_checked": media["checked"],
        "video_clips_checked": len(media["video_clips"]),
        "fps_warnings": fps_warnings,
        "normalized_clips": normalized_clips,
        "audio_sync": sync_info,
    }
