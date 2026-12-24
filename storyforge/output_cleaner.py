"""Strict post-render output whitelist cleaner for StoryForge (v4.3.1).

Retained items inside ``output/<slug>/`` after a verified render:
  1. ``<slug>.mp4``                — final compressed video
  2. ``raw_scenes/``               — single copy of original images WITH watermark
  3. ``scenes/``                   — single copy of cleaned images WITHOUT watermark
  4. ``flow_prompts.md``           — single Flow prompts Markdown
  5. ``publish_pack.md``           — single publish Markdown
  6. ONE thumbnail file            — ``thumbnail_recommended.jpg`` (else ``thumbnail_cover.png``)
  7. ``clips/``                    — kept ONLY when ``--export-clips`` was used (compressed MP4s only)

All other files/folders (``audio/``, ``images/``, ``raw_thumb/``, ``temp/``,
``temp_zip_extract/``, ``story_script.json``, ``subtitles.ass``, ``*_compact.mp4``,
``*.tmp``, ``*.bak``, ``<tempdir>/sf_work_<slug>/``, etc.) are deleted ONLY after
``ffprobe`` confirms the final MP4 is valid.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from storyforge.project_layout import WORK_PREFIX, sanitize_slug

ALLOWED_THUMBNAIL_PRIORITY: Tuple[str, ...] = (
    "thumbnail_recommended.jpg",
    "thumbnail_cover.png",
)


class OutputCleanupError(RuntimeError):
    """Raised when post-render output cleanup aborts due to missing/invalid MP4."""


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file() or path.is_symlink():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = Path(root) / fname
            try:
                total += fpath.stat().st_size
            except OSError:
                pass
    return total


def _remove_entry(path: Path, retries: int = 5, delay_s: float = 0.2) -> None:
    """Remove a file or directory tree with brief retries for Windows file locks."""
    if not path.exists() and not path.is_symlink():
        return
    last_err: Optional[OSError] = None
    for attempt in range(max(1, retries)):
        try:
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
            return
        except PermissionError as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(delay_s * (attempt + 1))
    if last_err is not None:
        raise last_err


def verify_final_mp4(
    mp4_path: Path,
    expected_frames: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate final MP4 via ``ffprobe`` before allowing any cleanup.

    Requires file existence, non-zero size, >= 1 video stream, >= 1 audio stream,
    duration > 0, and exact frame match when ``expected_frames`` is provided.
    """
    mp4 = Path(mp4_path)
    if not mp4.is_file() or mp4.stat().st_size <= 0:
        raise OutputCleanupError(f"Cleanup aborted: final MP4 missing or empty: {mp4}")

    try:
        res = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-count_packets",
                "-show_entries", "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_packets",
                "-of", "json",
                str(mp4),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        raise OutputCleanupError(f"Cleanup aborted: ffprobe execution failed for {mp4}: {exc}") from exc

    if res.returncode != 0:
        raise OutputCleanupError(
            f"Cleanup aborted: ffprobe rejected {mp4}: {(res.stderr or '').strip()}"
        )

    try:
        data = json.loads(res.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise OutputCleanupError(f"Cleanup aborted: invalid ffprobe JSON for {mp4}: {exc}") from exc

    streams = data.get("streams") or []
    v_streams = [s for s in streams if s.get("codec_type") == "video"]
    a_streams = [s for s in streams if s.get("codec_type") == "audio"]
    duration = float((data.get("format") or {}).get("duration") or 0.0)

    if not v_streams:
        raise OutputCleanupError(f"Cleanup aborted: no video stream in {mp4}")
    if not a_streams:
        raise OutputCleanupError(f"Cleanup aborted: no audio stream in {mp4}")
    if duration <= 0.0:
        raise OutputCleanupError(f"Cleanup aborted: non-positive duration ({duration}) in {mp4}")

    v0 = v_streams[0]
    raw_packets = v0.get("nb_read_packets")
    frames = int(raw_packets) if raw_packets is not None and str(raw_packets).isdigit() else 0
    if expected_frames is not None and expected_frames > 0 and frames != int(expected_frames):
        raise OutputCleanupError(
            f"Cleanup aborted: frame count mismatch for {mp4} "
            f"(expected {expected_frames}, got {frames})"
        )

    return {
        "path": str(mp4),
        "video_codec": v0.get("codec_name"),
        "audio_codec": a_streams[0].get("codec_name"),
        "width": int(v0.get("width") or 0),
        "height": int(v0.get("height") or 0),
        "duration_s": duration,
        "frames": frames,
        "size_bytes": mp4.stat().st_size,
    }


def _resolve_target_mp4(project_dir: Path, slug: str) -> Tuple[Path, bool]:
    """Return ``(mp4_path, needs_promotion_to_root)`` for flat or ProjectLayout bundles."""
    flat_mp4 = project_dir / f"{slug}.mp4"
    if flat_mp4.is_file():
        return flat_mp4, False

    nested_mp4 = project_dir / "final" / f"{slug}_final.mp4"
    if nested_mp4.is_file():
        return nested_mp4, True

    # Fallback: check single non-compact mp4 matching slug in root/final
    return flat_mp4, False


def _choose_thumbnail(project_dir: Path) -> Optional[str]:
    """Pick the single allowed thumbnail filename in priority order."""
    for name in ALLOWED_THUMBNAIL_PRIORITY:
        if (project_dir / name).is_file():
            return name
    # ProjectLayout fallback before promotion
    if (project_dir / "final" / "thumbnail.png").is_file():
        return "thumbnail_cover.png"
    return None


def _promote_nested_layout(
    project_dir: Path,
    slug: str,
    keep_clips: bool,
    dry_run: bool,
) -> List[str]:
    """Normalize a ``ProjectLayout`` bundle (``final/``, ``01_raw_watermarked/``, ``02_clean/``) to strict root whitelist."""
    moves: List[Tuple[Path, Path]] = []

    nested_mp4 = project_dir / "final" / f"{slug}_final.mp4"
    root_mp4 = project_dir / f"{slug}.mp4"
    if nested_mp4.is_file() and not root_mp4.exists():
        moves.append((nested_mp4, root_mp4))

    raw_src = project_dir / "01_raw_watermarked"
    raw_dst = project_dir / "raw_scenes"
    if raw_src.is_dir() and not raw_dst.exists():
        moves.append((raw_src, raw_dst))

    clean_src = project_dir / "02_clean"
    clean_dst = project_dir / "scenes"
    if clean_src.is_dir() and not clean_dst.exists():
        moves.append((clean_src, clean_dst))

    prompts_txt = project_dir / "script" / "flow_prompts.txt"
    prompts_md = project_dir / "flow_prompts.md"
    if prompts_txt.is_file() and not prompts_md.exists():
        moves.append((prompts_txt, prompts_md))

    thumb_src = project_dir / "final" / "thumbnail.png"
    has_root_thumb = any((project_dir / n).is_file() for n in ALLOWED_THUMBNAIL_PRIORITY)
    if thumb_src.is_file() and not has_root_thumb:
        moves.append((thumb_src, project_dir / "thumbnail_cover.png"))

    if keep_clips:
        clips_src = project_dir / "final" / "clips"
        clips_dst = project_dir / "clips"
        if clips_src.is_dir() and not clips_dst.exists():
            moves.append((clips_src, clips_dst))

    actions: List[str] = []
    for src, dst in moves:
        actions.append(f"move {src.relative_to(project_dir)} -> {dst.name}")
        if not dry_run:
            shutil.move(str(src), str(dst))
    return actions


def clean_project_output(
    project_dir: Path,
    slug: Optional[str] = None,
    *,
    export_clips: Optional[bool] = None,
    keep_intermediates: bool = False,
    dry_run: bool = False,
    expected_frames: Optional[int] = None,
    work_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Enforce strict post-render whitelist on ``output/<slug>/`` after ``ffprobe`` verification."""
    root = Path(project_dir).resolve()
    eff_slug = sanitize_slug(slug or root.name)

    if keep_intermediates:
        return {
            "slug": eff_slug,
            "project_dir": str(root),
            "skipped": True,
            "reason": "keep_intermediates",
            "removed": [],
            "kept": [],
            "promoted": [],
            "before_bytes": 0,
            "after_bytes": 0,
            "freed_bytes": 0,
            "before_mb": 0.0,
            "after_mb": 0.0,
            "freed_mb": 0.0,
        }

    if not root.is_dir():
        raise OutputCleanupError(f"Cleanup aborted: project directory not found: {root}")

    candidate_mp4, is_nested = _resolve_target_mp4(root, eff_slug)
    verif = verify_final_mp4(candidate_mp4, expected_frames=expected_frames)

    # Determine whether clips/ should be retained
    clips_dir_root = root / "clips"
    clips_dir_nested = root / "final" / "clips"
    if export_clips is not None:
        keep_clips = bool(export_clips)
    else:
        check_dir = clips_dir_root if clips_dir_root.is_dir() else clips_dir_nested
        keep_clips = check_dir.is_dir() and any(
            p.is_file() and p.suffix.lower() == ".mp4" and not p.name.endswith("_compact.mp4")
            for p in check_dir.iterdir()
        )

    scratch_dir = Path(work_root or tempfile.gettempdir()).resolve() / f"{WORK_PREFIX}{eff_slug}"
    before_bytes = _dir_size_bytes(root) + (_dir_size_bytes(scratch_dir) if scratch_dir.exists() else 0)

    promoted: List[str] = []
    if is_nested or (root / "01_raw_watermarked").is_dir() or (root / "02_clean").is_dir():
        promoted = _promote_nested_layout(root, eff_slug, keep_clips=keep_clips, dry_run=dry_run)

    chosen_thumb = _choose_thumbnail(root)
    allowed: Set[str] = {
        f"{eff_slug}.mp4",
        "raw_scenes",
        "scenes",
        "flow_prompts.md",
        "publish_pack.md",
    }
    if chosen_thumb:
        allowed.add(chosen_thumb)
    if keep_clips:
        allowed.add("clips")

    # In dry-run mode with nested layout, don't flag promoted sources as deleted
    dry_skip_names: Set[str] = set()
    if dry_run and promoted:
        for p in promoted:
            src_top = p.split()[1].split("/")[0]
            if src_top not in ("final", "script"):
                dry_skip_names.add(src_top)

    removed: List[str] = []
    kept: List[str] = []

    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name in allowed:
            if name == "clips" and entry.is_dir():
                for c_entry in sorted(entry.iterdir(), key=lambda p: p.name):
                    is_valid_clip = (
                        c_entry.is_file()
                        and c_entry.suffix.lower() == ".mp4"
                        and not c_entry.name.endswith("_compact.mp4")
                        and not c_entry.name.endswith((".tmp", ".bak"))
                    )
                    if not is_valid_clip:
                        removed.append(f"clips/{c_entry.name}")
                        if not dry_run:
                            _remove_entry(c_entry)
                if not dry_run and not any(entry.iterdir()):
                    _remove_entry(entry)
                    removed.append("clips/")
                else:
                    kept.append("clips/")
            else:
                kept.append(f"{name}/" if entry.is_dir() else name)
        else:
            if name in dry_skip_names:
                continue
            removed.append(f"{name}/" if entry.is_dir() else name)
            if not dry_run:
                _remove_entry(entry)

    # Also clean OS temp sf_work_<slug>/ scratch dir
    if scratch_dir.exists():
        removed.append(str(scratch_dir))
        if not dry_run:
            try:
                _remove_entry(scratch_dir)
            except OSError:
                shutil.rmtree(scratch_dir, ignore_errors=True)

    if dry_run:
        # Estimate bytes removed without touching disk
        freed_bytes = sum(
            _dir_size_bytes(root / r.rstrip("/"))
            for r in removed
            if not r.startswith("/") and "/" not in r.rstrip("/")
        )
        if scratch_dir.exists():
            freed_bytes += _dir_size_bytes(scratch_dir)
        after_bytes = max(0, before_bytes - freed_bytes)
    else:
        after_bytes = _dir_size_bytes(root) + (_dir_size_bytes(scratch_dir) if scratch_dir.exists() else 0)
        freed_bytes = max(0, before_bytes - after_bytes)

    return {
        "slug": eff_slug,
        "project_dir": str(root),
        "skipped": False,
        "dry_run": dry_run,
        "verified": verif,
        "promoted": promoted,
        "kept": sorted(kept),
        "removed": removed,
        "before_bytes": before_bytes,
        "after_bytes": after_bytes,
        "freed_bytes": freed_bytes,
        "before_mb": round(before_bytes / (1024.0 * 1024.0), 2),
        "after_mb": round(after_bytes / (1024.0 * 1024.0), 2),
        "freed_mb": round(freed_bytes / (1024.0 * 1024.0), 2),
    }
