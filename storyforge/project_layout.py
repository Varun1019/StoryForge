"""Clean output folder layout and temporary work directory hygiene for StoryForge.

Retained layout per project:
    output/<project_slug>/
    ├── 01_raw_watermarked/        # Untouched incoming Flow images/clips (001..N)
    ├── 02_clean/                  # Watermark-removed images/clips (1:1 mirror)
    ├── script/
    │   ├── story_script.json      # Beats with dual text, camera, fx, hud, sfx, etc.
    │   ├── flow_prompts.txt       # Numbered 1..N prompts + bright-theme thumbnail prompt
    │   └── voiceover.wav          # Final mastered narration track
    ├── final/
    │   ├── <project_slug>_final.mp4
    │   ├── thumbnail.png          # Bright-theme thumbnail/cover
    │   └── clips/                 # Exported 16:9 FB/IG cliffhanger clips
    └── publish_pack.md            # Titles, SEO description, chapters, hashtags, clip cmds

All intermediate scratch files live under ``<tempdir>/sf_work_<project_slug>/`` and are
automatically deleted after a verified render completes unless ``--keep-temp`` is passed.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional, Union

RAW_DIR_NAME = "01_raw_watermarked"
CLEAN_DIR_NAME = "02_clean"
SCRIPT_DIR_NAME = "script"
FINAL_DIR_NAME = "final"
CLIPS_DIR_NAME = "clips"
WORK_PREFIX = "sf_work_"


def sanitize_slug(slug: str) -> str:
    """Normalize project slug for filesystem and ``<tempdir>/sf_work_<slug>/`` safety."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", (slug or "project").strip()).strip("._-")
    return cleaned or "project"


class ProjectLayout:
    """Manages clean per-project output layout and isolated ``<tempdir>/sf_work_*`` scratch space."""

    def __init__(
        self,
        slug: str,
        workspace_dir: Optional[Union[str, Path]] = None,
        bundle_dir: Optional[Union[str, Path]] = None,
        work_root: Optional[Union[str, Path]] = None,
    ):
        self.workspace_dir = Path(workspace_dir or Path.cwd()).resolve()
        if bundle_dir is not None:
            self.root = Path(bundle_dir).resolve()
            self.slug = sanitize_slug(slug or self.root.name)
        else:
            self.slug = sanitize_slug(slug)
            self.root = (self.workspace_dir / "output" / self.slug).resolve()

        self.work_root = Path(work_root or tempfile.gettempdir()).resolve()
        self.work_dir = self.work_root / f"{WORK_PREFIX}{self.slug}"

    # --- Retained layout paths ---
    @property
    def raw_dir(self) -> Path:
        return self.root / RAW_DIR_NAME

    @property
    def clean_dir(self) -> Path:
        return self.root / CLEAN_DIR_NAME

    @property
    def script_dir(self) -> Path:
        return self.root / SCRIPT_DIR_NAME

    @property
    def script_json(self) -> Path:
        return self.script_dir / "story_script.json"

    @property
    def flow_prompts_txt(self) -> Path:
        return self.script_dir / "flow_prompts.txt"

    @property
    def voiceover_wav(self) -> Path:
        return self.script_dir / "voiceover.wav"

    @property
    def final_dir(self) -> Path:
        return self.root / FINAL_DIR_NAME

    @property
    def final_mp4(self) -> Path:
        return self.final_dir / f"{self.slug}_final.mp4"

    @property
    def thumbnail_png(self) -> Path:
        return self.final_dir / "thumbnail.png"

    @property
    def clips_dir(self) -> Path:
        return self.final_dir / CLIPS_DIR_NAME

    @property
    def final_srt(self) -> Path:
        return self.final_dir / f"{self.slug}.srt"

    @property
    def publish_pack_md(self) -> Path:
        return self.root / "publish_pack.md"

    # --- Scratch <tempdir>/sf_work_<slug>/ paths ---
    @property
    def work_frames_dir(self) -> Path:
        return self.work_dir / "frames"

    @property
    def work_depth_dir(self) -> Path:
        return self.work_dir / "depth"

    @property
    def work_render_dir(self) -> Path:
        return self.work_dir / "render"

    @property
    def work_tts_dir(self) -> Path:
        return self.work_dir / "tts"

    @property
    def work_whisper_dir(self) -> Path:
        return self.work_dir / "whisper"

    @property
    def work_debug_dir(self) -> Path:
        return self.work_dir / "debug"

    @property
    def clean_report_json(self) -> Path:
        return self.work_dir / "clean_report.json"

    def ensure_dirs(self, include_clips: bool = False, include_debug: bool = False) -> "ProjectLayout":
        """Create retained project folders and scratch subdirectories."""
        for p in (self.raw_dir, self.clean_dir, self.script_dir, self.final_dir):
            p.mkdir(parents=True, exist_ok=True)
        if include_clips:
            self.clips_dir.mkdir(parents=True, exist_ok=True)
        for wp in (
            self.work_frames_dir,
            self.work_depth_dir,
            self.work_render_dir,
            self.work_tts_dir,
            self.work_whisper_dir,
        ):
            wp.mkdir(parents=True, exist_ok=True)
        if include_debug:
            self.work_debug_dir.mkdir(parents=True, exist_ok=True)
        return self

    def cleanup_work_dir(self, keep_temp: bool = False) -> bool:
        """Delete ``<tempdir>/sf_work_<slug>/`` unless ``keep_temp`` is True. Returns True if deleted."""
        if keep_temp:
            return False
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)
            return not self.work_dir.exists()
        return True

    def resolve_script_json(self) -> Optional[Path]:
        """Find story_script.json preferring the clean ``script/`` layout, then legacy root."""
        for cand in (
            self.script_json,
            self.root / "story_script.json",
            self.root / "storyboard_beats.json",
        ):
            if cand.is_file():
                return cand
        return None

    def resolve_clean_dir(self) -> Path:
        """Prefer ``02_clean/`` when present; fall back to legacy ``scenes/`` or ``images/``."""
        if self.clean_dir.is_dir() and any(self.clean_dir.iterdir()):
            return self.clean_dir
        for legacy in ("scenes", "images"):
            cand = self.root / legacy
            if cand.is_dir():
                return cand
        return self.clean_dir

    def resolve_final_mp4(self) -> Optional[Path]:
        """Find rendered master MP4 preferring ``final/<slug>_final.mp4``."""
        if self.final_mp4.is_file():
            return self.final_mp4
        if self.final_dir.is_dir():
            mp4s = sorted(self.final_dir.glob("*.mp4"))
            if mp4s:
                return mp4s[0]
        legacy = sorted(p for p in self.root.glob("*.mp4") if not p.name.startswith("part_"))
        return legacy[0] if legacy else None


def find_project_layout(
    slug_or_path: Union[str, Path],
    workspace_dir: Optional[Union[str, Path]] = None,
    work_root: Optional[Union[str, Path]] = None,
) -> ProjectLayout:
    """Resolve a ProjectLayout from either a project slug or an explicit directory path."""
    ws = Path(workspace_dir or Path.cwd()).resolve()
    cand = Path(slug_or_path)
    if cand.is_dir():
        return ProjectLayout(slug=cand.name, workspace_dir=ws, bundle_dir=cand, work_root=work_root)
    return ProjectLayout(slug=str(slug_or_path), workspace_dir=ws, work_root=work_root)


def is_raw_watermarked_path(path: Union[str, Path]) -> bool:
    """Return True if path resides inside a raw watermarked directory."""
    parts = {p.lower() for p in Path(path).parts}
    return bool(parts & {RAW_DIR_NAME, "images_raw", "raw_watermarked"})


def assert_not_raw_paths(paths: Iterable[Union[str, Path]]) -> None:
    """Hard lock: abort if any path points inside ``01_raw_watermarked/`` or ``images_raw/``."""
    offenders: List[str] = [str(p) for p in paths if p and is_raw_watermarked_path(p)]
    if offenders:
        raise RuntimeError(
            "HARD PRE-RENDER LOCK: Attempted to read uncleaned raw watermarked asset(s): "
            + ", ".join(offenders[:5])
        )
