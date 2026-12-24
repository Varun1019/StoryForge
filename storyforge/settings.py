"""StoryForge Global and Workspace Configuration Settings.

Manages persistent preferences such as automatic thumbnail generation,
default creative universe (Wanderer vs Experimental), aspect ratios,
and narration profiles.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

SETTINGS_DIR = Path(os.environ.get("STORYFORGE_HOME", Path.home() / ".storyforge"))
SETTINGS_FILE = SETTINGS_DIR / "settings.json"

DEFAULT_SETTINGS: Dict[str, Any] = {
    "auto_thumbnail": True,
    "thumbnail_theme": "bright",
    "default_aspect_ratio": "9:16",
    "default_universe": "wanderer",
    "narrator_profile_id": "6f7af622",
    "narrator_speed": 0.90,
    "narrator_style": "natural",
    "flow_agent_beats_min": 25,
    "flow_agent_beats_max": 45,
    "auto_approve_credits": False,
    "style_preset": "dark_cinematic",
    "tts_engine": "auto",
    "video_codec": "hevc",
    "audio_bitrate": "128k",
    "auto_stop_voicestudio": True,
    "auto_free_voicestudio": False,
    "cleaner_backend": "python",
    "rust_cleaner_bin": None,
}


def get_settings_file_path(workspace_dir: Optional[Path] = None) -> Path:
    """Resolve active settings file path (workspace override takes precedence over home)."""
    if workspace_dir:
        ws_file = Path(workspace_dir).resolve() / ".storyforge.json"
        if ws_file.is_file():
            return ws_file
    return SETTINGS_FILE


def load_settings(workspace_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load settings merging defaults with persisted configuration."""
    settings = dict(DEFAULT_SETTINGS)
    target_file = get_settings_file_path(workspace_dir)

    if target_file.is_file():
        try:
            with open(target_file, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    settings.update(loaded)
        except Exception:
            pass
    return settings


def save_settings(new_settings: Dict[str, Any], workspace_dir: Optional[Path] = None) -> Path:
    """Save updated settings to disk."""
    target_file = get_settings_file_path(workspace_dir)
    target_file.parent.mkdir(parents=True, exist_ok=True)

    current = load_settings(workspace_dir)
    current.update(new_settings)

    with open(target_file, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)
    return target_file


def get_setting(key: str, default: Any = None, workspace_dir: Optional[Path] = None) -> Any:
    """Retrieve a single setting value."""
    settings = load_settings(workspace_dir)
    return settings.get(key, default if default is not None else DEFAULT_SETTINGS.get(key))


def set_setting(key: str, value: Any, workspace_dir: Optional[Path] = None) -> None:
    """Set a single setting value."""
    save_settings({key: value}, workspace_dir=workspace_dir)


VOICE_OPTIONS: Dict[str, Dict[str, Any]] = {
    "option_a": {
        "id": "6f7af622",
        "alias": "rooftop_survivor",
        "name": "Rooftop Survivor (Permanent Narrator)",
        "default_speed": 0.90,
        "style": "natural",
        "is_default": True,
        "description": "Edgy, intimate conversational American baritone. Fast, high-stakes suspense & apocalypse stories.",
    },
    "option_b": {
        "id": "f40a915e",
        "alias": "midnight_thrift",
        "name": "Midnight Thrift (Cloned Voice)",
        "default_speed": 1.0,
        "style": "reflective",
        "is_default": False,
        "description": "Low-pitch, calm, measured American baritone with natural pauses. Ideal for emotional thrift/marketplace mysteries.",
    },
}


def get_voice_option(key_or_alias: str = "option_a") -> Dict[str, Any]:
    """Retrieve voice option configuration by key, alias, or profile ID."""
    k = (key_or_alias or "option_a").lower().strip()
    if k in VOICE_OPTIONS:
        return VOICE_OPTIONS[k]
    for opt in VOICE_OPTIONS.values():
        if opt["id"] == k or opt["alias"] == k:
            return opt
    # Default to Option A
    return VOICE_OPTIONS["option_a"]


def get_default_voice() -> str:
    """Return default narrator profile ID (Option A)."""
    return VOICE_OPTIONS["option_a"]["id"]


def resolve_tts_engine(
    requested_engine: Optional[str] = None,
    profiles_path: Optional[Path] = None,
) -> str:
    """Resolve effective TTS engine: ``gpt-sovits`` when active in profiles.json, else ``omnivoice``."""
    req = str(requested_engine or "").strip().lower()
    if req in ("gpt-sovits", "gptsovits", "sovits"):
        return "gpt-sovits"
    if req in ("omnivoice", "omni", "voicestudio"):
        return "omnivoice"
    try:
        from storyforge.voice_prep import PROFILES_PATH, has_active_gpt_sovits_profile
        target = Path(profiles_path) if profiles_path else PROFILES_PATH
        if has_active_gpt_sovits_profile(target):
            return "gpt-sovits"
    except Exception:
        pass
    return "omnivoice"


CHANNEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "shorts_9_16": {
        "id": "shorts_9_16",
        "alias_of": "shorts",
        "aliases": ["shorts"],
        "name": "Shorts / Reels (9:16)",
        "format": "shortform",
        "aspect_ratio": "9:16",
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "voice_option": "option_b",
        "voice_id": VOICE_OPTIONS["option_b"]["id"],
        "packaging_mode": "shorts_reels",
        "thumbnail_theme": "bright",
        "target_runtime_sec": (45, 90),
        "batch_size": 10,
        "description": "9:16 Vertical Shorts/Reels channel (45-90s, Voice Option B f40a915e, punchy hook-first packaging).",
    },
    "longform_30m": {
        "id": "longform_30m",
        "name": "Long-Form 30m (16:9)",
        "format": "longform",
        "aspect_ratio": "16:9",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "voice_option": "option_a",
        "voice_id": VOICE_OPTIONS["option_a"]["id"],
        "packaging_mode": "longform_30m",
        "thumbnail_theme": "bright",
        "target_runtime_min": (25, 35),
        "target_words": (3800, 5200),
        "target_beats": (240, 360),
        "batch_size": 40,
        "description": (
            "16:9 Ultra-Long-Form channel (25-35 min, ~3,800-5,200 words, 240-360 beats in batches of 40, "
            "Voice Option A 6f7af622, multi-act 0:00 chapters, bright-theme thumbnail)."
        ),
    },
    "feelgood_15m": {
        "id": "feelgood_15m",
        "alias_of": "main",
        "aliases": ["main"],
        "name": "Feel-Good 15m (16:9)",
        "format": "longform",
        "aspect_ratio": "16:9",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "voice_option": "option_a",
        "voice_id": VOICE_OPTIONS["option_a"]["id"],
        "packaging_mode": "feelgood_15m",
        "thumbnail_theme": "bright",
        "target_runtime_min": (10, 15),
        "target_words": (1600, 2300),
        "target_beats": (120, 180),
        "batch_size": 40,
        "description": (
            "16:9 Mid-Long Feel-Good / Uplifting Story channel (10-15 min, ~1,600-2,300 words, 120-180 beats, "
            "Voice Option A 6f7af622, warm emotional packaging, bright-theme thumbnail)."
        ),
    },
    "main": {
        "id": "main",
        "canonical_id": "feelgood_15m",
        "name": "Main",
        "format": "longform",
        "aspect_ratio": "16:9",
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "voice_option": "option_a",
        "voice_id": VOICE_OPTIONS["option_a"]["id"],
        "packaging_mode": "longform_ctr",
        "thumbnail_theme": "bright",
        "target_runtime_min": (10, 15),
        "target_words": (1600, 2300),
        "target_beats": (120, 180),
        "batch_size": 40,
        "description": (
            "Primary 16:9 Long-Form YouTube channel built for high-CTR browse packaging "
            "(5 titles <65 chars, zero emojis, auto-chapters, survival SEO copy, bright-theme 16:9 thumbnail)."
        ),
    },
    "shorts": {
        "id": "shorts",
        "canonical_id": "shorts_9_16",
        "name": "Shorts",
        "format": "shortform",
        "aspect_ratio": "9:16",
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "voice_option": "option_b",
        "voice_id": VOICE_OPTIONS["option_b"]["id"],
        "packaging_mode": "shorts_reels",
        "thumbnail_theme": "bright",
        "target_runtime_sec": (45, 90),
        "batch_size": 10,
        "description": "Short-form 9:16 YouTube Shorts + Instagram Reels channel.",
    },
}

_CHANNEL_ALIASES: Dict[str, str] = {
    "shorts_9_16": "shorts_9_16",
    "shorts-9-16": "shorts_9_16",
    "shorts916": "shorts_9_16",
    "longform_30m": "longform_30m",
    "longform-30m": "longform_30m",
    "longform30m": "longform_30m",
    "feelgood_15m": "feelgood_15m",
    "feelgood-15m": "feelgood_15m",
    "feelgood15m": "feelgood_15m",
    "main": "main",
    "shorts": "shorts",
}


def get_channel_profile(channel: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return channel preset dictionary for supported V3/legacy channels, or None if unset."""
    if not channel:
        return None
    key = _CHANNEL_ALIASES.get(str(channel).strip().lower())
    if not key:
        raise ValueError(
            f"Unknown channel profile '{channel}'. Supported profiles: {', '.join(CHANNEL_PROFILES.keys())}"
        )
    return dict(CHANNEL_PROFILES[key])


def resolve_channel_defaults(
    channel: Optional[str] = None,
    aspect_ratio: Optional[str] = None,
    voice: Optional[str] = None,
    fallback_aspect_ratio: str = "9:16",
    fallback_voice: Optional[str] = None,
    workspace_dir: Optional[Path] = None,
    tone: Optional[str] = None,
    tts_engine: Optional[str] = None,
    profiles_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Resolve effective aspect_ratio, voice_id, tts_engine, packaging_mode, tone, and thumbnail_theme.

    Explicit aspect_ratio, voice, or tts_engine arguments override channel presets when provided.
    When ``tts_engine`` resolves to ``gpt-sovits`` and no explicit ``voice`` is passed, uses
    ``default_voice`` from ``assets/voices/profiles.json``.
    """
    profile = get_channel_profile(channel) if channel else None
    resolved_engine = resolve_tts_engine(tts_engine, profiles_path=profiles_path)
    gsv_default_voice: Optional[str] = None
    if resolved_engine == "gpt-sovits":
        try:
            from storyforge.voice_prep import PROFILES_PATH, get_default_gpt_sovits_voice_name
            target = Path(profiles_path) if profiles_path else PROFILES_PATH
            gsv_default_voice = get_default_gpt_sovits_voice_name(target)
        except Exception:
            gsv_default_voice = None

    resolved_tone = (tone or "standard").strip().lower() or "standard"
    if resolved_tone not in ("standard", "feelgood"):
        resolved_tone = "standard"

    is_feelgood_main = resolved_tone == "feelgood" and profile is not None and profile["id"] in ("main", "feelgood_15m")
    if is_feelgood_main:
        fg_profile = CHANNEL_PROFILES["feelgood_15m"]
        resolved_ar = aspect_ratio or "16:9"
        resolved_voice = voice or gsv_default_voice or VOICE_OPTIONS["option_a"]["id"]
        resolved_packaging = fg_profile["packaging_mode"]
        resolved_thumb_theme = "bright"
        return {
            "channel": profile["id"],
            "profile": profile,
            "tone": "feelgood",
            "aspect_ratio": resolved_ar,
            "voice": resolved_voice,
            "voice_option": "option_a",
            "tts_engine": resolved_engine,
            "packaging_mode": resolved_packaging,
            "thumbnail_theme": resolved_thumb_theme,
            "fps": 30,
            "width": 1920 if resolved_ar == "16:9" else 1080,
            "height": 1080 if resolved_ar == "16:9" else 1920,
            "batch_size": fg_profile.get("batch_size", 40),
            "target_beats": fg_profile.get("target_beats"),
            "target_words": fg_profile.get("target_words"),
            "target_runtime_min": fg_profile.get("target_runtime_min"),
            "target_runtime_sec": None,
        }

    resolved_ar = aspect_ratio or (profile["aspect_ratio"] if profile else fallback_aspect_ratio)
    resolved_voice = voice or (
        gsv_default_voice
        if (resolved_engine == "gpt-sovits" and gsv_default_voice)
        else (profile["voice_id"] if profile else (fallback_voice or get_default_voice()))
    )
    resolved_packaging = profile["packaging_mode"] if profile else (
        "longform_ctr" if resolved_ar == "16:9" else "shorts_reels"
    )
    resolved_thumb_theme = (
        profile.get("thumbnail_theme", "bright")
        if profile
        else (get_setting("thumbnail_theme", "bright", workspace_dir=workspace_dir) or "bright")
    )
    return {
        "channel": profile["id"] if profile else None,
        "profile": profile,
        "tone": resolved_tone,
        "aspect_ratio": resolved_ar,
        "voice": resolved_voice,
        "voice_option": profile["voice_option"] if profile else None,
        "tts_engine": resolved_engine,
        "packaging_mode": resolved_packaging,
        "thumbnail_theme": resolved_thumb_theme,
        "fps": profile["fps"] if profile else 30,
        "width": 1920 if resolved_ar == "16:9" else 1080,
        "height": 1080 if resolved_ar == "16:9" else 1920,
        "batch_size": profile.get("batch_size", 10) if profile else 10,
        "target_beats": profile.get("target_beats") if profile else None,
        "target_words": profile.get("target_words") if profile else None,
        "target_runtime_min": profile.get("target_runtime_min") if profile else None,
        "target_runtime_sec": profile.get("target_runtime_sec") if profile else None,
    }


def is_auto_thumbnail_enabled(workspace_dir: Optional[Path] = None) -> bool:
    """Check whether automatic Flow AI thumbnail generation is active in StoryForge settings."""
    return bool(get_setting("auto_thumbnail", True, workspace_dir=workspace_dir))


def set_auto_thumbnail_enabled(enabled: bool = True, workspace_dir: Optional[Path] = None) -> None:
    """Enable or disable automatic Flow AI thumbnail generation."""
    set_setting("auto_thumbnail", bool(enabled), workspace_dir=workspace_dir)
