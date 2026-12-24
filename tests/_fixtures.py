"""Self-contained synthetic fixtures for StoryForge unit tests (no binary repo assets required)."""

from __future__ import annotations

import json
import shutil
import tempfile
import wave
from pathlib import Path
from typing import Tuple

from storyforge.audio_manager import AudioManager


def make_silent_wav(path: Path, duration_s: float = 0.25, sample_rate: int = 16000) -> Path:
    """Create a tiny valid mono 16-bit silent WAV file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(duration_s * sample_rate))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * n_frames)
    return path


def make_dummy_jpeg(path: Path, size: Tuple[int, int] = (32, 32)) -> Path:
    """Create a tiny valid JPEG image."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (40, 40, 48)).save(path, format="JPEG")
    return path


def build_synthetic_audio_workspace(root: Path) -> Path:
    """Populate a temp workspace with minimal synthetic audio assets matching licenses.json."""
    repo_licenses = Path(__file__).resolve().parent.parent / "assets" / "licenses.json"
    assets_dir = root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    dst_licenses = assets_dir / "licenses.json"
    shutil.copy2(repo_licenses, dst_licenses)

    # Create silent WAVs for every verified asset referenced by assets/licenses.json
    manifest = json.loads(dst_licenses.read_text(encoding="utf-8"))
    for meta in manifest.get("verified_assets", {}).values():
        rel = meta.get("path")
        if rel:
            make_silent_wav(root / rel, duration_s=0.1)

    # Create minimal synthetic imported SFX / BGM / ambience trees
    vox_root = assets_dir / "imported" / "stickman_animation" / "skills" / "vox-doc-sound"
    sfx_dir = vox_root / "sfx"
    for stem in [
        "b2_paper_slide_a",
        "b2_paper_crumple_a",
        "b2_envelope_open_a",
        "sfx_sub_rumble",
        "sfx_door_creak",
        "synthetic_click",
    ]:
        make_silent_wav(sfx_dir / f"{stem}.wav", duration_s=0.1)

    music_dir = vox_root / "music" / "ambient"
    for stem in ["ambient_warm_01", "reflective_01", "ambient_sad_01"]:
        make_silent_wav(music_dir / f"{stem}.wav", duration_s=0.1)

    amb_dir = sfx_dir / "StableAudio" / "Ambience"
    for stem in ["b4_room_apartment", "s1_office_roomtone", "b2_warm_pad"]:
        make_silent_wav(amb_dir / f"{stem}.wav", duration_s=0.1)

    return dst_licenses


def build_synthetic_audio_manager() -> Tuple[tempfile.TemporaryDirectory, AudioManager]:
    """Create a TemporaryDirectory-backed AudioManager with synthetic silent WAVs."""
    td = tempfile.TemporaryDirectory()
    licenses_path = build_synthetic_audio_workspace(Path(td.name))
    return td, AudioManager(licenses_path=licenses_path)


def build_synthetic_style_configs(root: Path) -> dict:
    """Create minimal synthetic style JSON configs and dummy reference images inside root."""
    brand = root / "references" / "brand_identity"
    styles = brand / "styles"
    styles.mkdir(parents=True, exist_ok=True)

    refs = {
        "full": make_dummy_jpeg(brand / "ref_character_full_body.jpg"),
        "close": make_dummy_jpeg(brand / "ref_character_close_up.jpg"),
        "three": make_dummy_jpeg(brand / "ref_character_three_quarter.jpg"),
        "back": make_dummy_jpeg(brand / "ref_character_back_view.jpg"),
    }

    dark_cfg = brand / "style_config.json"
    dark_cfg.write_text(
        json.dumps(
            {
                "style_name": "Dark Cinematic",
                "character_name": "The Wanderer",
                "visual_style_characteristics": {
                    "color_palette_hex": {"charcoal": "#1A1A1D", "crimson": "#C0392B"}
                },
            }
        ),
        encoding="utf-8",
    )

    earthy_cfg = styles / "earthy_explainer_config.json"
    earthy_cfg.write_text(
        json.dumps(
            {
                "style_name": "Earthy Explainer",
                "character_name": "The Wanderer",
                "visual_style_characteristics": {
                    "color_palette_hex": {
                        "grey_concrete": "#7F8C8D",
                        "olive_green": "#6B7B4A",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    return {
        "refs": refs,
        "dark_cfg": dark_cfg,
        "earthy_cfg": earthy_cfg,
        "brand_dir": brand,
    }


def write_synthetic_narrator_configs(root: Path) -> Tuple[Path, Path]:
    """Create synthetic Option A and Option B narrator_config.json files."""
    perm = root / "references" / "voice" / "permanent_narrator" / "narrator_config.json"
    perm.parent.mkdir(parents=True, exist_ok=True)
    perm.write_text(
        json.dumps(
            {
                "narrator_name": "Rooftop Survivor",
                "voice_id": "6f7af622",
                "engine": "omnivoice",
                "default_speed": 0.90,
                "seed": 42101,
                "tone": "Conversational baritone",
                "locked": True,
            }
        ),
        encoding="utf-8",
    )
    opt_b = root / "references" / "voice" / "candidates" / "midnight_thrift" / "narrator_config.json"
    opt_b.parent.mkdir(parents=True, exist_ok=True)
    opt_b.write_text(
        json.dumps(
            {
                "narrator_name": "Midnight Thrift",
                "voice_id": "f40a915e",
                "engine": "omnivoice",
                "default_speed": 1.0,
                "locked": False,
            }
        ),
        encoding="utf-8",
    )
    return perm, opt_b
