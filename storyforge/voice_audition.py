from __future__ import annotations

"""Per-video voice audition and selection system for StoryForge.

Provides distinct narration delivery options for permanent narrator (Rooftop Survivor):
- Option A: Rooftop Survivor — Natural (Profile 6f7af622, speed 0.90, Permanent Narrator — Recommended)
- Option B: Rooftop Survivor — Suspenseful (Profile 6f7af622, speed 0.86)
- Option C: Rooftop Survivor — Serious (Profile 6f7af622, speed 0.84)
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from storyforge.voicestudio_client import VoiceStudioClient, get_audio_duration

VOICE_OPTIONS: Dict[str, Dict[str, Any]] = {
    "A": {
        "option": "A",
        "name": "Rooftop Survivor — Natural (Permanent Narrator — Recommended)",
        "profile_id": "6f7af622",
        "speed": 0.90,
        "style": "natural",
        "instructions": "Natural conversational survivalist tone, observant pacing, clear chest resonance",
        "description": "Authentic conversational survivalist tone with natural pacing and warm chest resonance (Recommended permanent voice).",
        "voice_type": "clone",
        "is_recommended": True,
        "is_permanent": True,
    },
    "B": {
        "option": "B",
        "name": "Rooftop Survivor — Suspenseful",
        "profile_id": "6f7af622",
        "speed": 0.86,
        "style": "suspenseful",
        "instructions": "Slow, deliberate, heavy pause cadence, quiet breathy tension, chilling mystery",
        "description": "Slow, deliberate delivery with heightened pause duration for mystery and tension.",
        "voice_type": "clone",
        "is_recommended": False,
        "is_permanent": False,
    },
    "C": {
        "option": "C",
        "name": "Rooftop Survivor — Serious",
        "profile_id": "6f7af622",
        "speed": 0.84,
        "style": "serious",
        "instructions": "Grounded solemn baritone, downward inflection on cadence, grim calculating stakes",
        "description": "Grounded, solemn, measured pacing with downward cadence inflections for critical stakes.",
        "voice_type": "clone",
        "is_recommended": False,
        "is_permanent": False,
    },
}


def extract_audition_excerpt(scenes: List[Dict[str, Any]], target_word_range: tuple = (35, 55)) -> str:
    """Extract a representative 15-25 second narration excerpt from the actual script."""
    text_parts: List[str] = []
    total_words = 0

    for sc in scenes:
        narr = sc.get("narration", "").strip()
        if not narr:
            continue
        words = narr.split()
        text_parts.append(narr)
        total_words += len(words)
        if total_words >= target_word_range[0]:
            break

    excerpt = " ".join(text_parts).strip()
    return excerpt


def compute_excerpt_hash(excerpt: str) -> str:
    """Deterministic hash of the excerpt text for cache invalidation."""
    return hashlib.sha256(excerpt.strip().encode("utf-8")).hexdigest()[:16]


def generate_auditions(
    excerpt: str,
    output_dir: Path,
    vs_client: Optional[VoiceStudioClient] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Generate 5 audition samples from the actual script excerpt.

    Reuses cached auditions if the excerpt hash matches and audio files exist.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_file = output_dir / "audition_metadata.json"
    excerpt_hash = compute_excerpt_hash(excerpt)

    # 1. Check cache hit
    if not force and metadata_file.is_file():
        try:
            with open(metadata_file, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("excerpt_hash") == excerpt_hash:
                all_exist = True
                for opt_k, sample in cached.get("samples", {}).items():
                    sample_p = Path(sample.get("path", ""))
                    if not sample_p.is_file() or sample_p.stat().st_size < 1000:
                        all_exist = False
                        break
                if all_exist:
                    print(f"  [✔] Reusing cached voice auditions (excerpt hash: {excerpt_hash})")
                    return cached
        except Exception:
            pass

    client = vs_client or VoiceStudioClient()
    samples: Dict[str, Dict[str, Any]] = {}

    print(f"\n[*] Generating 5 voice audition samples on script excerpt (~15-25s):")
    print(f'    "{excerpt[:80]}..."\n')

    for opt_key, opt_cfg in VOICE_OPTIONS.items():
        sample_filename = f"audition_{opt_key}_{opt_cfg['style']}.wav"
        sample_path = output_dir / sample_filename

        try:
            dur = client.generate_speech(
                text=excerpt,
                output_path=sample_path,
                voice=opt_cfg["profile_id"],
                speed=opt_cfg["speed"],
                instructions=opt_cfg["instructions"],
                response_format="wav",
            )
            samples[opt_key] = {
                "option": opt_key,
                "name": opt_cfg["name"],
                "profile_id": opt_cfg["profile_id"],
                "speed": opt_cfg["speed"],
                "style": opt_cfg["style"],
                "filename": sample_filename,
                "path": str(sample_path.resolve()),
                "duration_sec": round(dur, 2),
                "description": opt_cfg["description"],
            }
            print(f"  [{opt_key}] {opt_cfg['name']:<38} | {dur:.2f}s | {sample_filename}")
        except Exception as e:
            print(f"  [!] Failed to generate audition {opt_key} ({opt_cfg['name']}): {e}")
            # Fallback entry to avoid blocking pipeline completely
            samples[opt_key] = {
                "option": opt_key,
                "name": opt_cfg["name"],
                "profile_id": opt_cfg["profile_id"],
                "speed": opt_cfg["speed"],
                "style": opt_cfg["style"],
                "filename": sample_filename,
                "path": str(sample_path.resolve()),
                "duration_sec": 0.0,
                "error": str(e),
            }

    metadata = {
        "excerpt_text": excerpt,
        "excerpt_hash": excerpt_hash,
        "generated_at": time.time(),
        "samples": samples,
    }
    with open(metadata_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metadata


def select_voice_option(
    bundle_dir: Path,
    choice: Optional[str] = None,
    auto_approve: bool = False,
    interactive: bool = True,
) -> Dict[str, Any]:
    """Select preferred voice option, persisting choice to voice_selection.json in bundle_dir."""
    selection_file = bundle_dir / "voice_selection.json"
    auditions_file = bundle_dir / "auditions" / "audition_metadata.json"

    samples: Dict[str, Dict[str, Any]] = {}
    if auditions_file.is_file():
        try:
            with open(auditions_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
                samples = meta.get("samples", {})
        except Exception:
            pass

    # Normalize choice if provided
    selected_key = None
    if choice:
        c_upper = choice.strip().upper()
        if c_upper in VOICE_OPTIONS:
            selected_key = c_upper
        else:
            # Check matching by profile_id
            for k, v in VOICE_OPTIONS.items():
                if v["profile_id"].lower() == choice.strip().lower():
                    selected_key = k
                    break

    # If no choice provided via CLI, check existing persisted selection
    if not selected_key and selection_file.is_file():
        try:
            with open(selection_file, "r", encoding="utf-8") as f:
                prev = json.load(f)
                if prev.get("selected_option") in VOICE_OPTIONS:
                    selected_key = prev.get("selected_option")
        except Exception:
            pass

    # Interactive prompt if in terminal and not auto_approved
    is_tty = sys.stdin.isatty() if hasattr(sys.stdin, "isatty") else False
    if not selected_key and interactive and is_tty and not auto_approve:
        print("\n" + "=" * 70)
        print("🎙  STORYFORGE VOICE AUDITION COMPARISON")
        print("=" * 70)
        for k in ["A", "B", "C"]:
            s = samples.get(k, {})
            v = VOICE_OPTIONS[k]
            dur_str = f"{s.get('duration_sec', 0.0):.2f}s" if s else "ready"
            p_str = s.get("path", "") if s else ""
            print(f"  [{k}] {v['name']:<40} (Speed: {v['speed']}x, {dur_str})")
            print(f"      Tone: {v['description']}")
            if p_str:
                print(f"      Sample: {p_str}")
        print("-" * 70)

        while True:
            try:
                user_input = input("Select narration voice [A/B/C] (default: A): ").strip().upper()
            except (EOFError, KeyboardInterrupt):
                user_input = "A"

            if not user_input:
                user_input = "A"

            if user_input in VOICE_OPTIONS:
                selected_key = user_input
                break
            print(f"Invalid option '{user_input}'. Please choose A, B, or C.")

    # Default to A if still unresolved
    if not selected_key:
        selected_key = "A"

    opt_data = VOICE_OPTIONS[selected_key]
    result = {
        "selected_option": selected_key,
        "name": opt_data["name"],
        "profile_id": opt_data["profile_id"],
        "speed": opt_data["speed"],
        "style": opt_data["style"],
        "instructions": opt_data["instructions"],
        "selected_at": time.time(),
    }

    # Persist selection to project bundle
    with open(selection_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(f"\n[✔] Narration Voice Selected: [{selected_key}] {opt_data['name']}")
    print(f"    Profile ID: {opt_data['profile_id']} | Speed: {opt_data['speed']}x | Delivery: {opt_data['style']}")
    print(f"    Saved to: {selection_file.resolve()}\n")

    return result
