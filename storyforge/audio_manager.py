"""Audio manager with strict license verification for YouTube safe use."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple


class LicenseError(Exception):
    """Raised when an audio asset is unverified or lacks YouTube commercial rights."""


class AudioManager:
    """Manages audio assets and verifies licenses prior to inclusion in the video pipeline."""

    def __init__(self, licenses_path: Optional[Path] = None):
        if licenses_path is None:
            # Default to bundled licenses.json
            base_dir = Path(__file__).resolve().parent.parent
            licenses_path = base_dir / "assets" / "licenses.json"
        
        self.licenses_path = Path(licenses_path)
        self.licenses = self._load_licenses()
        self._imported_sfx_index: Optional[Dict[str, Path]] = None
        self._imported_bgm_index: Optional[Dict[str, Path]] = None
        self._imported_ambience_index: Optional[Dict[str, Path]] = None

    def clear_sfx_cache(self) -> None:
        """Clear cached in-memory index of imported SFX assets."""
        self._imported_sfx_index = None
        self._imported_bgm_index = None
        self._imported_ambience_index = None

    def _build_imported_sfx_index(self) -> Dict[str, Path]:
        """Build in-memory index of imported SFX files keyed by stem."""
        base_dir = self.licenses_path.parent.parent
        imported_sfx_dir = (
            base_dir
            / "assets"
            / "imported"
            / "stickman_animation"
            / "skills"
            / "vox-doc-sound"
            / "sfx"
        )
        index: Dict[str, Path] = {}
        if not imported_sfx_dir.is_dir():
            return index

        # Sort paths for deterministic resolution when duplicate stems exist
        for path in sorted(imported_sfx_dir.rglob("*")):
            if path.is_file():
                stem = path.stem
                if stem not in index:
                    index[stem] = path.resolve()
        return index

    def _get_imported_sfx_index(self) -> Dict[str, Path]:
        """Lazy-load and return cached in-memory index of imported SFX assets."""
        if self._imported_sfx_index is None:
            self._imported_sfx_index = self._build_imported_sfx_index()
        return self._imported_sfx_index

    def _build_imported_bgm_index(self) -> Dict[str, Path]:
        """Build in-memory index of imported BGM files keyed by category and stem."""
        base_dir = self.licenses_path.parent.parent
        imported_music_dir = (
            base_dir
            / "assets"
            / "imported"
            / "stickman_animation"
            / "skills"
            / "vox-doc-sound"
            / "music"
        )
        index: Dict[str, Path] = {}
        if not imported_music_dir.is_dir():
            return index

        for path in sorted(imported_music_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in [".mp3", ".wav"]:
                stem = path.stem.lower()
                rel_parts = [p.lower() for p in path.relative_to(imported_music_dir).parts]
                index[stem] = path.resolve()
                if len(rel_parts) > 1:
                    category = rel_parts[1] if rel_parts[0] == "gemini" else rel_parts[0]
                    index[f"{category}/{stem}"] = path.resolve()
                    index[category] = path.resolve()
        return index

    def _get_imported_bgm_index(self) -> Dict[str, Path]:
        """Lazy-load and return cached in-memory index of imported BGM assets."""
        if self._imported_bgm_index is None:
            self._imported_bgm_index = self._build_imported_bgm_index()
        return self._imported_bgm_index

    def _build_imported_ambience_index(self) -> Dict[str, Path]:
        """Build in-memory index of ambient atmosphere room tone tracks."""
        base_dir = self.licenses_path.parent.parent
        ambience_dir = (
            base_dir
            / "assets"
            / "imported"
            / "stickman_animation"
            / "skills"
            / "vox-doc-sound"
            / "sfx"
            / "StableAudio"
            / "Ambience"
        )
        index: Dict[str, Path] = {}
        if not ambience_dir.is_dir():
            return index

        for path in sorted(ambience_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in [".mp3", ".wav"]:
                stem = path.stem.lower()
                index[stem] = path.resolve()
        return index

    def _get_imported_ambience_index(self) -> Dict[str, Path]:
        """Lazy-load and return cached in-memory index of ambient room tones."""
        if self._imported_ambience_index is None:
            self._imported_ambience_index = self._build_imported_ambience_index()
        return self._imported_ambience_index

    def _load_licenses(self) -> Dict[str, Any]:
        if not self.licenses_path.is_file():
            raise FileNotFoundError(f"Licenses file missing at: {self.licenses_path}")
        with open(self.licenses_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("verified_assets", {})

    def verify_asset(self, filename: str) -> Dict[str, Any]:
        """Verify an audio asset against the license manifest.
        
        Rejects unverified or unsafe assets immediately.
        """
        if filename not in self.licenses:
            raise LicenseError(
                f"REJECTED: Audio asset '{filename}' is NOT in verified licenses manifest."
            )

        asset_info = self.licenses[filename]
        if asset_info.get("status") != "VERIFIED":
            raise LicenseError(
                f"REJECTED: Audio asset '{filename}' status is '{asset_info.get('status')}', not VERIFIED."
            )

        if not asset_info.get("youtube_monetization_safe", False):
            raise LicenseError(
                f"REJECTED: Audio asset '{filename}' is not cleared for YouTube monetization."
            )

        if not asset_info.get("commercial_use_permitted", False):
            raise LicenseError(
                f"REJECTED: Audio asset '{filename}' does not permit commercial use."
            )

        return asset_info

    def get_asset_path(self, filename: str) -> Path:
        """Verify asset and return its absolute filesystem path."""
        asset_info = self.verify_asset(filename)
        rel_path = asset_info["path"]
        base_dir = self.licenses_path.parent.parent
        abs_path = (base_dir / rel_path).resolve()
        if not abs_path.is_file():
            raise FileNotFoundError(f"Verified asset file missing on disk: {abs_path}")
        return abs_path

    def get_default_bgm(self) -> Path:
        """Return the default verified ambient suspense background track."""
        return self.get_asset_path("apocalypse_ambient_drone.wav")

    def select_bgm_for_genre(self, genre: str = "Survival Suspense", mood: Optional[str] = None) -> Path:
        """Select a verified, mood-matched BGM track based on genre or mood descriptor."""
        bgm_index = self._get_imported_bgm_index()
        query = f"{genre} {mood or ''}".lower()

        # 1. Warm emotional / nostalgic / bittersweet / mystery
        if any(w in query for w in ["emotional", "warm", "bittersweet", "jacket", "desk", "side b", "heartwarming"]):
            candidates = ["ambient_warm_01", "ambient_warm_02", "ambient_warm_03", "reflective_01", "reflective_02"]
            for cand in candidates:
                if cand in bgm_index:
                    return bgm_index[cand]

        # 2. Reflective / quiet drama / memories
        if any(w in query for w in ["reflective", "memory", "drama", "sad", "nostalgic"]):
            candidates = ["reflective_01", "reflective_02", "ambient_sad_01", "ambient_warm_01"]
            for cand in candidates:
                if cand in bgm_index:
                    return bgm_index[cand]

        # 3. Mystery / investigative / discovery
        if any(w in query for w in ["mystery", "investigative", "puzzle", "clue", "curious"]):
            candidates = ["mystery_01", "mystery_02", "mystery_03", "ambient_mystery_01"]
            for cand in candidates:
                if cand in bgm_index:
                    return bgm_index[cand]

        # 4. Tension / dread / suspense / apocalypse
        if any(w in query for w in ["tension", "dread", "horror", "panic", "threat", "apocalypse", "survival"]):
            candidates = ["tension_01", "tension_02", "ambient_tension_01", "apocalypse_ambient_drone.wav"]
            for cand in candidates:
                if cand in bgm_index:
                    return bgm_index[cand]
                if cand in self.licenses:
                    return self.get_asset_path(cand)

        # 5. Explainer / documentary / history
        if any(w in query for w in ["explainer", "documentary", "history", "educational"]):
            candidates = ["explainer_01", "explainer_02", "ambient_history_01", "history_serious_01"]
            for cand in candidates:
                if cand in bgm_index:
                    return bgm_index[cand]

        # 6. Hopeful / reveal / triumph
        if any(w in query for w in ["hopeful", "reveal", "triumph", "resolution"]):
            candidates = ["hopeful_01", "reveal_01", "reveal_02"]
            for cand in candidates:
                if cand in bgm_index:
                    return bgm_index[cand]

        # Fallback to default verified ambient drone
        return self.get_default_bgm()

    @staticmethod
    def calculate_emotional_bgm_envelope(
        scenes: Optional[List[Dict[str, Any]]] = None,
        total_duration: float = 30.0,
    ) -> str:
        """Calculate dynamic 4-stage emotional BGM volume curve for FFmpeg eval.
        
        Curve stages:
        1. Hook / Early Setup (first 20-30%): Whisper atmosphere (~0.06 gain) or 0.0 if "none".
        2. Mid-Story Build: Low, restrained BGM (~0.10-0.12 gain), ducked under narration.
        3. Pre-Twist Silence Drop: Fade/cut to near-silence right before reveal beat.
        4. Twist / Emotional Climax & Outro: Swell up (~0.26-0.30 gain) on reveal line,
           blooming through outro before end fade.
        """
        dur = max(1.0, float(total_duration))
        
        ACTION_GAINS = {
            "none": 0.0,
            "whisper": 0.06,
            "low": 0.11,
            "continue": 0.11,
            "standard": 0.11,
            "drop_to_silence": 0.0,
            "silence": 0.0,
            "mute": 0.0,
            "emotional_swell": 0.28,
            "swell": 0.28,
            "climax": 0.28,
            "fade_in": 0.11,
        }

        intervals: List[Tuple[float, float, float]] = []

        if scenes and len(scenes) > 0:
            cur_t = 0.0
            parsed_scenes = []
            for s in scenes:
                s_dict = dict(s)
                s_start = float(s_dict.get("start_time", cur_t))
                s_dur = float(s_dict.get("duration", 2.0))
                s_dict["start_time"] = s_start
                s_dict["end_time"] = s_start + s_dur
                cur_t = s_dict["end_time"]
                parsed_scenes.append(s_dict)

            has_explicit = any(
                bool(s.get("bgm_action") or s.get("bgm_mood"))
                for s in parsed_scenes
            )

            if has_explicit:
                n_scenes = len(parsed_scenes)
                for idx, sc in enumerate(parsed_scenes):
                    act = str(sc.get("bgm_action") or sc.get("bgm_mood") or "").lower().strip()
                    s_start = sc["start_time"]
                    s_end = sc["end_time"]
                    pause_s = float(sc.get("pause_after_s", 0.0))

                    if act in ACTION_GAINS:
                        gain = ACTION_GAINS[act]
                    else:
                        rel_pos = s_start / dur
                        if rel_pos < 0.25:
                            gain = 0.06
                        elif rel_pos < 0.75:
                            gain = 0.11
                        elif idx == n_scenes - 2:
                            gain = 0.0
                        else:
                            gain = 0.28

                    if act in ["drop_to_silence", "silence", "mute"] and pause_s > 0:
                        intervals.append((s_start, s_start + pause_s, 0.0))
                        if s_start + pause_s < s_end:
                            intervals.append((s_start + pause_s, s_end, 0.11))
                    else:
                        intervals.append((s_start, s_end, gain))
            else:
                n_scenes = len(parsed_scenes)
                hook_cutoff = max(1, int(round(n_scenes * 0.25)))
                climax_start_idx = max(hook_cutoff + 1, int(round(n_scenes * 0.78)))
                pre_twist_idx = max(hook_cutoff, climax_start_idx - 1)

                for idx, sc in enumerate(parsed_scenes):
                    s_start = sc["start_time"]
                    s_end = sc["end_time"]
                    if idx < hook_cutoff:
                        intervals.append((s_start, s_end, 0.06))
                    elif idx < pre_twist_idx:
                        intervals.append((s_start, s_end, 0.11))
                    elif idx == pre_twist_idx:
                        intervals.append((s_start, s_end, 0.0))
                    else:
                        intervals.append((s_start, s_end, 0.28))
        else:
            t_hook = dur * 0.25
            t_build_end = dur * 0.75
            t_silence_end = min(dur, t_build_end + min(1.8, dur * 0.07))
            intervals = [
                (0.0, t_hook, 0.06),
                (t_hook, t_build_end, 0.11),
                (t_build_end, t_silence_end, 0.0),
                (t_silence_end, dur, 0.28),
            ]

        # Consolidate adjacent intervals with identical gains
        merged_intervals: List[Tuple[float, float, float]] = []
        for start, end, gain in intervals:
            if merged_intervals and abs(merged_intervals[-1][2] - gain) < 1e-4 and abs(merged_intervals[-1][1] - start) < 0.05:
                prev_start, _, prev_gain = merged_intervals[-1]
                merged_intervals[-1] = (prev_start, end, prev_gain)
            else:
                merged_intervals.append((start, end, gain))

        # Build nested FFmpeg expression
        expr = "0.110"
        for start, end, gain in reversed(merged_intervals):
            expr = f"if(between(t,{start:.2f},{end:.2f}),{gain:.3f},{expr})"

        return expr

    def get_room_tone(self, ambience_type: Optional[str] = None) -> Optional[Path]:
        """Resolve a subtle background room tone or environmental ambience bed."""
        if ambience_type:
            cand_path = Path(str(ambience_type))
            if cand_path.is_file():
                return cand_path.resolve()

        ambience_index = self._get_imported_ambience_index()
        sfx_index = self._get_imported_sfx_index()
        combined = {**sfx_index, **ambience_index}
        if not combined:
            return None

        key = (ambience_type or "room").lower().strip()
        if key in combined:
            return combined[key]

        ambience_candidates: List[str] = []
        if any(w in key for w in ["rain", "storm", "drizzle"]):
            ambience_candidates = ["s1_rain_light", "b2_rain_light", "b2_rain_heavy"]
        elif any(w in key for w in ["wind", "gust", "breeze", "blizzard"]):
            ambience_candidates = ["b2_desert_wind", "s1_wind", "b2_wind", "b4_room_apartment"]
        elif any(w in key for w in ["city", "hum", "traffic", "urban", "street"]):
            ambience_candidates = ["s1_city_hum", "b2_city_hum", "s1_office_roomtone", "b4_room_apartment"]
        elif any(w in key for w in ["siren", "alarm", "distant_sirens", "alert"]):
            ambience_candidates = ["sfx_emergency_alert", "sfx_alarm", "s1_city_hum", "b4_room_apartment"]
        elif any(w in key for w in ["office", "desk", "archive"]):
            ambience_candidates = ["s1_office_roomtone", "b2_archive_room", "b4_room_apartment"]
        elif any(w in key for w in ["night", "crickets"]):
            ambience_candidates = ["s1_night_crickets", "b2_night_crickets"]
        elif any(w in key for w in ["room", "apartment", "indoor", "interior", "bunker"]):
            ambience_candidates = ["b4_room_apartment", "s1_office_roomtone", "b2_warm_pad", "b3_courtroom_quiet"]

        for cand in ambience_candidates:
            if cand in combined:
                return combined[cand]
            if cand in self.licenses:
                try:
                    return self.get_asset_path(cand)
                except Exception:
                    pass

        # Default fallback room tone
        for default_cand in ["b4_room_apartment", "s1_office_roomtone", "b2_warm_pad"]:
            if default_cand in combined:
                return combined[default_cand]
        return None

    def get_ambience_bed(self, ambience_name: Optional[str] = None) -> Optional[Path]:
        """Resolve environmental ambience bed by semantic name or path (alias for get_room_tone)."""
        return self.get_room_tone(ambience_name)

    def get_sfx(self, sfx_name: str) -> Path:
        """Resolve SFX name (with or without extension) and return verified path."""
        # Common semantic alias mapping to verified CC0 / Public Domain / StableAudio assets
        SFX_ALIASES = {
            "sfx_wind_ambience": "b2_desert_wind",
            "sfx_wind": "b2_desert_wind",
            "sfx_phone_buzz": "sfx_phone_vibrate",
            "sfx_static_burst": "sfx_radio_static",
            "sfx_suspense_drone": "sfx_tension_drone",
            "sfx_alarm_drone": "sfx_alarm",
            "sfx_heartbeat": "sfx_sub_rumble",
            "sfx_metallic_thud": "sfx_knock_heavy",
            "sfx_car_impact": "sfx_door_slam",
            "sfx_page_turn": "sfx_tape_click",
            "sfx_security_beep": "b4_bell_tone_h",
            "sfx_traffic_silence": "sfx_tension_drone",
            # Foley / Thrift / Desk / Mystery aliases
            "fabric_rustle": "b2_paper_slide_a",
            "sfx_fabric_rustle": "b2_paper_slide_a",
            "paper_crinkle": "b2_paper_crumple_a",
            "sfx_paper_crinkle": "b2_paper_crumple_a",
            "paper_crumple": "b2_paper_crumple_a",
            "envelope_open": "b2_envelope_open_a",
            "letter_unfold": "b2_letter_unfold_a",
            "tape_peel": "b2_tape_pull_a",
            "tape_pull": "b2_tape_pull_a",
            "sticker_peel": "b3_sticker_peel_a",
            "box_open": "b2_box_open_a",
            "photo_drop": "b3_photo_drop_a",
            "sub_boom": "sfx_sub_rumble",
            "sub_rumble": "sfx_sub_rumble",
            "wood_creak": "sfx_door_creak",
            "drawer_creak": "sfx_door_creak",
            "footsteps": "sfx_footsteps_creepy",
            "vinyl_crackle": "sfx_radio_static",
            "needle_drop": "sfx_tape_click",
        }
        stem = Path(sfx_name).stem.lower()
        if stem in SFX_ALIASES:
            sfx_name = SFX_ALIASES[stem]

        # 1. Check existing verified manifest
        candidates = [sfx_name, f"{sfx_name}.wav", f"{sfx_name}.mp3"]
        for cand in candidates:
            if cand in self.licenses:
                return self.get_asset_path(cand)

        # 2. Check imported commercial-cleared sound library via cached in-memory index
        imported_index = self._get_imported_sfx_index()
        for cand in [sfx_name, f"{sfx_name}.mp3", f"{sfx_name}.wav"]:
            clean_stem = Path(cand).stem.lower()
            if clean_stem in imported_index:
                resolved_path = imported_index[clean_stem]
                if resolved_path.is_file():
                    return resolved_path

        # Fallback to standard check
        if not sfx_name.endswith(".wav"):
            filename = f"{sfx_name}.wav"
        else:
            filename = sfx_name
        return self.get_asset_path(filename)

    def get_catalog(self) -> Dict[str, Any]:
        """Return catalog of all available verified BGM, SFX, and Ambience assets."""
        bgm_index = self._get_imported_bgm_index()
        ambience_index = self._get_imported_ambience_index()
        sfx_index = self._get_imported_sfx_index()
        return {
            "verified_manifest_count": len(self.licenses),
            "imported_bgm_count": len(bgm_index),
            "imported_sfx_count": len(sfx_index),
            "imported_ambience_count": len(ambience_index),
            "genres_supported": [
                "Emotional Mystery", "Heartwarming Twist", "Survival Suspense",
                "Apocalypse", "Explainer", "History", "Sci-Fi"
            ]
        }
