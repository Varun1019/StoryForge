"""3-Layer Audio Mixer for StoryForge V3 Peak Production.

Composes:
- Layer 1: Continuous Environmental Ambience (`ambience_bed` per act or global room tone),
           looped seamlessly at -28 LUFS and ducked under narration.
- Layer 2: Background Music (BGM) with preserved V2 4-stage emotional envelope,
           sidechain ducking under narration, and scripted silence drops.
- Layer 3: Beat-anchored Foley SFX nodes.
- Master: Narration chain + alimiter + broadcast -14 LUFS loudness normalization.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from storyforge.audio_manager import AudioManager

SFX_GAIN_TABLE: Dict[str, float] = {
    "sfx_whoosh_cinematic": 0.10,
    "sfx_whoosh_fast": 0.09,
    "sfx_swoosh": 0.09,
    "sfx_sub_rumble": 0.12,
    "sfx_emergency_alert": 0.15,
    "sfx_alarm": 0.14,
    "sfx_door_lock": 0.13,
    "sfx_water_faucet": 0.11,
    "sfx_water": 0.11,
    "sfx_knock_door": 0.16,
    "sfx_knock_heavy": 0.16,
    "sfx_knock": 0.14,
    "sfx_door_slam": 0.16,
    "sfx_door_creak": 0.12,
    "sfx_footsteps_creepy": 0.11,
    "sfx_tension_riser": 0.12,
    "sfx_phone_vibrate": 0.12,
    "sfx_phone_ring": 0.14,
    "sfx_clock_tick": 0.09,
    "fabric_rustle": 0.18,
    "paper_crinkle": 0.16,
    "envelope_open": 0.18,
    "sub_boom": 0.20,
    # Upgrade #6 canonical SFX tag defaults
    "whoosh": 0.10,
    "metal_slam": 0.16,
    "claxon": 0.14,
    "sparks": 0.12,
    "heartbeat": 0.15,
    "riser": 0.12,
    "chime": 0.11,
    "footsteps": 0.11,
    "static_glitch": 0.12,
}

# Friendly Upgrade #6 aliases mapped onto local assets/audio/sfx/* files
SFX_ALIASES: Dict[str, str] = {
    "whoosh": "sfx_whoosh_cinematic",
    "metal_slam": "sfx_door_slam",
    "claxon": "sfx_alarm",
    "sparks": "sfx_radio_static",
    "heartbeat": "sfx_sub_rumble",
    "riser": "sfx_tension_riser",
    "chime": "sfx_tape_click",
    "footsteps": "sfx_footsteps_creepy",
    "static_glitch": "sfx_radio_static",
}

AMBIENCE_BED_ALIASES: Dict[str, str] = {
    "bunker_hum": "sfx_tension_drone",
    "rain": "sfx_rain_heavy",
    "wind": "sfx_tension_drone",
    "quiet_room": "apocalypse_ambient_drone",
}


class AudioMixer:
    """Builds the 3-layer FFmpeg audio filter graph beneath narration."""

    def __init__(self, audio_manager: Optional[AudioManager] = None):
        self.audio_manager = audio_manager or AudioManager()

    def resolve_ambience_stems(
        self,
        scenes: List[Dict[str, Any]],
        total_duration: float,
        room_tone_path: Optional[Path] = None,
        default_ambience_bed: Optional[str] = None,
    ) -> List[Tuple[Path, List[Tuple[float, float]]]]:
        """Resolve per-act or global ambience_bed stems and their active time windows."""
        has_per_scene_bed = any(bool(s.get("ambience_bed")) for s in scenes)
        if has_per_scene_bed:
            bed_windows: Dict[Path, List[Tuple[float, float]]] = {}
            for sc in scenes:
                bed_spec = sc.get("ambience_bed") or sc.get("ambience") or default_ambience_bed
                if not bed_spec or str(bed_spec).strip().lower() == "none":
                    continue
                spec_str = str(bed_spec).strip()
                resolved = (
                    Path(spec_str).resolve()
                    if Path(spec_str).is_file()
                    else self.audio_manager.get_ambience_bed(spec_str)
                )
                if (not resolved or not resolved.is_file()) and spec_str.lower() in AMBIENCE_BED_ALIASES:
                    alias = AMBIENCE_BED_ALIASES[spec_str.lower()]
                    try:
                        resolved = self.audio_manager.get_sfx(alias)
                    except Exception:
                        try:
                            resolved = self.audio_manager.get_asset_path(f"{alias}.wav")
                        except Exception:
                            resolved = None
                if not resolved or not resolved.is_file():
                    print(f"  [!] Optional ambience bed '{spec_str}' not found in assets/audio/; skipping.")
                    continue
                s_start = float(sc.get("start_time", 0.0))
                s_end = s_start + float(sc.get("duration", 0.0))
                if s_end <= s_start:
                    continue
                wins = bed_windows.setdefault(resolved, [])
                if wins and abs(wins[-1][1] - s_start) < 0.05:
                    wins[-1] = (wins[-1][0], s_end)
                else:
                    wins.append((s_start, s_end))
            if bed_windows:
                return list(bed_windows.items())

        resolved_rt: Optional[Path] = None
        if room_tone_path and Path(room_tone_path).is_file():
            resolved_rt = Path(room_tone_path).resolve()
        elif default_ambience_bed:
            resolved_rt = self.audio_manager.get_ambience_bed(default_ambience_bed)
        else:
            resolved_rt = self.audio_manager.get_room_tone()

        if resolved_rt and Path(resolved_rt).is_file():
            return [(Path(resolved_rt), [(0.0, max(0.1, total_duration))])]
        return []

    def build_audio_filter_graph(
        self,
        scenes: List[Dict[str, Any]],
        narration_audio: Path,
        bgm_path: Optional[Path] = None,
        room_tone_path: Optional[Path] = None,
        ambience_bed: Optional[str] = None,
        total_duration: Optional[float] = None,
    ) -> Tuple[List[str], str, Dict[str, Any]]:
        """Construct FFmpeg audio inputs and filter_complex string for 3-layer mix."""
        dur = float(total_duration if total_duration is not None else sum(float(s.get("duration", 0.0)) for s in scenes))
        dur = max(0.5, dur)

        resolved_bgm = (
            Path(bgm_path)
            if bgm_path and Path(bgm_path).is_file()
            else self.audio_manager.get_default_bgm()
        )
        audio_inputs: List[str] = ["-i", str(narration_audio), "-i", str(resolved_bgm)]
        next_input_idx = 3

        # Layer 1: Continuous environmental ambience stems (global or per-act)
        ambience_stems = self.resolve_ambience_stems(
            scenes=scenes,
            total_duration=dur,
            room_tone_path=room_tone_path,
            default_ambience_bed=ambience_bed,
        )
        ambience_nodes: List[Tuple[int, List[Tuple[float, float]]]] = []
        for stem_path, windows in ambience_stems:
            audio_inputs.extend(["-i", str(stem_path)])
            ambience_nodes.append((next_input_idx, windows))
            next_input_idx += 1

        # Layer 3: Beat-anchored SFX nodes & silence drops
        sfx_nodes: List[Tuple[int, int, float]] = []
        silence_intervals: List[Tuple[float, float]] = []

        for scene in scenes:
            scene_sfx_list: List[Tuple[str, float, Optional[float]]] = []
            if scene.get("sfx_cue"):
                scene_sfx_list.append((scene["sfx_cue"], 0.0, None))
            if scene.get("sfx_cues"):
                for cue in scene["sfx_cues"]:
                    if isinstance(cue, (list, tuple)) and len(cue) >= 2:
                        scene_sfx_list.append((cue[0], float(cue[1]), None))
            if scene.get("sfx"):
                raw_sfx = scene["sfx"]
                if isinstance(raw_sfx, list):
                    for item in raw_sfx:
                        if isinstance(item, dict):
                            scene_sfx_list.append((item.get("asset", ""), float(item.get("offset_s", 0.0)), item.get("volume")))
                        elif isinstance(item, str):
                            scene_sfx_list.append((item, 0.0, None))
                elif isinstance(raw_sfx, dict):
                    scene_sfx_list.append((raw_sfx.get("asset", ""), float(raw_sfx.get("offset_s", 0.0)), raw_sfx.get("volume")))

            bgm_action = scene.get("bgm_action", scene.get("bgm_mood", ""))
            if bgm_action in ["drop_to_silence", "silence", "mute"]:
                s_start = float(scene.get("start_time", 0.0))
                pause_s = float(scene.get("pause_after_s", scene.get("duration", 1.0)))
                silence_intervals.append((s_start, s_start + pause_s))

            for sfx_name, rel_offset, custom_vol in scene_sfx_list:
                if not sfx_name or str(sfx_name).strip().lower() == "none":
                    continue
                lookup_name = SFX_ALIASES.get(str(sfx_name).strip().lower(), sfx_name)
                try:
                    sfx_file = self.audio_manager.get_sfx(lookup_name)
                    audio_inputs.extend(["-i", str(sfx_file)])
                    delay_ms = max(0, int((float(scene.get("start_time", 0.0)) + rel_offset) * 1000))
                    clean_key = str(sfx_name).replace(".wav", "").replace(".mp3", "").lower()
                    default_gain = SFX_GAIN_TABLE.get(clean_key, SFX_GAIN_TABLE.get(lookup_name.replace(".wav", ""), 0.10))
                    gain = float(custom_vol) if custom_vol is not None else default_gain
                    sfx_nodes.append((next_input_idx, delay_ms, gain))
                    next_input_idx += 1
                except Exception as exc:
                    print(f"  [!] Optional SFX cue '{sfx_name}' unavailable ({exc}); skipping.")

        bgm_envelope_expr = self.audio_manager.calculate_emotional_bgm_envelope(
            scenes=scenes,
            total_duration=dur,
        )

        # Split narration once per sidechain consumer (BGM + optional ambience ducking)
        if ambience_nodes:
            vox_split = "asplit=3[vox_mix][vox_sc][vox_sc_amb]"
        else:
            vox_split = "asplit=2[vox_mix][vox_sc]"

        filter_parts: List[str] = [
            # Stream 1: Broadcast Narration Chain (EQ + De-ess + Light Compression)
            f"[1:a]highpass=f=85,equalizer=f=400:t=q:w=1.5:g=-2.5,equalizer=f=3400:t=q:w=1.2:g=2.2,equalizer=f=6500:t=q:w=2.0:g=-2.8,acompressor=threshold=0.18:ratio=3:attack=15:release=120,{vox_split}",
            # Stream 2: BGM with dynamic V2 emotional volume curve + sidechain ducking
            f"[2:a]aloop=loop=-1:size=2e+09,atrim=0:{dur:.2f},highpass=f=45,afade=t=out:st={max(0, dur - 1.5):.2f}:d=1.5,volume=eval=frame:volume='{bgm_envelope_expr}'[raw_bgm]",
            "[raw_bgm][vox_sc]sidechaincompress=threshold=0.035:ratio=5:attack=40:release=350[ducked_bgm]",
        ]

        if silence_intervals:
            vol_expr_parts = [f"between(t,{start:.2f},{end:.2f})" for start, end in silence_intervals]
            cond = "+".join(vol_expr_parts)
            filter_parts.append(f"[ducked_bgm]volume=eval=frame:volume='if({cond},0,1)'[ducked_bgm_cut]")
            bgm_mix_tag = "[ducked_bgm_cut]"
        else:
            bgm_mix_tag = "[ducked_bgm]"

        mix_inputs = ["[vox_mix]", bgm_mix_tag]

        # Layer 1: Continuous Environmental Ambience (-28 LUFS + voice-ducked)
        if ambience_nodes:
            amb_stem_tags: List[str] = []
            for idx_i, (node_idx, windows) in enumerate(ambience_nodes):
                tag = f"[amb_stem_{idx_i}]"
                is_full_span = len(windows) == 1 and windows[0][0] <= 0.05 and windows[0][1] >= (dur - 0.1)
                if is_full_span:
                    filter_parts.append(
                        f"[{node_idx}:a]aloop=loop=-1:size=2e+09,atrim=0:{dur:.2f},"
                        f"highpass=f=60,lowpass=f=7500{tag}"
                    )
                else:
                    win_expr = "+".join(f"between(t,{s:.2f},{e:.2f})" for s, e in windows)
                    filter_parts.append(
                        f"[{node_idx}:a]aloop=loop=-1:size=2e+09,atrim=0:{dur:.2f},"
                        f"highpass=f=60,lowpass=f=7500,"
                        f"volume=eval=frame:volume='if({win_expr},1,0)'{tag}"
                    )
                amb_stem_tags.append(tag)

            if len(amb_stem_tags) == 1:
                amb_raw_tag = amb_stem_tags[0]
            else:
                filter_parts.append(
                    f"{''.join(amb_stem_tags)}amix=inputs={len(amb_stem_tags)}:duration=first:dropout_transition=0[amb_combined]"
                )
                amb_raw_tag = "[amb_combined]"

            filter_parts.append(
                f"{amb_raw_tag}loudnorm=I=-28:TP=-3.0:LRA=7,aresample=48000[amb_leveled]"
            )
            filter_parts.append(
                "[amb_leveled][vox_sc_amb]sidechaincompress=threshold=0.03:ratio=4:attack=35:release=300[amb_ducked]"
            )
            mix_inputs.append("[amb_ducked]")

        # Layer 3: Beat-anchored SFX nodes
        for node_idx, delay, gain in sfx_nodes:
            filter_parts.append(f"[{node_idx}:a]adelay={delay}|{delay},volume={gain:.2f}[sfx{node_idx}]")
            mix_inputs.append(f"[sfx{node_idx}]")

        filter_parts.append(
            f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:duration=first:dropout_transition=0,"
            f"alimiter=limit=0.95,"
            f"loudnorm=I=-14:TP=-1.5:LRA=8[out_audio]"
        )
        audio_filter_str = ";".join(filter_parts)

        return audio_inputs, audio_filter_str, {
            "ambience_stems": [str(p) for p, _ in ambience_stems],
            "sfx_count": len(sfx_nodes),
            "bgm_path": str(resolved_bgm),
        }
