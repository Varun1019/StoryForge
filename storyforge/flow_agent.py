"""StoryForge Google Flow Video Generation & Flow Agent Storyboard Director.

Provides master prompt generation for Google Flow Agent, intelligent script
breakdown into 25-45 visual image beats for 1-3 minute Reels, comprehensive
cinematographic and character continuity prompt compilation, asset ingestion,
and sequential scene generation.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Dict, Any, List, Optional, Sequence, Tuple, Union

from storyforge.flow_client import FlowClient, FlowConnectionError, FlowQuotaExceededError
from storyforge.visual_intelligence import (
    VideoQualityController,
    VideoValidationResult,
    CharacterSpec,
    DEFAULT_STICKMAN_IDENTITY,
    DARK_COMIC_STYLE_HEADER,
    SURVIVAL_EXPLAINER_STYLE_HEADER,
    STRICT_NEGATIVE_CONSTRAINTS,
    get_character_reference_for_shot,
)
from storyforge.border_detector import BorderDetector
from storyforge.settings import is_auto_thumbnail_enabled

# ==============================================================================
# CREATIVE UNIVERSES & CHARACTER ANCHORS
# ==============================================================================

UNIVERSE_WANDERER = "wanderer"
UNIVERSE_EXPERIMENTAL = "experimental"

WANDERER_CHARACTER_DESCRIPTION = (
    "The Wanderer, male 2D graphic-novel dark comic stickman protagonist. "
    "Smooth warm ivory oval head, two vertical black pill-shaped eyes, neutral slit mouth. "
    "Distinctive brick-red folded-brim ribbed knit beanie, thick warm knitted winter scarf with "
    "alternating horizontal mustard-gold and rust-maroon stripes with dangling fringe, "
    "dark charcoal short-sleeved t-shirt, solid thin black stick arms and legs, rugged boots."
)

WANDERER_REFERENCE_RELATIVE_PATH = "references/brand_identity/ref_character_full_body.jpg"


@dataclass
class VisualBeat:
    """Detailed visual beat for Flow Agent image generation."""
    beat_index: int
    scene_index: int
    title: str
    narration_line: str
    duration_sec: float
    emotional_purpose: str  # SUSPENSE, DREAD, PANIC, REVEAL, DISCOVERY, SHOCK, CLIMAX
    shot_type: str  # ESTABLISHING_WIDE, MEDIUM_CHARACTER, CLOSE_UP_INTENSE, EXTREME_CLOSE_UP, OVER_THE_SHOULDER, POINT_OF_VIEW, LOW_ANGLE_HEROIC, HIGH_ANGLE_VULNERABLE
    camera_movement: str
    subject_position: str
    character_action: str
    character_pose: str
    character_expression: str
    character_gaze: str
    character_interaction: str
    environment_location: str
    background_details: str
    foreground_details: str
    weather_atmosphere: str
    time_of_day: str
    lighting_direction_intensity: str
    shadows_depth_focus: str
    continuity_prior_event: str
    continuity_current_action: str
    continuity_next_event: str
    continuity_persistent_elements: str
    compiled_prompt: Optional[str] = None
    motion_beat: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def select_motion_clip_beats(
    beats: List[VisualBeat],
    min_clips: int = 8,
    max_clips: int = 15,
) -> List[int]:
    """Select the top 8-15 climax/high-tension beats to flag as [MOTION CLIP] in prompts."""
    if not beats:
        return []
    total = len(beats)
    target_k = min(total, max(min_clips, min(max_clips, round(total * 0.15))))
    emotion_scores = {
        "CLIMAX": 5.0,
        "SHOCK": 4.5,
        "PANIC": 4.0,
        "REVEAL": 3.8,
        "DREAD": 3.0,
        "DISCOVERY": 2.0,
        "SUSPENSE": 1.0,
    }
    scored = []
    for idx, b in enumerate(beats):
        score = emotion_scores.get((b.emotional_purpose or "").upper(), 1.0)
        if getattr(b, "motion_beat", False):
            score += 10.0
        # Slight boost for opening hook and late-act climax beats
        rel = idx / max(1, total - 1)
        if idx == 0 or rel >= 0.72:
            score += 1.2
        scored.append((score, b.beat_index))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = sorted(item[1] for item in scored[:target_k])
    chosen_set = set(chosen)
    for b in beats:
        if b.beat_index in chosen_set:
            b.motion_beat = True
    return chosen


class FlowAgentDirector:
    """Orchestrates Flow Agent master prompt generation, visual beat breakdown, and asset management."""

    def __init__(
        self,
        workspace_dir: Optional[Path] = None,
        flow_client: Optional[FlowClient] = None,
    ):
        self.workspace_dir = Path(workspace_dir or Path.cwd()).resolve()
        self.flow_client = flow_client or FlowClient()
        self.video_qc = VideoQualityController()
        self.border_detector = BorderDetector()

    # --------------------------------------------------------------------------
    # 1. Flow Native Agent Capability & Honesty Probe
    # --------------------------------------------------------------------------
    def inspect_agent_capabilities(self) -> Dict[str, Any]:
        """Verify whether Flow native Agent mode is supported or if sequential generation is required."""
        return self.flow_client.probe_agent_capabilities()

    # --------------------------------------------------------------------------
    # 2. Character & Universe System
    # --------------------------------------------------------------------------
    def establish_character(
        self,
        character_name: str = "The Wanderer",
        custom_description: Optional[str] = None,
        reference_image: Optional[Path] = None,
        universe: str = UNIVERSE_WANDERER,
    ) -> Dict[str, Any]:
        """Establish character visual identity and resolve approved reference anchors.
        
        Supports two creative directions:
        A. Wanderer Universe: default recurring stickman protagonist with red beanie identity.
        B. Experimental Stories: custom characters, distinct silhouettes, and non-stickman styles.
        """
        ref_p: Optional[Path] = None

        if reference_image and Path(reference_image).is_file():
            ref_p = Path(reference_image).resolve()
        elif universe == UNIVERSE_WANDERER or "wanderer" in character_name.lower():
            default_ref = self.workspace_dir / WANDERER_REFERENCE_RELATIVE_PATH
            if default_ref.is_file():
                ref_p = default_ref.resolve()

        if universe == UNIVERSE_WANDERER or "wanderer" in character_name.lower():
            description = WANDERER_CHARACTER_DESCRIPTION
            name = "The Wanderer"
            archetype = "Red Beanie Stickman Survivor"
            palette = "Brick-red (#A03325), Warm ivory (#F9E8CE), Mustard gold (#DFA028), Rust maroon (#8C2B1D), Dark charcoal (#454242), Carbon black (#18181A)"
        else:
            name = character_name
            archetype = "Experimental Protagonist"
            description = custom_description or f"{character_name}, stylized character with consistent visual identity and clothing."
            palette = "Custom cinematic palette matching narrative tone"

        return {
            "name": name,
            "universe": universe,
            "archetype": archetype,
            "description": description,
            "color_palette": palette,
            "reference_image": ref_p,
            "established": ref_p is not None and ref_p.is_file(),
        }

    # --------------------------------------------------------------------------
    # 3. Intelligent Script Breakdown into 25-45 Visual Beats
    # --------------------------------------------------------------------------
    def decompose_script_to_visual_beats(
        self,
        script_data: Dict[str, Any],
        target_beats_range: Tuple[int, int] = (25, 45),
        aspect_ratio: str = "9:16",
        universe: str = UNIVERSE_WANDERER,
        character_spec: Optional[Dict[str, Any]] = None,
    ) -> List[VisualBeat]:
        """Break down a story script into 25-45 rich, narrative-driven visual image beats.
        
        Optimized for 1-3 minute vertical Reels with high visual variety,
        rapid 2.5-4.5 second visual pacing, and guaranteed camera anti-repetition.
        """
        raw_scenes = script_data.get("scenes", [])
        if not raw_scenes:
            raise ValueError("Script data contains no scenes to decompose.")

        char_info = self.establish_character(
            character_name=(character_spec.get("name") if character_spec else "The Wanderer"),
            custom_description=(character_spec.get("description") if character_spec else None),
            reference_image=(character_spec.get("reference_image") if character_spec else None),
            universe=universe,
        )

        min_beats, max_beats = target_beats_range

        # 1. Extract all narrative sentences across scenes
        narrative_units: List[Dict[str, Any]] = []
        for s_idx, scene in enumerate(raw_scenes, start=1):
            s_title = scene.get("title", f"Scene {s_idx}")
            s_narr = (scene.get("narration") or "").strip()
            s_vis = (scene.get("visual_description") or scene.get("video_prompt") or "").strip()
            s_emo = scene.get("emotion") or scene.get("emotional_purpose") or "SUSPENSE"
            s_sfx = scene.get("sfx_cue")

            # Split narration into sentences
            raw_sentences = [sent.strip() for sent in re.split(r"(?<=[.!?])\s+", s_narr) if sent.strip()]
            if not raw_sentences and s_narr:
                raw_sentences = [s_narr]

            for sent in raw_sentences:
                narrative_units.append({
                    "scene_index": s_idx,
                    "scene_title": s_title,
                    "sentence": sent,
                    "visual_context": s_vis,
                    "scene_emotion": s_emo,
                    "sfx_cue": s_sfx,
                })

        # 2. Subdivide or pad units to reach target beats if pacing requires it
        total_units = len(narrative_units)
        expanded_units: List[Dict[str, Any]] = []

        if total_units > max_beats:
            # Proportionally partition narrative sentences across max_beats bins to retain 100% of story arc
            target_count = max_beats
            for i in range(target_count):
                start = int(round(i * total_units / target_count))
                end = int(round((i + 1) * total_units / target_count))
                if start >= end:
                    end = min(total_units, start + 1)
                bin_units = narrative_units[start:end]
                combined_sent = " ".join(u["sentence"] for u in bin_units)
                first_u = bin_units[0]
                last_u = bin_units[-1]
                expanded_units.append({
                    "scene_index": first_u["scene_index"],
                    "scene_title": first_u["scene_title"],
                    "sentence": combined_sent,
                    "visual_context": first_u.get("visual_context", ""),
                    "scene_emotion": last_u.get("scene_emotion", "SUSPENSE"),
                    "sfx_cue": first_u.get("sfx_cue") or last_u.get("sfx_cue"),
                    "beat_role": "condensed_beat",
                })
        elif total_units < min_beats:
            # Expand each sentence with complementary visual beat pairs (Action -> Reaction / Detail / POV)
            expansion_factor = max(2, int(round(min_beats / max(1, total_units))))
            for unit in narrative_units:
                words = unit["sentence"].split()
                if len(words) >= 8:
                    mid = len(words) // 2
                    part1 = " ".join(words[:mid])
                    part2 = " ".join(words[mid:])
                    expanded_units.append({**unit, "sentence": part1, "beat_role": "action_setup"})
                    expanded_units.append({**unit, "sentence": part2, "beat_role": "reaction_detail"})
                else:
                    expanded_units.append({**unit, "beat_role": "primary_beat"})
                    expanded_units.append({**unit, "sentence": f"[Visual focus on scene environment] {unit['sentence']}", "beat_role": "environmental_reaction"})
            while len(expanded_units) < min_beats:
                target_idx = min(len(expanded_units) - 1, max(1, len(expanded_units) // 2))
                base = expanded_units[target_idx]
                clone = dict(base)
                clone["beat_role"] = "macro_detail_accent"
                expanded_units.insert(target_idx + 1, clone)
            if len(expanded_units) > max_beats:
                expanded_units = expanded_units[:max_beats]
        else:
            expanded_units = narrative_units

        # 3. Direct each beat with high visual variation and cinematographic depth
        camera_palette = [
            ("ESTABLISHING_WIDE", "Wide establishing shot", "slow_push_in", "center_mobile_safe_zone"),
            ("MEDIUM_CHARACTER", "Waist-level medium character shot", "pan_left", "rule_of_thirds_left"),
            ("CLOSE_UP_INTENSE", "Intense cinematic close-up on head and eyes", "fast_push_in", "center_mobile_safe_zone"),
            ("EXTREME_CLOSE_UP", "Macro focal close-up on key prop or trembling hands", "static_hold", "center_mobile_safe_zone"),
            ("OVER_THE_SHOULDER", "Over-the-shoulder framing past scarf towards obstacle", "pan_right", "foreground_silhouette"),
            ("POINT_OF_VIEW", "First-person subjective POV looking through protagonist eyes", "slow_push_in", "center_mobile_safe_zone"),
            ("LOW_ANGLE_HEROIC", "Low-angle dramatic worm's-eye perspective looking upward", "pan_up", "rule_of_thirds_right"),
            ("HIGH_ANGLE_VULNERABLE", "High-angle perspective looking downward from above", "pan_down", "background_isolated"),
        ]

        beats: List[VisualBeat] = []
        total_beats = len(expanded_units)
        prev_shot = ""

        # Environment continuity tracking
        location_tracker = script_data.get("setting") or "Abandoned Urban Megastructure"
        persistent_props = ["two-way radio", "flashlight"]

        for b_idx, u in enumerate(expanded_units, start=1):
            sent = u["sentence"]
            sent_lower = sent.lower()
            context_lower = (u.get("visual_context") or "").lower()

            # Classify emotional tone
            if any(k in sent_lower or k in context_lower for k in ["run", "flee", "breach", "alarm", "chase", "danger", "fast"]):
                emo = "PANIC"
            elif any(k in sent_lower or k in context_lower for k in ["reveal", "truth", "door opened", "discovered", "stared"]):
                emo = "REVEAL"
            elif any(k in sent_lower or k in context_lower for k in ["listen", "creak", "shadow", "whisper", "static", "frozen"]):
                emo = "DREAD"
            elif any(k in sent_lower or k in context_lower for k in ["shock", "sudden", "snapped", "blood", "eyes", "horror"]):
                emo = "SHOCK"
            elif b_idx == 1:
                emo = "SUSPENSE"
            elif b_idx == total_beats:
                emo = "CLIMAX"
            else:
                emo = u.get("scene_emotion") or "SUSPENSE"

            # Select camera shot with repetition guard
            if "look through" in sent_lower or "saw" in sent_lower or "peephole" in sent_lower:
                candidate_shot = "POINT_OF_VIEW"
            elif any(k in sent_lower for k in ["key", "dial", "lock", "switch", "radio", "handle", "fingers", "wire"]):
                candidate_shot = "EXTREME_CLOSE_UP"
            elif any(k in sent_lower for k in ["eyes", "breath", "face", "stared in horror"]):
                candidate_shot = "CLOSE_UP_INTENSE"
            elif b_idx == 1:
                candidate_shot = "ESTABLISHING_WIDE"
            elif b_idx == total_beats:
                candidate_shot = "CLOSE_UP_INTENSE" if emo in ["SHOCK", "CLIMAX"] else "ESTABLISHING_WIDE"
            else:
                # Rotate sequentially
                candidate_shot = camera_palette[(b_idx - 1) % len(camera_palette)][0]

            if candidate_shot == prev_shot:
                # Switch to alternative
                alts = [item[0] for item in camera_palette if item[0] != prev_shot]
                candidate_shot = alts[(b_idx) % len(alts)]
            prev_shot = candidate_shot

            # Find matching camera metadata
            cam_entry = next((item for item in camera_palette if item[0] == candidate_shot), camera_palette[1])
            shot_type, shot_desc, cam_move, subj_pos = cam_entry

            # Derive detailed character action, pose, expression, and gaze
            if emo in ["SHOCK", "HORROR"]:
                expr = "vertical black pill eyes widened in absolute stunned horror, slit mouth parted slightly"
                gaze = "fixed directly onto the terrifying anomaly ahead"
            elif emo in ["DREAD", "SUSPENSE"]:
                expr = "narrowed vertical black pill eyes scanning the perimeter with calculating vigilance"
                gaze = "angled sharply toward the shadows"
            elif emo in ["PANIC"]:
                expr = "tense wide vertical eyes, browline strained in hyper-adrenaline survival focus"
                gaze = "darting toward the exit route"
            else:
                expr = "calm, stoic vertical pill eyes observing the environment with intense survival focus"
                gaze = "focused steadily on the immediate objective"

            if any(k in sent_lower for k in ["pressed", "button", "slammed"]):
                pose = "frantic posture, thin black stick hand forcefully slamming into illuminated elevator button console"
                action = f"Desperately pressing elevator buttons during '{sent[:45]}...'"
                interaction = "Forceful physical striking of illuminated brass button panel"
            elif any(k in sent_lower for k in ["behind me", "behind"]):
                pose = "rigid frozen posture, head beginning to whip over shoulder in terror, eyes dilated"
                action = f"Detecting shadowy duplicate standing directly behind inside elevator cab during '{sent[:45]}...'"
                interaction = "Terrifying proximity dread inside confined elevator cab"
            elif any(k in sent_lower for k in ["bed", "camera", "phone", "notification"]):
                pose = "seated eerily motionless on mattress edge, hands resting flat, head tilting upward"
                action = f"Duplicate entity seated in bedroom slowly turning toward camera during '{sent[:45]}...'"
                interaction = "Slow deliberate head turn toward live security camera lens"
            elif candidate_shot == "EXTREME_CLOSE_UP":
                pose = "thin black stick hands with splayed fingers firmly gripping the mechanical apparatus"
                action = f"Fingers adjusting the mechanism during '{sent[:40]}...'"
                interaction = "Direct physical manipulation of foreground mechanical hardware"
            elif candidate_shot == "POINT_OF_VIEW":
                pose = "subjective first-person viewpoint, character hands briefly visible entering the lower frame"
                action = f"Looking directly at '{sent[:50]}...'"
                interaction = "Visual scanning of the immediate spatial anomaly"
            elif candidate_shot == "CLOSE_UP_INTENSE":
                pose = "taut neck posture, brick-red beanie brim casting subtle shadow across ivory brow, striped scarf wrapped high"
                action = f"Reacting with acute emotional dread to '{sent[:40]}...'"
                interaction = "Breath held rigid in stillness"
            elif candidate_shot == "OVER_THE_SHOULDER":
                pose = "angled three-quarters away from camera, left shoulder and scarf fringe framing foreground"
                action = f"Confronting the mystery of '{sent[:40]}...'"
                interaction = "Positioned defensively against doorframe or wall"
            else:
                pose = "dynamic grounded survivalist posture, knees slightly bent, center of gravity low"
                action = f"Actively navigating the environment during '{sent[:40]}...'"
                interaction = "Interacting with structural surroundings and persistent equipment"

            # Derive environment details
            if "elevator" in sent_lower:
                env_loc = "Vintage Brass Elevator Cab: Trapped Between Floors"
                bg_details = "Scratched brass interior cab walls, glowing red floor indicator lights, vertical floor button column with missing 13th button"
                fg_details = "Sliding brass elevator doors with rubber gasket edges, heavy metallic floor threshold"
            elif any(k in sent_lower for k in ["hallway", "corridor", "doors", "13th", "wallpaper"]):
                env_loc = "The Impossible 13th Floor Hallway"
                bg_details = "Identical repeating apartment doors receding into darkness, flickering art-deco sconce lights, peeling damask wallpaper"
                fg_details = "Narrow worn floral carpet runner, shadowy stairwell doorway at far corridor end"
            elif any(k in sent_lower for k in ["phone", "camera", "bed", "notification"]):
                env_loc = "Apartment Bedroom & Live Security Cam View"
                bg_details = "Monochrome night-vision security camera view of unmade mattress, dark window blinds, bedroom doorway"
                fg_details = "Glowing smartphone held in thin black stick hand displaying live infrared security alert video"
            elif "stair" in sent_lower or "staircase" in sent_lower:
                env_loc = "The 13th Floor Stairwell Landing"
                bg_details = "Open concrete emergency staircase, flickering overhead light tube, peeling hallway wallpaper"
                fg_details = "Disturbing duplicate stickman silhouette wearing identical brick-red beanie and striped scarf standing frozen"
            elif "rooftop" in sent_lower or "sky" in sent_lower or "tower" in sent_lower:
                env_loc = f"{location_tracker}: 30th Floor Rooftop Perch"
                bg_details = "Expansive dark city skyline, cold dead skyscrapers under overcast night clouds, distant transmission beacon"
                fg_details = "Rusted iron safety grating, ventilation shafts, loose gravel shifting underfoot"
            elif "subway" in sent_lower or "tunnel" in sent_lower:
                env_loc = f"{location_tracker}: Flooded Metro Concourse"
                bg_details = "Cracked subway tiles, rusted turnstiles, black vaulted tunnel opening"
                fg_details = "Murky shallow reflective water, broken glass shards, discarded metro tickets"
            else:
                env_loc = f"{location_tracker}: Enclosed Sector"
                bg_details = "Heavy bolted steel bulkheads, industrial control panels with amber indicator dials, pipework"
                fg_details = "Industrial grated catwalk, metallic rivets catching directional light"

            time_of_day = "Midnight / Dead of Night"
            weather_atm = "Cold, damp atmospheric mist, visible breath condensation, claustrophobic psychological tension"

            # Derive lighting & shadows
            if emo == "PANIC":
                lighting = "Pulsing amber and crimson emergency strobe cutting through darkness with stark contrast"
                shadows_focus = "Harsh elongated black shadows whipping across surfaces; razor-sharp focus on character"
            elif emo in ["REVEAL", "DISCOVERY"]:
                lighting = "Focused single-source directional spotlight or flashlight beam piercing dense gloom"
                shadows_focus = "Deep negative space surrounding a brightly illuminated golden circle; crisp subject focus"
            else:
                lighting = "Subtle cool blue moonlight rim lighting complemented by warm amber console indicator glow"
                shadows_focus = "Graduated soft cel-shaded shadows giving strong volumetric depth; clean midtone clarity"

            # Derive continuity links
            prior_ev = expanded_units[b_idx - 2]["sentence"] if b_idx > 1 else "Opening of narrative; establishing setting"
            next_ev = expanded_units[b_idx]["sentence"] if b_idx < total_beats else "Final climax resolution"

            # Upgraded pacing: 2.0-3.0s in 0:00-0:30 hook zone or climax/twist; 3.5-5.5s in main body
            cum_time = sum(b.duration_sec for b in beats)
            raw_dur = len(sent.split()) * 0.42
            if cum_time < 30.0 or emo in ["SHOCK", "CLIMAX", "PANIC", "HORROR"]:
                beat_dur = round(max(2.0, min(3.0, raw_dur)), 2)
            else:
                beat_dur = round(max(3.5, min(5.5, raw_dur)), 2)

            beat = VisualBeat(
                beat_index=b_idx,
                scene_index=u["scene_index"],
                title=f"{u['scene_title']} (Beat {b_idx})",
                narration_line=sent,
                duration_sec=beat_dur,
                emotional_purpose=emo,
                shot_type=shot_type,
                camera_movement=cam_move,
                subject_position=subj_pos,
                character_action=action,
                character_pose=pose,
                character_expression=expr,
                character_gaze=gaze,
                character_interaction=interaction,
                environment_location=env_loc,
                background_details=bg_details,
                foreground_details=fg_details,
                weather_atmosphere=weather_atm,
                time_of_day=time_of_day,
                lighting_direction_intensity=lighting,
                shadows_depth_focus=shadows_focus,
                continuity_prior_event=prior_ev,
                continuity_current_action=sent,
                continuity_next_event=next_ev,
                continuity_persistent_elements=", ".join(persistent_props),
            )
            beats.append(beat)

        select_motion_clip_beats(beats)
        return beats

    # --------------------------------------------------------------------------
    # 4. Detailed Image Prompt Builder for Every Beat
    # --------------------------------------------------------------------------
    def build_detailed_beat_prompt(
        self,
        beat: VisualBeat,
        total_beats: int,
        character_info: Dict[str, Any],
        universe: str = UNIVERSE_WANDERER,
        aspect_ratio: str = "9:16",
        style_preset: str = "dark_cinematic",
    ) -> Dict[str, str]:
        """Compile an exhaustive, four-dimensional image prompt for Google Flow.
        
        Strictly covers:
        - Character (appearance, clothing, pose, expression, gaze, frame position, object interaction)
        - Environment (exact location, background, foreground, weather, time)
        - Cinematography (shot type, angle, distance, subject placement, lighting, shadows, focus)
        - Story Continuity (what happened before, happening now, what happens next, persistent items)
        """
        is_wanderer = (universe == UNIVERSE_WANDERER) or ("wanderer" in character_info.get("name", "").lower())
        char_desc = character_info.get("description", WANDERER_CHARACTER_DESCRIPTION)

        if aspect_ratio == "16:9":
            comp_rule = "Native 16:9 widescreen composition with expansive horizontal environmental storytelling."
        else:
            comp_rule = "Native 9:16 vertical mobile composition with subject centered within vertical safe-zone (30%-70% height)."

        # Style Header
        if style_preset in ["earthy_explainer", "earthy"]:
            style_desc = (
                "Cinematic 2D hand-drawn graphic-novel illustration, earthy cel-shaded explainer animation style. "
                "Thick dark charcoal ink linework, muted earthy color palette with warm golden highlights, "
                "clean illustrated architectural textures, full-bleed borderless artwork edge-to-edge."
            )
        else:
            style_desc = (
                "Cinematic 2D graphic-novel dark comic illustration, professional animated thriller style. "
                "Crisp bold black ink outlines, clean cel-shaded color fills, readable midtones, rich atmospheric lighting, "
                "single continuous cinematic frame, edge-to-edge full canvas illustration, completely borderless."
            )

        # Character Block
        if is_wanderer:
            char_block = (
                f"- Appearance & Clothing: {char_desc}\n"
                f"- Body Position & Pose: {beat.character_pose}\n"
                f"- Facial Expression & Emotion: {beat.character_expression}\n"
                f"- Direction of Gaze: {beat.character_gaze}\n"
                f"- Position in Frame: {beat.subject_position.replace('_', ' ').title()}\n"
                f"- Interaction with Nearby Objects: {beat.character_interaction}"
            )
        else:
            char_block = (
                f"- Appearance & Clothing: {char_desc}\n"
                f"- Body Position & Pose: {beat.character_pose}\n"
                f"- Facial Expression & Emotion: {beat.character_expression}\n"
                f"- Direction of Gaze: {beat.character_gaze}\n"
                f"- Position in Frame: {beat.subject_position.replace('_', ' ').title()}\n"
                f"- Interaction with Nearby Objects: {beat.character_interaction}"
            )

        # Environment Block
        env_block = (
            f"- Exact Location: {beat.environment_location}\n"
            f"- Background Architecture & Objects: {beat.background_details}\n"
            f"- Foreground & Midground Details: {beat.foreground_details}\n"
            f"- Weather & Atmosphere: {beat.weather_atmosphere}\n"
            f"- Time of Day: {beat.time_of_day}"
        )

        # Cinematography Block
        cine_block = (
            f"- Shot Type & Camera Angle: {beat.shot_type.replace('_', ' ').title()} ({comp_rule})\n"
            f"- Camera Movement Intent: {beat.camera_movement.replace('_', ' ').title()}\n"
            f"- Subject Placement & Composition: {beat.subject_position.replace('_', ' ').title()}\n"
            f"- Lighting Direction & Intensity: {beat.lighting_direction_intensity}\n"
            f"- Shadows, Depth & Perspective: {beat.shadows_depth_focus}\n"
            f"- Visual Focus: Sharp hero subject clarity with atmospheric depth in background"
        )

        # Story Continuity Block
        cont_block = (
            f"- What Happened Immediately Before: {beat.continuity_prior_event}\n"
            f"- What Is Happening in This Image: {beat.continuity_current_action}\n"
            f"- What Happens in Next Image: {beat.continuity_next_event}\n"
            f"- Consistent Character Details & Persistent Objects: {beat.continuity_persistent_elements}"
        )

        # Negative Constraints
        neg_block = STRICT_NEGATIVE_CONSTRAINTS

        # Unified single-prompt synthesis for Flow
        concise_prompt = (
            f"{style_desc} "
            f"Framing: {beat.shot_type.replace('_', ' ').title()} ({aspect_ratio}). "
            f"Character: {char_desc}. Pose: {beat.character_pose}; {beat.character_expression}. "
            f"Scene Action: {beat.continuity_current_action}. "
            f"Setting: {beat.environment_location}, {beat.background_details}. Foreground: {beat.foreground_details}. "
            f"Lighting: {beat.lighting_direction_intensity}. "
            f"Continuity: Persistent props {beat.continuity_persistent_elements}. "
            f"{comp_rule} {neg_block}"
        )
        concise_prompt = re.sub(r"\s{2,}", " ", concise_prompt).strip()

        return {
            "style_header": style_desc,
            "character_block": char_block,
            "environment_block": env_block,
            "cinematography_block": cine_block,
            "continuity_block": cont_block,
            "negative_block": neg_block,
            "concise_prompt": concise_prompt,
        }

    # --------------------------------------------------------------------------
    # 5. Master Prompt Generation for Flow Agent (All 9 Sections)
    # --------------------------------------------------------------------------
    def generate_master_agent_prompt(
        self,
        story_data: Dict[str, Any],
        visual_beats: Optional[List[VisualBeat]] = None,
        universe: str = UNIVERSE_WANDERER,
        style_preset: str = "dark_cinematic",
        aspect_ratio: str = "9:16",
        character_spec: Optional[Dict[str, Any]] = None,
        target_beats_range: Tuple[int, int] = (25, 45),
    ) -> Tuple[str, List[VisualBeat]]:
        """Generate ONE comprehensive, detailed Flow Agent master prompt containing all 9 required sections.
        
        Outputs formatted text ready for the user to paste directly into Google Flow Agent.
        Does NOT falsely claim that StoryForge submitted or started Flow Agent generation.
        """
        title = story_data.get("story_title") or story_data.get("title", "Untitled StoryForge Story")
        genre = story_data.get("genre", "Suspense Thriller")
        summary = story_data.get("summary") or story_data.get("story_summary", "")

        # 1. Establish character
        char_info = self.establish_character(
            character_name=(character_spec.get("name") if character_spec else "The Wanderer"),
            custom_description=(character_spec.get("description") if character_spec else None),
            reference_image=(character_spec.get("reference_image") if character_spec else None),
            universe=universe,
        )

        # 2. Decompose beats if not provided
        beats = visual_beats or self.decompose_script_to_visual_beats(
            script_data=story_data,
            target_beats_range=target_beats_range,
            aspect_ratio=aspect_ratio,
            universe=universe,
            character_spec=character_spec,
        )

        total_beats = len(beats)
        total_dur = sum(b.duration_sec for b in beats)

        # Assemble Master Prompt Sections
        p_lines: List[str] = [
            "================================================================================",
            "🎬 STORYFORGE GOOGLE FLOW AGENT MASTER STORYBOARD DIRECTIVE",
            "================================================================================",
            f"PROJECT TITLE:         {title}",
            f"GENRE & TONE:          {genre}",
            f"TARGET ASPECT RATIO:   {aspect_ratio} ({'1080x1920 Vertical Mobile Safe-Zone' if aspect_ratio == '9:16' else '1920x1080 Horizontal Master'})",
            f"CREATIVE UNIVERSE:     {universe.upper()} ({char_info['name']})",
            f"TOTAL VISUAL BEATS:    {total_beats} individual image beats",
            f"ESTIMATED DURATION:    ~{total_dur:.1f}s ({total_dur / 60:.1f} minutes)",
            "================================================================================",
            "",
            "### SECTION 1: OVERALL VISUAL STYLE & INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            "Generate a continuous sequence of standalone, high-impact illustrated story frames in the following style:",
            "- Aesthetic: 2D graphic-novel dark comic illustration, professional animated thriller style.",
            "- Linework: Crisp, bold, uniform dark black ink outlines, clean closed vector-style contours.",
            "- Color & Shading: Clean cel-shaded fills, rich atmospheric lighting, muted narrative palette with vivid focal highlights.",
            "- Canvas Bleed: Single continuous cinematic frame, edge-to-edge full canvas illustration, completely borderless.",
            "- Absolute Rules: Strictly ZERO white borders, NO decorative photo margins, NO letterbox bars, NO split-screen panels, NO comic book text captions, NO speech bubbles, NO subtitles, NO 3D CGI photorealism.",
            "",
            "### SECTION 2: CHARACTER REFERENCE & CONSISTENCY INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            f"Primary Character: {char_info['name']} ({char_info['archetype']})",
            f"Identity & Attire: {char_info['description']}",
            f"Color Palette:     {char_info['color_palette']}",
            f"Reference Anchor:  {'ref_character_full_body.jpg' if char_info.get('reference_image') else 'Brand identity anchor'}",
            "",
            "Character Continuity Mandatory Rules:",
            "1. When The Wanderer appears, he MUST wear the folded-brim brick-red knit beanie and mustard/maroon striped scarf.",
            "2. His head is a smooth warm ivory oval with two vertical pill-shaped black eyes and slit mouth; NEVER render hair, human skin textures, or a bare head.",
            "3. Limbs are solid thin black stick arms and legs with dark charcoal shirt.",
            "4. All costume details must remain 100% consistent across every consecutive shot.",
            "",
            "### SECTION 3: COMPLETE STORY CONTEXT",
            "--------------------------------------------------------------------------------",
            f"Title:   {title}",
            f"Genre:   {genre}",
            f"Premise: {summary}",
            "Narrative Arc: High-retention psychological thriller structure; begins with an urgent hook, escalates mystery, tightens claustrophobic dread, and peaks with a memorable climactic revelation.",
            "",
            "### SECTION 4: NUMBERED IMAGE-GENERATION INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            f"Please generate the following {total_beats} sequential images in EXACT numerical order.",
            "Each image corresponds to a critical story beat with unique camera framing, emotional progression, and physical action.",
            "Maintain complete continuity of lighting, environment, character clothing, and persistent props across every frame.",
            "",
            "### SECTION 5: DETAILED INDIVIDUAL DESCRIPTIONS FOR EVERY IMAGE",
            "--------------------------------------------------------------------------------",
        ]

        # Flag top 8-15 climax beats as [MOTION CLIP]
        motion_indices = set(select_motion_clip_beats(beats))

        # Generate individual beat descriptions
        for b in beats:
            details = self.build_detailed_beat_prompt(
                beat=b,
                total_beats=total_beats,
                character_info=char_info,
                universe=universe,
                aspect_ratio=aspect_ratio,
                style_preset=style_preset,
            )
            b.compiled_prompt = details["concise_prompt"]
            motion_tag = " [MOTION CLIP]" if (b.motion_beat or b.beat_index in motion_indices) else ""

            p_lines.extend([
                f"--- [IMAGE BEAT {b.beat_index:02d} OF {total_beats:02d}]{motion_tag}: {b.title} ---",
                f"Spoken Narration: \"{b.narration_line}\"",
                f"Emotional Purpose: {b.emotional_purpose} | Duration: {b.duration_sec:.1f}s",
                "",
                "[1. CHARACTER SPECIFICATION]",
                details["character_block"],
                "",
                "[2. ENVIRONMENT & SETTING]",
                details["environment_block"],
                "",
                "[3. CINEMATOGRAPHY & LIGHTING]",
                details["cinematography_block"],
                "",
                "[4. STORY CONTINUITY & PERSISTENT ELEMENTS]",
                details["continuity_block"],
                "",
                "[PROMPT PAYLOAD FOR THIS BEAT]:",
                details["concise_prompt"],
                "",
            ])

        # Sections 6-9
        p_lines.extend([
            "### SECTION 6: CONTINUITY INSTRUCTIONS BETWEEN CONSECUTIVE IMAGES",
            "--------------------------------------------------------------------------------",
            "1. Spatial Logic: Character movement must obey physical continuity from frame to frame.",
            "2. Persistent Props: Keys, flashlight, radio, and environment damage introduced in early beats must remain visible in subsequent beats.",
            "3. Lighting Transitions: Shifts between daylight, twilight, flashlight beams, and darkness must follow the environmental timeline without sudden random palette swaps.",
            "4. Costume Permanence: Never alter or remove the character's beanie, scarf, or garments.",
            "",
            "### SECTION 7: COMPOSITION AND CAMERA INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            f"1. Aspect Ratio: Strict native {aspect_ratio} composition.",
            f"2. Framing Safe Zone: Keep critical character action and expressions inside the vertical 30% to 70% safe area to prevent UI overlap on mobile screens.",
            "3. Anti-Repetition Guard: Do not reuse consecutive identical shot types. Alternate dynamically between Establishing Wides, Mediums, Close-Ups, POV, and Over-the-Shoulder angles.",
            "4. Depth & Contrast: Maintain clear separation between foreground silhouette, crisp midground subject, and atmospheric background gloom.",
            "",
            "### SECTION 8: NEGATIVE CONSTRAINTS",
            "--------------------------------------------------------------------------------",
            STRICT_NEGATIVE_CONSTRAINTS,
            "",
            "### SECTION 9: FINAL SEQUENCE & IMAGE-COUNT REQUIREMENTS",
            "--------------------------------------------------------------------------------",
            f"1. Exact Count: Deliver exactly {total_beats} finished, borderless illustrations.",
            "2. File Naming: Save frames sequentially as scene_01.jpg, scene_02.jpg, ... scene_N.jpg.",
            "3. Delivery: Output full-bleed high-resolution images ready for StoryForge video rendering.",
            "================================================================================",
        ])

        # Section 10: Dedicated Independent Thumbnail Prompt (Story-Context Details Rule)
        from storyforge.thumbnail_generator import ThumbnailGenerator
        thumb_gen = ThumbnailGenerator(workspace_dir=self.workspace_dir)
        thumb_analysis = thumb_gen.analyze_story_for_thumbnail(story_data)
        thumb_prompt = thumb_gen.build_thumbnail_prompt(
            analysis=thumb_analysis,
            aspect_ratio=aspect_ratio,
            style_preset=style_preset,
        )
        is_subsequent = thumb_analysis.get("is_subsequent_part", False)
        part_num = thumb_analysis.get("part_number", 1)
        premise_rule_text = (
            f"MANDATORY (Part {part_num}): Core story premise detail is required in thumbnail prompt "
            f"so viewers immediately know what the ongoing story is about."
            if is_subsequent
            else "OPTIONAL (Standalone / Part 1): Explicit story-premise text/detail is optional—only included if it genuinely strengthens the hook."
        )

        p_lines.extend([
            "",
            "### SECTION 10: DEDICATED INDEPENDENT THUMBNAIL PROMPT",
            "--------------------------------------------------------------------------------",
            f"Target Aspect Ratio: {aspect_ratio} ({'1080x1920 Vertical' if aspect_ratio == '9:16' else '1920x1080 Horizontal Master'})",
            "1-Second Mobile Glance Test Rules (Bright High-Visibility Theme Default):",
            "- 3-Element Maximum Rule: Stickman Survivor (large, zoomed-in, bold black ink outlines, eyes in upper third) + Immediate Threat + optional Focal Object/Counter.",
            "- Bright, High-Visibility Palette: Crisp daylight sky, bright outdoor scene, vibrant sunlit-orange / hazard-yellow / electric-cyan backdrop with punchy saturation and crisp bright key lighting (NEVER pitch-black, muddy grey, or heavily shadowed backgrounds).",
            "- Never reuse a wide scenic beat frame—always compose a dedicated, zoomed-in, exaggerated focal shot.",
            "- Strict Text Rules: 0 to 3 words MAX in heavy bold sans-serif with clean high-contrast outline stroke (top-left or top-center safe zone ONLY; NEVER bottom-right timestamp badge zone; NEVER repeat video title; NEVER duplicate text between in-scene signs and hook text).",
            f"Story-Context Details Rule: {premise_rule_text}",
            f"Poster Concept: High-Impact Independent Thumbnail for \"{title}\"",
            "",
            "Thumbnail Prompt:",
            thumb_prompt,
            "================================================================================",
        ])

        master_text = "\n".join(p_lines)
        return master_text, beats

    def generate_thumbnail_prompt_section(
        self,
        story_data: Dict[str, Any],
        aspect_ratio: str = "16:9",
        style_preset: str = "dark_cinematic",
        channel: Optional[str] = None,
        thumbnail_theme: Optional[str] = None,
    ) -> str:
        """Generate Section 4 Dedicated Independent Thumbnail Prompt obeying Bright-Theme High-CTR & Story-Context rules."""
        from storyforge.thumbnail_generator import ThumbnailGenerator
        thumb_gen = ThumbnailGenerator(workspace_dir=self.workspace_dir)
        thumb_analysis = thumb_gen.analyze_story_for_thumbnail(story_data, thumbnail_theme=thumbnail_theme)
        thumb_prompt = thumb_gen.build_thumbnail_prompt(
            analysis=thumb_analysis,
            aspect_ratio=aspect_ratio,
            style_preset=style_preset,
            channel=channel or story_data.get("channel"),
            thumbnail_theme=thumbnail_theme,
        )
        is_subsequent = thumb_analysis.get("is_subsequent_part", False)
        part_num = thumb_analysis.get("part_number", 1)
        premise_rule = (
            f"MANDATORY: Core story/video premise detail is required in thumbnail prompt for Part {part_num} "
            f"so viewers immediately recognize the ongoing story."
            if is_subsequent
            else "OPTIONAL: Explicit story-premise text/details in thumbnail prompt is optional for Standalone / Part 1."
        )
        return (
            "================================================================================\n"
            "### SECTION 4: DEDICATED INDEPENDENT THUMBNAIL PROMPT\n"
            "================================================================================\n"
            f"Target Aspect Ratio: {aspect_ratio}\n"
            "3-Element Maximum Rule: Survivor (large zoomed-in, bold black ink outlines, eyes in upper third) + Immediate Threat + optional Focal Object/Counter.\n"
            "Bright High-Visibility Theme: Vivid daylight/sunlit-orange/hazard-yellow/electric-cyan background, punchy saturation, crisp bright key lighting (never pitch-black or muddy grey).\n"
            "Strict Text Rule: 0-3 words max in heavy bold sans-serif with clean outline stroke in top-left/top-center safe zone (NEVER repeat title, NEVER duplicate in-scene sign text, NEVER bottom-right).\n"
            f"Story-Context Details Rule: {premise_rule}\n"
            f"Poster Concept: High-Impact Independent Poster for \"{story_data.get('story_title') or story_data.get('title', 'Story')}\"\n\n"
            "Prompt:\n"
            f"{thumb_prompt}\n"
            "================================================================================"
        )

    # --------------------------------------------------------------------------
    # 6. Save Master Prompt Bundle & User Instructions (with Batch Support)
    # --------------------------------------------------------------------------
    def generate_batch_prompt(
        self,
        story_data: Dict[str, Any],
        batch_beats: List[VisualBeat],
        batch_idx: int,
        total_batches: int,
        total_beats: int,
        universe: str = UNIVERSE_WANDERER,
        style_preset: str = "dark_cinematic",
        aspect_ratio: str = "9:16",
        character_spec: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Compile a standalone prompt for Batch X of Y (e.g. 10 images) ready for Flow Agent turn limit."""
        title = story_data.get("story_title") or story_data.get("title", "Untitled StoryForge Story")
        genre = story_data.get("genre", "Suspense Thriller")
        summary = story_data.get("summary") or story_data.get("story_summary", "")

        char_info = self.establish_character(
            character_name=(character_spec.get("name") if character_spec else "The Wanderer"),
            custom_description=(character_spec.get("description") if character_spec else None),
            reference_image=(character_spec.get("reference_image") if character_spec else None),
            universe=universe,
        )

        first_beat = batch_beats[0].beat_index
        last_beat = batch_beats[-1].beat_index
        batch_count = len(batch_beats)

        lines: List[str] = [
            "================================================================================",
            f"🎬 STORYFORGE FLOW AGENT DIRECTIVE — BATCH {batch_idx:02d} OF {total_batches:02d}",
            f"PROJECT: {title} | BEATS {first_beat:02d} TO {last_beat:02d} (OF {total_beats:02d} TOTAL)",
            "================================================================================",
            f"TARGET ASPECT RATIO: {aspect_ratio} ({'1080x1920 Vertical Mobile Safe-Zone' if aspect_ratio == '9:16' else '1920x1080 Landscape'})",
            f"BATCH SCOPE:         {batch_count} sequential images (Images {first_beat:02d} through {last_beat:02d})",
            f"CHARACTER ANCHOR:    {char_info['name']} (Ref: ref_character_full_body.jpg)",
            "================================================================================",
            "",
            "### SECTION 1: OVERALL VISUAL STYLE & INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            "Generate standalone, high-impact illustrated story frames in the following style:",
            "- Aesthetic: 2D graphic-novel dark comic illustration, professional animated thriller style.",
            "- Linework: Crisp, bold, uniform dark black ink outlines, clean closed vector-style contours.",
            "- Color & Shading: Clean cel-shaded fills, rich atmospheric lighting, muted narrative palette with vivid focal highlights.",
            "- Canvas Bleed: Single continuous cinematic frame, edge-to-edge full canvas illustration, completely borderless.",
            "- Absolute Rules: Strictly ZERO white borders, NO decorative photo margins, NO letterbox bars, NO split-screen panels, NO comic book text captions, NO speech bubbles, NO subtitles, NO 3D CGI photorealism.",
            "",
            "### SECTION 2: CHARACTER REFERENCE & CONSISTENCY INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            f"Primary Character: {char_info['name']} ({char_info['archetype']})",
            f"Identity & Attire: {char_info['description']}",
            f"Color Palette:     {char_info['color_palette']}",
            "Mandatory Rules: When The Wanderer appears, he MUST wear the folded-brim brick-red knit beanie and mustard/maroon striped scarf. Head is smooth warm ivory oval with vertical pill eyes. Thin black stick limbs.",
            "",
            "### SECTION 3: BATCH NARRATIVE CONTEXT",
            "--------------------------------------------------------------------------------",
            f"Title: {title} | Genre: {genre}",
            f"Overall Story: {summary}",
            f"Batch Context: Generating Part {batch_idx} of {total_batches} covering Beats {first_beat:02d} to {last_beat:02d} in exact numerical order.",
            "",
            "### SECTION 4: NUMBERED IMAGE-GENERATION INSTRUCTIONS FOR THIS BATCH",
            "--------------------------------------------------------------------------------",
            f"Please generate the following {batch_count} sequential images in EXACT numerical order.",
            "",
            "### SECTION 5: DETAILED INDIVIDUAL DESCRIPTIONS FOR EVERY IMAGE IN THIS BATCH",
            "--------------------------------------------------------------------------------",
        ]

        for b in batch_beats:
            details = self.build_detailed_beat_prompt(
                beat=b,
                total_beats=total_beats,
                character_info=char_info,
                universe=universe,
                aspect_ratio=aspect_ratio,
                style_preset=style_preset,
            )
            motion_tag = " [MOTION CLIP]" if getattr(b, "motion_beat", False) else ""
            lines.extend([
                f"--- [IMAGE BEAT {b.beat_index:02d} OF {total_beats:02d}]{motion_tag}: {b.title} ---",
                f"Spoken Narration: \"{b.narration_line}\"",
                f"Emotional Purpose: {b.emotional_purpose} | Duration: {b.duration_sec:.1f}s",
                "",
                "[1. CHARACTER SPECIFICATION]",
                details["character_block"],
                "",
                "[2. ENVIRONMENT & SETTING]",
                details["environment_block"],
                "",
                "[3. CINEMATOGRAPHY & LIGHTING]",
                details["cinematography_block"],
                "",
                "[4. STORY CONTINUITY & PERSISTENT ELEMENTS]",
                details["continuity_block"],
                "",
                "[PROMPT PAYLOAD FOR THIS BEAT]:",
                details["concise_prompt"],
                "",
            ])

        lines.extend([
            "### SECTION 6: BATCH CONTINUITY INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            "1. Maintain seamless visual and lighting continuity with prior and upcoming beats.",
            "2. Keep character costume, beanie ribbing, scarf stripes, and props 100% consistent.",
            "",
            "### SECTION 7: COMPOSITION AND CAMERA INSTRUCTIONS",
            "--------------------------------------------------------------------------------",
            f"1. Strict native {aspect_ratio} composition.",
            "2. Keep critical action inside the central 30%-70% vertical safe zone for mobile UI.",
            "3. High contrast, sharp midtone clarity, deep atmospheric negative space.",
            "",
            "### SECTION 8: NEGATIVE CONSTRAINTS",
            "--------------------------------------------------------------------------------",
            STRICT_NEGATIVE_CONSTRAINTS,
            "",
            "### SECTION 9: BATCH DELIVERY REQUIREMENTS",
            "--------------------------------------------------------------------------------",
            f"1. Deliver exactly {batch_count} finished, borderless illustrations for Beats {first_beat:02d} through {last_beat:02d}.",
            f"2. Save frames sequentially as scene_{first_beat:02d}.jpg through scene_{last_beat:02d}.jpg.",
            "================================================================================",
        ])

        return "\n".join(lines)

    def render_flow_master_prompt_md(
        self,
        story_data: Dict[str, Any],
        visual_beats: List[VisualBeat],
        aspect_ratio: str = "16:9",
        style_preset: str = "dark_cinematic",
        character_spec: Optional[Dict[str, Any]] = None,
        thumb_prompt: Optional[str] = None,
    ) -> str:
        """Render the rich 4-section `.md` Flow Agent Master Storyboard Directive matching reference format."""
        title = story_data.get("story_title") or story_data.get("title", "Untitled StoryForge Story")
        genre = story_data.get("genre", "2D Gritty Stickman Psychological Mystery / Urban Thriller")
        total_beats = len(visual_beats)
        total_dur = sum(b.duration_sec for b in visual_beats)
        mins = int(total_dur // 60)
        secs = int(round(total_dur % 60))
        runtime_str = f"{mins}:{secs:02d}"

        ar_label = (
            "16:9 Widescreen (1920x1080 YouTube Long-Form)"
            if aspect_ratio == "16:9"
            else "9:16 Vertical (1080x1920 Shorts/Reels)"
        )
        ar_beat_label = "16:9 Widescreen (1920x1080)" if aspect_ratio == "16:9" else "9:16 Vertical (1080x1920)"
        voice_profile = (
            "StoryForge Voice Option A (`6f7af622`, Rooftop Survivor) via VoiceStudio port 3900"
            if aspect_ratio == "16:9"
            else "StoryForge Voice Option B (`f40a915e`, Midnight Thrift) via VoiceStudio port 3900"
        )

        num_batches = max(1, (total_beats + 23) // 24)
        palette_desc = (
            "gritty muted industrial & sunlit ocean colors"
            if any(k in (title + " " + genre).lower() for k in ["train", "ocean", "ship", "sea", "industrial"])
            else "gritty muted urban colors"
        )
        mandatory_suffix = (
            f"2D hand-drawn stickman cartoon style, clean dark ink outlines, {palette_desc}, "
            f"moody atmospheric lighting, {aspect_ratio} aspect ratio."
        )

        char_tag = (
            character_spec.get("description")
            if character_spec and character_spec.get("description")
            else "a 2D hand-drawn stickman with a round cream head, simple dot eyes, reddish-brown beanie, red-and-gold striped scarf, and dark grey t-shirt"
        )
        char_name = (character_spec.get("name") if character_spec and character_spec.get("name") else "Main Protagonist (Narrator)")

        shot_desc_map = {
            "ESTABLISHING_WIDE": "Dramatic wide establishing shot",
            "MEDIUM_CHARACTER": "Tense medium action shot",
            "CLOSE_UP_INTENSE": "Tight emotional close-up",
            "EXTREME_CLOSE_UP": "Extreme close-up",
            "LOW_ANGLE_HEROIC": "Dynamic low-angle shot",
            "HIGH_ANGLE_VULNERABLE": "Chilling high-angle wide shot",
            "OVER_THE_SHOULDER": "Tense over-the-shoulder shot",
            "POINT_OF_VIEW": "Subjective first-person POV shot",
        }

        hook_end = min(12, total_beats)
        pacing_summary = (
            f"Hook (Beats 1–{hook_end} | 2.0–3.0s each), "
            f"Main Body (Beats {hook_end + 1}–{total_beats} | 3.5–5.5s, tightening to 2.0–3.0s on twists)"
            if total_beats > hook_end
            else f"Hook (Beats 1–{total_beats} | 2.0–3.0s each)"
        )

        lines: List[str] = [
            "================================================================================",
            "🎬 STORYFORGE GOOGLE FLOW AGENT MASTER STORYBOARD DIRECTIVE",
            "================================================================================",
            f"PROJECT TITLE:         {str(title).upper()}",
            f"GENRE & TONE:          {genre}",
            f"TARGET ASPECT RATIO:   {ar_label}",
            f"TOTAL VISUAL BEATS:    {total_beats} Sequential Image Beats across {num_batches} Batch(es) of 24 (approx. {runtime_str} runtime)",
            f"TARGET PACING:         {pacing_summary}",
            f"VOICE PROFILE:         {voice_profile}",
            "================================================================================",
            "",
            "### SECTION 1: GLOBAL STYLE & ART DIRECTIVES",
            "--------------------------------------------------------------------------------",
            f"Generate {total_beats} sequential, standalone, borderless {ar_beat_label} full-bleed illustrated frames across {num_batches} batch(es) of 24:",
            "- Art Style: 2D hand-drawn stickman cartoon style, gritty psychological mystery / survival thriller aesthetic.",
            "- Linework: Clean, deliberate dark ink outlines with subtle atmospheric shading, crosshatching, and dynamic environmental detail.",
            f"- Palette & Lighting: {palette_desc.capitalize()} paired with moody atmospheric lighting and high-contrast focal illumination.",
            f"- Canvas: Full-bleed {ar_beat_label}. Single continuous cinematic frame, edge-to-edge illustration.",
            "- Prohibitions: Strictly ZERO white margins, NO decorative photo borders, NO letterbox bars, NO split-panel comic gutters, NO comic speech bubbles, NO subtitles, NO 3D photorealism.",
            "- Mandatory Prompt Suffix: Every single image prompt ends verbatim with:",
            f"  `{mandatory_suffix}`",
            "",
            "### SECTION 2: CHARACTER & PROP CONTINUITY RULES",
            "--------------------------------------------------------------------------------",
            f"1. {char_name}:",
            f"   - Exact Appearance Tag: `{char_tag}`",
        ]

        extra_chars = story_data.get("characters") or []
        for idx_c, ch in enumerate(extra_chars, start=2):
            if isinstance(ch, dict) and ch.get("name") and ch.get("description"):
                lines.extend([
                    f"{idx_c}. {ch['name']}:",
                    f"   - Exact Appearance Tag: `{ch['description']}`",
                ])

        lines.extend([
            "",
            "================================================================================",
            f"### SECTION 3: SEQUENTIAL {total_beats}-IMAGE MASTER PROMPT LIST",
            "================================================================================",
        ])

        pad_w = 3 if total_beats >= 100 else 2
        for batch_start in range(0, total_beats, 24):
            batch_num = (batch_start // 24) + 1
            batch_end = min(total_beats, batch_start + 24)
            lines.extend([
                "",
                "--------------------------------------------------------------------------------",
                f"BATCH {batch_num} (IMAGES {batch_start + 1}–{batch_end})",
                "--------------------------------------------------------------------------------",
            ])
            for b in visual_beats[batch_start:batch_end]:
                shot_phrase = shot_desc_map.get(b.shot_type, "Cinematic medium shot")
                env_loc = b.environment_location or "Atmospheric interior setting"
                bg = b.background_details or ""
                fg = b.foreground_details or ""
                pose = b.character_pose or b.character_action or ""
                expr = b.character_expression or ""
                lighting = b.lighting_direction_intensity or ""
                action_text = b.continuity_current_action or b.character_action or b.narration_line

                prompt_body = (
                    f"{shot_phrase} in {env_loc}: {char_tag}, {pose}"
                    + (f" ({expr})" if expr else "")
                    + f", {action_text.rstrip('.')}. "
                    + (f"Setting details: {bg}. " if bg else "")
                    + (f"Foreground props: {fg}. " if fg else "")
                    + (f"Lighting: {lighting.rstrip('.')}. " if lighting else "")
                    + mandatory_suffix
                )
                prompt_body = re.sub(r"\s{2,}", " ", prompt_body).strip()
                lines.extend([
                    "",
                    f"--- [IMAGE BEAT {b.beat_index:0{pad_w}d} OF {total_beats:0{pad_w}d}] ---",
                    f"Narration: \"{b.narration_line}\"",
                    f"Aspect Ratio: {ar_beat_label}",
                    f"Prompt: {prompt_body}",
                ])

        if not thumb_prompt:
            from storyforge.thumbnail_generator import ThumbnailGenerator
            tg = ThumbnailGenerator(workspace_dir=self.workspace_dir)
            analysis = tg.analyze_story_for_thumbnail(story_data)
            thumb_prompt = tg.build_thumbnail_prompt(analysis, aspect_ratio=aspect_ratio, style_preset=style_preset)
        if mandatory_suffix.lower() not in thumb_prompt.lower():
            thumb_prompt = f"{thumb_prompt.rstrip()} {mandatory_suffix}"

        lines.extend([
            "",
            "================================================================================",
            f"### SECTION 4: DEDICATED INDEPENDENT THUMBNAIL PROMPT ({aspect_ratio} BRIGHT/HIGH-VISIBILITY POSTER)",
            "================================================================================",
            thumb_prompt,
            "",
        ])
        return "\n".join(lines)

    def render_flow_prompts_txt(
        self,
        story_data: Dict[str, Any],
        visual_beats: List[VisualBeat],
        aspect_ratio: str = "16:9",
        thumb_prompt: Optional[str] = None,
    ) -> str:
        """Render numbered 1-to-N `flow_prompts.txt` with shot-type tags, negative guard, and bright thumbnail."""
        shot_tag_map = {
            "ESTABLISHING_WIDE": "[Wide Establishing]",
            "MEDIUM_CHARACTER": "[Medium Action]",
            "CLOSE_UP_INTENSE": "[Close-Up Reaction]",
            "EXTREME_CLOSE_UP": "[Close-Up Reaction]",
            "LOW_ANGLE_HEROIC": "[Low-Angle Dramatic]",
            "HIGH_ANGLE_VULNERABLE": "[Wide Establishing]",
            "OVER_THE_SHOULDER": "[Over-the-Shoulder]",
            "POINT_OF_VIEW": "[Over-the-Shoulder]",
        }
        negative_guard = (
            "NO random background text, NO speech bubbles, NO split panels, "
            "NO watermarks, NO extra limbs, NO white borders."
        )
        title = story_data.get("story_title") or story_data.get("title", "Untitled")
        lines = [
            "================================================================================",
            f"STORYFORGE GOOGLE FLOW PROMPTS ({aspect_ratio}) — {title}",
            "================================================================================",
            f"TOTAL BEATS: {len(visual_beats)}",
            "ART & CHARACTER LOCK: Bold black-ink 2D stickman main character with expressive",
            "posture and clear facial/body emotion, clean modern illustrated backgrounds,",
            "cohesive lighting per act.",
            f"STRICT NEGATIVE GUARD: {negative_guard}",
            "================================================================================",
            "",
        ]
        shot_cycle = [
            "[Wide Establishing]",
            "[Medium Action]",
            "[Close-Up Reaction]",
            "[Low-Angle Dramatic]",
            "[Over-the-Shoulder]",
        ]
        prev_tag = None
        for idx, b in enumerate(visual_beats):
            tag = shot_tag_map.get(b.shot_type, "[Medium Action]")
            if tag == prev_tag:
                # Never repeat same camera framing twice in a row
                for cand in shot_cycle[idx % len(shot_cycle):] + shot_cycle:
                    if cand != prev_tag:
                        tag = cand
                        break
            prev_tag = tag
            payload = b.compiled_prompt or (
                f"Bold black-ink 2D stickman character, expressive posture and clear emotion, "
                f"clean modern illustrated background. {tag} ({aspect_ratio}). "
                f"Action: {b.character_action}. Setting: {b.environment_location}, {b.background_details}. "
                f"Props: {b.foreground_details}. Lighting: {b.lighting_direction_intensity}. {negative_guard}"
            )
            if "extra limbs" not in payload.lower():
                payload = f"{payload} {negative_guard}"
            lines.extend([
                f"{b.beat_index}. {tag} {payload}",
                "",
            ])

        if not thumb_prompt:
            from storyforge.thumbnail_generator import ThumbnailGenerator
            tg = ThumbnailGenerator(workspace_dir=self.workspace_dir)
            analysis = tg.analyze_story_for_thumbnail(story_data)
            thumb_prompt = tg.build_thumbnail_prompt(analysis, aspect_ratio=aspect_ratio)

        lines.extend([
            "================================================================================",
            f"BRIGHT-THEME THUMBNAIL PROMPT ({aspect_ratio})",
            "================================================================================",
            thumb_prompt,
            "COMPOSITION RULE: Daylight/vibrant lighting, max 3 focal elements, zoomed-in "
            "expressive stickman in upper-third eye line, 0-3 bold words in top-left or "
            "top-center ONLY, bottom-right completely clear.",
            "",
        ])
        return "\n".join(lines)

    def save_master_prompt_bundle(
        self,
        output_dir: Path,
        story_data: Dict[str, Any],
        visual_beats: List[VisualBeat],
        master_prompt: str,
        aspect_ratio: str = "9:16",
        style_preset: str = "dark_cinematic",
        batch_size: Optional[int] = 10,
        thumb_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save master prompt, flow_prompts.txt, beats json, batch files, and user execution guide to disk."""
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        prompt_txt = output_dir / "flow_agent_master_prompt.txt"
        flow_prompts_txt = output_dir / "flow_prompts.txt"
        prompt_md = output_dir / "flow_agent_master_prompt.md"
        flow_prompts_md = output_dir / "flow_prompts.md"
        beats_json = output_dir / "storyboard_beats.json"
        guide_txt = output_dir / "FLOW_AGENT_INSTRUCTIONS.txt"

        master_md = self.render_flow_master_prompt_md(
            story_data=story_data,
            visual_beats=visual_beats,
            aspect_ratio=aspect_ratio,
            style_preset=style_preset,
            thumb_prompt=thumb_prompt,
        )
        prompt_txt.write_text(master_prompt, encoding="utf-8")
        prompt_md.write_text(master_md, encoding="utf-8")
        flow_prompts_md.write_text(master_md, encoding="utf-8")
        flow_prompts_txt.write_text(
            self.render_flow_prompts_txt(
                story_data=story_data,
                visual_beats=visual_beats,
                aspect_ratio=aspect_ratio,
                thumb_prompt=thumb_prompt,
            ),
            encoding="utf-8",
        )

        beats_data = {
            "title": story_data.get("story_title", "Untitled"),
            "aspect_ratio": aspect_ratio,
            "style_preset": style_preset,
            "total_beats": len(visual_beats),
            "beats": [b.to_dict() for b in visual_beats],
        }
        with open(beats_json, "w", encoding="utf-8") as f:
            json.dump(beats_data, f, indent=2, default=str)

        # Generate batch files if requested or if total beats > 10
        batch_files: List[Path] = []
        if batch_size and len(visual_beats) > batch_size:
            batches_dir = output_dir / "batches"
            batches_dir.mkdir(parents=True, exist_ok=True)
            total_beats = len(visual_beats)
            num_batches = (total_beats + batch_size - 1) // batch_size

            for b_idx in range(num_batches):
                start = b_idx * batch_size
                end = min(total_beats, start + batch_size)
                chunk = visual_beats[start:end]
                batch_text = self.generate_batch_prompt(
                    story_data=story_data,
                    batch_beats=chunk,
                    batch_idx=b_idx + 1,
                    total_batches=num_batches,
                    total_beats=total_beats,
                    style_preset=style_preset,
                    aspect_ratio=aspect_ratio,
                )
                b_file = batches_dir / f"flow_agent_batch_{b_idx + 1:02d}_of_{num_batches:02d}.txt"
                b_file.write_text(batch_text, encoding="utf-8")
                batch_files.append(b_file)

        guide_content = (
            "====================================================================\n"
            "STORYFORGE -> GOOGLE FLOW AGENT WORKFLOW GUIDE\n"
            "====================================================================\n"
            f"Total Visual Beats: {len(visual_beats)} images (Aspect Ratio: {aspect_ratio})\n\n"
            "OPTION A: SINGLE GENERATION (All images in one prompt):\n"
            f"   Copy the full master prompt from: {prompt_txt.name}\n\n"
            "OPTION B: BATCHED GENERATION (Batches of 10 images):\n"
            f"   Copy from 'batches/' folder:\n"
            + "".join(f"   - {bf.name}\n" for bf in batch_files)
            + "\n"
            "2. PASTE INTO GOOGLE FLOW AGENT:\n"
            "   Paste the prompt into Google Flow's Agent interface and start generation.\n"
            "   (StoryForge prepares the prompt; submission is performed by you in Flow).\n\n"
            "3. RETRIEVE & ORGANIZE GENERATED IMAGES:\n"
            f"   Once Flow Agent completes the {len(visual_beats)} images, place them into:\n"
            f"   {output_dir / 'images'}\n"
            "   Or run: python3 -m storyforge.cli ingest-assets --bundle <bundle_dir> --source <download_dir>\n\n"
            "4. RENDER FINAL VIDEO & AUTOMATIC THUMBNAIL:\n"
            "   Run: python3 -m storyforge.cli assemble --bundle <bundle_dir>\n"
            "====================================================================\n"
        )
        guide_txt.write_text(guide_content, encoding="utf-8")

        return {
            "prompt_txt": prompt_txt,
            "flow_prompts_txt": flow_prompts_txt,
            "prompt_md": prompt_md,
            "flow_prompts_md": flow_prompts_md,
            "beats_json": beats_json,
            "guide_txt": guide_txt,
            "batch_files": batch_files,
        }

    # --------------------------------------------------------------------------
    # 7. Asset Intake, Organization & Full-Bleed Normalization
    # --------------------------------------------------------------------------
    def ingest_agent_assets(
        self,
        source_path: Union[Path, Sequence[Path]],
        output_dir: Path,
        expected_beats: Optional[int] = None,
        aspect_ratio: str = "9:16",
    ) -> List[Path]:
        """Retrieve, sort, validate, and normalize Flow Agent generated images into the project bundle.

        Supports a single folder/zip or multiple zip archives in batch order (e.g. batch1.zip batch2.zip).
        Cleans unwanted AI letterbox borders using BorderDetector and renames to scene_01.jpg .. scene_N.jpg.
        """
        if isinstance(source_path, (list, tuple)):
            sources = [Path(p).resolve() for p in source_path]
        else:
            sources = [Path(source_path).resolve()]

        if not sources:
            raise FileNotFoundError("No source paths provided for asset ingestion.")

        output_dir = Path(output_dir).resolve()
        target_images_dir = output_dir / "images"
        target_images_dir.mkdir(parents=True, exist_ok=True)

        extract_temp = output_dir / "temp_zip_extract"
        if extract_temp.exists():
            shutil.rmtree(extract_temp, ignore_errors=True)

        valid_exts = {".jpg", ".jpeg", ".png", ".webp"}

        # Natural sorting helper (splits into numeric and text chunks for 1, 2, 3... 10, 11)
        def natural_keys(path: Path):
            return [int(c) if c.isdigit() else c.lower() for c in re.split(r"(\d+)", path.name)]

        batch_dirs: List[Path] = []
        for b_idx, src in enumerate(sources, start=1):
            if not src.exists():
                raise FileNotFoundError(f"Source path not found: {src}")
            if src.is_file() and src.suffix.lower() == ".zip":
                import zipfile
                batch_dir = extract_temp / f"batch_{b_idx:03d}"
                batch_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(src, "r") as zf:
                    zf.extractall(batch_dir)
                batch_dirs.append(batch_dir)
            else:
                batch_dirs.append(src)

        ref_files: List[Path] = []
        thumbnail_files: List[Path] = []
        ordered_scene_files: List[Path] = []

        # Legacy semantic ordering patterns for unnumbered single-batch downloads
        underground_patterns = [
            "stickman_holding_duffel_bag", "steel_bunker_door_slamming", "stickman_locking_steel_bunker",
            "interior_of_subterranean", "stickman_smiling_on_metal", "bulb_flickers_and_darkens",
            "stickman_holding_flashlight_look", "ribbon_hanging_on_vent", "stickman_sitting_on_cot_sweating",
            "flashlight_beam_scanning", "stickman_sprinting_across_backyard", "stickman_climbing_down_ladder",
            "stickman_securing_bunker_door", "interior_of_curved_bunker", "buckets_labeled_with_emergency",
            "map_pinned_to_concrete", "stickman_eating_from_bowl", "stickman_drawing_tally_mark",
            "underground_bunker_sanctuary", "battery_gauge_showing_green", "stickman_reading_book_on_cot",
            "food_bowl_and_bottle", "stickman_wearing_scarf_and_jacket", "subterranean_bunker_exhaust",
            "steam_rising_from_ventilation", "stickman_sleeping_on_army", "ventilation_pipe_in_bunker",
            "stickman_sitting_under_sparking", "bunker_plunged_into_darkness", "stickman_checking_dead_battery",
            "stickman_clicking_handheld", "stickman_lying_in_dark", "water_droplet_sliding",
            "stickman_shining_flashlight_in_b", "rusted_metal_pipe_vibrating", "stickman_aiming_flashlight_at_vent",
            "stickman_zombie_scraping_vent", "stickman_curled_under_blanket", "stickman_operating_emergency_radio",
            "radio_dial_glowing_in_dark", "water_tower_against_twilight", "stickman_listening_to_radio",
            "diagram_showing_heat_plumes", "stickman_realizing_grim_truth", "infected_figures_standing_in_mud",
            "stickman_sitting_defeated", "stickman_holding_head_in_agony", "fabric_hanging_from_ceiling",
            "stickman_tapping_ceiling_pipe", "carbon_dioxide_pooling", "stickman_struggling_for_oxygen",
            "tally_marks_on_concrete", "stickman_shining_flashlight_at_door", "keys_dangling_beside_steel",
            "stickman_lifting_brass_keys", "stickman_grabbing_empty_bucket", "stickman_turning_heavy_door",
            "heavy_steel_door_ajar", "stickman_climbing_ladder_a", "stickman_pushing_ground_hatch",
            "looking_out_through_hatch", "stickman_peering_through_hatch", "zombies_gathered_on_exhaust",
            "stickman_throwing_bucket", "bucket_crashing_into_tree", "zombies_turning_toward_trees",
            "stickman_sprints_from_horde", "stickman_ripping_mud_from_grille", "silhouettes_turning_toward_bunker",
            "stickman_diving_into_bunker", "stickman_sitting_on_army_cot", "cloth_fluttering_in_air_vent",
            "stickman_holding_flashlight_in_d", "muddy_footprints_lead_in_bunker", "hand_emerging_from_bucket"
        ]

        elevator_patterns = [
            "floor_thirteen", "stops_at", "elevator_doors", "stepping_into_hallway",
            "vintage_wall", "hovering_near_apartmen", "trapped_in_elevator", "lunges_into_elevator",
            "observing_flickering", "wearing_red_beanie", "walking_toward_elev",
            "pounding_illuminated", "staring_at_approaching", "hearing_voice_from_speaker",
            "closing_brass", "standing_in_elevator", "locking_apartment_door", "phone_screen_twist"
        ]

        recipe_box_patterns = [
            "thrift_store_shelves", "stickman_lifting_recipe_box", "hands_opening_wooden_recipe_box",
            "recipe_box_with_pink_note", "stickman_peeling_tape", "hands_unfolding_pink_stationery",
            "fountain_pen_cursive", "handwritten_date_on_pink_note", "flipping_through_recipe_cards",
            "holding_recipe_card_0", "hands_lifting_recipe_cards", "cardboard_tab_divider",
            "folded_note_on_wooden_floor", "sunlit_vintage_1986_kitchen", "morning_light_beneath_wooden_door",
            "elderly_mother_mixing_cake", "lemon_bundt_cake_cooling", "unlit_candle_on_lemon_cake",
            "handwritten_note_reading", "protagonist_examining_signed_name", "stickman_looking_at_note",
            "hands_opening_laptop", "typing_name_into_search_bar", "protagonist_recognizing_woman",
            "digital_map_showing_driving_route", "holding_smartphone_above_pink_note", "stickman_pressing_send_button",
            "smartphone_buzzing_on_table", "woman_crying_at_window", "empty_kitchen_with_moving_boxes",
            "pickup_truck_unloading", "woman_crying_while_holding_phone", "protagonist_flipping_through_rec",
            "stained_lemon_cake_recipe_card", "car_pulling_into_residential", "recipe_box_on_car_seat",
            "woman_opening_door_looking_hopeful", "hands_passing_recipe_box", "woman_holding_recipe_card_gratef",
            "suburban_home_at_night"
        ]

        def semantic_order(p: Path):
            name_lower = p.stem.lower()
            for idx, pat in enumerate(underground_patterns):
                if pat in name_lower:
                    return idx
            for idx, pat in enumerate(recipe_box_patterns):
                if pat in name_lower:
                    return idx
            for idx, pat in enumerate(elevator_patterns):
                if pat in name_lower:
                    return idx
            return natural_keys(p)

        for b_dir in batch_dirs:
            found_files = [
                p for p in b_dir.rglob("*")
                if p.is_file()
                and p.suffix.lower() in valid_exts
                and not p.name.startswith(".")
                and "__macosx" not in str(p).lower()
            ]
            if not found_files:
                raise FileNotFoundError(f"No image files found in source path: {b_dir}")

            b_refs = [
                p for p in found_files
                if p.stem.lower().startswith("ref_")
                or p.stem.lower().startswith("reference_")
                or "character_full_body" in p.stem.lower()
            ]
            ref_files.extend(b_refs)
            b_scene = [p for p in found_files if p not in b_refs]

            b_thumbs = [
                p for p in b_scene
                if p.stem.lower().startswith("thumbnail")
                or "cradling" in p.stem.lower()
                or "poster" in p.stem.lower()
                or "survivor_shining_flashl" in p.stem.lower()
            ]
            thumbnail_files.extend(b_thumbs)
            b_scene = [p for p in b_scene if p not in b_thumbs]

            if b_scene:
                has_explicit_numbers = sum(
                    bool(re.search(r"^\d+|scene_\d+|\b\d+\b", p.stem.lower())) for p in b_scene
                ) >= len(b_scene) * 0.8
                if has_explicit_numbers:
                    b_scene.sort(key=natural_keys)
                else:
                    b_scene.sort(key=semantic_order)
                ordered_scene_files.extend(b_scene)

        if ref_files:
            ref_dir = output_dir / "references"
            ref_dir.mkdir(parents=True, exist_ok=True)
            for rf in ref_files:
                shutil.copy2(rf, ref_dir / rf.name)
            print(f"  [✔] Identified and isolated {len(ref_files)} reference image(s) in {ref_dir.name}/")

        if thumbnail_files:
            thumb_src = thumbnail_files[0]
            thumb_dst = output_dir / "thumbnail.png"
            try:
                from PIL import Image
                with Image.open(thumb_src) as img:
                    img.convert("RGB").save(thumb_dst)
            except Exception:
                shutil.copy2(thumb_src, thumb_dst)
            print(f"  [✔] Identified and isolated dedicated thumbnail: {thumb_dst.name} (from {thumb_src.name})")

        scene_files = ordered_scene_files
        if not scene_files:
            raise FileNotFoundError(f"No scene image files found in source path(s) (only references): {sources}")

        # Validate expected beat count if script or storyboard is present
        if expected_beats is None:
            script_path = output_dir / "story_script.json"
            beats_path = output_dir / "storyboard_beats.json"
            if script_path.is_file():
                try:
                    with open(script_path, "r", encoding="utf-8") as f:
                        s_data = json.load(f)
                        scenes_list = s_data.get("scenes", []) or s_data.get("beats", [])
                        if scenes_list:
                            expected_beats = len(scenes_list)
                except Exception:
                    pass
            elif beats_path.is_file():
                try:
                    with open(beats_path, "r", encoding="utf-8") as f:
                        b_data = json.load(f)
                        beats_list = b_data.get("beats", [])
                        if beats_list:
                            expected_beats = len(beats_list)
                except Exception:
                    pass

        if expected_beats is not None and expected_beats > 0:
            found_count = len(scene_files)
            if found_count != expected_beats:
                if found_count < expected_beats:
                    missing_indices = list(range(found_count + 1, expected_beats + 1))
                    err_msg = (
                        f"\n{'=' * 72}\n"
                        f"[!] IMAGE COUNT MISMATCH ERROR:\n"
                        f"    Project Bundle:   {output_dir.name}\n"
                        f"    Expected Beats:   {expected_beats} (from story_script.json)\n"
                        f"    Found in Archive: {found_count} image(s)\n"
                        f"    Missing Beats:    {missing_indices}\n\n"
                        f"ACTION REQUIRED:\n"
                        f"    Google Flow generated {found_count} of {expected_beats} required visual beats.\n"
                        f"    Generate missing beats ({missing_indices[0]}..{missing_indices[-1]}) in Flow,\n"
                        f"    re-download complete zip, and run:\n"
                        f"    storyforge ingest {output_dir.name} <path_to_zip>\n"
                        f"{'=' * 72}\n"
                    )
                else:
                    extra_indices = list(range(expected_beats + 1, found_count + 1))
                    err_msg = (
                        f"\n{'=' * 72}\n"
                        f"[!] IMAGE COUNT MISMATCH ERROR:\n"
                        f"    Project Bundle:   {output_dir.name}\n"
                        f"    Expected Beats:   {expected_beats} (from story_script.json)\n"
                        f"    Found in Archive: {found_count} image(s)\n"
                        f"    Extra Images:     {len(extra_indices)} unexpected file(s)\n\n"
                        f"ACTION REQUIRED:\n"
                        f"    Archive contains more images than scripted ({found_count} vs {expected_beats}).\n"
                        f"    Ensure zip contains exactly the {expected_beats} visual beats matching the script.\n"
                        f"{'=' * 72}\n"
                    )
                print(err_msg)
                raise ValueError(
                    f"Image count mismatch for '{output_dir.name}': expected {expected_beats} beats, "
                    f"found {found_count} images in archive."
                )

        print(f"\n[*] Ingesting and organizing {len(scene_files)} Flow Agent generated assets...")
        organized_files: List[Path] = []
        manifest_records: List[Dict[str, Any]] = []

        for idx, src_file in enumerate(scene_files, start=1):
            dst_file = target_images_dir / f"scene_{idx:02d}.jpg"

            # Check and eliminate AI borders
            _, border_info = self.border_detector.clean_image(src_file, dst_file, target_aspect_ratio=aspect_ratio)
            if border_info.has_border and border_info.safe_to_crop:
                print(f"  [✔] Normalized borderless image for Beat {idx:02d}: {dst_file.name} (from {src_file.name})")
            else:
                print(f"  [✔] Ingested Beat {idx:02d}: {dst_file.name} (from {src_file.name})")

            organized_files.append(dst_file)
            manifest_records.append({
                "beat_index": idx,
                "original_filename": src_file.name,
                "destination_file": dst_file.name,
                "had_border": border_info.has_border,
                "border_type": border_info.border_type,
            })

        # Save manifest
        manifest_file = target_images_dir / "agent_assets_manifest.json"
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump({
                "total_ingested": len(organized_files),
                "expected_beats": expected_beats or len(organized_files),
                "aspect_ratio": aspect_ratio,
                "assets": manifest_records,
            }, f, indent=2)

        print(f"[✔] Asset ingestion complete. {len(organized_files)} scene illustrations verified in {target_images_dir}\n")
        return organized_files

    # --------------------------------------------------------------------------
    # 8. Existing Video Generation Methods (Backward Compatibility Preserved)
    # --------------------------------------------------------------------------
    def format_scene_plan(
        self,
        scenes: List[Dict[str, Any]],
        character_info: Dict[str, Any],
        story_title: str = "Story Project",
        aspect_ratio: str = "16:9",
        model: str = "omni-flash",
    ) -> str:
        """Format human-readable scene plan with credit estimates for user approval."""
        total_scenes = len(scenes)
        total_duration = sum(float(s.get("duration", s.get("target_duration", 6.0))) for s in scenes)
        remaining_quota = self.flow_client.get_remaining_quota()

        lines = [
            "=" * 70,
            f"🎬 STORYFORGE FLOW VIDEO PRODUCTION PLAN: {story_title}",
            "=" * 70,
            f"Aspect Ratio:        {aspect_ratio} ({'1920x1080 Landscape' if aspect_ratio == '16:9' else '1080x1920 Vertical'})",
            f"Flow Video Model:    {model}",
            f"Character Anchor:    {character_info['name']} (Ref: {character_info['reference_image'].name if character_info.get('reference_image') else 'None'})",
            f"Total Scenes:        {total_scenes} scenes",
            f"Estimated Duration:  {total_duration:.1f}s (~{total_duration / 60:.1f} min)",
            f"Flow Credits Needed: {total_scenes} video generations (1 per scene)",
            f"Daily Quota Remain:  {remaining_quota} image/video slots",
            "-" * 70,
            "SCENE-BY-SCENE VIDEO SPECIFICATION:",
            "-" * 70,
        ]

        for idx, s in enumerate(scenes, start=1):
            s_num = s.get("scene_index", s.get("scene_number", idx))
            title = s.get("title", s.get("scene_title", f"Scene {s_num}"))
            dur = float(s.get("duration", s.get("target_duration", 6.0)))
            framing = s.get("shot_type", "MEDIUM_SHOT")
            camera = s.get("camera_movement", "subtle_drift")
            prompt = s.get("video_prompt") or s.get("visual_description") or s.get("narration", "")

            lines.append(f"[{s_num:02d}] {title} ({dur:.1f}s) | Framing: {framing} | Camera: {camera}")
            lines.append(f"     Prompt: {prompt[:120]}..." if len(prompt) > 120 else f"     Prompt: {prompt}")

        lines.append("=" * 70)
        return "\n".join(lines)

    def request_user_approval(
        self,
        scene_plan_text: str,
        auto_approve: bool = False,
    ) -> bool:
        """Print scene plan and require user approval before spending Flow credits."""
        print("\n" + scene_plan_text + "\n")

        if auto_approve:
            print("[✔] Flow video scene plan automatically approved via --auto-approve flag.")
            return True

        if not sys.stdin.isatty():
            print("[!] Non-interactive shell detected. Use --auto-approve to proceed with video generation.")
            return False

        try:
            choice = input("Proceed with Google Flow video generation and credit expenditure? [y/N]: ").strip().lower()
            if choice in ["y", "yes"]:
                print("[✔] Production approved. Starting Flow video generation...")
                return True
            else:
                print("[*] Production aborted by user. No Flow credits were spent.")
                return False
        except (KeyboardInterrupt, EOFError):
            print("\n[*] Production canceled. Zero Flow credits spent.")
            return False

    def generate_scenes(
        self,
        scenes: List[Dict[str, Any]],
        output_dir: Path,
        story_title: str = "StoryForge Production",
        character_name: str = "The Wanderer",
        reference_image: Optional[Path] = None,
        aspect_ratio: str = "16:9",
        model: str = "omni-flash",
        auto_approve: bool = False,
        dry_run: bool = False,
    ) -> List[Dict[str, Any]]:
        """Orchestrate full video generation across all scenes with validation and manifest."""
        output_dir = Path(output_dir).resolve()
        videos_dir = output_dir / "videos"
        videos_dir.mkdir(parents=True, exist_ok=True)

        probe = self.inspect_agent_capabilities()
        print("\n============================================================")
        print("GOOGLE FLOW AGENT CAPABILITY AUDIT")
        print("============================================================")
        print(f"Native Agent Supported: {'YES' if probe['native_agent_supported'] else 'NO'}")
        print(f"Flow UI Mode:           {probe['mode_name']}")
        print(f"Flow Connected:         {'YES' if probe['connected'] else 'NO'}")
        print(f"Audit Diagnosis:        {probe['reason']}")
        if not probe["native_agent_supported"]:
            print(f"Active Fallback Path:   {probe['closest_alternative']}")
            print("Note:                   Never claimed as native Agent mode; executing verified sequential generation.")
        print("============================================================\n")

        char_info = self.establish_character(
            character_name=character_name,
            reference_image=reference_image,
        )
        if char_info.get("reference_image"):
            print(f"[*] Established character continuity reference: {char_info['reference_image'].name}")

        plan_text = self.format_scene_plan(
            scenes=scenes,
            character_info=char_info,
            story_title=story_title,
            aspect_ratio=aspect_ratio,
            model=model,
        )

        approved = self.request_user_approval(plan_text, auto_approve=auto_approve or dry_run)
        if not approved:
            return scenes

        char_ref = char_info.get("reference_image")
        updated_scenes: List[Dict[str, Any]] = []

        print(f"\n[*] Generating {len(scenes)} scene video clip(s) (Format: {aspect_ratio}, Model: {model})...")

        for idx, s in enumerate(scenes, start=1):
            s_num = s.get("scene_index", s.get("scene_number", idx))
            clip_path = videos_dir / f"scene_{s_num:02d}.mp4"
            dur = int(round(float(s.get("duration", s.get("target_duration", 6.0)))))
            video_prompt = s.get("video_prompt") or s.get("visual_description") or s.get("narration", "")

            is_char_scene = any(
                k in video_prompt.lower() or k in s.get("narration", "").lower()
                for k in ["wanderer", "stickman", "protagonist", "ethan", "he ", "him", "his", "character", "survivor"]
            )
            full_prompt = video_prompt
            if is_char_scene and char_info.get("description"):
                full_prompt = f"{video_prompt}. Character: {char_info['description']}"

            if clip_path.is_file():
                val = self.video_qc.validate_video(clip_path, expected_aspect_ratio=aspect_ratio)
                if val.valid:
                    print(f"  [✔] Reusing verified video clip for Scene {s_num}: {clip_path.name} ({val.width}x{val.height}, {val.duration:.1f}s)")
                    s_copy = dict(s)
                    s_copy["video_path"] = str(clip_path)
                    updated_scenes.append(s_copy)
                    continue

            try:
                self.flow_client.generate_video(
                    prompt=full_prompt,
                    output_path=clip_path,
                    start_image=s.get("image_path"),
                    reference_image=char_ref if is_char_scene else None,
                    character_name=char_info["name"] if is_char_scene else None,
                    duration=dur,
                    aspect_ratio=aspect_ratio,
                    model=model,
                    scene_idx=s_num,
                    dry_run=dry_run,
                )
                val = self.video_qc.validate_video(clip_path, expected_aspect_ratio=aspect_ratio)
                if not val.valid and not dry_run:
                    print(f"  [!] Scene {s_num} video validation warning: {val.error_message}")
            except Exception as e:
                print(f"  [!] Failed to generate video clip for Scene {s_num}: {e}")
                if dry_run:
                    self.flow_client.generate_video(
                        prompt=full_prompt,
                        output_path=clip_path,
                        duration=dur,
                        aspect_ratio=aspect_ratio,
                        dry_run=True,
                    )

            s_copy = dict(s)
            s_copy["video_path"] = str(clip_path) if clip_path.is_file() else None
            updated_scenes.append(s_copy)

        manifest_file = videos_dir / "scene_manifest.json"
        manifest_data = {
            "story_title": story_title,
            "aspect_ratio": aspect_ratio,
            "model": model,
            "character": char_info["name"],
            "total_scenes": len(updated_scenes),
            "completed_scenes": sum(1 for s in updated_scenes if s.get("video_path") and Path(s["video_path"]).is_file()),
            "probe_audit": probe,
            "scenes": updated_scenes,
        }
        with open(manifest_file, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2, default=str)

        print(f"\n[✔] Flow video generation complete. {manifest_data['completed_scenes']}/{len(updated_scenes)} scene clips verified.")
        print(f"    Manifest saved to: {manifest_file.resolve()}\n")

        return updated_scenes


def parse_flow_connect_manifest(folder: Path) -> List[Path]:
    """Read scene ordering from a ``flow_connect_3`` ``manifest.json``, ignoring ``_unassigned/``.

    Supports common manifest schemas:
    - ``{"scenes": [{"index": 1, "file": "..."}, ...]}`` (or ``path`` / ``filename`` / ``output``)
    - ``{"items": [...]}`` / ``{"beats": [...]}`` / ``{"files": [...]}`` / ``{"outputs": [...]}``
    - top-level JSON list of entries or filename strings
    - mapping of ``{"1": "file.png", "2": "file2.png", ...}``
    """
    folder = Path(folder).resolve()
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest.json not found in {folder}")

    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_entries: List[Tuple[int, str]] = []

    def _extract_file(entry: Any) -> Optional[str]:
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            for key in ("file", "path", "filename", "output", "image", "video", "asset", "name"):
                val = entry.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        return None

    def _extract_idx(entry: Any, fallback: int) -> int:
        if isinstance(entry, dict):
            for key in ("scene_index", "beat_index", "scene", "beat", "index", "order", "number", "id"):
                val = entry.get(key)
                if isinstance(val, int):
                    return val
                if isinstance(val, str):
                    m = re.search(r"(\d+)", val)
                    if m:
                        return int(m.group(1))
        return fallback

    items_list: Optional[List[Any]] = None
    if isinstance(data, list):
        items_list = data
    elif isinstance(data, dict):
        for list_key in ("scenes", "beats", "items", "files", "outputs", "assets", "results"):
            if isinstance(data.get(list_key), list):
                items_list = data[list_key]
                break
        if items_list is None:
            # Check numeric dict mapping {"1": "a.png", "2": "b.png"}
            for k, v in data.items():
                f_str = _extract_file(v)
                if f_str and re.fullmatch(r"\d+", str(k).strip()):
                    raw_entries.append((int(str(k).strip()), f_str))

    if items_list is not None:
        for pos, entry in enumerate(items_list, start=1):
            # Explicitly ignore unassigned entries
            if isinstance(entry, dict) and (
                entry.get("unassigned")
                or str(entry.get("status") or "").lower() == "unassigned"
            ):
                continue
            f_str = _extract_file(entry)
            if not f_str:
                continue
            if "_unassigned" in Path(f_str).parts:
                continue
            raw_entries.append((_extract_idx(entry, pos), f_str))

    raw_entries.sort(key=lambda t: t[0])
    resolved: List[Path] = []
    for _, rel_or_abs in raw_entries:
        p = Path(rel_or_abs)
        cand = p if p.is_absolute() else (folder / p)
        if not cand.is_file():
            # Try matching basename anywhere outside _unassigned/
            matches = [
                m for m in folder.rglob(p.name)
                if m.is_file() and "_unassigned" not in m.parts
            ]
            cand = matches[0] if matches else cand
        if "_unassigned" in cand.parts:
            continue
        if cand.is_file():
            resolved.append(cand.resolve())
        else:
            raise FileNotFoundError(
                f"manifest.json references missing file '{rel_or_abs}' inside {folder}"
            )

    if not resolved:
        raise ValueError(f"manifest.json in {folder} yielded zero valid assigned scene files.")
    return resolved


def ingest_sources_to_raw(
    sources: Union[Path, str, Sequence[Union[Path, str]]],
    raw_dir: Path,
    work_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Ingest Flow assets into ``01_raw_watermarked/`` cleanly renamed ``001.<ext>..N.<ext>``.

    Accepts any of three inputs:
    1. ``.zip`` archive(s) from Google Flow.
    2. Flat folder of images/clips.
    3. ``flow_connect_3`` output folder containing ``manifest.json`` (ignores ``_unassigned/``).
    """
    import zipfile

    if isinstance(sources, (str, Path)):
        src_list = [Path(sources).resolve()]
    else:
        src_list = [Path(s).resolve() for s in sources]

    if not src_list:
        raise FileNotFoundError("No ingest source path provided.")

    raw_dir = Path(raw_dir).resolve()
    raw_dir.mkdir(parents=True, exist_ok=True)
    # Clear old files in raw_dir before fresh copy so counts stay exact 1..N
    for existing in list(raw_dir.iterdir()):
        if existing.is_file():
            existing.unlink()

    media_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".mp4", ".mov", ".mkv", ".webm", ".m4v"}
    temp_extract = (Path(work_dir) / "ingest_extract") if work_dir else (raw_dir.parent / ".ingest_extract_tmp")

    def _nat_key(p: Path):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

    ordered_files: List[Path] = []
    source_modes: List[str] = []
    thumb_candidates: List[Path] = []

    try:
        for idx, src in enumerate(src_list, start=1):
            if not src.exists():
                raise FileNotFoundError(f"Ingest source not found: {src}")

            if src.is_dir() and (src / "manifest.json").is_file():
                source_modes.append("flow_connect_3_manifest")
                ordered_files.extend(parse_flow_connect_manifest(src))
            elif src.is_file() and src.suffix.lower() == ".zip":
                source_modes.append("zip")
                b_dir = temp_extract / f"batch_{idx:03d}"
                b_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(src, "r") as zf:
                    zf.extractall(b_dir)
                if (b_dir / "manifest.json").is_file():
                    ordered_files.extend(parse_flow_connect_manifest(b_dir))
                else:
                    found = [
                        p for p in b_dir.rglob("*")
                        if p.is_file()
                        and not p.name.startswith(".")
                        and p.suffix.lower() in media_exts
                        and "__macosx" not in str(p).lower()
                        and "_unassigned" not in p.parts
                    ]
                    found.sort(key=_nat_key)
                    for fp in found:
                        if fp.stem.lower().startswith("thumbnail"):
                            thumb_candidates.append(fp)
                        else:
                            ordered_files.append(fp)
            elif src.is_dir():
                source_modes.append("folder")
                found = [
                    p for p in src.iterdir()
                    if p.is_file()
                    and not p.name.startswith(".")
                    and p.suffix.lower() in media_exts
                ]
                if not found:
                    found = [
                        p for p in src.rglob("*")
                        if p.is_file()
                        and not p.name.startswith(".")
                        and p.suffix.lower() in media_exts
                        and "_unassigned" not in p.parts
                    ]
                found.sort(key=_nat_key)
                for fp in found:
                    if fp.stem.lower().startswith("thumbnail"):
                        thumb_candidates.append(fp)
                    else:
                        ordered_files.append(fp)
            else:
                raise ValueError(f"Unsupported ingest source: {src}")

        if not ordered_files:
            raise FileNotFoundError(f"No media files found in source(s): {[str(s) for s in src_list]}")

        copied: List[Path] = []
        width = max(3, len(str(len(ordered_files))))
        for i, src_file in enumerate(ordered_files, start=1):
            dst = raw_dir / f"{i:0{width}d}{src_file.suffix.lower()}"
            shutil.copy2(src_file, dst)
            copied.append(dst)

        saved_thumb: Optional[Path] = None
        if thumb_candidates:
            saved_thumb = raw_dir.parent / "final" / "thumbnail.png"
            saved_thumb.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(thumb_candidates[0], saved_thumb)

        return {
            "source_modes": source_modes,
            "raw_files": copied,
            "count": len(copied),
            "thumbnail_path": saved_thumb,
        }
    finally:
        if temp_extract.exists():
            shutil.rmtree(temp_extract, ignore_errors=True)
