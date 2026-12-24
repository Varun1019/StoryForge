"""Dedicated Google Flow AI Thumbnail Generator for StoryForge.

Analyzes story drama, character identity, and climatic moments to generate
an entirely NEW, independent image via Google Flow Nano Banana image generation.
Never extracts frames or screenshots from rendered video files.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List

from storyforge.flow_client import FlowClient, FlowQuotaExceededError
from storyforge.settings import is_auto_thumbnail_enabled, get_setting


class ThumbnailGenerator:
    """Generates dedicated high-impact AI thumbnails independently generated through Google Flow."""

    def __init__(self, flow_client: Optional[FlowClient] = None, workspace_dir: Optional[Path] = None):
        self.flow_client = flow_client or FlowClient()
        self.workspace_dir = Path(workspace_dir or Path.cwd()).resolve()

    def is_auto_enabled(self) -> bool:
        """Check if automatic thumbnail generation is enabled in StoryForge settings."""
        return is_auto_thumbnail_enabled(self.workspace_dir)

    def analyze_story_for_thumbnail(
        self,
        story_data: Dict[str, Any],
        thumbnail_theme: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Analyze story structure, title, character identity, and identify the strongest visual hook."""
        resolved_theme = (
            thumbnail_theme
            or story_data.get("thumbnail_theme")
            or get_setting("thumbnail_theme", "bright", self.workspace_dir)
            or "bright"
        ).strip().lower()
        is_bright = resolved_theme != "dark"

        title = story_data.get("story_title") or story_data.get("title", "Survival Story")
        genre = story_data.get("genre", "Suspense Thriller")
        summary = story_data.get("summary") or story_data.get("story_summary", "")
        scenes = story_data.get("scenes", [])
        beats = story_data.get("beats", [])

        # Check visual beats if available, else scenes
        candidate_items = beats if beats else scenes

        # 1. Resolve character identity
        chars = story_data.get("characters", [])
        primary_char = chars[0] if chars and isinstance(chars[0], dict) else {}
        char_name = primary_char.get("name") or "The Wanderer"
        char_desc = primary_char.get("visual_description") or primary_char.get("description")

        if not char_desc:
            if "wanderer" in char_name.lower():
                char_desc = (
                    "The Wanderer, stylized stickman survivor with smooth warm ivory head, "
                    "two vertical black pill eyes, brick-red ribbed knit beanie, and striped mustard-gold and rust-maroon scarf"
                )
            elif "ethan" in char_name.lower():
                char_desc = (
                    "Ethan, young adult male stickman with round white head, simple black facial features, "
                    "matte black hoodie, dark trousers, white sneakers"
                )
            else:
                char_desc = f"{char_name}, stylized character with clean bold ink outlines and consistent clothing"

        # 2. Identify strongest visual hook and peak dramatic tension moment
        peak_item = None
        max_tension = -1.0

        for item in candidate_items:
            t_val = 0.0
            raw_t = item.get("tension_level", 0.0)
            try:
                t_val = float(raw_t)
            except (ValueError, TypeError):
                if str(raw_t).upper() in ["HIGH", "MAX", "EXTREME", "CLIMAX"]:
                    t_val = 9.0
                elif str(raw_t).upper() == "MEDIUM":
                    t_val = 5.0

            # Boost if contains dramatic visual hook indicators
            vis_lower = (item.get("visual_description") or item.get("character_action") or item.get("video_prompt") or "").lower()
            act_lower = (item.get("act") or item.get("emotional_purpose") or "").lower()
            if any(k in vis_lower or k in act_lower for k in ["climax", "confrontation", "revelation", "countdown", "discovery", "shock", "horror"]):
                t_val += 3.0

            if t_val > max_tension:
                max_tension = t_val
                peak_item = item

        if not peak_item and candidate_items:
            climax_idx = max(0, int(len(candidate_items) * 0.75) - 1)
            peak_item = candidate_items[climax_idx]

        focal_event = ""
        if peak_item:
            focal_event = (
                peak_item.get("visual_description")
                or peak_item.get("character_action")
                or peak_item.get("video_prompt")
                or peak_item.get("narration_line")
                or peak_item.get("narration", "")
            )

        # Check series / part info for Story-Context Details Rule
        series_info = story_data.get("series_info")
        part_num = (
            story_data.get("part")
            or story_data.get("part_number")
            or story_data.get("part_num")
        )
        if not part_num and isinstance(series_info, dict):
            part_num = series_info.get("part_num") or series_info.get("episode_num")
        if not part_num:
            match = re.search(r"\b(?:part|pt|episode|ep)\s*(\d+)\b", title, re.IGNORECASE)
            if match:
                part_num = int(match.group(1))

        try:
            part_int = int(part_num) if part_num is not None else 1
        except (ValueError, TypeError):
            part_int = 1

        is_subsequent_part = part_int >= 2
        core_premise = (
            story_data.get("core_premise")
            or story_data.get("premise")
            or story_data.get("story_premise")
            or summary
            or title
        ).strip().rstrip(".")

        # Strict 0-3 word thumbnail hook text (never repeats video title)
        raw_hook = (
            story_data.get("thumbnail_text")
            or story_data.get("optional_premise_detail")
            or story_data.get("premise_detail")
            or ""
        ).strip()
        validated_hook_words: List[str] = []
        if raw_hook and raw_hook.lower().strip(" .!?") != title.lower().strip(" .!?"):
            validated_hook_words = raw_hook.split()[:3]
        thumbnail_hook_text = " ".join(validated_hook_words).upper() if validated_hook_words else ""
        has_overlay_text = bool(thumbnail_hook_text) or is_subsequent_part

        # 3. High-CTR 3-Element Extraction (Survivor, Immediate Threat, Optional Focal Object/Counter)
        combined_ctx = f"{title} {summary} {focal_event}".lower()
        threat_element = story_data.get("thumbnail_threat")
        if not threat_element:
            if any(k in combined_ctx for k in ["zombie", "infected", "horde", "outbreak", "eyes"]):
                threat_element = (
                    "glowing red infected eyes and clawed silhouettes clearly separated against bright hazard-lit cracked glass"
                    if is_bright
                    else "glowing red infected eyes and clawed silhouettes pressing outside cracked glass"
                )
            elif any(k in combined_ctx for k in ["oil rig", "ocean", "storm", "wave", "sea", "flood"]):
                threat_element = (
                    "towering electric-cyan and sunlit storm wave with fractured steel rigging illuminated by bright sky light"
                    if is_bright
                    else "towering dark storm wave and fractured steel rigging looming behind"
                )
            elif any(k in combined_ctx for k in ["bunker", "hatch", "door", "lock", "elevator"]):
                threat_element = (
                    "heavy cracked steel bunker door straining inward under bright hazard-yellow floodlights and red alert beacon"
                    if is_bright
                    else "heavy cracked steel bunker door straining inward with red emergency alert light"
                )
            elif any(k in combined_ctx for k in ["phone", "alert", "broadcast", "signal", "countdown"]):
                threat_element = (
                    "vivid hazard-yellow and bright red emergency alert glow with approaching silhouettes under crisp floodlight"
                    if is_bright
                    else "blaring red emergency alert glow and shadowy figures closing in from the dark"
                )
            else:
                threat_element = (
                    focal_event[:140].strip()
                    if focal_event
                    else (
                        "clearly visible hostile silhouette backlit by vibrant sunlit-orange and warning-red hazard glow"
                        if is_bright
                        else "looming hostile silhouette and red emergency hazard glow"
                    )
                )

        focal_object = story_data.get("thumbnail_focal_object")
        if focal_object is None:
            day_match = re.search(r"\b(\d+\s+(?:days?|hours?|nights?))\b", combined_ctx, re.IGNORECASE)
            if "phone" in combined_ctx or "alert" in combined_ctx:
                if has_overlay_text:
                    focal_object = "glowing cracked smartphone screen flashing a bold red warning triangle icon (no text)"
                else:
                    badge = day_match.group(1).upper() if day_match else "6 DAYS"
                    focal_object = f"glowing cracked phone screen flashing emergency alert '{badge}'"
            elif day_match:
                if has_overlay_text:
                    focal_object = "weathered mechanical countdown dial locked in the red danger zone (no text)"
                else:
                    focal_object = f"stark survival counter / weathered sign showing '{day_match.group(1).upper()}'"
            elif any(k in combined_ctx for k in ["flare", "flashlight", "radio", "oxygen", "gauge"]):
                focal_object = "bright emergency flare / cracked oxygen pressure gauge in the red zone"
            else:
                focal_object = ""

        # Bright, high-visibility key lighting vs optional dark override
        accent_light = story_data.get("thumbnail_accent_light")
        if not accent_light:
            if is_bright:
                if any(k in combined_ctx for k in ["alert", "zombie", "bunker", "alarm", "breach", "blood"]):
                    accent_light = "vibrant hazard-yellow and warning-red rim highlight"
                elif any(k in combined_ctx for k in ["oil rig", "ocean", "flashlight", "night", "winter", "submarine"]):
                    accent_light = "electric-cyan sky and sunlit-orange rim highlight"
                else:
                    accent_light = "vibrant sunlit-orange and hazard-yellow color pop"
            else:
                if any(k in combined_ctx for k in ["alert", "zombie", "bunker", "alarm", "breach", "blood"]):
                    accent_light = "one harsh warning-red emergency rim light"
                elif any(k in combined_ctx for k in ["oil rig", "ocean", "flashlight", "night", "winter", "submarine"]):
                    accent_light = "one harsh cold-cyan flashlight beam"
                else:
                    accent_light = "one harsh emergency-amber rim light"

        elements = [
            f"1) Stickman Survivor: {char_desc} (large, zoomed-in, bold black ink outlines, clear emotion, eyes in upper third, consistent hooded coat style)",
            f"2) Immediate Threat: {threat_element}",
        ]
        if focal_object:
            elements.append(f"3) Focal Object/Counter: {focal_object}")

        return {
            "title": title,
            "genre": genre,
            "summary": summary,
            "thumbnail_theme": resolved_theme,
            "character_name": char_name,
            "character_description": char_desc,
            "peak_moment": focal_event[:250],
            "peak_scene_index": peak_item.get("scene_index", 1) if peak_item else 1,
            "visual_hook": focal_event[:180] or f"Critical survival confrontation in {title}",
            "part_number": part_int,
            "is_subsequent_part": is_subsequent_part,
            "core_premise": core_premise,
            "optional_premise_detail": story_data.get("optional_premise_detail") or story_data.get("premise_detail"),
            "threat_element": threat_element,
            "focal_object": focal_object,
            "accent_light": accent_light,
            "thumbnail_text": thumbnail_hook_text,
            "elements": elements[:3],
            "element_count": min(3, len(elements)),
        }

    def build_thumbnail_prompt(
        self,
        analysis: Dict[str, Any],
        aspect_ratio: str = "16:9",
        style_preset: str = "earthy_explainer",
        custom_prompt: Optional[str] = None,
        channel: Optional[str] = None,
        thumbnail_theme: Optional[str] = None,
    ) -> str:
        """Create a dedicated, clutter-free high-CTR AI thumbnail prompt passing the 1-second mobile glance test."""
        resolved_theme = (
            thumbnail_theme
            or analysis.get("thumbnail_theme")
            or get_setting("thumbnail_theme", "bright", self.workspace_dir)
            or "bright"
        ).strip().lower()
        is_bright = resolved_theme != "dark"

        if custom_prompt and custom_prompt.strip():
            clean_user = custom_prompt.strip()
            if is_bright:
                return (
                    f"{clean_user}. "
                    f"3-Element Maximum Rule, zoomed-in exaggerated focal shot on bright, vivid, high-visibility background "
                    f"(crisp daylight sky, sunlit-orange, hazard-yellow, or electric-cyan) with punchy saturation, "
                    f"crisp bright key lighting, and bold black ink outlines. Art style: clean bold 2D graphic illustration "
                    f"optimized for 168x94 mobile thumbnail clarity. Never pitch-black or muddy grey. "
                    f"No text, no letters, no logos, no borders, no margins."
                )
            return (
                f"{clean_user}. "
                f"3-Element Maximum Rule, zoomed-in exaggerated focal shot on deep matte charcoal-navy background "
                f"with one harsh accent light source. Art style: clean bold 2D graphic illustration, high-contrast "
                f"atmospheric lighting, cinematic masterwork. No text, no letters, no logos, no borders, no margins."
            )

        char_desc = analysis["character_description"]
        peak = analysis["peak_moment"]
        title = analysis["title"]
        threat_element = analysis.get("threat_element") or peak or "looming hostile threat"
        focal_object = analysis.get("focal_object", "")
        accent_light = analysis.get("accent_light", "crisp bright key lighting with vibrant hazard-yellow and electric-cyan highlights")

        is_subsequent_part = bool(analysis.get("is_subsequent_part", False))
        part_num = analysis.get("part_number", 1)
        core_premise = analysis.get("core_premise") or title
        optional_hook_detail = (
            analysis.get("thumbnail_text")
            or analysis.get("optional_premise_detail")
            or analysis.get("premise_detail")
            or ""
        ).strip()
        if optional_hook_detail:
            # Enforce strict 0-3 word limit and never repeat the video title
            if optional_hook_detail.lower().strip(" .!?") == title.lower().strip(" .!?"):
                optional_hook_detail = ""
            else:
                optional_hook_detail = " ".join(optional_hook_detail.split()[:3]).upper()

        # Story-Context & Strict Thumbnail Text Rules:
        # 1. Standalone / Part 1: 0-3 words MAX in heavy bold sans-serif with clean high-contrast outline stroke,
        #    NEVER repeat video title, NEVER duplicate text between in-scene sign and hook text,
        #    placed strictly in top-left or top-center safe zone (NEVER bottom-right).
        # 2. Part 2+: Mandatory concise premise + part number like "30 DAYS ON AN OIL RIG — PART 2"
        if is_subsequent_part:
            context_clause = (
                f"Mandatory Part {part_num} premise banner in heavy bold sans-serif with a clean high-contrast outline stroke, "
                f"placed strictly in top-left or top-center safe zone (NEVER bottom-right timestamp area): "
                f"'{core_premise.upper()} — PART {part_num}'. "
            )
            text_rule = (
                "Never repeat full video title, never duplicate text between any in-scene sign/prop and the hook text "
                "(keep all in-scene props text-free), keep bottom-right completely clear of YouTube timestamp badge, "
                "no clutter, no subtitles, no margins, no white borders."
            )
        elif optional_hook_detail:
            context_clause = (
                f"Optional 0-3 word hook text in heavy bold sans-serif with a clean high-contrast outline stroke, "
                f"placed strictly in top-left or top-center safe zone "
                f"(NEVER bottom-right timestamp badge zone, NEVER repeat video title): '{optional_hook_detail}'. "
            )
            text_rule = (
                "Strictly 3 words max, never duplicate text between any in-scene sign/screen and the hook text "
                "(keep all in-scene props text-free), no extraneous text, no captions, no logos, no margins, no white borders."
            )
        else:
            context_clause = ""
            text_rule = (
                "Pure visual storytelling. No text, no captions, no logos, no margins, no white borders "
                "(0-3 words max rule in heavy bold sans-serif with high-contrast outline if used; never repeat the video title; "
                "never duplicate text on in-scene signs; keep top-left/top-center clean and bottom-right clear of YouTube timestamp badge)."
            )

        if is_bright:
            style_cue = (
                "Bright, high-visibility 2D graphic novel illustration built to pop on YouTube Dark Mode and 168x94 mobile feeds: "
                "bright vivid background (crisp daylight sky, bright outdoor environment, vibrant sunlit-orange, hazard-yellow, or electric-cyan backdrop), "
                f"punchy color saturation, {accent_light}, crisp bright key lighting, and bold black ink outlines "
                "so survivor and threat separate cleanly. Never default to pitch-black, muddy grey, or heavily shadowed backgrounds—"
                "even if the story happens at night, light the thumbnail brightly with dramatic daylight, bright floodlights, or vivid sky/fire glow"
            )
        elif style_preset in ["earthy_explainer", "earthy"]:
            style_cue = (
                "Cinematic 2D hand-drawn graphic novel illustration, clean bold black outlines, "
                "deep matte charcoal-navy and pitch-black background with high-contrast color separation "
                f"driven by {accent_light}, cel-shaded volumetric depth"
            )
        else:
            style_cue = (
                "Dark cinematic 2D graphic novel illustration, deep matte charcoal-navy and pitch-black background "
                f"with high-contrast color separation driven by {accent_light}, "
                "gritty survival thriller aesthetic, sharp bold ink outlines"
            )

        focal_clause = f"3) Focal object/counter: {focal_object}. " if focal_object else ""

        if aspect_ratio == "16:9":
            # 16:9 Landscape YouTube Master Thumbnail: 1-second mobile glance test, 3-element max, zoomed-in focal shot
            bg_pop = (
                "Clean bright negative space and crisp separation so silhouette pops at 168x94 mobile size and on YouTube Dark Mode"
                if is_bright
                else "Extreme atmospheric depth, clean negative space so silhouette pops on both dark and light YouTube themes"
            )
            prompt = (
                f"16:9 high-CTR YouTube master thumbnail designed for the 1-second mobile glance test. {style_cue}. "
                f"Dedicated zoomed-in, exaggerated focal shot (NEVER a wide scenic beat frame). "
                f"Strictly 3-Element Maximum composition: "
                f"1) {char_desc} (large, zoomed-in on the right third of the frame with eyes in the upper third, bold black ink outlines, clear urgent survival emotion, consistent hooded coat style). "
                f"2) Immediate threat on the left: {threat_element}. "
                f"{focal_clause}"
                f"{context_clause}"
                f"{bg_pop}. "
                f"{text_rule}"
            )
        else:
            # 9:16 Vertical Shorts / Reels Cover Thumbnail: Centered focal power
            bg_pop = (
                "Bright vivid high-visibility background separation with bold black ink outlines and crisp bright key lighting"
                if is_bright
                else "Bold high-contrast silhouette against deep charcoal-navy background, intense directional lighting"
            )
            prompt = (
                f"Vertical 9:16 YouTube Shorts cover thumbnail designed for 1-second mobile clarity. {style_cue}. "
                f"Dedicated zoomed-in focal shot (never a wide scenic beat). "
                f"Strictly 3-Element Maximum: "
                f"1) {char_desc} centered in the middle safe area (between 30% and 70% frame height, eyes in upper third, bold black ink outlines, clear emotion). "
                f"2) Immediate threat: {threat_element}. "
                f"{focal_clause}"
                f"{context_clause}"
                f"{bg_pop}. "
                f"{text_rule}"
            )

        return prompt

    def generate_thumbnail_prompt_markdown(
        self,
        story_data: Dict[str, Any],
        aspect_ratio: str = "16:9",
        style_preset: str = "earthy_explainer",
        channel: Optional[str] = "main",
        thumbnail_theme: Optional[str] = None,
    ) -> str:
        """Render a structured Markdown specification for the High-CTR Thumbnail Prompt Engine."""
        analysis = self.analyze_story_for_thumbnail(story_data, thumbnail_theme=thumbnail_theme)
        prompt = self.build_thumbnail_prompt(
            analysis=analysis,
            aspect_ratio=aspect_ratio,
            style_preset=style_preset,
            channel=channel,
            thumbnail_theme=thumbnail_theme,
        )
        elements_md = "\n".join(f"- {el}" for el in analysis["elements"])
        text_status = (
            f"MANDATORY Part {analysis['part_number']} Premise: `{analysis['core_premise'].upper()} — PART {analysis['part_number']}` (Top-Left / Top-Center)"
            if analysis["is_subsequent_part"]
            else (
                f"Optional 0-3 Word Hook (Top-Left / Top-Center): `{analysis['thumbnail_text']}`"
                if analysis.get("thumbnail_text")
                else "0 Words (Pure Visual Hook — Never Repeat Video Title)"
            )
        )
        return (
            f"# StoryForge High-CTR Thumbnail Prompt ({channel or 'default'})\n\n"
            f"- **Story Title**: {analysis['title']}\n"
            f"- **Aspect Ratio**: `{aspect_ratio}`\n"
            f"- **Thumbnail Theme**: `{analysis.get('thumbnail_theme', 'bright')}`\n"
            f"- **Key Lighting**: {analysis['accent_light']}\n"
            f"- **Text Rule**: {text_status}\n"
            f"- **Safe Zone Guard**: Keep bottom-right clear (YouTube timestamp badge); never duplicate text on in-scene signs\n\n"
            f"## 3-Element Maximum Breakdown ({analysis['element_count']}/3 Elements)\n"
            f"{elements_md}\n\n"
            f"## Dedicated Google Flow Thumbnail Prompt\n"
            f"```text\n{prompt}\n```\n"
        )

    def resolve_character_reference(self, character_name: str = "The Wanderer") -> Optional[Path]:
        """Find the approved visual consistency anchor image for character generation."""
        if "wanderer" in character_name.lower():
            official_ref = self.workspace_dir / "references" / "brand_identity" / "ref_character_full_body.jpg"
            if official_ref.is_file():
                return official_ref.resolve()

        test_shot = self.workspace_dir / "output" / "test_single_shot.jpg"
        if test_shot.is_file():
            return test_shot.resolve()

        return None

    def generate_flow_ai_thumbnail(
        self,
        story_data: Dict[str, Any],
        output_dir: Path,
        aspect_ratio: str = "16:9",
        style_preset: str = "earthy_explainer",
        character_ref: Optional[Path] = None,
        custom_prompt: Optional[str] = None,
        auto_approve: bool = False,
        dry_run: bool = False,
        channel: Optional[str] = None,
        thumbnail_theme: Optional[str] = None,
    ) -> Dict[str, Path]:
        """Generate an entirely NEW AI thumbnail via Google Flow image generation.
        
        Strictly satisfies requirements:
        - NEVER extracts a frame from the finished video.
        - NEVER takes a screenshot.
        - Uses native 16:9 for longform or 9:16 for Shorts/Reels covers.
        - Preserves character visual identity via Flow Connector image-to-image.
        - Respects Flow credits and account restrictions.
        """
        output_dir = Path(output_dir).resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        thumb_png = output_dir / "thumbnail.png"
        thumb_jpg = output_dir / "thumbnail_recommended.jpg"
        prompt_txt = output_dir / "thumbnail_prompt.txt"

        if thumb_png.is_file() and thumb_png.stat().st_size > 10000:
            print(f"  [✔] Dedicated thumbnail already exists: {thumb_png.name} (reusing)")
            if not thumb_jpg.is_file():
                try:
                    from PIL import Image
                    with Image.open(thumb_png) as im:
                        im.convert("RGB").save(thumb_jpg, format="JPEG", quality=95)
                except Exception:
                    pass
            return {"png": thumb_png, "jpg": thumb_jpg if thumb_jpg.is_file() else thumb_png}

        # 1. Analyze story and build dedicated thumbnail prompt
        analysis = self.analyze_story_for_thumbnail(story_data, thumbnail_theme=thumbnail_theme)
        full_prompt = self.build_thumbnail_prompt(
            analysis=analysis,
            aspect_ratio=aspect_ratio,
            style_preset=style_preset,
            custom_prompt=custom_prompt,
            channel=channel or story_data.get("channel"),
            thumbnail_theme=thumbnail_theme,
        )

        # 2. Resolve character reference
        resolved_ref = character_ref or self.resolve_character_reference(analysis["character_name"])
        if resolved_ref and resolved_ref.is_file():
            print(f"[*] Thumbnail character continuity reference: {resolved_ref.name}")

        # Record prompt to output directory
        prompt_txt.write_text(
            f"=== STORYFORGE FLOW AI THUMBNAIL PROMPT ===\n"
            f"Story Title:     {analysis['title']}\n"
            f"Visual Hook:     {analysis['visual_hook']}\n"
            f"Aspect Ratio:    {aspect_ratio}\n"
            f"Character:       {analysis['character_name']}\n"
            f"Reference Image: {resolved_ref.name if resolved_ref else 'None'}\n"
            f"Prompt:\n{full_prompt}\n",
            encoding="utf-8"
        )

        print(f"\n[*] Generating dedicated {aspect_ratio} AI Thumbnail via Google Flow...")
        print(f"    Target File: {thumb_png.name}")
        print(f"    Visual Hook: {analysis['visual_hook'][:100]}...")
        print(f"    Prompt:      {full_prompt[:140]}...")

        # 3. Credit Guard & Dry Run Check
        if dry_run:
            print("  [DRY-RUN] Simulating Flow AI thumbnail generation without credit consumption...")
            w, h = (1920, 1080) if aspect_ratio == "16:9" else (1080, 1920)
            from PIL import Image, ImageDraw
            bg_color = (250, 204, 21) if analysis.get("thumbnail_theme", "bright") != "dark" else (20, 20, 24)
            outline_color = (24, 24, 27) if analysis.get("thumbnail_theme", "bright") != "dark" else (223, 160, 40)
            img = Image.new("RGB", (w, h), color=bg_color)
            draw = ImageDraw.Draw(img)
            draw.rectangle([25, 25, w - 25, h - 25], outline=outline_color, width=6)
            img.save(thumb_png, format="PNG")
            img.save(thumb_jpg, format="JPEG", quality=95)
            print(f"  [✔] Dry-run thumbnail created: {thumb_png.name}")
            return {"png": thumb_png, "jpg": thumb_jpg}

        # Check budget authorization
        remaining = self.flow_client.get_remaining_quota()
        if remaining <= 0:
            raise FlowQuotaExceededError("Daily Flow credit quota exhausted. Cannot generate thumbnail.")

        # Require authorization if not auto_approved
        has_auth = auto_approve or get_setting("auto_approve_credits", False, self.workspace_dir)
        if not has_auth and sys.stdin.isatty():
            choice = input(f"Flow Thumbnail requires 1 generation credit (Remaining: {remaining}). Proceed? [Y/n]: ").strip().lower()
            if choice in ["n", "no"]:
                print("[*] Flow thumbnail generation skipped by user choice. No credits spent.")
                return {"png": thumb_png, "jpg": thumb_jpg}

        # 4. Generate brand new image via Google Flow image generation
        raw_temp = output_dir / f"raw_thumbnail_{int(os.getpid())}.jpg"
        clean_bin = shutil.which("flow-auto")

        self.flow_client.generate_image(
            prompt=full_prompt,
            output_path=raw_temp,
            scene_idx=99,
            reference_image=resolved_ref,
            folder_name="storyforge_thumbnail",
            aspect_ratio=aspect_ratio,
            dry_run=False,
        )

        # Clean watermark if available
        if clean_bin:
            try:
                subprocess.run(
                    ["flow-auto", "clean", str(raw_temp), "--mark", "flow", "-o", str(thumb_jpg)],
                    check=True,
                    capture_output=True,
                )
            except Exception:
                shutil.copy2(raw_temp, thumb_jpg)
        else:
            shutil.copy2(raw_temp, thumb_jpg)

        # Convert to PNG for master thumbnail
        from PIL import Image
        with Image.open(thumb_jpg) as im:
            im.save(thumb_png, format="PNG")

        if raw_temp.exists():
            raw_temp.unlink()

        print(f"  [✔] Flow AI Thumbnail generated successfully: {thumb_png.name} & {thumb_jpg.name}")
        return {"png": thumb_png, "jpg": thumb_jpg}

    def generate_thumbnail(
        self,
        prompt: str,
        output_path: Path,
        title_hook: str = "",
        aspect_ratio: str = "16:9",
        style_preset: str = "earthy_explainer",
        use_flow: bool = True,
        thumbnail_theme: Optional[str] = None,
    ) -> Path:
        """Backward-compatible thumbnail generator.
        
        If use_flow is True and Flow is connected, generates via Flow AI.
        Otherwise falls back to high-contrast procedural graphic rendering.
        """
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        w, h = (1920, 1080) if aspect_ratio == "16:9" else (1080, 1920)
        resolved_theme = (
            thumbnail_theme
            or get_setting("thumbnail_theme", "bright", self.workspace_dir)
            or "bright"
        ).strip().lower()

        if use_flow:
            try:
                story_mock = {
                    "story_title": title_hook or "Cinematic Story",
                    "genre": style_preset,
                    "scenes": [{"visual_description": prompt, "tension_level": 9.0}],
                }
                res = self.generate_flow_ai_thumbnail(
                    story_data=story_mock,
                    output_dir=output_path.parent,
                    aspect_ratio=aspect_ratio,
                    style_preset=style_preset,
                    custom_prompt=prompt,
                    dry_run=False,
                    thumbnail_theme=resolved_theme,
                )
                if output_path.suffix.lower() == ".png" and res["png"].is_file():
                    if res["png"] != output_path:
                        shutil.copy2(res["png"], output_path)
                    return output_path
                elif res["jpg"].is_file():
                    if res["jpg"] != output_path:
                        shutil.copy2(res["jpg"], output_path)
                    return output_path
            except Exception as e:
                print(f"  [!] Flow thumbnail generation unavailable ({e}), using high-contrast procedural render...")

        # Procedural fallback render (bright high-visibility theme by default)
        from PIL import Image, ImageDraw
        if resolved_theme != "dark":
            bg_col = (250, 204, 21)
            border_col = (24, 24, 27)
            text_col = (24, 24, 27)
        else:
            bg_col = (15, 15, 20)
            border_col = (220, 160, 40)
            text_col = (255, 255, 255)
        img = Image.new("RGB", (w, h), color=bg_col)
        draw = ImageDraw.Draw(img)
        draw.rectangle([30, 30, w - 30, h - 30], outline=border_col, width=8)
        text = title_hook.upper() if title_hook else "STORYFORGE"
        draw.text((w // 2, h // 2), text, fill=text_col, anchor="mm")
        img.save(output_path)
        return output_path

    def regenerate_thumbnail(
        self,
        output_dir: Path,
        revised_prompt: str,
        story_data: Optional[Dict[str, Any]] = None,
        aspect_ratio: str = "16:9",
        style_preset: str = "earthy_explainer",
        dry_run: bool = False,
        thumbnail_theme: Optional[str] = None,
    ) -> Dict[str, Path]:
        """Regenerate the video's thumbnail using a revised, user-specified prompt."""
        output_dir = Path(output_dir).resolve()

        if not story_data:
            script_path = output_dir / "story_script.json"
            if script_path.is_file():
                with open(script_path, "r", encoding="utf-8") as f:
                    story_data = json.load(f)
            else:
                story_data = {
                    "story_title": output_dir.name,
                    "scenes": [],
                }

        print(f"\n[*] Regenerating Flow AI Thumbnail with revised prompt...")
        print(f"    Revised Prompt: {revised_prompt}")

        return self.generate_flow_ai_thumbnail(
            story_data=story_data,
            output_dir=output_dir,
            aspect_ratio=aspect_ratio,
            style_preset=style_preset,
            custom_prompt=revised_prompt,
            dry_run=dry_run,
            thumbnail_theme=thumbnail_theme,
        )
