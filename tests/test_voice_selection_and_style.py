"""Unit and integration tests for Voice Selection (5 Options) and Earthy Explainer Aspect Ratios."""

import json
import shutil
import unittest
from pathlib import Path

from storyforge.voice_audition import (
    VOICE_OPTIONS,
    extract_audition_excerpt,
    compute_excerpt_hash,
    generate_auditions,
    select_voice_option,
)
from storyforge.visual_intelligence import (
    CinematicPromptEngine,
    CharacterSpec,
    get_style_preset_config,
)
from storyforge.prompt_builder import build_prompts_from_scenes
from storyforge.voicestudio_client import VoiceStudioClient, get_scene_delivery_params


class TestVoiceAuditionAndSelection(unittest.TestCase):
    """Verify 5 voice options, excerpt extraction, caching, and selection persistence."""

    def setUp(self):
        self.test_dir = Path("scratch/test_auditions_unit")
        self.test_dir.mkdir(parents=True, exist_ok=True)
        self.sample_scenes = [
            {
                "scene_index": 1,
                "narration": "Thirty days ago, the city fell. You are on the roof of your tower, thirty-four floors up, sitting on the only way in.",
                "emotion": "SUSPENSE",
                "tension_level": 5,
            },
            {
                "scene_index": 2,
                "narration": "Five thousand gallons of water in the tank behind you, two days of food, and your flat, four floors down, is full of them.",
                "emotion": "DREAD",
                "tension_level": 7,
            },
            {
                "scene_index": 3,
                "narration": "Every night, you sit listening for news in the dark.",
                "emotion": "REVEAL",
                "tension_level": 9,
            },
        ]

    def tearDown(self):
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir, ignore_errors=True)

    def test_01_voice_options_configured_with_option_a_permanent(self):
        """Verify 3 voice options are present with Option A as permanent recommended voice and D/E deleted."""
        self.assertEqual(len(VOICE_OPTIONS), 3)
        self.assertIn("A", VOICE_OPTIONS)
        self.assertIn("B", VOICE_OPTIONS)
        self.assertIn("C", VOICE_OPTIONS)
        self.assertNotIn("D", VOICE_OPTIONS)
        self.assertNotIn("E", VOICE_OPTIONS)

        # Option A is Permanent Narrator and Recommended
        self.assertEqual(VOICE_OPTIONS["A"]["profile_id"], "6f7af622")
        self.assertEqual(VOICE_OPTIONS["A"]["speed"], 0.90)
        self.assertEqual(VOICE_OPTIONS["A"]["style"], "natural")
        self.assertTrue(VOICE_OPTIONS["A"].get("is_permanent"))
        self.assertTrue(VOICE_OPTIONS["A"].get("is_recommended"))

        # Options B and C are delivery variations
        self.assertEqual(VOICE_OPTIONS["B"]["profile_id"], "6f7af622")
        self.assertEqual(VOICE_OPTIONS["B"]["speed"], 0.86)
        self.assertEqual(VOICE_OPTIONS["B"]["style"], "suspenseful")

        self.assertEqual(VOICE_OPTIONS["C"]["profile_id"], "6f7af622")
        self.assertEqual(VOICE_OPTIONS["C"]["speed"], 0.84)
        self.assertEqual(VOICE_OPTIONS["C"]["style"], "serious")

    def test_02_extract_audition_excerpt(self):
        """Verify excerpt extraction extracts 15-25s equivalent (~35-55 words) from actual scenes."""
        excerpt = extract_audition_excerpt(self.sample_scenes)
        words = excerpt.split()
        self.assertTrue(30 <= len(words) <= 60, f"Expected 30-60 words, got {len(words)}")
        self.assertTrue(excerpt.startswith("Thirty days ago"))
        self.assertIn("Five thousand gallons of water", excerpt)

    def test_03_audition_caching_and_invalidation(self):
        """Verify cached auditions are reused and invalidated on script change."""
        excerpt_1 = "Short test narration excerpt for auditioning voices."
        excerpt_2 = "A completely different narration excerpt for testing cache invalidation."

        hash_1 = compute_excerpt_hash(excerpt_1)
        hash_2 = compute_excerpt_hash(excerpt_2)
        self.assertNotEqual(hash_1, hash_2)

        # Mock VoiceStudioClient for offline unit testing
        class MockVSClient:
            def __init__(self):
                self.calls = 0

            def generate_speech(self, text, output_path, voice, speed, instructions, response_format):
                self.calls += 1
                p = Path(output_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"RIFF" + b"\x00" * 2000)  # > 1000 bytes mock wav
                return 16.5

        mock_client = MockVSClient()
        meta1 = generate_auditions(excerpt_1, self.test_dir, vs_client=mock_client)
        self.assertEqual(mock_client.calls, 3)
        self.assertEqual(len(meta1["samples"]), 3)

        # Second call with same excerpt must reuse cache (0 new calls)
        meta2 = generate_auditions(excerpt_1, self.test_dir, vs_client=mock_client)
        self.assertEqual(mock_client.calls, 3)
        self.assertEqual(meta2["excerpt_hash"], hash_1)

        # Third call with new excerpt must invalidate and regenerate 3 new calls
        meta3 = generate_auditions(excerpt_2, self.test_dir, vs_client=mock_client)
        self.assertEqual(mock_client.calls, 6)
        self.assertEqual(meta3["excerpt_hash"], hash_2)

    def test_04_voice_selection_persistence(self):
        """Verify selecting an option persists to voice_selection.json."""
        # Create dummy auditions metadata
        aud_dir = self.test_dir / "auditions"
        aud_dir.mkdir(parents=True, exist_ok=True)
        meta_p = aud_dir / "audition_metadata.json"
        meta_p.write_text(json.dumps({"samples": {}}))

        # Select option C (Serious)
        sel_c = select_voice_option(self.test_dir, choice="C", auto_approve=True, interactive=False)
        self.assertEqual(sel_c["selected_option"], "C")
        self.assertEqual(sel_c["profile_id"], "6f7af622")
        self.assertEqual(sel_c["speed"], 0.84)
        self.assertEqual(sel_c["style"], "serious")

        sel_file = self.test_dir / "voice_selection.json"
        self.assertTrue(sel_file.is_file())
        with open(sel_file, "r") as f:
            saved = json.load(f)
        self.assertEqual(saved["selected_option"], "C")
        self.assertEqual(saved["profile_id"], "6f7af622")

        # Select option A (Rooftop Survivor — Natural, Permanent/Recommended)
        sel_a = select_voice_option(self.test_dir, choice="A", auto_approve=True, interactive=False)
        self.assertEqual(sel_a["selected_option"], "A")
        self.assertEqual(sel_a["profile_id"], "6f7af622")
        self.assertEqual(sel_a["style"], "natural")

    def test_05_scene_delivery_params_scaling(self):
        """Verify delivery modulation respects the chosen option's base speed."""
        # Option A (base speed 0.90)
        deliv_a_norm = get_scene_delivery_params("SUSPENSE", 5, base_speed=0.90, delivery_style="natural")
        self.assertEqual(deliv_a_norm["speed"], 0.90)
        self.assertIn("Natural", deliv_a_norm["instructions"])

        deliv_a_rev = get_scene_delivery_params("REVEAL", 9, base_speed=0.90, delivery_style="natural")
        self.assertEqual(deliv_a_rev["speed"], 0.86)  # 0.90 - 0.04

        deliv_a_panic = get_scene_delivery_params("PANIC", 8, base_speed=0.90, delivery_style="natural")
        self.assertEqual(deliv_a_panic["speed"], 0.97)  # 0.90 + 0.07

        # Option C (base speed 0.84)
        deliv_c_norm = get_scene_delivery_params("SUSPENSE", 5, base_speed=0.84, delivery_style="serious")
        self.assertEqual(deliv_c_norm["speed"], 0.84)
        self.assertIn("Serious", deliv_c_norm["instructions"])

        deliv_c_rev = get_scene_delivery_params("REVEAL", 9, base_speed=0.84, delivery_style="serious")
        self.assertEqual(deliv_c_rev["speed"], 0.80)  # 0.84 - 0.04


class TestEarthyExplainerAspectRatios(unittest.TestCase):
    """Verify Earthy Explainer style consistency and native composition across 9:16 and 16:9."""

    def test_01_earthy_explainer_preset_config_loading(self):
        """Verify Earthy Explainer preset loads approved config without altering originals."""
        import tempfile
        from unittest.mock import patch
        from tests._fixtures import build_synthetic_style_configs

        with tempfile.TemporaryDirectory() as td:
            fx = build_synthetic_style_configs(Path(td))
            with patch("storyforge.visual_intelligence.OFFICIAL_BRAND_STYLE_CONFIG_PATH", fx["dark_cfg"]), \
                 patch("storyforge.visual_intelligence.EARTHY_EXPLAINER_STYLE_CONFIG_PATH", fx["earthy_cfg"]):
                cfg = get_style_preset_config("earthy_explainer")
                self.assertIsNotNone(cfg)
                self.assertEqual(cfg.get("character_name"), "The Wanderer")
                self.assertIn("Earthy Explainer", cfg.get("style_name", ""))
                self.assertIn("grey_concrete", cfg["visual_style_characteristics"]["color_palette_hex"])
                self.assertIn("olive_green", cfg["visual_style_characteristics"]["color_palette_hex"])

                # Verify dark_cinematic still loads original
                dark_cfg = get_style_preset_config("dark_cinematic")
                self.assertIsNotNone(dark_cfg)

    def test_02_prompt_engine_native_9_16_composition(self):
        """Verify 9:16 prompt generation produces vertical safe-zone composition instructions."""
        engine = CinematicPromptEngine()
        char = CharacterSpec()
        prompt_9_16, shot = engine.build_scene_prompt(
            scene_idx=1,
            total_scenes=4,
            title="Rooftop Observation",
            narration="You sit watching the dark city streets below.",
            visual_action="The Wanderer sits on the edge of the high rooftop watching the horizon.",
            character=char,
            emotion="SUSPENSE",
            aspect_ratio="9:16",
            style_preset="earthy_explainer",
        )
        self.assertIn("9:16 vertical composition", prompt_9_16)
        self.assertIn("Native 9:16 vertical portrait composition", prompt_9_16)
        self.assertIn("strictly center Wanderer", prompt_9_16)
        self.assertIn("mobile safe-zone", prompt_9_16)
        self.assertIn("The Wanderer", prompt_9_16)
        self.assertIn("brick-red", prompt_9_16)
        self.assertIn("NO white borders", prompt_9_16)

    def test_03_prompt_engine_native_16_9_composition(self):
        """Verify 16:9 prompt generation produces horizontal panoramic composition instructions."""
        engine = CinematicPromptEngine()
        char = CharacterSpec()
        prompt_16_9, shot = engine.build_scene_prompt(
            scene_idx=1,
            total_scenes=4,
            title="Rooftop Horizon",
            narration="The city stretches into the dark misty horizon.",
            visual_action="Wide panoramic shot of the ruined skyline at dusk.",
            character=char,
            emotion="SUSPENSE",
            aspect_ratio="16:9",
            style_preset="earthy_explainer",
        )
        self.assertIn("16:9 widescreen composition", prompt_16_9)
        self.assertIn("Native 16:9 cinematic widescreen composition", prompt_16_9)
        self.assertIn("panoramic background breadth", prompt_16_9)
        self.assertIn("environmental storytelling", prompt_16_9)
        self.assertIn("The Wanderer", prompt_16_9)
        self.assertIn("brick-red", prompt_16_9)

    def test_04_build_prompts_from_scenes_aspect_ratio_propagation(self):
        """Verify aspect_ratio propagates to all ScenePrompt objects."""
        scenes = [
            {"scene_index": 1, "title": "S1", "narration": "Line 1.", "visual_description": "V1", "emotion": "SUSPENSE"},
            {"scene_index": 2, "title": "S2", "narration": "Line 2.", "visual_description": "V2", "emotion": "REVEAL"},
        ]

        # 9:16 Shorts
        prompts_vert = build_prompts_from_scenes(scenes, aspect_ratio="9:16", style_preset="earthy_explainer")
        for sp in prompts_vert:
            self.assertEqual(sp.aspect_ratio, "9:16")
            self.assertEqual(sp.style_preset, "earthy_explainer")
            self.assertIn("9:16", sp.full_prompt())

        # 16:9 Horizontal
        prompts_horiz = build_prompts_from_scenes(scenes, aspect_ratio="16:9", style_preset="earthy_explainer")
        for sp in prompts_horiz:
            self.assertEqual(sp.aspect_ratio, "16:9")
            self.assertEqual(sp.style_preset, "earthy_explainer")
            self.assertIn("16:9", sp.full_prompt())


if __name__ == "__main__":
    unittest.main()
