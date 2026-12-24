"""Unit tests for StoryForge master workflow upgrades (watermark gate, pronunciation map, dual text, sync, flow_prompts)."""

import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image


class TestMasterWorkflowUpgrades(unittest.TestCase):
    @staticmethod
    def _make_png(path: Path, size=(320, 180), color=(40, 90, 140)) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)

    def test_custom_watermark_cleaner_and_stamp_gate(self):
        from storyforge.custom_watermark_cleaner import clean_images
        from storyforge.flow_clean import (
            assert_no_raw_images,
            run_mandatory_watermark_gate,
            verify_cleaned_stamp,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "images_raw"
            out_dir = root / "images"
            scenes_dir = root / "scenes"
            for i in range(1, 4):
                self._make_png(raw_dir / f"scene_{i:02d}.png")

            # Direct pluggable hook (v2 returns summary dict)
            cleaned_res = clean_images(str(raw_dir), str(out_dir))
            self.assertIsInstance(cleaned_res, dict)
            cleaned = cleaned_res["files"]
            self.assertEqual(len(cleaned), 3)
            for p in cleaned:
                self.assertTrue(Path(p).is_file())

            # Hard pre-render gate writes .cleaned_ok in scenes/
            res = run_mandatory_watermark_gate(
                raw_dir=raw_dir,
                out_dir=out_dir,
                aspect_ratio="16:9",
                scenes_stamp_dir=scenes_dir,
            )
            self.assertEqual(len(res["files"]), 3)
            stamp = verify_cleaned_stamp(scenes_dir)
            self.assertTrue(stamp["cleaned_ok"])

            # Missing stamp raises RuntimeError
            with self.assertRaises(RuntimeError):
                verify_cleaned_stamp(root / "missing_scenes")

            # Raw image path aborts renderer
            with self.assertRaises(RuntimeError):
                assert_no_raw_images([raw_dir / "scene_01.png"])

    def test_pronunciation_map_and_dual_text_fields(self):
        from storyforge.narration import (
            build_beat_text_fields,
            build_subtitle_words_from_beats,
            group_beats_into_chunks,
            load_pronunciation_map,
            normalize_text_for_tts,
        )

        pmap = load_pronunciation_map()
        self.assertIn("Dr.", pmap)
        self.assertEqual(pmap["Dr."], "Doctor")

        tts = normalize_text_for_tts("Dr. Rao paid $500 at 3:00 AM.", pmap)
        self.assertIn("Doctor", tts)
        self.assertIn("five hundred dollars", tts)
        self.assertIn("three A.M.", tts)

        beat = {"subtitle_text": "He paid $500 to Dr. Rao at 3:00 AM."}
        sub_txt, tts_txt = build_beat_text_fields(beat, pmap)
        self.assertEqual(sub_txt, "He paid $500 to Dr. Rao at 3:00 AM.")
        self.assertIn("five hundred dollars", tts_txt)

        # VoiceStudio chunks read ONLY tts_text
        chunks = group_beats_into_chunks([beat])
        self.assertEqual(len(chunks), 1)
        self.assertIn("five hundred dollars", chunks[0]["text"])
        self.assertNotIn("$500", chunks[0]["text"])

        # Captions map back to clean subtitle_text using Whisper-aligned speech window
        aligned = [{
            "subtitle_text": "He paid $500.",
            "tts_text": "He paid five hundred dollars.",
            "speech_start": 0.0,
            "speech_end": 2.0,
        }]
        whisper_words = [
            {"word": "He", "start": 0.0, "end": 0.3},
            {"word": "paid", "start": 0.3, "end": 0.6},
            {"word": "five", "start": 0.6, "end": 1.0},
            {"word": "hundred", "start": 1.0, "end": 1.5},
            {"word": "dollars", "start": 1.5, "end": 2.0},
        ]
        mapped = build_subtitle_words_from_beats(aligned, whisper_words)
        self.assertEqual([w["word"] for w in mapped], ["He", "paid", "$500."])

    def test_verify_scene_count_sync_reports_missing_and_extra(self):
        from storyforge.pipeline import verify_scene_count_sync

        beats = [{"scene_index": i} for i in range(1, 5)]
        assets_ok = [Path(f"scene_{i:02d}.png") for i in range(1, 5)]
        verify_scene_count_sync(assets_ok, beats)

        assets_missing = [Path("scene_01.png"), Path("scene_02.png"), Path("scene_04.png")]
        with self.assertRaises(ValueError) as ctx_m:
            verify_scene_count_sync(assets_missing, beats)
        self.assertIn("3", str(ctx_m.exception))

        assets_extra = [Path(f"scene_{i:02d}.png") for i in range(1, 6)]
        with self.assertRaises(ValueError) as ctx_e:
            verify_scene_count_sync(assets_extra, beats)
        self.assertIn("5", str(ctx_e.exception))

    def test_flow_prompts_txt_and_master_rules_files(self):
        from storyforge.flow_agent import FlowAgentDirector

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            director = FlowAgentDirector(workspace_dir=ws)
            story_data = {
                "story_title": "The Midnight Knock",
                "aspect_ratio": "16:9",
                "scenes": [
                    {"scene_index": 1, "title": "Opening", "narration": "At 3:00 AM someone knocked on the door."},
                    {"scene_index": 2, "title": "Hallway", "narration": "I grabbed the flashlight and stepped into the hall."},
                    {"scene_index": 3, "title": "Reveal", "narration": "Dr. Rao stood outside holding $500 in cash."},
                ],
            }
            beats = director.decompose_script_to_visual_beats(
                story_data, target_beats_range=(3, 4), aspect_ratio="16:9"
            )
            master_prompt, beats = director.generate_master_agent_prompt(
                story_data, visual_beats=beats, aspect_ratio="16:9"
            )
            saved = director.save_master_prompt_bundle(
                output_dir=ws / "out",
                story_data=story_data,
                visual_beats=beats,
                master_prompt=master_prompt,
                aspect_ratio="16:9",
            )
            fp = saved["flow_prompts_txt"]
            self.assertTrue(fp.is_file())
            txt = fp.read_text(encoding="utf-8")
            self.assertIn("BRIGHT-THEME THUMBNAIL PROMPT (16:9)", txt)
            self.assertIn("NO extra limbs", txt)
            self.assertIn("1. [", txt)

            md_path = saved["prompt_md"]
            self.assertTrue(md_path.is_file())
            self.assertTrue(saved["flow_prompts_md"].is_file())
            md_txt = md_path.read_text(encoding="utf-8")
            self.assertIn("SECTION 1: GLOBAL STYLE & ART DIRECTIVES", md_txt)
            self.assertIn("Mandatory Prompt Suffix:", md_txt)
            self.assertIn("SECTION 2: CHARACTER & PROP CONTINUITY RULES", md_txt)
            self.assertIn("Exact Appearance Tag:", md_txt)
            self.assertIn("SECTION 3: SEQUENTIAL", md_txt)
            self.assertIn("BATCH 1 (IMAGES 1–", md_txt)
            self.assertIn("--- [IMAGE BEAT 01 OF", md_txt)
            self.assertIn("Narration:", md_txt)
            self.assertIn("Aspect Ratio: 16:9 Widescreen (1920x1080)", md_txt)
            self.assertIn("2D hand-drawn stickman cartoon style, clean dark ink outlines,", md_txt)
            self.assertIn("SECTION 4: DEDICATED INDEPENDENT THUMBNAIL PROMPT", md_txt)


if __name__ == "__main__":
    unittest.main()
