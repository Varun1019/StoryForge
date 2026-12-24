"""Unit tests for all 12 StoryForge upgrades."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image


def _make_textured_png(path: Path, size=(640, 360), seed: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base = np.full((size[1], size[0], 3), (42, 74, 118), dtype=np.uint8)
    # Add diagonal gradient + mild texture so blank check passes
    yy, xx = np.mgrid[0:size[1], 0:size[0]]
    base[:, :, 0] = np.clip(base[:, :, 0] + (xx / size[0]) * 90, 0, 255).astype(np.uint8)
    base[:, :, 2] = np.clip(base[:, :, 2] + (yy / size[1]) * 70, 0, 255).astype(np.uint8)
    noise = rng.integers(-8, 9, size=base.shape, dtype=np.int16)
    arr = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path)


class TestV4TwelveUpgrades(unittest.TestCase):
    def test_project_layout_and_work_cleanup(self):
        from storyforge.project_layout import ProjectLayout, assert_not_raw_paths

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            wroot = Path(tmp) / "work"
            layout = ProjectLayout("test_proj", workspace_dir=ws, work_root=wroot)
            layout.ensure_dirs(include_clips=True)

            self.assertTrue(layout.raw_dir.is_dir())
            self.assertTrue(layout.clean_dir.is_dir())
            self.assertTrue(layout.script_dir.is_dir())
            self.assertTrue(layout.final_dir.is_dir())
            self.assertTrue(layout.clips_dir.is_dir())
            self.assertTrue(layout.work_dir.is_dir())

            # Hard raw lock blocks 01_raw_watermarked/
            with self.assertRaises(RuntimeError):
                assert_not_raw_paths([layout.raw_dir / "001.png"])

            # --keep-temp retains work dir
            self.assertFalse(layout.cleanup_work_dir(keep_temp=True))
            self.assertTrue(layout.work_dir.is_dir())

            # Default auto-cleanup deletes work dir
            self.assertTrue(layout.cleanup_work_dir(keep_temp=False))
            self.assertFalse(layout.work_dir.exists())

    def test_ingest_zip_folder_and_flow_connect_3_manifest(self):
        from storyforge.flow_agent import ingest_sources_to_raw

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Flat folder
            flat = root / "flat"
            _make_textured_png(flat / "img_10.png", seed=1)
            _make_textured_png(flat / "img_2.png", seed=2)
            out_flat = root / "raw_flat"
            r1 = ingest_sources_to_raw(flat, raw_dir=out_flat)
            self.assertEqual(r1["count"], 2)
            self.assertEqual([p.name for p in r1["raw_files"]], ["001.png", "002.png"])
            self.assertIn("folder", r1["source_modes"])

            # 2. Zip archive
            zpath = root / "batch.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.write(flat / "img_2.png", arcname="02.png")
                zf.write(flat / "img_10.png", arcname="01.png")
            out_zip = root / "raw_zip"
            r2 = ingest_sources_to_raw(zpath, raw_dir=out_zip)
            self.assertEqual(r2["count"], 2)
            self.assertIn("zip", r2["source_modes"])

            # 3. flow_connect_3 manifest.json folder ignoring _unassigned/
            fc = root / "fc3"
            _make_textured_png(fc / "gen_b.png", seed=3)
            _make_textured_png(fc / "gen_a.png", seed=4)
            _make_textured_png(fc / "_unassigned" / "extra.png", seed=5)
            manifest = {
                "project": "Test",
                "scenes": [
                    {"index": 2, "file": "gen_a.png"},
                    {"index": 1, "file": "gen_b.png"},
                    {"index": 3, "file": "_unassigned/extra.png"},
                ],
            }
            (fc / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            out_fc = root / "raw_fc"
            r3 = ingest_sources_to_raw(fc, raw_dir=out_fc)
            self.assertEqual(r3["count"], 2)
            self.assertIn("flow_connect_3_manifest", r3["source_modes"])
            self.assertEqual([p.name for p in r3["raw_files"]], ["001.png", "002.png"])
            # Ensure index 1 (gen_b) landed at 001.png
            self.assertEqual(
                (fc / "gen_b.png").read_bytes(),
                (out_fc / "001.png").read_bytes(),
            )

    def test_watermark_cleaner_v2_report_stamp_and_stale_lock(self):
        from storyforge.custom_watermark_cleaner import clean_images
        from storyforge.flow_clean import verify_cleaned_stamp

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "01_raw_watermarked"
            clean_dir = root / "02_clean"
            work_dir = root / "sf_work_test"
            _make_textured_png(raw_dir / "001.png", size=(1376, 768), seed=10)
            _make_textured_png(raw_dir / "002.png", size=(1080, 1920), seed=11)

            with mock.patch("storyforge.custom_watermark_cleaner._run_selective_lama", return_value=["001.png"]):
                res = clean_images(
                    raw_dir=str(raw_dir),
                    out_dir=str(clean_dir),
                    debug=False,
                    work_dir=str(work_dir),
                )
            self.assertIsInstance(res, dict)
            self.assertEqual(res["total"], 2)
            self.assertEqual(res["debug_sheets"], [])
            self.assertTrue((clean_dir / ".cleaned_ok").is_file())
            self.assertTrue((work_dir / "clean_report.json").is_file())

            # Fresh stamp passes
            stamp = verify_cleaned_stamp(clean_dir, raw_dir=raw_dir)
            self.assertTrue(stamp["cleaned_ok"])

            # Stale stamp fails if raw image is newer than .cleaned_ok
            future = time.time() + 10.0
            os.utime(raw_dir / "001.png", (future, future))
            with self.assertRaises(RuntimeError):
                verify_cleaned_stamp(clean_dir, raw_dir=raw_dir)

    def test_preflight_sync_blank_and_drift_checks(self):
        from storyforge.preflight import PreflightError, check_one_to_one_counts, validate_clean_media

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_dir = root / "01_raw_watermarked"
            clean_dir = root / "02_clean"
            _make_textured_png(raw_dir / "001.png", seed=1)
            _make_textured_png(raw_dir / "002.png", seed=2)
            _make_textured_png(clean_dir / "001.png", seed=1)
            _make_textured_png(clean_dir / "002.png", seed=2)

            res = check_one_to_one_counts(raw_dir, clean_dir, [{"narration": "a"}, {"narration": "b"}])
            self.assertEqual(res["clean_count"], 2)

            # Missing beat index reported clearly
            with self.assertRaises(PreflightError) as ctx:
                check_one_to_one_counts(raw_dir, clean_dir, [{"narration": "a"}, {"narration": "b"}, {"narration": "c"}])
            self.assertIn("3", str(ctx.exception))

            # Pure-black frame rejected
            Image.new("RGB", (320, 180), (0, 0, 0)).save(clean_dir / "002.png")
            with self.assertRaises(PreflightError) as ctx2:
                validate_clean_media(clean_dir)
            self.assertIn("pure-black", str(ctx2.exception))

    def test_eased_camera_rotation_no_consecutive_repeats(self):
        from storyforge.camera import assign_camera_presets, build_eased_zoompan_expr

        scenes = [{"camera": "zoom_in_slow"} for _ in range(10)]
        assign_camera_presets(scenes)
        for i in range(1, len(scenes)):
            self.assertNotEqual(scenes[i]["camera"], scenes[i - 1]["camera"])

        z_expr, x_expr, y_expr = build_eased_zoompan_expr("zoom_in_slow", total_frames=90)
        self.assertIn("cos(PI", z_expr)
        self.assertTrue(x_expr and y_expr)

    def test_parallax_graceful_fallback_without_weights(self):
        from storyforge.parallax import ParallaxEngine, should_apply_parallax

        self.assertTrue(should_apply_parallax({"parallax": True}, index=3, mode="hero"))
        self.assertFalse(should_apply_parallax({"parallax": True}, index=0, mode="off"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "001.png"
            _make_textured_png(img, seed=7)
            eng = ParallaxEngine(
                work_depth_dir=root / "depth",
                mode="all",
                model_path=root / "nonexistent_depth.onnx",
            )
            self.assertFalse(eng.available)
            self.assertIsNone(eng.try_render_beat({"parallax": True}, 0, img, root / "out.mp4", 2.0))

    def test_atmosphere_grade_fx_and_hud_schema(self):
        from storyforge.effects import (
            ATMOSPHERE_TAGS,
            FX_TAGS,
            GRADE_TAGS,
            build_atmosphere_filters,
            build_fx_filters,
            build_grade_filter,
            generate_story_hud_ass,
        )

        for tag in ATMOSPHERE_TAGS:
            f = build_atmosphere_filters(tag)
            self.assertIsInstance(f, list)
        for tag in GRADE_TAGS:
            build_grade_filter(tag)
        for tag in FX_TAGS:
            f = build_fx_filters(tag, duration=3.0)
            self.assertIsInstance(f, list)

        with tempfile.TemporaryDirectory() as tmp:
            ass_p = Path(tmp) / "hud.ass"
            scenes = [
                {
                    "start_time": 0.0,
                    "duration": 3.0,
                    "hud": {"label": "FLOOR", "value": "97", "timer": "71:42:00", "tag": "SUBJECT 14", "corner": "top_left"},
                },
                {
                    "start_time": 3.0,
                    "duration": 3.0,
                    "hud": {"label": "FLOOR", "value": "96", "timer": "71:41:57", "tag": "SUBJECT 14", "corner": "top_left"},
                },
            ]
            out = generate_story_hud_ass(scenes, ass_p, width=1920, height=1080)
            self.assertIsNotNone(out)
            txt = ass_p.read_text(encoding="utf-8")
            self.assertIn("HudTopLeft", txt)
            self.assertIn("FLOOR 97", txt)
            # Update pulse fires when value changes from 97 -> 96
            self.assertIn("\\fscx112\\fscy112", txt)

    def test_pre_tts_linter_duplicates_codes_and_pronunciation(self):
        from storyforge.script_linter import lint_script_beats

        beats = [
            {
                "subtitle_text": "Dr. Rao crossed across the floor to CAM01 and punched 4912.",
                "tts_text": "Dr. Rao crossed across the the floor to CAM01 and punched 4912 at Sector 1-90.",
            }
        ]
        rep = lint_script_beats(beats, auto_fix=True)
        self.assertGreaterEqual(rep.fixed_count, 3)
        tts = beats[0]["tts_text"]
        self.assertNotIn("the the", tts.lower())
        self.assertNotIn("across across", tts.lower())
        self.assertIn("Doctor", tts)
        self.assertIn("four nine one two", tts.lower())

    def test_compiler_recap_stripping_and_merged_chapters(self):
        from storyforge.compiler import compute_merged_chapters, strip_recap_beats

        p2_beats = [
            {"narration": "Previously...", "is_recap": True, "duration": 5.0},
            {"narration": "Still recapping...", "is_recap": True, "duration": 4.0},
            {"narration": "The door opened.", "is_recap": False, "duration": 3.0},
        ]
        kept, stripped_n, stripped_s = strip_recap_beats(p2_beats, is_first_part=False, keep_recaps=False)
        self.assertEqual(stripped_n, 2)
        self.assertAlmostEqual(stripped_s, 9.0)
        self.assertEqual(len(kept), 1)

        # Keep recaps override
        kept2, stripped_n2, _ = strip_recap_beats(p2_beats, is_first_part=False, keep_recaps=True)
        self.assertEqual(stripped_n2, 0)
        self.assertEqual(len(kept2), 3)

        # Merged chapters start at 0:00 and include 2.0s stinger
        ch = compute_merged_chapters(
            [
                {"title": "The Bunker", "effective_duration_s": 120.0},
                {"title": "The Reset Room", "effective_duration_s": 180.0},
            ],
            stinger_duration_s=2.0,
        )
        self.assertEqual(ch[0]["timestamp"], "0:00")
        self.assertEqual(ch[1]["seconds"], 122)

    def test_publish_pack_banned_and_leak_validator(self):
        from storyforge.metadata_generator import sanitize_hashtags_for_channel, validate_publish_pack

        dirty = ["#ai", "#aivideo", "#StoryForge", "#AutoStudio", "#viralstories", "#shorts", "#shortschannel", "#thriftfinds", "#survival"]
        cleaned = sanitize_hashtags_for_channel(dirty, channel="main", aspect_ratio="16:9", script_text="trapped in concrete bunker")
        for bad in ("#ai", "#aivideo", "#storyforge", "#autostudio", "#viralstories", "#shorts", "#shortschannel", "#thriftfinds"):
            self.assertNotIn(bad, [t.lower() for t in cleaned])
        self.assertIn("#survival", [t.lower() for t in cleaned])

        bad_pack = {
            "channel": "main",
            "youtube_longform": {
                "titles": [
                    "Ep 1 Trapped Inside Floor 95",
                    "This Title Is Intentionally Way Too Long To Pass The Sixty Five Character YouTube Limit",
                    "Short",
                ],
                "description": "Placeholder description",
                "hashtags": ["#ai", "#StoryForge", "#shortschannel", "#shorts", "#thriftfinds"],
            },
        }
        v = validate_publish_pack(bad_pack, story_data={"aspect_ratio": "16:9", "story_title": "Floor 95"}, channel="main")
        self.assertFalse(v["valid"])
        self.assertTrue(len(v["issues"]) >= 4)


if __name__ == "__main__":
    unittest.main()
