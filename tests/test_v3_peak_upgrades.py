"""Verification tests for StoryForge V3 Peak Production upgrades."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


class TestV3ChannelProfiles(unittest.TestCase):
    """Verify the 3 V3 channel profiles and their packaging/resolution defaults."""

    def test_three_v3_channel_profiles_and_bright_thumbnail_default(self):
        from storyforge.settings import get_channel_profile, resolve_channel_defaults
        from storyforge.cli import build_parser

        shorts = get_channel_profile("shorts_9_16")
        self.assertEqual(shorts["id"], "shorts_9_16")
        self.assertEqual(shorts["aspect_ratio"], "9:16")
        self.assertEqual((shorts["width"], shorts["height"], shorts["fps"]), (1080, 1920, 30))
        self.assertEqual(shorts["voice_id"], "f40a915e")
        self.assertEqual(shorts["packaging_mode"], "shorts_reels")
        self.assertEqual(shorts["thumbnail_theme"], "bright")
        self.assertEqual(shorts["target_runtime_sec"], (45, 90))

        lf30 = get_channel_profile("longform_30m")
        self.assertEqual(lf30["id"], "longform_30m")
        self.assertEqual(lf30["aspect_ratio"], "16:9")
        self.assertEqual((lf30["width"], lf30["height"], lf30["fps"]), (1920, 1080, 30))
        self.assertEqual(lf30["voice_id"], "6f7af622")
        self.assertEqual(lf30["packaging_mode"], "longform_30m")
        self.assertEqual(lf30["thumbnail_theme"], "bright")
        self.assertEqual(lf30["target_runtime_min"], (25, 35))
        self.assertEqual(lf30["target_words"], (3800, 5200))
        self.assertEqual(lf30["target_beats"], (240, 360))
        self.assertEqual(lf30["batch_size"], 40)

        fg15 = get_channel_profile("feelgood_15m")
        self.assertEqual(fg15["id"], "feelgood_15m")
        self.assertEqual(fg15["aspect_ratio"], "16:9")
        self.assertEqual((fg15["width"], fg15["height"], fg15["fps"]), (1920, 1080, 30))
        self.assertEqual(fg15["voice_id"], "6f7af622")
        self.assertEqual(fg15["packaging_mode"], "feelgood_15m")
        self.assertEqual(fg15["thumbnail_theme"], "bright")
        self.assertEqual(fg15["target_runtime_min"], (10, 15))
        self.assertEqual(fg15["target_words"], (1600, 2300))
        self.assertEqual(fg15["target_beats"], (120, 180))

        # Legacy aliases remain valid and keep bright thumbnail default
        self.assertEqual(resolve_channel_defaults("shorts")["aspect_ratio"], "9:16")
        self.assertEqual(resolve_channel_defaults("main")["thumbnail_theme"], "bright")

        parser = build_parser()
        for ch in ("shorts_9_16", "longform_30m", "feelgood_15m"):
            args = parser.parse_args(["ingest", "proj_slug", "b1.zip", "--channel", ch])
            self.assertEqual(args.channel, ch)

    def test_v3_channel_packaging_metadata_and_captions(self):
        from storyforge.metadata_generator import MetadataGenerator, _EMOJI_PATTERN
        from storyforge.caption_generator import CaptionGenerator

        meta_gen = MetadataGenerator()
        cap_gen = CaptionGenerator()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. shorts_9_16
            shorts_story = {
                "story_title": "The Locked Locker",
                "genre": "Suspense",
                "channel": "shorts_9_16",
                "aspect_ratio": "9:16",
                "hashtags": ["#shorts", "#aivideo", "#ai", "#aistory", "#mystery"],
                "scenes": [{"narration": "A rusted locker buzzed from the inside at 2 AM."}],
            }
            meta_gen.generate_publish_pack(root / "shorts", shorts_story, channel="shorts_9_16")
            s_pack = json.loads((root / "shorts" / "publish_pack.json").read_text(encoding="utf-8"))
            self.assertEqual(s_pack["channel"], "shorts_9_16")
            self.assertEqual(s_pack["packaging_mode"], "shorts_reels")
            self.assertNotIn("#aivideo", s_pack["youtube_shorts"]["hashtags"])
            self.assertNotIn("#ai", s_pack["youtube_shorts"]["hashtags"])
            self.assertNotIn("#aistory", s_pack["youtube_shorts"]["hashtags"])

            # 2. longform_30m
            lf_story = {
                "story_title": "30 Days Trapped in a Frozen Bunker",
                "genre": "Survival Suspense",
                "channel": "longform_30m",
                "aspect_ratio": "16:9",
                "summary": "With power dying and water running low, every decision inside the bunker counts.",
                "scenes": [
                    {"scene_index": 1, "chapter": "Day 1 — The Grid Fails", "start_time": 0, "duration": 600, "narration": "The generator coughs out at midnight."},
                    {"scene_index": 2, "chapter": "Day 15 — Rationing Water", "start_time": 600, "duration": 600, "narration": "Only 12 liters remain in the tank."},
                ],
            }
            meta_gen.generate_publish_pack(root / "lf30", lf_story, channel="longform_30m")
            lf_pack = json.loads((root / "lf30" / "publish_pack.json").read_text(encoding="utf-8"))
            self.assertEqual(lf_pack["channel"], "longform_30m")
            self.assertEqual(lf_pack["packaging_mode"], "longform_30m")
            self.assertEqual(len(lf_pack["youtube_longform"]["titles"]), 5)
            for t in lf_pack["youtube_longform"]["titles"]:
                self.assertLess(len(t), 65)
                self.assertIsNone(_EMOJI_PATTERN.search(t))
            self.assertIn("0:00 Day 1 — The Grid Fails", lf_pack["youtube_longform"]["description"])

            # 3. feelgood_15m
            fg_story = {
                "story_title": "The Brass Key in the Bakery Jar",
                "genre": "Heartwarming Mystery",
                "channel": "feelgood_15m",
                "aspect_ratio": "16:9",
                "summary": "An old brass key hidden inside a thrift-store cookie jar reunites two strangers.",
                "scenes": [
                    {"scene_index": 1, "chapter": "The Discovery", "start_time": 0, "duration": 300, "narration": "Beneath a faded ribbon sat a small brass key."},
                    {"scene_index": 2, "chapter": "The Reunion", "start_time": 300, "duration": 300, "narration": "Forty years later, the bakery door opened again."},
                ],
            }
            meta_gen.generate_publish_pack(root / "fg15", fg_story, channel="feelgood_15m")
            fg_pack = json.loads((root / "fg15" / "publish_pack.json").read_text(encoding="utf-8"))
            self.assertEqual(fg_pack["channel"], "feelgood_15m")
            self.assertEqual(fg_pack["packaging_mode"], "feelgood_15m")
            for t in fg_pack["youtube_longform"]["titles"]:
                self.assertLess(len(t), 65)
                self.assertIsNone(_EMOJI_PATTERN.search(t))
            self.assertIn("0:00 The Discovery", fg_pack["youtube_longform"]["description"])
            self.assertIn("#heartwarming", fg_pack["youtube_longform"]["hashtags"])

            fg_cap = cap_gen.generate_caption(fg_story, channel="feelgood_15m")
            self.assertIn("0:00 The Discovery", fg_cap.description)
            self.assertNotIn("#shorts", fg_cap.format_text())

    def test_30m_main_and_multipart_reels_pack(self):
        """Verify 30-minute main YouTube rules (8-14 chapters, #mainchannel, <65 char titles) and 6-10 Multi-Part Reels."""
        from storyforge.metadata_generator import MetadataGenerator, _EMOJI_PATTERN, BANNED_AI_HASHTAGS
        import re

        meta_gen = MetadataGenerator()
        scenes = []
        for idx in range(240):
            start_s = idx * 7.5
            narr = (
                f"Car {30 - (idx // 10)} groaned as the frost crept closer to the hatch!"
                if idx % 9 == 0
                else f"Nobody on the runaway train dared speak while the brake gauge dropped at beat {idx}."
            )
            scenes.append({
                "scene_index": idx + 1,
                "start_time": start_s,
                "end_time": start_s + 7.5,
                "duration": 7.5,
                "title": f"Train Car Turning Point {idx + 1}",
                "narration": narr,
            })

        story_30m = {
            "story_title": "The Train That Never Stops — Part 1",
            "genre": "Survival Thriller",
            "channel": "main",
            "aspect_ratio": "16:9",
            "summary": "Trapped on a runaway train that never stops, passengers must survive freezing cars.",
            "scenes": scenes,
        }

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "train_30m"
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / "Train_Master_30MIN.mp4").write_bytes(b"")
            pack_md_path = meta_gen.generate_publish_pack(bundle, story_30m, channel="main")
            pack_json = json.loads((bundle / "publish_pack.json").read_text(encoding="utf-8"))
            pack_md = pack_md_path.read_text(encoding="utf-8")

            yt = pack_json["youtube_longform"]
            self.assertEqual(len(yt["titles"]), 5)
            for t in yt["titles"]:
                self.assertLess(len(t), 65)
                self.assertIsNone(_EMOJI_PATTERN.search(t))
                self.assertIsNone(re.search(r"\b(?:part|ep|episode)\s*0?1\b", t, re.IGNORECASE))

            self.assertGreaterEqual(len(yt["chapters"]), 8)
            self.assertLessEqual(len(yt["chapters"]), 14)
            self.assertEqual(yt["chapters"][0]["timestamp"], "0:00")
            self.assertIn("#mainchannel", yt["hashtags"])
            self.assertGreaterEqual(len(yt["hashtags"]), 3)
            self.assertLessEqual(len(yt["hashtags"]), 5)
            for banned in BANNED_AI_HASHTAGS:
                self.assertNotIn(banned, pack_md.lower())

            reels = pack_json.get("reels_shorts_pack", [])
            self.assertGreaterEqual(len(reels), 6)
            self.assertLessEqual(len(reels), 10)
            for idx, clip in enumerate(reels, 1):
                self.assertEqual(clip["part"], idx)
                self.assertRegex(clip["start_hms"], r"^\d{2}:\d{2}:\d{2}$")
                self.assertRegex(clip["end_hms"], r"^\d{2}:\d{2}:\d{2}$")
                self.assertGreaterEqual(clip["duration_sec"], 45)
                self.assertLessEqual(clip["duration_sec"], 90)
                self.assertIn("ffmpeg -ss ", clip["ffmpeg_cmd"])
                self.assertIn("-i Train_Master_30MIN.mp4 -c copy", clip["ffmpeg_cmd"])
                self.assertIn("shorts", clip["shorts_crop_note"])
                self.assertTrue(clip["reel_title"].startswith(f"Part {idx} — "))
                self.assertLess(len(clip["reel_title"]), 55)
                self.assertIsNone(_EMOJI_PATTERN.search(clip["reel_title"]))
                self.assertEqual(len(clip["caption"].splitlines()), 3)
                self.assertIn("main", clip["pinned_comment"].lower())


class TestRustCleanerHookAndParallelFallback(unittest.TestCase):
    """Verify pluggable Rust binary contract and ProcessPoolExecutor Python fallback."""

    @staticmethod
    def _create_test_png(path: Path, width: int = 320, height: int = 180) -> None:
        from PIL import Image, ImageDraw
        path.parent.mkdir(parents=True, exist_ok=True)
        img = Image.new("RGB", (width, height), (35, 65, 95))
        draw = ImageDraw.Draw(img)
        draw.rectangle((width - 50, height - 20, width - 5, height - 5), fill=(245, 245, 245))
        img.save(path)

    def test_rust_binary_hook_invocation_and_auto_detection(self):
        from storyforge.flow_clean import clean_images, resolve_rust_cleaner_bin

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            raw_dir = ws / "raw"
            clean_dir = ws / "clean"
            for i in range(1, 4):
                self._create_test_png(raw_dir / f"scene_{i:02d}.png")

            # ./bin/flow_clean_rs must NOT be auto-detected by default
            rust_bin = ws / "bin" / "flow_clean_rs"
            rust_bin.parent.mkdir(parents=True, exist_ok=True)
            args_log = ws / "rust_args.txt"
            rust_bin.write_text(
                "#!/usr/bin/env python3\n"
                "import shutil, sys\n"
                "from pathlib import Path\n"
                f"Path({str(args_log)!r}).write_text(' '.join(sys.argv[1:]))\n"
                "in_dir = Path(sys.argv[sys.argv.index('--input-dir') + 1])\n"
                "out_dir = Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
                "out_dir.mkdir(parents=True, exist_ok=True)\n"
                "for p in in_dir.iterdir():\n"
                "    shutil.copy2(p, out_dir / p.name)\n",
                encoding="utf-8",
            )
            rust_bin.chmod(rust_bin.stat().st_mode | stat.S_IEXEC)

            detected = resolve_rust_cleaner_bin(workspace_dir=ws)
            self.assertIsNone(detected)

            # Explicit CLI path (--rust-cleaner) still works
            explicit = resolve_rust_cleaner_bin(cli_path=rust_bin, workspace_dir=ws)
            self.assertEqual(explicit, rust_bin.resolve())

            res = clean_images(raw_dir, clean_dir, aspect_ratio="16:9", rust_cleaner_bin=rust_bin, workspace_dir=ws)
            self.assertEqual(res["backend"], "rust")
            self.assertEqual(len(res["files"]), 3)
            logged = args_log.read_text(encoding="utf-8")
            self.assertIn(f"--input-dir {raw_dir.resolve()}", logged)
            self.assertIn(f"--output-dir {clean_dir.resolve()}", logged)
            self.assertIn("--aspect-ratio 16:9", logged)

    def test_parallel_python_fallback_when_rust_missing_or_fails(self):
        from storyforge.flow_clean import clean_images

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            raw_dir = ws / "raw"
            clean_dir = ws / "clean"
            for i in range(1, 5):
                self._create_test_png(raw_dir / f"scene_{i:02d}.png")

            # Default cleaner uses wmclean.py
            res = clean_images(raw_dir, clean_dir, aspect_ratio="16:9", workspace_dir=ws, max_workers=2)
            self.assertIn(res["backend"], ("wmclean", "python_parallel"))
            self.assertEqual(len(res["files"]), 4)
            for out_p in res["files"]:
                self.assertTrue(out_p.is_file())
                self.assertGreater(out_p.stat().st_size, 0)

            # Failing explicit Rust binary (non-zero exit) -> graceful fallback to Python
            bad_bin = ws / "bin" / "flow_clean_rs"
            bad_bin.parent.mkdir(parents=True, exist_ok=True)
            bad_bin.write_text("#!/bin/sh\nexit 2\n", encoding="utf-8")
            bad_bin.chmod(bad_bin.stat().st_mode | stat.S_IEXEC)

            clean_dir2 = ws / "clean2"
            res2 = clean_images(
                raw_dir,
                clean_dir2,
                aspect_ratio="9:16",
                rust_cleaner_bin=bad_bin,
                workspace_dir=ws,
                max_workers=2,
            )
            self.assertIn(res2["backend"], ("wmclean", "python_parallel"))
            self.assertEqual(len(res2["files"]), 4)


class TestV3PeakProductionUpgrades(unittest.TestCase):
    """Verify motion beats, HUD/day cards, kinetic FX, ambience_bed mix, and isolation."""

    @staticmethod
    def _make_sample_image(path: Path, color=(30, 80, 140), size=(640, 360)) -> None:
        from PIL import Image
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, color).save(path)

    @staticmethod
    def _make_sample_video(path: Path, duration: float = 1.0, size: str = "640x360") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", f"color=c=red:s={size}:d={duration}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30",
                str(path),
            ],
            check=True,
            capture_output=True,
        )

    @staticmethod
    def _make_sample_wav(path: Path, freq: int = 330, duration: float = 2.0) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-f", "lavfi",
                "-i", f"sine=frequency={freq}:duration={duration}",
                "-ar", "48000", "-ac", "2",
                str(path),
            ],
            check=True,
            capture_output=True,
        )

    def test_hybrid_motion_beats_resolution_and_flow_agent_tagging(self):
        from storyforge.pipeline import resolve_beat_visual_asset
        from storyforge.flow_agent import FlowAgentDirector

        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle"
            static_12 = bundle / "scenes" / "12.png"
            motion_12 = bundle / "scenes" / "12.mp4"
            self._make_sample_image(static_12)
            self._make_sample_video(motion_12, duration=1.0)

            asset, is_motion = resolve_beat_visual_asset(
                bundle, 12, {"image_path": str(static_12), "motion_beat": True}
            )
            self.assertTrue(is_motion)
            self.assertEqual(asset, motion_12.resolve())

            # FlowAgentDirector flags top 8-15 climax beats as [MOTION CLIP]
            director = FlowAgentDirector()
            story = {
                "story_title": "Bunker Test",
                "genre": "Survival",
                "scenes": [
                    {"scene_index": i, "narration": f"Beat {i} alarm flashes as flood water rises.", "tension_level": 8.0 if i > 10 else 4.0}
                    for i in range(1, 21)
                ],
            }
            beats = director.decompose_script_to_visual_beats(story, target_beats_range=(20, 20), aspect_ratio="16:9")
            flagged = [b for b in beats if b.motion_beat]
            self.assertTrue(8 <= len(flagged) <= 15)

            batch_txt = director.generate_batch_prompt(
                story_data=story,
                batch_beats=beats,
                batch_idx=1,
                total_batches=1,
                total_beats=len(beats),
                aspect_ratio="16:9",
            )
            self.assertIn("[MOTION CLIP]", batch_txt)

    def test_hud_day_cards_kinetic_fx_and_ambience_bed_audio_mix(self):
        from storyforge.video_engine import (
            VideoEngine,
            build_kinetic_fx_filters,
            generate_hud_overlay_ass,
        )
        from storyforge.audio_mixer import AudioMixer

        # 1. Kinetic FX filter strings
        shake_f = build_kinetic_fx_filters("camera_shake", duration=2.0, fps=30, width=640, height=360)
        flash_f = build_kinetic_fx_filters("flash_hit", duration=2.0, fps=30, width=640, height=360)
        alert_f = build_kinetic_fx_filters("alert_pulse", duration=2.0, fps=30, width=640, height=360)
        self.assertTrue(any("crop=640:360" in f and "sin(t*55)" in f for f in shake_f))
        self.assertTrue(any("eq=eval=frame:brightness=" in f for f in flash_f))
        self.assertTrue(any("drawbox=" in f and "0xFF1A1A" in f for f in alert_f))

        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            img1 = work / "s1.png"
            vid2 = work / "s2.mp4"
            img3 = work / "s3.png"
            self._make_sample_image(img1)
            self._make_sample_video(vid2, duration=1.0)
            self._make_sample_image(img3, color=(120, 40, 40))

            narr_wav = work / "narr.wav"
            bgm_wav = work / "bgm.wav"
            rain_wav = work / "rain_bed.wav"
            wind_wav = work / "wind_bed.wav"
            self._make_sample_wav(narr_wav, freq=440, duration=3.0)
            self._make_sample_wav(bgm_wav, freq=220, duration=3.0)
            self._make_sample_wav(rain_wav, freq=180, duration=1.0)
            self._make_sample_wav(wind_wav, freq=140, duration=1.0)

            scenes = [
                {
                    "scene_index": 1,
                    "start_time": 0.0,
                    "duration": 1.0,
                    "image_path": str(img1),
                    "fx": "camera_shake",
                    "day_card": "DAY 1 — BLACKOUT",
                    "hud_stats": "WATER: 12L | FOOD: 6D | BATTERY: 18%",
                    "ambience_bed": str(rain_wav),
                    "apply_effects": False,
                },
                {
                    "scene_index": 2,
                    "start_time": 1.0,
                    "duration": 1.0,
                    "video_path": str(vid2),
                    "motion_beat": True,
                    "fx": "flash_hit",
                    "hud_stats": "WATER: 11L | FOOD: 5D | BATTERY: 14%",
                    "ambience_bed": str(wind_wav),
                    "apply_effects": False,
                },
                {
                    "scene_index": 3,
                    "start_time": 2.0,
                    "duration": 1.0,
                    "image_path": str(img3),
                    "fx": "alert_pulse",
                    "ambience_bed": str(wind_wav),
                    "apply_effects": False,
                },
            ]

            # 2. HUD / Day-Card ASS verification
            hud_ass = generate_hud_overlay_ass(scenes, work / "hud.ass", width=640, height=360)
            self.assertIsNotNone(hud_ass)
            hud_txt = hud_ass.read_text(encoding="utf-8")
            self.assertIn("Style: DayCard", hud_txt)
            self.assertIn(",5,", hud_txt)  # centered Alignment=5
            self.assertIn("Style: HudBadge", hud_txt)
            self.assertIn(",9,", hud_txt)  # top-right Alignment=9
            self.assertIn("DAY 1 — BLACKOUT", hud_txt)
            self.assertIn("0:00:01.00,DayCard", hud_txt)
            self.assertIn("WATER: 12L | FOOD: 6D | BATTERY: 18%", hud_txt)

            # Check 1.8s exact clamping on a 4.0s scene
            long_hud = generate_hud_overlay_ass(
                [{"start_time": 0.0, "duration": 4.0, "day_card": "ACT II"}],
                work / "hud_long.ass",
            )
            self.assertIn("0:00:01.80,DayCard", long_hud.read_text(encoding="utf-8"))

            # 3. AudioMixer 3-layer graph with per-act ambience_bed at -28 LUFS
            mixer = AudioMixer()
            a_inputs, a_graph, a_meta = mixer.build_audio_filter_graph(
                scenes=scenes,
                narration_audio=narr_wav,
                bgm_path=bgm_wav,
                total_duration=3.0,
            )
            self.assertEqual(len(a_meta["ambience_stems"]), 2)
            self.assertIn("loudnorm=I=-28", a_graph)
            self.assertIn("[amb_ducked]", a_graph)
            self.assertIn("loudnorm=I=-14", a_graph)
            self.assertIn("sidechaincompress", a_graph)

            # 4. End-to-end FFmpeg render via VideoEngine
            engine = VideoEngine()
            out_mp4 = work / "v3_peak_out.mp4"
            engine.build_full_video(
                scenes=scenes,
                narration_audio=narr_wav,
                subtitles_ass=None,
                output_mp4=out_mp4,
                temp_dir=work / "render_tmp",
                fps=30,
                width=640,
                height=360,
                bgm_path=bgm_wav,
                burn_subtitles=False,
                quality_preset="fast",
                apply_effects=False,
                allow_cpu=True,
            )
            self.assertTrue(out_mp4.is_file())
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error",
                    "-show_entries", "stream=width,height,codec_type",
                    "-show_entries", "format=duration",
                    "-of", "json",
                    str(out_mp4),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            pdata = json.loads(probe.stdout)
            vstream = next(s for s in pdata["streams"] if s["codec_type"] == "video")
            self.assertEqual((vstream["width"], vstream["height"]), (640, 360))
            self.assertAlmostEqual(float(pdata["format"]["duration"]), 3.0, delta=0.3)

    def test_project_temp_isolation_no_global_temp_writes(self):
        """Ensure pipeline temp artifacts live strictly inside output/<project_slug>/temp."""
        from storyforge.pipeline import StoryForgePipeline

        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            bundle = ws / "output" / "isolated_proj"
            bundle.mkdir(parents=True, exist_ok=True)
            img1 = bundle / "images" / "scene_01.jpg"
            self._make_sample_image(img1, size=(1920, 1080))

            story_data = {
                "story_title": "Isolated Project",
                "channel": "feelgood_15m",
                "aspect_ratio": "16:9",
                "scenes": [{"scene_index": 1, "narration": "A quiet sunrise over the harbor.", "duration": 2.0}],
            }
            from tests._fixtures import build_synthetic_audio_manager

            audio_tmp, audio_mgr = build_synthetic_audio_manager()
            self.addCleanup(audio_tmp.cleanup)
            pipe = StoryForgePipeline(workspace_dir=ws, auto_approve=True, dry_run=True, auto_thumbnail=False)
            pipe.audio_manager = audio_mgr
            pipe.video_engine.audio_manager = audio_mgr
            mock_valid = type("Val", (), {"valid": True})()
            mock_qc = type("QC", (), {"needs_manual_review": False})()
            with patch("storyforge.pipeline.generate_auditions", return_value={}), \
                 patch("storyforge.pipeline.select_voice_option", return_value={"profile_id": "6f7af622", "speed": 0.9, "style": "natural", "name": "Rooftop Survivor"}), \
                 patch("storyforge.pipeline.generate_full_narration") as mock_narr, \
                 patch.object(pipe.flow_client.quality_controller, "validate_image", return_value=mock_valid), \
                 patch.object(pipe.flow_client.quality_controller, "inspect_vision_quality", return_value=mock_qc), \
                 patch.object(pipe.video_engine, "build_full_video") as mock_build, \
                 patch("storyforge.pipeline.verify_video", return_value={"duration": 2.0, "width": 1920, "height": 1080, "fps": "30/1", "video_codec": "h264", "audio_codec": "aac"}):
                wav = bundle / "audio" / "narr.wav"
                ass = bundle / "audio" / "subs.ass"
                wav.parent.mkdir(parents=True, exist_ok=True)
                wav.write_bytes(b"RIFF")
                ass.write_text("[Script Info]\n", encoding="utf-8")
                mock_narr.return_value = ([{"scene_index": 1, "narration": "A quiet sunrise.", "duration": 2.0, "audio_path": str(wav)}], wav, ass)

                def _fake_build(**kwargs):
                    Path(kwargs["output_mp4"]).write_bytes(b"mp4")
                    return kwargs["output_mp4"]
                mock_build.side_effect = _fake_build

                pipe._execute_pipeline("Isolated Project", story_data, bundle_dir=bundle)
                used_temp_dir = mock_build.call_args.kwargs["temp_dir"]
                self.assertTrue(str(used_temp_dir).startswith(str(bundle.resolve())))
                self.assertFalse((ws / "temp").exists())


if __name__ == "__main__":
    unittest.main()
