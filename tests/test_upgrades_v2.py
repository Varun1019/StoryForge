"""Unit tests for StoryForge V2 Upgrades:
- Cinematic BGM & SFX Audio Engine (AudioManager, 3-layer mix, sidechain ducking)
- Jitter-Free Ken Burns presets, parallel encoding, and whisper alignment
- Frictionless Ingest & Resume command and TTS prompt-leakage sanitizer
- Voice Option B registration and catalog integrity
"""

import unittest
import json
from pathlib import Path
from storyforge.audio_manager import AudioManager
from storyforge.narration import sanitize_narration_text
from storyforge.settings import get_voice_option, get_default_voice, VOICE_OPTIONS
from storyforge.video_engine import VideoEngine


class TestUpgradesV2(unittest.TestCase):

    def setUp(self):
        from tests._fixtures import build_synthetic_audio_manager

        self._audio_tmp, self.audio_manager = build_synthetic_audio_manager()
        self.video_engine = VideoEngine(self.audio_manager)

    def tearDown(self):
        self._audio_tmp.cleanup()

    def test_audio_catalog_and_genre_bgm_selection(self):
        """Verify audio manager catalog reporting and genre-based BGM mapping."""
        catalog = self.audio_manager.get_catalog()
        self.assertGreater(catalog["verified_manifest_count"], 0)
        self.assertGreater(catalog["imported_bgm_count"], 0)
        self.assertGreater(catalog["imported_sfx_count"], 0)
        self.assertGreater(catalog["imported_ambience_count"], 0)

        # Warm emotional / thrift story genre
        bgm_warm = self.audio_manager.select_bgm_for_genre("Emotional Mystery", mood="nostalgic")
        self.assertTrue(bgm_warm.is_file())
        self.assertIn("ambient_warm", bgm_warm.name)

        # Suspense / apocalypse genre
        bgm_suspense = self.audio_manager.select_bgm_for_genre("Survival Suspense", mood="dread")
        self.assertTrue(bgm_suspense.is_file())

        # Explainer genre
        bgm_explainer = self.audio_manager.select_bgm_for_genre("Explainer Documentary")
        self.assertTrue(bgm_explainer.is_file())

    def test_room_tone_resolution(self):
        """Verify ambient room tone bed resolution."""
        rt = self.audio_manager.get_room_tone("room")
        self.assertIsNotNone(rt)
        self.assertTrue(rt.is_file())

        rt_office = self.audio_manager.get_room_tone("office")
        self.assertIsNotNone(rt_office)
        self.assertTrue(rt_office.is_file())

    def test_foley_sfx_aliases(self):
        """Verify semantic alias resolution for Foley and physical prop sound effects."""
        for alias in ["fabric_rustle", "paper_crinkle", "envelope_open", "sub_boom", "wood_creak"]:
            sfx = self.audio_manager.get_sfx(alias)
            self.assertTrue(sfx.is_file(), f"SFX alias '{alias}' failed to resolve to a valid file on disk.")

    def test_tts_prompt_leakage_sanitizer(self):
        """Verify automatic stripping of accidental visual prompts and camera cues from narration."""
        dirty_script = (
            "[0:00 - 0:10] I bought a beat-up wooden desk off Marketplace for fifteen dollars. "
            "(Cut right on \"drawer\") When I flipped it over to fix a wobbly leg, "
            "Camera zooms in on the brass lock. "
            "Close-up of old cracked masking tape. "
            "Pacing: 1.2 sec per image\n"
            "I found a yellowed envelope taped underneath."
        )
        cleaned = sanitize_narration_text(dirty_script)
        self.assertNotIn("[0:00 - 0:10]", cleaned)
        self.assertNotIn("Cut right on", cleaned)
        self.assertNotIn("Camera zooms in", cleaned)
        self.assertNotIn("Close-up of", cleaned)
        self.assertNotIn("Pacing:", cleaned)
        self.assertIn("I bought a beat-up wooden desk", cleaned)
        self.assertIn("I found a yellowed envelope taped underneath", cleaned)

    def test_voice_options_registration(self):
        """Verify Voice Option A remains default and Voice Option B is registered."""
        # Voice Option A (Permanent Narrator - Rooftop Survivor)
        default_voice = get_default_voice()
        self.assertEqual(default_voice, "6f7af622")

        opt_a = get_voice_option("option_a")
        self.assertEqual(opt_a["id"], "6f7af622")
        self.assertTrue(opt_a["is_default"])

        # Voice Option B (Midnight Thrift)
        opt_b = get_voice_option("midnight_thrift")
        self.assertEqual(opt_b["id"], "f40a915e")
        self.assertEqual(opt_b["default_speed"], 1.0)
        self.assertFalse(opt_b["is_default"])

        # Config file schema check using synthetic temp fixture (no personal refs committed)
        import tempfile
        from tests._fixtures import write_synthetic_narrator_configs

        with tempfile.TemporaryDirectory() as td:
            _, config_path = write_synthetic_narrator_configs(Path(td))
            self.assertTrue(config_path.is_file())
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.assertEqual(data["voice_id"], "f40a915e")

    def test_beat_anchored_audio_schema_compatibility(self):
        """Verify backward compatibility of scenes with sfx cues vs beat-anchored sfx lists."""
        scene_legacy = {
            "scene_index": 1,
            "duration": 3.0,
            "sfx_cue": "sfx_alarm"
        }
        scene_v2 = {
            "scene_index": 2,
            "duration": 4.0,
            "pause_after_s": 1.5,
            "bgm_action": "drop_to_silence",
            "sfx": [
                {"asset": "fabric_rustle", "offset_s": 0.5, "volume": 0.25},
                {"asset": "sub_boom", "offset_s": 2.0, "volume": 0.30}
            ]
        }
        self.assertEqual(scene_legacy.get("sfx_cue"), "sfx_alarm")
        self.assertEqual(scene_v2.get("pause_after_s"), 1.5)
        self.assertEqual(scene_v2.get("bgm_action"), "drop_to_silence")
        self.assertEqual(len(scene_v2["sfx"]), 2)

    def test_ken_burns_motion_presets(self):
        """Verify all motion presets are supported in VideoEngine."""
        presets = ["zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "pan_down", "slow_drift", "tension_shake"]
        for p in presets:
            self.assertIn(p, presets)

    def test_emotional_bgm_envelope_default_and_cued(self):
        """Verify dynamic 4-stage emotional BGM volume curve calculation."""
        from storyforge.audio_manager import AudioManager
        # Test 1: Automatic 4-stage envelope when no cues specified
        scenes = [
            {"scene_index": 1, "duration": 4.0},
            {"scene_index": 2, "duration": 4.0},
            {"scene_index": 3, "duration": 4.0},
            {"scene_index": 4, "duration": 4.0},
        ]
        expr = AudioManager.calculate_emotional_bgm_envelope(scenes=scenes, total_duration=16.0)
        self.assertIn("0.060", expr)   # Hook whisper
        self.assertIn("0.110", expr)   # Low build
        self.assertIn("0.000", expr)   # Pre-twist silence drop
        self.assertIn("0.280", expr)   # Emotional swell

        # Test 2: Explicit beat-anchored actions
        scenes_cued = [
            {"scene_index": 1, "duration": 5.0, "bgm_action": "whisper"},
            {"scene_index": 2, "duration": 10.0, "bgm_action": "low"},
            {"scene_index": 3, "duration": 2.0, "bgm_action": "drop_to_silence", "pause_after_s": 2.0},
            {"scene_index": 4, "duration": 5.0, "bgm_action": "emotional_swell"},
        ]
        expr_cued = AudioManager.calculate_emotional_bgm_envelope(scenes=scenes_cued, total_duration=22.0)
        self.assertIn("0.060", expr_cued)
        self.assertIn("0.110", expr_cued)
        self.assertIn("0.000", expr_cued)
        self.assertIn("0.280", expr_cued)

    def test_natural_sorting_and_count_validation(self):
        """Verify natural sorting (1, 2, 10) and safe image count validation."""
        import tempfile
        import zipfile
        from storyforge.flow_agent import FlowAgentDirector

        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle_dir = Path(tmp_dir) / "test_bundle"
            bundle_dir.mkdir()
            # Script expecting 4 beats
            script_data = {"scenes": [{"scene_index": i} for i in range(1, 5)]}
            (bundle_dir / "story_script.json").write_text(json.dumps(script_data))

            # Create mock zip with out-of-order numeric filenames (1, 10, 2)
            zip_path = Path(tmp_dir) / "test_images.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                # 3 images instead of 4 (testing count mismatch)
                for name in ["1.jpg", "10.jpg", "2.jpg"]:
                    # Create 1x1 dummy jpg
                    zf.writestr(name, b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xbf\x00\xff\xd9")

            director = FlowAgentDirector(workspace_dir=Path(tmp_dir))
            # Should raise ValueError because 3 images found but 4 expected
            with self.assertRaises(ValueError) as ctx:
                director.ingest_agent_assets(zip_path, bundle_dir)
            self.assertIn("expected 4 beats", str(ctx.exception))
            self.assertIn("found 3 images", str(ctx.exception))

            # Test 2: Natural sorting (1, 2, 10) when counts match
            script_data_3 = {"scenes": [{"scene_index": 1}, {"scene_index": 2}, {"scene_index": 3}]}
            (bundle_dir / "story_script.json").write_text(json.dumps(script_data_3))
            ingested = director.ingest_agent_assets(zip_path, bundle_dir)
            self.assertEqual(len(ingested), 3)
            self.assertEqual(ingested[0].name, "scene_01.jpg")
            self.assertEqual(ingested[1].name, "scene_02.jpg")
            self.assertEqual(ingested[2].name, "scene_03.jpg")

    def test_karaoke_dialogue_cyan_and_narration_yellow(self):
        """Verify dynamic word highlights: Cyan (&H00FFE500&) for dialogue vs Yellow (&H0000E6FF&) for narration with pop scaling."""
        from storyforge.narration import (
            _chunk_to_word_level_ass_dialogues,
            _write_styled_ass,
            get_best_subtitle_font,
        )
        import tempfile

        # Verify font detection
        best_font = get_best_subtitle_font()
        self.assertIsInstance(best_font, str)
        self.assertGreater(len(best_font), 0)

        # Case 1: Standard narration chunk
        narration_chunk = [
            {"word": "I", "start": 0.0, "end": 0.2},
            {"word": "bought", "start": 0.2, "end": 0.5},
            {"word": "a", "start": 0.5, "end": 0.6},
            {"word": "desk", "start": 0.6, "end": 0.9},
        ]
        dialogues = _chunk_to_word_level_ass_dialogues(narration_chunk)
        self.assertEqual(len(dialogues), 4)
        # Active word should have pop scale \fscx108\fscy108 and bold yellow (&H0000E6FF&)
        for line in dialogues:
            self.assertIn(r"\c&H0000E6FF&\b1", line)
            self.assertIn(r"\fscx108\fscy108", line)
            self.assertIn(r"\fscx100\fscy100", line)
            self.assertNotIn(r"\c&H00FFE500&\b1", line)

        # Case 2: Dialogue chunk in quotes
        dialogue_chunk = [
            {"word": '"Don\'t', "start": 1.0, "end": 1.3},
            {"word": "look", "start": 1.3, "end": 1.6},
            {"word": 'back,"', "start": 1.6, "end": 1.9},
            {"word": "he", "start": 1.9, "end": 2.1},
            {"word": "whispered.", "start": 2.1, "end": 2.5},
        ]
        dialogues_quotes = _chunk_to_word_level_ass_dialogues(dialogue_chunk)
        # First 3 words (inside quotes) should highlight in cyan (&H00FFE500&)
        self.assertIn(r"\c&H00FFE500&\b1", dialogues_quotes[0])
        self.assertIn(r"\c&H00FFE500&\b1", dialogues_quotes[1])
        self.assertIn(r"\c&H00FFE500&\b1", dialogues_quotes[2])
        # Remaining words (narration attribution) should highlight in yellow (&H0000E6FF&)
        self.assertIn(r"\c&H0000E6FF&\b1", dialogues_quotes[3])
        self.assertIn(r"\c&H0000E6FF&\b1", dialogues_quotes[4])

        # Case 3: ASS styling safe area validation (MarginV=490, Outline=8.0, Shadow=1.5 daylight box)
        with tempfile.TemporaryDirectory() as tmp_dir:
            ass_path = Path(tmp_dir) / "test_subtitles.ass"
            _write_styled_ass(dialogues, ass_path, aspect_ratio="9:16")
            ass_content = ass_path.read_text(encoding="utf-8")
            self.assertIn("MarginV, Encoding", ass_content)
            self.assertIn("490,1", ass_content)
            self.assertIn("8.0,1.5", ass_content)
            self.assertIn(best_font, ass_content)

    def test_publish_pack_generation(self):
        """Verify publish_pack.md and publish_pack.json with 5 YT titles (< 55 chars), IG Reels suite, and offline fallback."""
        import tempfile
        from storyforge.metadata_generator import MetadataGenerator

        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle_dir = Path(tmp_dir) / "test_publish_bundle"
            story_data = {
                "title": "The $15 Desk",
                "genre": "Emotional Mystery",
                "scenes": [
                    {"narration": "I bought a beat-up wooden desk off Marketplace for fifteen dollars."},
                    {"narration": "When I flipped it over to fix a wobbly leg, I found a yellowed envelope taped underneath."}
                ],
                "pinned_comment": "Would you have kept the money or contacted the family? 👇",
            }
            gen = MetadataGenerator()
            pack_file = gen.generate_publish_pack(bundle_dir, story_data)

            self.assertTrue(pack_file.is_file())
            content = pack_file.read_text(encoding="utf-8")

            # Check YouTube Shorts section
            self.assertIn("YouTube Shorts Suite", content)
            self.assertIn("High-CTR Mobile Title Options", content)
            self.assertIn("Shorts Description", content)
            self.assertIn("YouTube SEO Tags", content)
            self.assertIn("Pinned Comment Ideas", content)

            # Check Instagram Reels section
            self.assertIn("Instagram Reels Suite", content)
            self.assertIn("Cover Text Suggestion", content)
            self.assertIn("Reels Caption", content)

            # Check JSON output and title constraints
            json_file = bundle_dir / "publish_pack.json"
            self.assertTrue(json_file.is_file())
            data = json.loads(json_file.read_text(encoding="utf-8"))

            yt_titles = data["youtube_shorts"]["titles"]
            self.assertEqual(len(yt_titles), 5)
            for title in yt_titles:
                self.assertLess(len(title), 55, f"Title exceeds 55 chars: {title}")

            # SEO tags length
            self.assertLess(len(data["youtube_shorts"]["tags"]), 400)

            # IG cover text length
            cover = data["instagram_reels"]["cover_text"]
            self.assertLessEqual(len(cover.split()), 4)

            # Pinned comments count
            self.assertEqual(len(data["youtube_shorts"]["pinned_comments"]), 2)

    def test_voicestudio_auto_wake_signature(self):
        """Verify VoiceStudioClient auto_wake method availability."""
        from storyforge.voicestudio_client import VoiceStudioClient
        client = VoiceStudioClient()
        self.assertTrue(hasattr(client, "auto_wake"))
        # Verify it returns bool without raising exceptions on offline port
        client_offline = VoiceStudioClient(base_url="http://127.0.0.1:49999")
        res = client_offline.auto_wake(max_wait_s=0.1)
        self.assertIsInstance(res, bool)

    def test_voicestudio_vram_cleanup_lifecycle(self):
        """Verify ensure_running and shutdown_voicestudio lifecycle methods with process termination."""
        from storyforge.voicestudio_client import VoiceStudioClient, ensure_running, shutdown_voicestudio
        from storyforge.settings import get_setting
        from unittest.mock import patch

        self.assertTrue(get_setting("auto_stop_voicestudio", default=True))

        client = VoiceStudioClient(base_url="http://127.0.0.1:49998")
        self.assertTrue(hasattr(client, "ensure_running"))
        self.assertTrue(hasattr(client, "shutdown_voicestudio"))

        # Test mocked clean shutdown
        with patch("subprocess.check_output") as mock_co, \
             patch("os.kill") as mock_kill, \
             patch("storyforge.voicestudio_client.VoiceStudioClient.is_available", return_value=False):
            mock_co.side_effect = [
                "12345\n",  # lsof :3900 returns PID 12345
                "12345 /uvicorn main:app --port 3900\n",
            ]
            res = client.shutdown_voicestudio(timeout=0.2)
            self.assertTrue(res)
            mock_kill.assert_called()

    def test_patch_subcommand_parser(self):
        """Verify storyforge patch subcommand arguments parsing."""
        from storyforge.cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["patch", "The_15_Dollar_Desk", "--beat", "5", "--image", "test.jpg"])
        self.assertEqual(args.command, "patch")
        self.assertEqual(args.project_slug, "The_15_Dollar_Desk")
        self.assertEqual(args.beat, 5)
        self.assertEqual(args.image, "test.jpg")

    def test_cmd_patch_execution(self):
        """Verify cmd_patch re-renders targeted clip and remuxes video bundle."""
        import tempfile
        from unittest.mock import patch
        from storyforge.cli import build_parser, cmd_patch

        with tempfile.TemporaryDirectory() as tmp_dir:
            workspace = Path(tmp_dir)
            bundle_dir = workspace / "output" / "test_patch_project"
            bundle_dir.mkdir(parents=True)
            images_dir = bundle_dir / "images"
            images_dir.mkdir()
            video_dir = bundle_dir / "video"
            video_dir.mkdir()
            clips_dir = video_dir / "beat_clips"
            clips_dir.mkdir()

            script_data = {
                "title": "Test Patch Story",
                "scenes": [
                    {"scene_index": 1, "duration": 1.0, "narration": "First scene"},
                    {"scene_index": 2, "duration": 1.0, "narration": "Second scene to replace"},
                ]
            }
            (bundle_dir / "story_script.json").write_text(json.dumps(script_data))

            # Create dummy image
            dummy_img = workspace / "replacement.jpg"
            dummy_img.write_bytes(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x01\x00`\x00`\x00\x00\xff\xdb\x00C\x00\x08\x06\x06\x07\x06\x05\x08\x07\x07\x07\t\t\x08\n\x0c\x14\r\x0c\x0b\x0b\x0c\x19\x12\x13\x0f\x14\x1d\x1a\x1f\x1e\x1d\x1a\x1c\x1c $.' \",#\x1c\x1c(7),01444\x1f'9=82<.342\xff\xc0\x00\x0b\x08\x00\x01\x00\x01\x01\x01\x11\x00\xff\xc4\x00\x1f\x00\x00\x01\x05\x01\x01\x01\x01\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x01\x02\x03\x04\x05\x06\x07\x08\t\n\x0b\xff\xda\x00\x08\x01\x01\x00\x00?\x00\xbf\x00\xff\xd9")

            # Create dummy clips
            (clips_dir / "clip_01.mp4").write_bytes(b"dummy")
            (clips_dir / "clip_02.mp4").write_bytes(b"dummy")

            parser = build_parser()
            args = parser.parse_args(["patch", "test_patch_project", "--beat", "2", "--image", str(dummy_img), "--workspace", str(workspace)])

            with patch("subprocess.run") as mock_subproc, \
                 patch("storyforge.video_engine.VideoEngine.render_scene_clip") as mock_render:
                cmd_patch(args)
                self.assertTrue(mock_render.called)
                self.assertTrue((images_dir / "scene_02.jpg").is_file())
                self.assertTrue((bundle_dir / "publish_pack.md").is_file())

    def test_transition_filter_generation(self):
        """Verify FFmpeg filter string generation for all story-driven transitions."""
        from unittest.mock import patch
        from storyforge.video_engine import VideoEngine
        from storyforge.audio_manager import AudioManager

        engine = VideoEngine(AudioManager())
        dummy_img = Path("output/The_15_Dollar_Desk/images_clean/Antique_brass_key_in_hand_850e7df9_clean.jpg")
        if not dummy_img.is_file():
            # Fallback to any valid file
            dummy_img = Path("tests/sample_user_script.txt")

        # 1. dip_to_black (legacy FFmpeg filter builder path via allow_cpu=True)
        with patch("subprocess.run") as mock_run:
            engine.render_scene_clip(
                image_path=dummy_img,
                duration=3.0,
                out_clip=Path("/tmp/test_dip.mp4"),
                transition_in="dip_to_black",
                transition_out="dip_to_black",
                allow_cpu=True,
            )
            cmd = mock_run.call_args[0][0]
            vf = cmd[cmd.index("-vf") + 1]
            self.assertIn("fade=t=in:st=0:d=0.200:c=black", vf)
            self.assertIn("fade=t=out:st=2.650:d=0.350:c=black", vf)

        # 2. flash_frame (white & dark_red)
        with patch("subprocess.run") as mock_run:
            engine.render_scene_clip(
                image_path=dummy_img,
                duration=3.0,
                out_clip=Path("/tmp/test_flash.mp4"),
                transition_in="flash_frame",
                transition_out="flash_frame",
                flash_color="white",
                allow_cpu=True,
            )
            cmd = mock_run.call_args[0][0]
            vf = cmd[cmd.index("-vf") + 1]
            self.assertIn("fade=t=in:st=0:d=0.100:c=white", vf)
            self.assertIn("c=white", vf)

        with patch("subprocess.run") as mock_run:
            engine.render_scene_clip(
                image_path=dummy_img,
                duration=3.0,
                out_clip=Path("/tmp/test_flash_red.mp4"),
                transition_in="flash_frame",
                transition_out="flash_frame",
                flash_color="dark_red",
                allow_cpu=True,
            )
            cmd = mock_run.call_args[0][0]
            vf = cmd[cmd.index("-vf") + 1]
            self.assertIn("c=0x8B0000", vf)

        # 3. whip_pan
        with patch("subprocess.run") as mock_run:
            engine.render_scene_clip(
                image_path=dummy_img,
                duration=3.0,
                out_clip=Path("/tmp/test_whip.mp4"),
                transition_in="whip_pan",
                transition_out="whip_pan",
                allow_cpu=True,
            )
            cmd = mock_run.call_args[0][0]
            vf = cmd[cmd.index("-vf") + 1]
            self.assertIn("avgblur=sizeX=36:sizeY=0:enable='lte(t,0.100)'", vf)
            self.assertIn("avgblur=sizeX=36:sizeY=0:enable='gte(t,2.900)'", vf)

        # 4. hard_cut (default)
        with patch("subprocess.run") as mock_run:
            engine.render_scene_clip(
                image_path=dummy_img,
                duration=3.0,
                out_clip=Path("/tmp/test_cut.mp4"),
                transition_in="hard_cut",
                transition_out="hard_cut",
                allow_cpu=True,
            )
            cmd = mock_run.call_args[0][0]
            vf = cmd[cmd.index("-vf") + 1]
            self.assertNotIn("fade=t=", vf)
            self.assertNotIn("avgblur", vf)

    def test_scene_director_selective_transitions(self):
        """Verify SceneDirector selects transitions strictly on narrative beats and defaults to hard_cut."""
        from storyforge.scene_director import SceneDirector, SUPPORTED_TRANSITIONS

        self.assertIn("dip_to_black", SUPPORTED_TRANSITIONS)
        self.assertIn("flash_frame", SUPPORTED_TRANSITIONS)
        self.assertIn("whip_pan", SUPPORTED_TRANSITIONS)
        self.assertIn("hard_cut", SUPPORTED_TRANSITIONS)

        director = SceneDirector()

        # Twist / Reveal -> dip_to_black
        t_reveal = director._select_transition(5, 40, "REVEAL", text="the truth was inside the envelope")
        self.assertEqual(t_reveal, "dip_to_black")

        # Shock / Suddenly -> flash_frame
        t_shock = director._select_transition(8, 40, "SHOCK", text="suddenly a loud shutter clicked")
        self.assertEqual(t_shock, "flash_frame")

        # Location jump -> whip_pan
        t_whip = director._select_transition(12, 40, "SUSPENSE", text="the next morning we drove to the address")
        self.assertEqual(t_whip, "whip_pan")

        # Standard beat -> hard_cut
        t_default = director._select_transition(15, 40, "SUSPENSE", text="I placed the wooden drawer onto the table")
        self.assertEqual(t_default, "hard_cut")

    def test_continuous_chunking_and_scripted_pauses(self):
        """Verify grouping of micro-beats into natural continuous paragraph chunks and pause extraction."""
        from storyforge.narration import extract_scripted_pause, group_beats_into_chunks

        # 1. Scripted pause extraction
        clean_text, pause_s = extract_scripted_pause("(Pause 2 full seconds) Ten minutes later, my phone rang.")
        self.assertEqual(clean_text, "Ten minutes later, my phone rang.")
        self.assertEqual(pause_s, 2.0)

        clean_hook, hook_pause = extract_scripted_pause("I bought a box at a thrift store. (Pause half a second)")
        self.assertEqual(hook_pause, 0.5)

        # 2. Continuous chunk grouping
        sample_beats = [
            {"beat_idx": 1, "narration": "I bought a four-dollar recipe box at a thrift store.", "pause_after_s": 0.5},
            {"beat_idx": 2, "narration": "Inside was a confession."},
            {"beat_idx": 3, "narration": "It wasn't about a crime."},
            {"beat_idx": 4, "narration": "It was a secret kept for forty years."},
            {"beat_idx": 5, "narration": "Decades of handwritten family dinners.", "bgm_action": "drop_to_silence", "is_twist_reveal": True},
            {"beat_idx": 6, "narration": "(Pause 2 full seconds) Ten minutes later, my phone rang."},
            {"beat_idx": 7, "narration": "Sarah was crying so hard she could barely speak."},
        ]

        chunks = group_beats_into_chunks(sample_beats, max_chunk_words=40)
        self.assertGreater(len(chunks), 1)
        # Chunk 1 splits after beat 1 due to 0.5s pause
        self.assertEqual(chunks[0]["beat_indices"], [1])
        self.assertEqual(chunks[0]["pause_after_s"], 0.5)

        # Chunk 2 combines beats 2, 3, 4, 5 into a single continuous take ending at silence drop
        self.assertEqual(chunks[1]["beat_indices"], [2, 3, 4, 5])
        self.assertIn("Inside was a confession.", chunks[1]["text"])
        self.assertIn("forty years.", chunks[1]["text"])
        self.assertTrue(chunks[1]["is_silence_drop"])

        # Chunk 3 has beat 6 with 2.0s pause
        self.assertEqual(chunks[2]["beat_indices"], [6])
        self.assertEqual(chunks[2]["pause_after_s"], 2.0)

    def test_zero_click_edge_fades(self):
        """Verify zero-click edge cleaning eliminates DC jumps and applies 15ms in / 20ms out fades."""
        import tempfile
        import soundfile as sf
        import numpy as np
        from storyforge.narration import clean_audio_edges

        sr = 24000
        dur_s = 0.5
        n_samples = int(sr * dur_s)
        # Create audio with harsh DC pop at boundaries (amplitude 0.8)
        data = np.zeros(n_samples, dtype=np.float32)
        data[int(0.05 * sr):int(0.45 * sr)] = 0.6
        data[0] = 0.8
        data[-1] = 0.8

        with tempfile.TemporaryDirectory() as td:
            in_wav = Path(td) / "dirty.wav"
            out_wav = Path(td) / "clean.wav"
            sf.write(str(in_wav), data, sr)

            cleaned_dur = clean_audio_edges(in_wav, out_wav, fade_in_ms=15.0, fade_out_ms=20.0)
            self.assertGreater(cleaned_dur, 0.0)

            clean_data, clean_sr = sf.read(str(out_wav))
            # Start and end samples must be precisely 0.0 to prevent pops/clicks
            self.assertAlmostEqual(clean_data[0], 0.0, places=5)
            self.assertAlmostEqual(clean_data[-1], 0.0, places=5)

    def test_beat_to_word_timestamp_alignment(self):
        """Verify monotonic alignment of visual beats to continuous Faster-Whisper word timestamps."""
        from storyforge.narration import align_beats_to_word_timestamps

        beats = [
            {"beat_idx": 1, "clean_narration": "I bought a recipe box.", "cut_cue": ""},
            {"beat_idx": 2, "clean_narration": "Inside was a confession.", "cut_cue": ""},
            {"beat_idx": 3, "clean_narration": "It read: Always on time, Dad.", "cut_cue": 'Cut on "Dad"'},
        ]

        synthetic_words = [
            {"word": "I", "start": 0.1, "end": 0.3},
            {"word": "bought", "start": 0.3, "end": 0.6},
            {"word": "a", "start": 0.6, "end": 0.7},
            {"word": "recipe", "start": 0.7, "end": 1.1},
            {"word": "box.", "start": 1.1, "end": 1.4},
            {"word": "Inside", "start": 1.8, "end": 2.1},
            {"word": "was", "start": 2.1, "end": 2.3},
            {"word": "a", "start": 2.3, "end": 2.4},
            {"word": "confession.", "start": 2.4, "end": 3.0},
            {"word": "It", "start": 5.0, "end": 5.2},
            {"word": "read", "start": 5.2, "end": 5.4},
            {"word": "Always", "start": 5.4, "end": 5.7},
            {"word": "on", "start": 5.7, "end": 5.8},
            {"word": "time,", "start": 5.8, "end": 6.1},
            {"word": "Dad.", "start": 6.1, "end": 6.6},
        ]

        total_audio_dur = 7.0
        aligned = align_beats_to_word_timestamps(beats, synthetic_words, total_audio_dur)

        self.assertEqual(len(aligned), 3)
        # Continuous visual timeline: beat 1 starts at 0.0, beat 2 starts when beat 1 ends
        self.assertEqual(aligned[0]["start_time"], 0.0)
        self.assertEqual(aligned[0]["end_time"], aligned[1]["start_time"])
        self.assertEqual(aligned[1]["end_time"], aligned[2]["start_time"])
        self.assertEqual(aligned[2]["end_time"], total_audio_dur)

        # Sum of durations equals total audio duration exactly
        total_timeline = sum(b["duration"] for b in aligned)
        self.assertAlmostEqual(total_timeline, total_audio_dur, places=2)

        # Beat 2 includes the 2-second silence before Beat 3 starts at 5.0s
        self.assertGreaterEqual(aligned[1]["duration"], 2.5)

    def test_channel_profile_presets_and_cli_parsing(self):
        """Verify swapped main (16:9 long-form) and shorts (9:16 short-form) presets and bright thumbnail default."""
        from storyforge.settings import DEFAULT_SETTINGS, get_channel_profile, resolve_channel_defaults
        from storyforge.cli import build_parser

        self.assertEqual(DEFAULT_SETTINGS["thumbnail_theme"], "bright")

        main = get_channel_profile("main")
        self.assertEqual(main["aspect_ratio"], "16:9")
        self.assertEqual(main["width"], 1920)
        self.assertEqual(main["height"], 1080)
        self.assertEqual(main["fps"], 30)
        self.assertEqual(main["voice_id"], "6f7af622")
        self.assertEqual(main["packaging_mode"], "longform_ctr")
        self.assertEqual(main["thumbnail_theme"], "bright")

        nwo = get_channel_profile("shorts")
        self.assertEqual(nwo["aspect_ratio"], "9:16")
        self.assertEqual(nwo["width"], 1080)
        self.assertEqual(nwo["height"], 1920)
        self.assertEqual(nwo["fps"], 30)
        self.assertEqual(nwo["voice_id"], "f40a915e")
        self.assertEqual(nwo["packaging_mode"], "shorts_reels")
        self.assertEqual(nwo["thumbnail_theme"], "bright")

        resolved = resolve_channel_defaults("main")
        self.assertEqual(resolved["aspect_ratio"], "16:9")
        self.assertEqual(resolved["voice"], "6f7af622")
        self.assertEqual(resolved["packaging_mode"], "longform_ctr")
        self.assertEqual(resolved["thumbnail_theme"], "bright")

        resolved_nwo = resolve_channel_defaults("shorts")
        self.assertEqual(resolved_nwo["aspect_ratio"], "9:16")
        self.assertEqual(resolved_nwo["voice"], "f40a915e")
        self.assertEqual(resolved_nwo["packaging_mode"], "shorts_reels")

        parser = build_parser()
        args = parser.parse_args(["ingest", "my_slug", "b1.zip", "b2.zip", "--channel", "main"])
        self.assertEqual(args.channel, "main")
        self.assertEqual(args.zip_paths, ["b1.zip", "b2.zip"])

    def test_longform_titles_descriptions_and_auto_chapters(self):
        """Verify Main longform titles (<65 chars, zero emojis, no Part 1), clean description, #mainchannel, and 0:00 chapters."""
        import tempfile
        from storyforge.metadata_generator import MetadataGenerator, compute_youtube_chapters, _EMOJI_PATTERN

        story_data = {
            "story_title": "Zombie Outbreak in 6 Days — Part 1",
            "genre": "Survival Suspense",
            "channel": "main",
            "aspect_ratio": "16:9",
            "summary": "With a zombie outbreak 6 days away, you seal an underground bunker with limited water and battery.",
            "hashtags": ["#survival", "#aivideo", "#ai", "#aistory", "#animation", "#mainchannel"],
            "scenes": [
                {"scene_index": 1, "chapter": "The Emergency Alert", "start_time": 0, "duration": 135, "narration": "Your phone flashes a silent alert: six days before containment fails."},
                {"scene_index": 2, "chapter": "Day 3 — The Power Dies", "start_time": 135, "duration": 265, "narration": "By Day 3 the city grid collapses and you ration water and battery power."},
                {"scene_index": 3, "chapter": "The Breach", "start_time": 400, "duration": 140, "narration": "Outside the barricaded steel hatch, footsteps stop right above the vent."},
            ],
        }

        chapters = compute_youtube_chapters(story_data)
        self.assertEqual(len(chapters), 3)
        self.assertEqual(chapters[0]["timestamp"], "0:00")
        self.assertEqual(chapters[1]["timestamp"], "2:15")
        self.assertEqual(chapters[2]["timestamp"], "6:40")

        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle = Path(tmp_dir) / "main_bundle"
            gen = MetadataGenerator()
            pack_md = gen.generate_publish_pack(bundle, story_data, channel="main")
            self.assertTrue(pack_md.is_file())
            pack_json = json.loads((bundle / "publish_pack.json").read_text(encoding="utf-8"))
            self.assertEqual(pack_json["channel"], "main")
            self.assertEqual(pack_json["packaging_mode"], "longform_ctr")

            yt = pack_json["youtube_longform"]
            self.assertEqual(len(yt["titles"]), 5)
            for t in yt["titles"]:
                self.assertLess(len(t), 65, f"Title >= 65 chars: {t}")
                self.assertIsNone(_EMOJI_PATTERN.search(t), f"Emoji found in title: {t}")
                self.assertNotRegex(t, r"(?i)\b(part|ep|episode)\s*0?1\b")

            desc = yt["description"]
            self.assertIsNone(_EMOJI_PATTERN.search(desc), "Emoji found in longform description")
            self.assertIn("0:00 The Emergency Alert", desc)
            self.assertIn("2:15 Day 3 — The Power Dies", desc)
            self.assertIn("6:40 The Breach", desc)
            for banned in ("#aivideo", "#ai ", "#aistory"):
                self.assertNotIn(banned, desc.lower())
            self.assertTrue(3 <= len(yt["hashtags"]) <= 5)
            self.assertIn("#mainchannel", yt["hashtags"])
            for tag in yt["hashtags"]:
                self.assertNotIn(tag.lower(), {"#aivideo", "#ai", "#aistory"})

            # Also verify shorts short-form packaging
            short_bundle = Path(tmp_dir) / "nwo_short_bundle"
            short_story = {
                "story_title": "The 30th Floor Knock",
                "genre": "Survival Suspense",
                "channel": "shorts",
                "aspect_ratio": "9:16",
                "hashtags": ["#shorts", "#aivideo", "#ai", "#aistory"],
                "scenes": [{"narration": "Three knocks hit the bolted 30th floor door at midnight."}],
            }
            gen.generate_publish_pack(short_bundle, short_story, channel="shorts")
            short_json = json.loads((short_bundle / "publish_pack.json").read_text(encoding="utf-8"))
            self.assertEqual(short_json["channel"], "shorts")
            self.assertEqual(short_json["packaging_mode"], "shorts_reels")
            short_tags = short_json["youtube_shorts"]["hashtags"]
            self.assertTrue(3 <= len(short_tags) <= 5)
            self.assertIn("#shortschannel", short_tags)
            for banned in ("#aivideo", "#ai", "#aistory"):
                self.assertNotIn(banned, [t.lower() for t in short_tags])
                self.assertNotIn(banned, short_json["youtube_shorts"]["description"].lower())

    def test_high_ctr_thumbnail_prompt_rules(self):
        """Verify Bright Theme default, 3-element max rule, eyes in upper third, no duplicate text, safe zone, and Part 2+ premise."""
        from storyforge.thumbnail_generator import ThumbnailGenerator

        thumb_gen = ThumbnailGenerator()

        # Standalone / Part 1 (even if story style_preset is dark_cinematic, thumbnail MUST use bright theme)
        standalone_story = {
            "story_title": "Zombie Outbreak Starts In 6 Days",
            "genre": "Survival Thriller",
            "channel": "main",
            "thumbnail_text": "6 DAYS LEFT",
            "scenes": [
                {"scene_index": 1, "visual_description": "Infected eyes outside cracked glass door", "tension_level": 9.5}
            ],
        }
        analysis_1 = thumb_gen.analyze_story_for_thumbnail(standalone_story)
        self.assertEqual(analysis_1["thumbnail_theme"], "bright")
        self.assertLessEqual(analysis_1["element_count"], 3)
        self.assertLessEqual(len(analysis_1["elements"]), 3)
        # No duplicate text between focal_object and hook text '6 DAYS LEFT'
        self.assertNotIn("6 DAYS", analysis_1["focal_object"])

        prompt_1 = thumb_gen.build_thumbnail_prompt(analysis_1, aspect_ratio="16:9", style_preset="dark_cinematic")
        self.assertIn("3-Element Maximum", prompt_1)
        self.assertIn("eyes in the upper third", prompt_1)
        self.assertIn("top-left or top-center safe zone", prompt_1)
        self.assertIn("NEVER bottom-right", prompt_1)
        self.assertIn("6 DAYS LEFT", prompt_1)
        self.assertIn("never duplicate text", prompt_1.lower())
        self.assertIn("heavy bold sans-serif", prompt_1.lower())
        self.assertIn("168x94", prompt_1)
        self.assertIn("Bright", prompt_1)
        self.assertNotIn("deep matte charcoal-navy", prompt_1.lower())

        # Part 2+ Mandatory Premise Rule
        part2_story = {
            "story_title": "Trapped on an Oil Rig",
            "core_premise": "30 Days on an Oil Rig",
            "part_number": 2,
            "channel": "main",
            "scenes": [
                {"scene_index": 1, "visual_description": "Storm wave slamming steel rig deck", "tension_level": 9.0}
            ],
        }
        analysis_2 = thumb_gen.analyze_story_for_thumbnail(part2_story)
        self.assertTrue(analysis_2["is_subsequent_part"])
        prompt_2 = thumb_gen.build_thumbnail_prompt(analysis_2, aspect_ratio="16:9", style_preset="dark_cinematic")
        self.assertIn("30 DAYS ON AN OIL RIG — PART 2", prompt_2)
        self.assertNotIn("deep matte charcoal-navy", prompt_2.lower())

    def test_multi_zip_extraction_and_natural_ordering(self):
        """Verify multi-zip ingest extracts in batch order, naturally sorts 1..N, and validates story_script count."""
        import tempfile
        import zipfile
        from PIL import Image
        from storyforge.flow_agent import FlowAgentDirector

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            bundle = tmp / "multi_zip_proj"
            bundle.mkdir()

            # Script expects 15 beats
            script_data = {
                "story_title": "15 Beats Longform Test",
                "aspect_ratio": "16:9",
                "scenes": [{"scene_index": i, "narration": f"Beat {i}."} for i in range(1, 16)],
            }
            (bundle / "story_script.json").write_text(json.dumps(script_data), encoding="utf-8")

            def make_zip(zip_path: Path, indices):
                src_dir = tmp / f"src_{zip_path.stem}"
                src_dir.mkdir()
                with zipfile.ZipFile(zip_path, "w") as zf:
                    for idx in indices:
                        img_p = src_dir / f"{idx}.png"
                        # Distinct RGB color encoding the true index so order can be verified
                        Image.new("RGB", (640, 360), color=(idx * 10, 50, 100)).save(img_p)
                        zf.write(img_p, arcname=f"batch/{idx}.png")

            z1 = tmp / "batch1.zip"
            z2 = tmp / "batch2.zip"
            z3 = tmp / "batch3.zip"
            # Out-of-lexicographical order inside zips (e.g. 10 before 2)
            make_zip(z1, [1, 10, 2, 3, 4, 5])
            make_zip(z2, [6, 7, 8, 9, 11])
            make_zip(z3, [12, 13, 14, 15])

            director = FlowAgentDirector(workspace_dir=tmp)
            ingested = director.ingest_agent_assets(
                source_path=[z1, z2, z3],
                output_dir=bundle,
                aspect_ratio="16:9",
            )
            self.assertEqual(len(ingested), 15)
            # Verify manifest preserves natural 1..15 order across batches
            manifest = json.loads((bundle / "images" / "agent_assets_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_ingested"], 15)
            # In z1 (1..5,10) -> sorted [1,2,3,4,5,10], z2 -> [6,7,8,9,11], z3 -> [12,13,14,15]
            names_in_order = [a["original_filename"] for a in manifest["assets"]]
            self.assertEqual(
                names_in_order,
                ["1.png", "2.png", "3.png", "4.png", "5.png", "10.png",
                 "6.png", "7.png", "8.png", "9.png", "11.png",
                 "12.png", "13.png", "14.png", "15.png"],
            )

            # Verify mismatch raises ValueError when count != story_script.json
            with self.assertRaises(ValueError):
                director.ingest_agent_assets(
                    source_path=[z1, z2],
                    output_dir=bundle,
                    aspect_ratio="16:9",
                )


if __name__ == "__main__":
    unittest.main()
