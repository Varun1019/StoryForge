"""Unit tests for Social Media Video Caption Generator."""

import unittest
from storyforge.caption_generator import CaptionGenerator, SocialCaption, copy_to_clipboard


class TestCaptionGenerator(unittest.TestCase):

    def setUp(self):
        self.gen = CaptionGenerator()

    def test_standalone_story_caption(self):
        story = {
            "title": "Your Phone Knows When You'll Die",
            "genre": "Psychological Horror",
            "summary": "A phone counts down 60 seconds offline warning not to look behind.",
            "scenes": [
                {"narration": "At 11:59, your phone buzzes with an unclosable alert: Sixty seconds left to live."},
                {"narration": "Zero signal bars, completely offline."}
            ],
            "opening_hook": "At 11:59, your phone buzzes.",
            "engagement_question": "Would you answer that call?",
        }
        caption = self.gen.generate_caption(story, platform="youtube_shorts")
        text = caption.format_text("youtube_shorts")

        # 1. Standalone header: No invented episode
        self.assertEqual(caption.header, "YOUR PHONE KNOWS WHEN YOU'LL DIE")
        self.assertNotIn("EPISODE", text)
        self.assertNotIn("PART", text)

        # 2. Suspenseful description present
        self.assertTrue(len(caption.description) > 20)
        self.assertNotIn("ending", caption.description.lower())

        # 3. No invented episode info
        self.assertIsNone(caption.episode_info)

        # 4. Engagement question
        self.assertIn("Would you answer that call?", text)

        # 5. Hashtags
        self.assertTrue(4 <= len(caption.hashtags) <= 6)
        self.assertTrue(any("horror" in tag for tag in caption.hashtags))
        self.assertIn("#shorts", text)

    def test_series_story_caption(self):
        story = {
            "title": "The Lockdown",
            "genre": "Zombie Survival",
            "summary": "Three survivors barricade inside an apartment as infected gather outside.",
            "engagement_question": "Would you wake them?",
            "series_info": {
                "series_name": "Zombie Outbreak",
                "episode_num": 5,
                "part_num": 3,
                "total_parts": 4,
                "total_episodes": 4,
            }
        }
        caption = self.gen.generate_caption(story, platform="youtube_shorts")
        text = caption.format_text("youtube_shorts")

        # 1. Episode header
        self.assertEqual(caption.header, "ZOMBIE OUTBREAK - EPISODE 5 (PART 3/4)")
        self.assertIn("ZOMBIE OUTBREAK - EPISODE 5 (PART 3/4)", text)

        # 2. Episode info
        self.assertEqual(caption.episode_info, "Part 3 - Episode 5 (3/4). Part 4 coming soon.")
        self.assertIn("Part 3 - Episode 5 (3/4). Part 4 coming soon.", text)

        # 3. Question & hashtags
        self.assertIn("Would you wake them?", text)
        self.assertTrue(any("survival" in tag or "zombie" in tag for tag in caption.hashtags))

    def test_instagram_reels_formatting(self):
        story = {
            "title": "The 30th Floor",
            "genre": "Psychological Suspense",
            "summary": "Knocks at 3:17 AM on the 30th floor.",
            "scenes": [{"narration": "Whatever you do, do not check the hallway peephole at 3:17 AM."}],
        }
        caption = self.gen.generate_caption(story, platform="instagram_reels")
        ig_text = caption.format_text("instagram_reels")

        self.assertIn("#reels", ig_text)
        self.assertNotIn("#shorts", ig_text)

    def test_swapped_channel_captions(self):
        """Verify main routes to 16:9 long-form packaging and shorts routes to 9:16 Shorts/Reels."""
        longform_story = {
            "title": "Blackout in 6 Days",
            "genre": "Survival Suspense",
            "channel": "main",
            "scenes": [
                {"scene_index": 1, "chapter": "The Alert", "start_time": 0, "duration": 120, "narration": "Your phone warns of a six-day grid collapse."},
                {"scene_index": 2, "chapter": "Day 3", "start_time": 120, "duration": 120, "narration": "Water pressure drops to zero."},
            ],
        }
        main_cap = self.gen.generate_caption(longform_story, channel="main")
        self.assertEqual(main_cap.platform, "youtube_longform")
        self.assertIn("#mainchannel", main_cap.hashtags)
        self.assertIn("0:00 The Alert", main_cap.description)
        self.assertNotIn("#shorts", main_cap.format_text())

        shorts_story = {
            "title": "The Locked Hatch",
            "genre": "Survival",
            "channel": "shorts",
            "scenes": [{"narration": "Someone knocked from inside the sealed bunker hatch."}],
        }
        nwo_cap = self.gen.generate_caption(shorts_story, channel="shorts")
        self.assertEqual(nwo_cap.platform, "youtube_shorts")
        self.assertTrue(3 <= len(nwo_cap.hashtags) <= 5)
        self.assertIn("#shortschannel", nwo_cap.hashtags)
        self.assertIn("#shortschannel", nwo_cap.format_text("youtube_shorts"))

    def test_shorts_feelgood_rules(self):
        """Verify shorts Feel-Good 9:16 Shorts rules in CaptionGenerator and MetadataGenerator."""
        import json
        import tempfile
        from pathlib import Path
        from storyforge.metadata_generator import MetadataGenerator, _EMOJI_PATTERN

        story = {
            "story_title": "The Extra Lunchbox — Part 1 🔥",
            "genre": "Feel-Good",
            "channel": "shorts",
            "aspect_ratio": "9:16",
            "summary": "A tired janitor quietly leaves a warm meal on a lonely student's desk every Friday. Subscribe for more!",
            "hashtags": ["#shortschannel", "#aivideo", "#ai", "#aistory", "#aiart", "#fyp", "#viral"],
            "scenes": [
                {"narration": "Every Friday at noon, an extra lunchbox appeared on Leo's desk."},
                {"narration": "He never knew who left it until the rainy afternoon he stayed behind."},
            ],
        }

        cap = self.gen.generate_caption(story, channel="shorts")
        self.assertIsNone(_EMOJI_PATTERN.search(cap.title))
        self.assertLess(len(cap.title), 55)
        self.assertNotRegex(cap.title, r"(?i)\bpart\s*0?1\b")
        self.assertNotIn("subscribe for more", cap.description.lower())
        self.assertEqual(
            cap.hashtags,
            ["#shortschannel", "#feelgoodstory", "#wholesome", "#stickmananimation", "#kindness"],
        )
        formatted = cap.format_text("youtube_shorts")
        for banned in ("#aivideo", "#ai ", "#aistory", "#aiart", "#fyp", "#viral"):
            self.assertNotIn(banned, formatted.lower())

        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle = Path(tmp_dir) / "shorts_fg_bundle"
            meta_gen = MetadataGenerator()
            pack_md = meta_gen.generate_publish_pack(bundle, story, channel="shorts")
            self.assertTrue(pack_md.is_file())
            pack_json = json.loads((bundle / "publish_pack.json").read_text(encoding="utf-8"))
            yt = pack_json["youtube_shorts"]
            ig = pack_json["instagram_reels"]

            self.assertEqual(len(yt["titles"]), 5)
            for t in yt["titles"]:
                self.assertLess(len(t), 55)
                self.assertIsNone(_EMOJI_PATTERN.search(t))
                self.assertNotRegex(t, r"(?i)\bpart\s*0?1\b")

            self.assertIsNone(_EMOJI_PATTERN.search(yt["description"]))
            self.assertNotIn("subscribe for more", yt["description"].lower())
            self.assertEqual(
                yt["hashtags"],
                ["#shortschannel", "#feelgoodstory", "#wholesome", "#stickmananimation", "#kindness"],
            )
            for banned in ("#aivideo", "#ai ", "#aistory", "#aiart", "#fyp", "#viral"):
                self.assertNotIn(banned, yt["description"].lower())
                self.assertNotIn(banned.lstrip("#").strip(), yt["tags"].lower())

            self.assertLessEqual(len(ig["cover_text"].split()), 2)

    def test_main_feelgood_16x9_packaging_and_cli(self):
        """Verify --channel main --tone feelgood 16:9 rules in settings, CLI, CaptionGenerator, and MetadataGenerator."""
        import json
        import tempfile
        from pathlib import Path
        from storyforge.cli import build_parser
        from storyforge.settings import resolve_channel_defaults
        from storyforge.metadata_generator import MetadataGenerator, _EMOJI_PATTERN

        # 1. Settings resolution: default tone=standard vs tone=feelgood
        std_defaults = resolve_channel_defaults(channel="main")
        self.assertEqual(std_defaults["tone"], "standard")
        self.assertEqual(std_defaults["packaging_mode"], "longform_ctr")

        fg_defaults = resolve_channel_defaults(channel="main", tone="feelgood")
        self.assertEqual(fg_defaults["tone"], "feelgood")
        self.assertEqual(fg_defaults["aspect_ratio"], "16:9")
        self.assertEqual((fg_defaults["width"], fg_defaults["height"], fg_defaults["fps"]), (1920, 1080, 30))
        self.assertEqual(fg_defaults["voice"], "6f7af622")
        self.assertEqual(fg_defaults["thumbnail_theme"], "bright")
        self.assertEqual(fg_defaults["target_runtime_min"], (10, 15))
        self.assertEqual(fg_defaults["target_words"], (1600, 2300))
        self.assertEqual(fg_defaults["target_beats"], (120, 180))

        # 2. CLI parser accepts --channel main --tone feelgood and defaults --tone to standard
        parser = build_parser()
        args_default = parser.parse_args(["ingest", "proj_std", "b1.zip", "--channel", "main"])
        self.assertEqual(args_default.channel, "main")
        self.assertEqual(args_default.tone, "standard")
        args_fg = parser.parse_args(["ingest", "proj_fg", "b1.zip", "--channel", "main", "--tone", "feelgood"])
        self.assertEqual(args_fg.channel, "main")
        self.assertEqual(args_fg.tone, "feelgood")

        # 3. 12-minute (144-beat) feelgood story on main
        scenes = [
            {
                "scene_index": i + 1,
                "start_time": i * 5.0,
                "end_time": (i + 1) * 5.0,
                "duration": 5.0,
                "title": f"Quiet Moment {i + 1}",
                "narration": (
                    "Every rainy Tuesday, the baker left a warm loaf and a kind note on the bench."
                    if i % 10 == 0
                    else f"Beat {i + 1}: Small choices quietly brought the neighborhood closer together."
                ),
            }
            for i in range(144)
        ]
        fg_story = {
            "story_title": "The Extra Loaf on Bench 4 — Part 1 ✨",
            "genre": "Feel-Good",
            "channel": "main",
            "tone": "feelgood",
            "aspect_ratio": "16:9",
            "summary": "A quiet baker leaves an extra loaf every Tuesday until a stranger returns the kindness.",
            "hashtags": ["#mainchannel", "#aivideo", "#ai", "#aistory", "#aiart", "#fyp", "#viral"],
            "scenes": scenes,
        }

        cap = self.gen.generate_caption(fg_story, channel="main", tone="feelgood")
        self.assertEqual(cap.platform, "youtube_feelgood")
        self.assertLess(len(cap.title), 65)
        self.assertIsNone(_EMOJI_PATTERN.search(cap.title))
        self.assertNotRegex(cap.title, r"(?i)\bpart\s*0?1\b")
        self.assertEqual(
            cap.hashtags,
            ["#mainchannel", "#feelgoodstory", "#wholesomestory", "#stickmananimation", "#storytime"],
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            bundle = Path(tmp_dir) / "main_fg_bundle"
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / "Extra_Loaf_Master.mp4").write_bytes(b"")
            meta_gen = MetadataGenerator()
            pack_md_path = meta_gen.generate_publish_pack(bundle, fg_story, channel="main", tone="feelgood")
            pack_md = pack_md_path.read_text(encoding="utf-8")
            pack_json = json.loads((bundle / "publish_pack.json").read_text(encoding="utf-8"))

            yt = pack_json["youtube_longform"]
            self.assertEqual(pack_json["tone"], "feelgood")
            self.assertEqual(len(yt["titles"]), 5)
            for t in yt["titles"]:
                self.assertLess(len(t), 65)
                self.assertIsNone(_EMOJI_PATTERN.search(t))
                self.assertNotRegex(t, r"(?i)\bpart\s*0?1\b")

            self.assertIsNone(_EMOJI_PATTERN.search(yt["description"]))
            self.assertNotIn("welcome to my channel", yt["description"].lower())
            self.assertNotIn("in this video", yt["description"].lower())
            self.assertGreaterEqual(len(yt["chapters"]), 5)
            self.assertLessEqual(len(yt["chapters"]), 8)
            self.assertEqual(yt["chapters"][0]["timestamp"], "0:00")
            self.assertEqual(
                yt["hashtags"],
                ["#mainchannel", "#feelgoodstory", "#wholesomestory", "#stickmananimation", "#storytime"],
            )
            for banned in ("#aivideo", "#ai ", "#aistory", "#aiart", "#fyp", "#viral"):
                self.assertNotIn(banned, pack_md.lower())
                self.assertNotIn(banned.lstrip("#").strip(), yt["tags"].lower())

            clips = pack_json.get("reels_shorts_pack", [])
            self.assertGreaterEqual(len(clips), 3)
            self.assertLessEqual(len(clips), 5)
            for clip in clips:
                self.assertGreaterEqual(clip["duration_sec"], 45)
                self.assertLessEqual(clip["duration_sec"], 90)
                self.assertIn("ffmpeg -ss ", clip["ffmpeg_cmd"])
                self.assertIn("-i Extra_Loaf_Master.mp4 -c copy", clip["ffmpeg_cmd"])
                self.assertIn("main", clip["pinned_comment"].lower())


if __name__ == "__main__":
    unittest.main()
