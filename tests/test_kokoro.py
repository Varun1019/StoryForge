"""Unit tests for Kokoro TTS Engine integration in StoryForge."""

import unittest
from pathlib import Path
from storyforge.kokoro_engine import KokoroEngine, detect_device, ALL_TEST_VOICES, VOICE_CATEGORIES


class TestKokoroEngine(unittest.TestCase):
    def test_voice_registry(self):
        self.assertIn("am_adam", VOICE_CATEGORIES["male"])
        self.assertIn("am_onyx", VOICE_CATEGORIES["male"])
        self.assertIn("am_michael", VOICE_CATEGORIES["male"])
        self.assertIn("af_heart", VOICE_CATEGORIES["female"])
        self.assertIn("af_bella", VOICE_CATEGORIES["female"])
        self.assertIn("af_sarah", VOICE_CATEGORIES["female"])
        self.assertEqual(len(ALL_TEST_VOICES), 6)

    def test_device_detection(self):
        device, hw_info = detect_device()
        self.assertIn(device, ["cuda", "cpu"])
        self.assertIn("cuda_available", hw_info)

    def test_engine_init(self):
        engine = KokoroEngine(device="cpu")
        self.assertEqual(engine.device, "cpu")
        self.assertTrue(engine.venv_python.exists())
