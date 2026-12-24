"""Unit tests for GPT-SoVITS voice preparation, profile registry, chunking, voice switching, and VRAM handoff."""

from __future__ import annotations

import json
import subprocess
import tempfile
import urllib.error
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from storyforge.narration import (
    generate_full_narration,
    group_beats_into_chunks,
    resolve_tts_engine,
    split_text_into_sentence_chunks,
)
from storyforge.settings import resolve_channel_defaults
from storyforge.voice_prep import (
    GPTSoVITSClient,
    get_audio_duration,
    has_active_gpt_sovits_profile,
    load_voice_profiles,
    prepare_voice,
    resolve_voice_profile,
    select_best_speech_window,
)
from storyforge.vram_guard import GpuGuardError, clear_unload_history, get_unload_history, unload_tts_and_guard_vram


def _make_speech_like_wav(path: Path, segments: list[tuple[float, float]], sr: int = 32000) -> float:
    """Create a synthetic WAV with speech-energy tone bursts separated by silence."""
    chunks = []
    for dur_s, amp in segments:
        n = int(dur_s * sr)
        if amp > 0:
            t = np.linspace(0, dur_s, n, endpoint=False, dtype=np.float32)
            # Mix two frequencies for a clear speech-like harmonic envelope
            sig = amp * (0.65 * np.sin(2 * np.pi * 180.0 * t) + 0.35 * np.sin(2 * np.pi * 420.0 * t))
        else:
            sig = np.zeros(n, dtype=np.float32)
        chunks.append(sig)
    audio = np.concatenate(chunks)
    sf.write(str(path), audio, sr, subtype="PCM_16")
    return float(len(audio)) / float(sr)


class TestVoicePrepAndSlicing(unittest.TestCase):
    def test_keep_clip_already_in_range(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "short.wav"
            dur = _make_speech_like_wav(src, [(6.5, 0.2)])
            st, en = select_best_speech_window(src, dur)
            self.assertEqual(st, 0.0)
            self.assertAlmostEqual(en, dur, places=2)

    def test_auto_slice_long_clip_to_clean_window(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "long.wav"
            # 2s silence + 3.5s speech + 0.4s pause + 4.0s speech + 3.0s silence + 2.0s speech = 14.9s
            dur = _make_speech_like_wav(
                src,
                [(2.0, 0.0), (3.5, 0.22), (0.4, 0.0), (4.0, 0.22), (3.0, 0.0), (2.0, 0.22)],
            )
            self.assertGreater(dur, 10.0)
            st, en = select_best_speech_window(src, dur)
            win_dur = en - st
            self.assertGreaterEqual(win_dur, 6.0)
            self.assertLessEqual(win_dur, 9.0)
            # Window should sit inside the active speech region (~2.0..9.9s)
            self.assertGreaterEqual(st, 1.5)
            self.assertLessEqual(en, 10.5)

    def test_prepare_voice_creates_mono_32k_wav_and_registry(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            src = td_p / "input.wav"
            _make_speech_like_wav(src, [(1.0, 0.0), (4.0, 0.2), (0.35, 0.0), (3.8, 0.2), (2.0, 0.0), (2.5, 0.2)])
            src_txt = src.with_suffix(".txt")
            src_txt.write_text("Hello world, this is a clean reference voice.", encoding="utf-8")

            refs_dir = td_p / "refs"
            profiles_path = td_p / "profiles.json"

            res = prepare_voice(
                name="demo_narrator",
                source_path=src,
                refs_dir=refs_dir,
                profiles_path=profiles_path,
                make_default=True,
                register=False,
            )
            self.assertEqual(res["name"], "demo_narrator")
            self.assertEqual(res["transcript_source"], "existing")
            out_wav = Path(res["profile"]["ref_audio"])
            self.assertTrue(out_wav.is_file())
            self.assertGreaterEqual(get_audio_duration(out_wav), 3.5)
            self.assertLessEqual(get_audio_duration(out_wav), 10.0)

            info = sf.info(str(out_wav))
            self.assertEqual(info.samplerate, 32000)
            self.assertEqual(info.channels, 1)
            self.assertEqual(info.subtype, "PCM_16")

            reg = load_voice_profiles(profiles_path)
            self.assertEqual(reg["default_voice"], "demo_narrator")
            self.assertIn("demo_narrator", reg["profiles"])
            self.assertIn("omnivoice", reg["profiles"])
            self.assertTrue(has_active_gpt_sovits_profile(profiles_path))

            # Add second voice with space in name -> normalized slug
            res2 = prepare_voice(
                name="story narration",
                source_path=src,
                refs_dir=refs_dir,
                profiles_path=profiles_path,
                make_default=False,
                register=False,
            )
            self.assertEqual(res2["name"], "story_narration")
            # Default remains demo_narrator
            self.assertEqual(load_voice_profiles(profiles_path)["default_voice"], "demo_narrator")
            # Lookup works by slug or space form
            self.assertEqual(resolve_voice_profile("story narration", profiles_path)["name"], "story_narration")

            # Engine resolution defaults to gpt-sovits when active profile exists
            self.assertEqual(resolve_tts_engine(profiles_path=profiles_path), "gpt-sovits")
            self.assertEqual(resolve_tts_engine("omnivoice", profiles_path=profiles_path), "omnivoice")
            ch = resolve_channel_defaults(channel="main", profiles_path=profiles_path)
            self.assertEqual(ch["tts_engine"], "gpt-sovits")
            self.assertEqual(ch["voice"], "demo_narrator")

            ch_omni = resolve_channel_defaults(channel="main", tts_engine="omnivoice", profiles_path=profiles_path)
            self.assertEqual(ch_omni["tts_engine"], "omnivoice")
            self.assertEqual(ch_omni["voice"], "6f7af622")


class TestChunkingAndVoiceSwitching(unittest.TestCase):
    def test_sentence_chunking_preserves_abbreviations_and_limits_size(self):
        text = (
            "Dr. Mercer stepped off the elevator at 3:00 A.M. Nobody answered the intercom. "
            "The corridor lights flickered twice! He checked the steel door carefully. "
            "Something scratched on the opposite side."
        )
        chunks = split_text_into_sentence_chunks(text, max_sentences=2, max_words=38)
        self.assertEqual(len(chunks), 3)
        self.assertIn("Dr. Mercer", chunks[0])
        self.assertIn("3:00 A.M.", chunks[0])
        self.assertIn("Nobody answered", chunks[0])
        self.assertEqual(chunks[-1], "Something scratched on the opposite side.")

    def test_beat_level_voice_switching(self):
        beats = [
            {"scene_index": 1, "narration": "The rain hammered the iron gate."},
            {"scene_index": 2, "narration": "Wait, who is standing there?", "voice": "story_narration"},
            {"scene_index": 3, "narration": "She stepped into the fog."},
            {"scene_index": 4, "narration": "He locked the basement hatch.", "pause_after_ms": 600},
        ]
        chunks = group_beats_into_chunks(
            beats,
            max_chunk_words=38,
            default_voice="demo_narrator",
            split_by_voice=True,
            max_sentences=2,
        )
        voices = [c["voice"] for c in chunks]
        self.assertEqual(voices, ["demo_narrator", "story_narration", "demo_narrator"])
        self.assertAlmostEqual(chunks[-1]["pause_after_s"], 0.6, places=2)


class TestPostTtsVramGuard(unittest.TestCase):
    def test_aborts_when_vram_below_3_5gb_without_auto_free(self):
        unload_called = []
        with mock.patch("storyforge.vram_guard.query_free_vram_mb", return_value=(2200, 6144)):
            with self.assertRaises(GpuGuardError) as ctx:
                unload_tts_and_guard_vram(
                    stage_name="gpt_sovits_tts",
                    unload_fn=lambda: unload_called.append(True),
                    auto_free_voicestudio=False,
                    allow_cpu=False,
                    wait_timeout_s=0.0,
                )
        self.assertTrue(unload_called)
        self.assertIn("pkill -f -i voicestudio", str(ctx.exception))

    def test_auto_free_stops_worker_and_passes_when_vram_recovers(self):
        seq = [(2100, 6144), (5600, 6144)]
        stopped = []
        with mock.patch("storyforge.vram_guard.query_free_vram_mb", side_effect=seq):
            res = unload_tts_and_guard_vram(
                stage_name="gpt_sovits_tts",
                unload_fn=lambda: None,
                stop_workers_fn=lambda: stopped.append(True),
                auto_free_voicestudio=True,
                allow_cpu=False,
                wait_timeout_s=0.0,
            )
        self.assertTrue(res["ok"])
        self.assertTrue(res["auto_freed"])
        self.assertTrue(stopped)
        self.assertEqual(res["free_vram_mb"], 5600)


class TestServerPayloadAndHybridBatching(unittest.TestCase):
    def test_is_available_accepts_200_400_405_and_rejects_404(self):
        client = GPTSoVITSClient(base_url="http://127.0.0.1:9880")
        for code in (400, 405):
            err = urllib.error.HTTPError("http://127.0.0.1:9880/tts", code, "err", {}, None)
            with mock.patch("urllib.request.urlopen", side_effect=err):
                self.assertTrue(client.is_available())
        err404 = urllib.error.HTTPError("http://127.0.0.1:9880/tts", 404, "not found", {}, None)
        with mock.patch("urllib.request.urlopen", side_effect=err404):
            self.assertFalse(client.is_available())

    def test_synthesize_payload_uses_cut0_and_cuda_graph_false(self):
        captured = {}
        with tempfile.TemporaryDirectory() as td:
            ref_wav = Path(td) / "ref.wav"
            out_wav = Path(td) / "out.wav"
            _make_speech_like_wav(ref_wav, [(4.0, 0.2)])
            raw_bytes = ref_wav.read_bytes()

            class _FakeResp:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self):
                    return raw_bytes

            def _fake_urlopen(req, timeout=180):
                captured["url"] = req.full_url
                captured["body"] = json.loads(req.data.decode("utf-8"))
                return _FakeResp()

            client = GPTSoVITSClient(base_url="http://127.0.0.1:9880")
            with mock.patch.object(client, "is_available", return_value=True):
                with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen):
                    dur = client.synthesize(
                        text="Testing cut0 payload.",
                        output_path=out_wav,
                        ref_audio_path=ref_wav,
                        prompt_text="Hello world.",
                    )
            self.assertGreater(dur, 3.0)
            self.assertEqual(captured["body"]["text_split_method"], "cut0")
            self.assertFalse(captured["body"]["use_cuda_graph"])

    def test_hybrid_sequential_gptsovits_then_stop_then_omnivoice_and_48k_stitch(self):
        events = []
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ref_wav = td_p / "demo_narrator.wav"
            _make_speech_like_wav(ref_wav, [(4.0, 0.2)])
            profiles_path = td_p / "profiles.json"
            profiles_path.write_text(
                json.dumps(
                    {
                        "default_voice": "demo_narrator",
                        "profiles": {
                            "demo_narrator": {
                                "engine": "gpt-sovits",
                                "model": "gpt-sovits-v2",
                                "voice_id": "gptsovits:demo_narrator",
                                "ref_audio": str(ref_wav),
                                "ref_text_path": "",
                                "ref_text": "Reference text.",
                                "language": "en",
                                "speed": 1.05,
                                "temperature": 0.75,
                                "top_p": 0.75,
                                "top_k": 15,
                            },
                            "secondary": {
                                "engine": "omnivoice",
                                "model": "omnivoice",
                                "voice_id": "f40a915e",
                                "ref_audio": "",
                                "ref_text_path": "",
                                "ref_text": "",
                                "language": "en",
                                "speed": 0.95,
                                "temperature": 0.75,
                                "top_p": 0.75,
                                "top_k": 15,
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )

            beats = [
                {"scene_index": 1, "narration": "First narrator line.", "voice": "demo_narrator"},
                {"scene_index": 2, "narration": "Second character speaks.", "voice": "secondary"},
                {"scene_index": 3, "narration": "Back to narrator.", "voice": "demo_narrator"},
            ]

            def _fake_gsv_synth(self, text, output_path, **kw):
                events.append(f"gsv:{text}")
                # Distinct frequency for GPT-SoVITS beats at 32 kHz
                _make_speech_like_wav(Path(output_path), [(0.5, 0.2)], sr=32000)
                return 0.5

            def _fake_gsv_unload(self, timeout=5.0):
                events.append("gsv:stop")
                return True

            def _fake_omni_synth(text, out_audio, out_vtt, **kw):
                events.append(f"omni:{kw.get('voice')}:{text}")
                # Distinct sample rate (24 kHz) for OmniVoice beat
                _make_speech_like_wav(Path(out_audio), [(0.7, 0.25)], sr=24000)
                Path(out_vtt).write_text("WEBVTT\n\n", encoding="utf-8")
                return 0.7

            clear_unload_history()
            with (
                mock.patch("storyforge.voice_prep.GPTSoVITSClient.is_available", return_value=False),
                mock.patch("storyforge.voice_prep.GPTSoVITSClient.ensure_running", side_effect=lambda *a, **k: (events.append("gsv:start"), True)[1]),
                mock.patch("storyforge.voice_prep.GPTSoVITSClient.synthesize", new=_fake_gsv_synth),
                mock.patch("storyforge.voice_prep.GPTSoVITSClient.unload_model", new=_fake_gsv_unload),
                mock.patch("storyforge.voice_prep.GPTSoVITSClient.force_stop_workers", side_effect=lambda *a, **k: True),
                mock.patch("storyforge.voicestudio_client.VoiceStudioClient.ensure_running", side_effect=lambda *a, **k: (events.append("vs:start"), True)[1]),
                mock.patch("storyforge.voicestudio_client.shutdown_voicestudio", side_effect=lambda *a, **k: (events.append("vs:stop"), True)[1]),
                mock.patch("storyforge.narration.synthesize_scene_narration", side_effect=_fake_omni_synth),
                mock.patch("storyforge.narration.extract_word_timestamps", return_value=[]),
                mock.patch("storyforge.vram_guard.query_free_vram_mb", return_value=(5700, 6144)),
            ):
                aligned, vo_path, ass_path = generate_full_narration(
                    scenes=beats,
                    output_dir=td_p / "out",
                    work_dir=td_p / "work",
                    voice="demo_narrator",
                    voiceover_out_path=td_p / "voiceover.wav",
                    master_audio=True,
                    export_srt=False,
                    profiles_path=profiles_path,
                )

            # Verify strict Pass A -> stop/unload -> Pass B order
            self.assertEqual(events[0], "gsv:start")
            self.assertEqual(events[1], "gsv:First narrator line.")
            self.assertEqual(events[2], "gsv:Back to narrator.")
            self.assertEqual(events[3], "gsv:stop")
            self.assertEqual(events[4], "vs:start")
            self.assertEqual(events[5], "omni:f40a915e:Second character speaks.")
            self.assertEqual(events[6], "vs:stop")
            self.assertIn("gptsovits", get_unload_history())
            self.assertIn("voicestudio_tts", get_unload_history())

            # Verify beat files saved inside tts_beats/ and final voiceover is 48 kHz mono
            self.assertTrue((td_p / "work" / "tts_beats" / "beat_001.wav").is_file())
            self.assertTrue((td_p / "work" / "tts_beats" / "beat_002.wav").is_file())
            self.assertTrue((td_p / "work" / "tts_beats" / "beat_003.wav").is_file())
            info = sf.info(str(vo_path))
            self.assertEqual(info.samplerate, 48000)
            self.assertEqual(info.channels, 1)
            # Total duration should be ~0.5 + 0.7 + 0.5 + 2*0.04 = ~1.78s (no silence dropped)
            self.assertGreater(info.duration, 1.5)
            self.assertLess(info.duration, 2.2)


if __name__ == "__main__":
    unittest.main()
