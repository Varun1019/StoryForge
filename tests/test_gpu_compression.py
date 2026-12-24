"""Unit tests for StoryForge v4.3 NVENC HEVC/H264 compression & stream-copy clips."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from storyforge import compiler, vram_guard
from storyforge.vram_guard import (
    DEFAULT_AUDIO_BITRATE,
    DEFAULT_CODEC,
    VIDEO_TRACK_TIMESCALE,
    build_audio_encode_args,
    build_video_encode_args,
    normalize_codec,
    probe_nvenc_flags,
    set_runtime_flags,
)


def _flag_val(args: list[str], flag: str) -> str:
    return args[args.index(flag) + 1]


class TestGpuCompressionV43(unittest.TestCase):
    def setUp(self) -> None:
        set_runtime_flags(allow_cpu=False, low_cpu=False, quality="high", codec="hevc")
        vram_guard._PROBED_DROPPED_FLAGS.clear()

    def tearDown(self) -> None:
        set_runtime_flags(allow_cpu=False, low_cpu=False, quality="high", codec="hevc")
        vram_guard._PROBED_DROPPED_FLAGS.clear()

    def test_hevc_nvenc_default_profile(self):
        self.assertEqual(DEFAULT_CODEC, "hevc")
        args = build_video_encode_args()
        self.assertEqual(_flag_val(args, "-c:v"), "hevc_nvenc")
        self.assertEqual(_flag_val(args, "-preset"), "p5")
        self.assertEqual(_flag_val(args, "-tune"), "hq")
        self.assertEqual(_flag_val(args, "-rc"), "vbr")
        self.assertEqual(_flag_val(args, "-cq"), "25")
        self.assertEqual(_flag_val(args, "-b:v"), "0")
        self.assertEqual(_flag_val(args, "-maxrate"), "6M")
        self.assertEqual(_flag_val(args, "-bufsize"), "12M")
        self.assertEqual(_flag_val(args, "-spatial-aq"), "1")
        self.assertNotIn("-temporal-aq", args)
        self.assertEqual(_flag_val(args, "-bf"), "3")
        self.assertEqual(_flag_val(args, "-b_ref_mode"), "middle")
        self.assertEqual(_flag_val(args, "-rc-lookahead"), "20")
        self.assertEqual(_flag_val(args, "-g"), "60")
        self.assertEqual(_flag_val(args, "-pix_fmt"), "yuv420p")
        self.assertEqual(_flag_val(args, "-colorspace"), "bt709")
        self.assertEqual(_flag_val(args, "-color_primaries"), "bt709")
        self.assertEqual(_flag_val(args, "-color_trc"), "bt709")
        self.assertEqual(_flag_val(args, "-tag:v"), "hvc1")
        self.assertEqual(_flag_val(args, "-movflags"), "+faststart")
        self.assertEqual(_flag_val(args, "-video_track_timescale"), str(VIDEO_TRACK_TIMESCALE))
        self.assertNotIn("libx264", args)
        self.assertNotIn("libx265", args)

    def test_h264_nvenc_fallback_profile(self):
        args = build_video_encode_args(codec="h264", quality="high", fps=30)
        self.assertEqual(_flag_val(args, "-c:v"), "h264_nvenc")
        self.assertEqual(_flag_val(args, "-preset"), "p5")
        self.assertEqual(_flag_val(args, "-tune"), "hq")
        self.assertEqual(_flag_val(args, "-rc"), "vbr")
        self.assertEqual(_flag_val(args, "-cq"), "23")
        self.assertEqual(_flag_val(args, "-b:v"), "0")
        self.assertEqual(_flag_val(args, "-maxrate"), "8M")
        self.assertEqual(_flag_val(args, "-bufsize"), "16M")
        self.assertEqual(_flag_val(args, "-spatial-aq"), "1")
        self.assertNotIn("-temporal-aq", args)
        self.assertEqual(_flag_val(args, "-bf"), "3")
        self.assertEqual(_flag_val(args, "-b_ref_mode"), "middle")
        self.assertEqual(_flag_val(args, "-rc-lookahead"), "20")
        self.assertEqual(_flag_val(args, "-g"), "60")
        self.assertEqual(_flag_val(args, "-colorspace"), "bt709")
        self.assertNotIn("-tag:v", args)
        self.assertEqual(_flag_val(args, "-movflags"), "+faststart")

    def test_draft_preset_and_audio_128k(self):
        for codec in ("hevc", "h264"):
            args = build_video_encode_args(codec=codec, quality="draft", fps=30)
            self.assertEqual(_flag_val(args, "-preset"), "p3")
            self.assertEqual(_flag_val(args, "-cq"), "30")
            self.assertNotIn("-temporal-aq", args)

        self.assertEqual(DEFAULT_AUDIO_BITRATE, "128k")
        self.assertEqual(
            build_audio_encode_args(),
            ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"],
        )

    def test_strict_rejection_of_libx264_and_libx265(self):
        for bad in ("libx264", "libx265", "x264", "x265", "vp9"):
            with self.assertRaises(ValueError):
                normalize_codec(bad)
            with self.assertRaises(ValueError):
                build_video_encode_args(codec=bad)
            with self.assertRaises(ValueError):
                compiler.compress_video(Path("/tmp/nonexistent.mp4"), codec=bad)

    def test_nvenc_probe_drops_only_rejected_single_flag(self):
        def fake_run(cmd, **_kw):
            if "-b_ref_mode" in cmd:
                return MagicMock(returncode=1, stderr="Option b_ref_mode not supported")
            return MagicMock(returncode=0, stderr="")

        with patch("subprocess.run", side_effect=fake_run):
            dropped = probe_nvenc_flags("hevc", force=True)
        self.assertEqual(dropped, ["-b_ref_mode"])
        args = build_video_encode_args(codec="hevc", quality="high")
        self.assertNotIn("-b_ref_mode", args)
        self.assertEqual(_flag_val(args, "-rc-lookahead"), "20")
        self.assertEqual(_flag_val(args, "-spatial-aq"), "1")

    def test_compress_audio_copy_and_safe_temp_file_logic(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            src = work / "demo.mp4"
            src.write_bytes(b"0" * 4096)

            src_probe = {
                "has_video": True, "has_audio": True,
                "video_codec": "h264", "audio_codec": "aac",
                "width": 1920, "height": 1080, "fps": 30.0,
                "frames": 300, "duration_s": 10.0,
            }
            dst_probe = dict(src_probe, video_codec="hevc")
            seen_cmds: list[list[str]] = []

            def fake_run(cmd, **_kw):
                seen_cmds.append(list(cmd))
                out_path = Path(cmd[-1])
                out_path.write_bytes(b"1" * 1024)
                # Ensure output writes to a temp file, never directly to src
                self.assertIn(".tmp.", out_path.name)
                return MagicMock(returncode=0, stderr="")

            with patch.object(compiler, "require_gpu", return_value={"mode": "gpu"}), \
                 patch.object(compiler, "probe_nvenc_flags", create=True), \
                 patch("storyforge.vram_guard.probe_nvenc_flags", return_value=[]), \
                 patch.object(compiler, "_probe_media_integrity", side_effect=[src_probe, dst_probe]), \
                 patch("subprocess.run", side_effect=fake_run):
                res = compiler.compress_video(src, codec="hevc", cq=25, in_place=False)

            self.assertEqual(Path(res["output_mp4"]), work / "demo_compact.mp4")
            self.assertTrue((work / "demo_compact.mp4").is_file())
            self.assertEqual(src.stat().st_size, 4096)  # original untouched
            cmd = seen_cmds[0]
            self.assertEqual(_flag_val(cmd, "-c:a"), "copy")
            self.assertEqual(_flag_val(cmd, "-c:v"), "hevc_nvenc")
            self.assertEqual(_flag_val(cmd, "-cq"), "25")
            self.assertNotIn("libx264", cmd)
            self.assertNotIn("libx265", cmd)
            self.assertAlmostEqual(res["saved_pct"], 75.0, places=1)

            # In-place replaces original ONLY after verification passes; failure leaves original untouched
            bad_probe = dict(dst_probe, frames=299)
            with patch.object(compiler, "require_gpu", return_value={"mode": "gpu"}), \
                 patch("storyforge.vram_guard.probe_nvenc_flags", return_value=[]), \
                 patch.object(compiler, "_probe_media_integrity", side_effect=[src_probe, bad_probe]), \
                 patch("subprocess.run", side_effect=fake_run):
                with self.assertRaises(RuntimeError) as ctx:
                    compiler.compress_video(src, codec="hevc", in_place=True)
            self.assertIn("Frame count mismatch", str(ctx.exception))
            self.assertEqual(src.stat().st_size, 4096)  # untouched after failed verify
            leftover_tmps = list(work.glob("*.tmp.*"))
            self.assertEqual(leftover_tmps, [])

    def test_stream_copy_clips_and_segments(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            master = work / "master.mp4"
            master.write_bytes(b"mp4")
            clips_dir = work / "clips"
            cmds: list[list[str]] = []

            def fake_run(cmd, **_kw):
                cmds.append(list(cmd))
                return MagicMock(returncode=0)

            with patch.object(compiler, "get_audio_duration", return_value=120.0), \
                 patch("subprocess.run", side_effect=fake_run):
                clips = compiler.slice_cliffhanger_clips(
                    master_mp4=master,
                    story_data={"story_title": "Test"},
                    clips_dir=clips_dir,
                    export_files=True,
                )
            self.assertGreaterEqual(len(clips), 2)
            self.assertIn("-c:v copy -c:a copy", clips[0]["ffmpeg_cmd"])
            for cmd in cmds:
                self.assertEqual(_flag_val(cmd, "-c:v"), "copy")
                self.assertEqual(_flag_val(cmd, "-c:a"), "copy")

            # Segment check supports both hevc and h264 matching codecs
            hevc_probe = json.dumps({
                "streams": [
                    {
                        "codec_type": "video", "codec_name": "hevc",
                        "width": 1920, "height": 1080, "pix_fmt": "yuv420p",
                        "r_frame_rate": "30/1", "time_base": "1/15360",
                    },
                    {
                        "codec_type": "audio", "codec_name": "aac",
                        "sample_rate": "48000", "channels": 2,
                    },
                ]
            })
            with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=hevc_probe)):
                self.assertTrue(compiler._can_stream_copy_segment(master, 1920, 1080, 30, codec="hevc"))
                self.assertFalse(compiler._can_stream_copy_segment(master, 1920, 1080, 30, codec="h264"))


if __name__ == "__main__":
    unittest.main()
