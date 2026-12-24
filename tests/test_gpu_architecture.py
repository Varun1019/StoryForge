"""Unit tests for StoryForge Always-GPU (RTX 3050 6 GB) & High-Throughput NV12 architecture."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image

from storyforge import cli, vram_guard
from storyforge.compiler import _can_stream_copy_segment
from storyforge.custom_watermark_cleaner import clean_images as clean_images_v2
from storyforge.gpu_compositor import GpuCompositor, rgb_to_nv12_bt709
from storyforge.vram_guard import (
    GpuGuardError,
    MIN_FREE_VRAM_MB,
    VIDEO_TRACK_TIMESCALE,
    apply_cpu_thread_caps,
    build_audio_encode_args,
    build_video_encode_args,
    clear_unload_history,
    get_unload_history,
    require_gpu,
    set_runtime_flags,
    unload_gpu_stage,
)


class TestGpuArchitecture(unittest.TestCase):
    def setUp(self) -> None:
        set_runtime_flags(allow_cpu=False, low_cpu=False, quality="high", render_batch=8)
        clear_unload_history()

    def tearDown(self) -> None:
        set_runtime_flags(allow_cpu=False, low_cpu=False, quality="high", render_batch=8)
        apply_cpu_thread_caps(low_cpu=False)
        clear_unload_history()

    def test_guard_aborts_when_cuda_unavailable(self):
        with patch.object(vram_guard, "check_cuda_available", return_value=False), \
             patch.object(vram_guard, "check_nvenc_available", return_value=True):
            with self.assertRaises(GpuGuardError) as ctx:
                require_gpu("render", allow_cpu=False)
            self.assertIn("CUDA", str(ctx.exception))
            self.assertIn("--allow-cpu", str(ctx.exception))

    def test_guard_aborts_when_nvenc_unavailable(self):
        with patch.object(vram_guard, "check_cuda_available", return_value=True), \
             patch.object(vram_guard, "check_nvenc_available", return_value=False):
            with self.assertRaises(GpuGuardError) as ctx:
                require_gpu("compile", allow_cpu=False)
            self.assertIn("h264_nvenc", str(ctx.exception))
            self.assertIn("--allow-cpu", str(ctx.exception))

    def test_guard_allows_cpu_when_explicitly_requested(self):
        with patch.object(vram_guard, "check_cuda_available", return_value=False), \
             patch.object(vram_guard, "check_nvenc_available", return_value=False):
            res = require_gpu("ingest", allow_cpu=True)
            self.assertEqual(res["mode"], "cpu")
            self.assertTrue(res["allow_cpu"])

    def test_guard_aborts_on_low_vram_and_lists_offender(self):
        fake_procs = [
            {
                "pid": "4242",
                "name": "/usr/local/bin/llama-server",
                "used_mb": "4100",
                "kill_cmd": "pkill -f llama-server",
            }
        ]
        with patch.object(vram_guard, "check_cuda_available", return_value=True), \
             patch.object(vram_guard, "check_nvenc_available", return_value=True), \
             patch.object(vram_guard, "query_free_vram_mb", return_value=(1500, 6144)), \
             patch.object(vram_guard, "list_gpu_processes", return_value=fake_procs):
            with self.assertRaises(GpuGuardError) as ctx:
                require_gpu("render", allow_cpu=False, min_free_vram_mb=MIN_FREE_VRAM_MB)
            msg = str(ctx.exception)
            self.assertIn("1500 MiB", msg)
            self.assertIn("llama-server", msg)
            self.assertIn("pkill -f llama-server", msg)

    def test_nvenc_encode_args_presets_bt709_timescale_and_no_libx264(self):
        expected = {
            "draft": ("p3", "30", "6M", "12M", "3"),
            "high": ("p5", "25", "6M", "12M", "3"),
            "max": ("p7", "21", "10M", "20M", "3"),
        }
        for quality, (preset, cq, maxrate, bufsize, bf) in expected.items():
            args = build_video_encode_args(quality=quality, fps=30, allow_cpu=False)
            self.assertIn("hevc_nvenc", args)
            self.assertNotIn("libx264", args)
            self.assertNotIn("libx265", args)
            self.assertEqual(args[args.index("-preset") + 1], preset)
            self.assertEqual(args[args.index("-cq") + 1], cq)
            self.assertEqual(args[args.index("-tune") + 1], "hq")
            self.assertEqual(args[args.index("-rc") + 1], "vbr")
            self.assertEqual(args[args.index("-b:v") + 1], "0")
            self.assertEqual(args[args.index("-maxrate") + 1], maxrate)
            self.assertEqual(args[args.index("-bufsize") + 1], bufsize)
            self.assertEqual(args[args.index("-bf") + 1], bf)
            self.assertEqual(args[args.index("-b_ref_mode") + 1], "middle")
            self.assertEqual(args[args.index("-rc-lookahead") + 1], "20")
            self.assertEqual(args[args.index("-g") + 1], "60")
            self.assertEqual(args[args.index("-spatial-aq") + 1], "1")
            self.assertNotIn("-temporal-aq", args)
            self.assertEqual(args[args.index("-tag:v") + 1], "hvc1")
            self.assertEqual(args[args.index("-pix_fmt") + 1], "yuv420p")
            self.assertEqual(args[args.index("-colorspace") + 1], "bt709")
            self.assertEqual(args[args.index("-color_primaries") + 1], "bt709")
            self.assertEqual(args[args.index("-color_trc") + 1], "bt709")
            self.assertEqual(args[args.index("-color_range") + 1], "tv")
            self.assertEqual(args[args.index("-video_track_timescale") + 1], str(VIDEO_TRACK_TIMESCALE))
            self.assertEqual(args[args.index("-movflags") + 1], "+faststart")
            self.assertEqual(args[args.index("-r") + 1], "30")

        # Default quality must be high (hevc_nvenc p5 / cq 25)
        default_args = build_video_encode_args()
        self.assertIn("hevc_nvenc", default_args)
        self.assertEqual(default_args[default_args.index("-preset") + 1], "p5")
        self.assertEqual(default_args[default_args.index("-cq") + 1], "25")

        # Explicit allow_cpu permits libx264
        cpu_args = build_video_encode_args(quality="high", fps=30, allow_cpu=True)
        self.assertIn("libx264", cpu_args)
        self.assertNotIn("hevc_nvenc", cpu_args)

        a_args = build_audio_encode_args()
        self.assertEqual(a_args, ["-c:a", "aac", "-b:a", "128k", "-ar", "48000", "-ac", "2"])

    def test_cpu_thread_caps_default_and_low_cpu(self):
        self.assertEqual(apply_cpu_thread_caps(low_cpu=False), 4)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS"):
            self.assertEqual(os.environ.get(k), "4")
        self.assertEqual(build_video_encode_args()[:2], ["-threads", "4"])

        self.assertEqual(apply_cpu_thread_caps(low_cpu=True), 2)
        for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TORCH_NUM_THREADS"):
            self.assertEqual(os.environ.get(k), "2")
        self.assertEqual(build_video_encode_args()[:2], ["-threads", "2"])

    def test_cli_main_applies_thread_caps_and_runtime_flags(self):
        with patch.object(sys, "argv", ["storyforge", "--low-cpu", "--quality", "max", "--render-batch", "4", "settings"]):
            with patch.object(cli, "cmd_settings") as mock_cmd:
                cli.main()
                mock_cmd.assert_called_once()
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "2")
        self.assertEqual(os.environ.get("TORCH_NUM_THREADS"), "2")
        flags = vram_guard.get_runtime_flags()
        self.assertEqual(flags["quality"], "max")
        self.assertTrue(flags["low_cpu"])
        self.assertEqual(flags["render_batch"], 4)

    def test_sequential_vram_unload_hooks_fire(self):
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        stages = ["watermark_lama", "voicestudio_tts", "faster_whisper", "depth_anything_v2", "gpu_compositor"]
        with patch.dict(sys.modules, {"torch": fake_torch}), \
             patch.object(vram_guard.gc, "collect") as mock_gc:
            for st in stages:
                unload_gpu_stage(st)
        self.assertEqual(get_unload_history(), stages)
        self.assertEqual(mock_gc.call_count, len(stages))
        self.assertEqual(fake_torch.cuda.empty_cache.call_count, len(stages))
        self.assertEqual(fake_torch.cuda.ipc_collect.call_count, len(stages))

    def test_cli_ingest_and_compile_call_gpu_guard(self):
        with patch("storyforge.vram_guard.require_gpu", side_effect=GpuGuardError("GPU blocked")) as mock_guard:
            with patch.object(sys, "argv", ["storyforge", "compile", "test_movie", "--parts", "p1"]):
                with self.assertRaises(SystemExit) as cm:
                    cli.main()
                self.assertEqual(cm.exception.code, 1)
            mock_guard.assert_called_once_with("compile", allow_cpu=False)

        with patch("storyforge.vram_guard.require_gpu", side_effect=GpuGuardError("GPU blocked")) as mock_guard:
            with patch.object(sys, "argv", ["storyforge", "ingest", "test_slug", "/tmp/does_not_matter.zip"]):
                with self.assertRaises(SystemExit) as cm:
                    cli.main()
                self.assertEqual(cm.exception.code, 1)
            mock_guard.assert_called_once_with("ingest", allow_cpu=False)

    def test_rgb_to_nv12_bt709_roundtrip_accuracy(self):
        # Solid primaries + skin tone + neutral grey + gradient
        samples = [
            (0.0, 0.0, 0.0),      # black -> Y=16, U=128, V=128
            (1.0, 1.0, 1.0),      # white -> Y=235, U=128, V=128
            (0.5, 0.5, 0.5),      # mid-grey
            (1.0, 0.0, 0.0),      # red
            (0.0, 1.0, 0.0),      # green
            (0.0, 0.0, 1.0),      # blue
            (0.95, 0.80, 0.65),   # warm skin / stickman cream
        ]
        h, w = 16, 16
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch = torch.zeros((len(samples), 3, h, w), dtype=torch.float32, device=device)
        for i, (r, g, b) in enumerate(samples):
            batch[i, 0] = r
            batch[i, 1] = g
            batch[i, 2] = b

        nv12 = rgb_to_nv12_bt709(batch)
        self.assertEqual(nv12.dtype, torch.uint8)
        self.assertEqual(tuple(nv12.shape), (len(samples), int(h * 1.5), w))

        nv12_np = nv12.cpu().numpy().astype(np.float32)
        for i, (r, g, b) in enumerate(samples):
            y = nv12_np[i, :h, :]
            uv = nv12_np[i, h:, :].reshape(h // 2, w // 2, 2)
            u = uv[:, :, 0]
            v = uv[:, :, 1]
            # Inverse BT.709 limited-range transform
            yn = (y - 16.0) / 219.0
            un = (np.repeat(np.repeat(u, 2, axis=0), 2, axis=1) - 128.0) / 224.0
            vn = (np.repeat(np.repeat(v, 2, axis=0), 2, axis=1) - 128.0) / 224.0
            rr = np.clip(yn + 1.5748 * vn, 0.0, 1.0)
            gg = np.clip(yn - 0.187324 * un - 0.468124 * vn, 0.0, 1.0)
            bb = np.clip(yn + 1.8556 * un, 0.0, 1.0)
            max_err = max(
                float(np.abs(rr - r).max()),
                float(np.abs(gg - g).max()),
                float(np.abs(bb - b).max()),
            )
            self.assertLess(max_err, 0.02, f"Sample {i} ({r},{g},{b}) round-trip max_err={max_err:.4f}")

        # Exact black/white TV range check
        self.assertEqual(int(nv12_np[0, 0, 0]), 16)
        self.assertEqual(int(nv12_np[1, 0, 0]), 235)

    def test_batched_compositor_non_multiple_frame_count_and_ffmpeg_error_propagation(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            img_p = work / "s1.png"
            Image.new("RGB", (640, 360), (40, 80, 120)).save(img_p)
            # 11 frames (11/30 s) with batch_size=4 -> batches of 4, 4, 3
            scenes = [{"image_path": str(img_p), "duration": 11.0 / 30.0, "camera_movement": "zoom_in_slow"}]
            out_mp4 = work / "out.mp4"
            comp = GpuCompositor(width=640, height=360, fps=30, quality="draft", allow_cpu=False, batch_size=4)
            try:
                res = comp.render_timeline_to_mp4(scenes=scenes, output_mp4=out_mp4, burn_subtitles=False)
                self.assertEqual(res["frames"], 11)
                self.assertEqual(res["pix_fmt_pipe"], "nv12")
                self.assertEqual(res["encoder"], "hevc_nvenc")
                self.assertTrue(out_mp4.is_file())
            finally:
                comp.unload()

            # Verify clean error propagation when FFmpeg exits immediately
            bad_proc = MagicMock()
            bad_proc.stdin = MagicMock()
            bad_proc.stdin.closed = False
            bad_proc.stdin.write.side_effect = BrokenPipeError("pipe closed")
            bad_proc.stderr = MagicMock()
            bad_proc.stderr.read.return_value = b"simulated nvenc failure"
            bad_proc.returncode = 1
            comp2 = GpuCompositor(width=320, height=180, fps=30, quality="draft", allow_cpu=False, batch_size=4)
            try:
                with patch.object(comp2, "_open_ffmpeg_pipe", return_value=bad_proc):
                    with self.assertRaises(RuntimeError) as ctx:
                        comp2.render_timeline_to_mp4(scenes=scenes, output_mp4=work / "bad.mp4", burn_subtitles=False)
                    self.assertIn("simulated nvenc failure", str(ctx.exception))
            finally:
                comp2.unload()

    def test_parallel_stage1_watermark_cleaning_deterministic_order(self):
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            raw_d = work / "raw"
            out_d = work / "clean"
            raw_d.mkdir()
            for i in range(1, 7):
                Image.new("RGB", (320, 180), (i * 25, 40, 80)).save(raw_d / f"{i:03d}.png")
            summary = clean_images_v2(str(raw_d), str(out_d), use_lama_fallback=False)
            self.assertEqual(summary["total"], 6)
            names = [Path(p).name for p in summary["files"]]
            self.assertEqual(names, [f"{i:03d}.png" for i in range(1, 7)])
            self.assertTrue((out_d / ".cleaned_ok").is_file())

    def test_compiler_stream_copy_timescale_check(self):
        import json
        ok_probe = json.dumps({
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "pix_fmt": "yuv420p",
                    "r_frame_rate": "30/1",
                    "time_base": "1/15360",
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "sample_rate": "48000",
                    "channels": 2,
                },
            ]
        })
        bad_probe = json.dumps({
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "h264",
                    "width": 1920,
                    "height": 1080,
                    "pix_fmt": "yuv420p",
                    "r_frame_rate": "30/1",
                    "time_base": "1/12800",
                }
            ]
        })
        with tempfile.NamedTemporaryFile(suffix=".mp4") as tf:
            with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=ok_probe)):
                self.assertTrue(_can_stream_copy_segment(Path(tf.name), 1920, 1080, 30))
                self.assertFalse(_can_stream_copy_segment(Path(tf.name), 1920, 1080, 30, trim_start_s=1.0))
            with patch("subprocess.run", return_value=MagicMock(returncode=0, stdout=bad_probe)):
                self.assertFalse(_can_stream_copy_segment(Path(tf.name), 1920, 1080, 30))


if __name__ == "__main__":
    unittest.main()
