"""Unit tests for StoryForge v4.3.1 strict post-render output cleaner."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from storyforge import output_cleaner
from storyforge.output_cleaner import OutputCleanupError, clean_project_output


def _ok_probe(frames: int = 300, duration: float = 10.0) -> MagicMock:
    payload = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "hevc",
                "width": 1920,
                "height": 1080,
                "r_frame_rate": "30/1",
                "nb_read_packets": str(frames),
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
            },
        ],
        "format": {"duration": str(duration)},
    }
    return MagicMock(returncode=0, stdout=json.dumps(payload), stderr="")


def _populate_junk_bundle(root: Path, slug: str = "demo", include_clips: bool = False) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # Allowed items
    (root / f"{slug}.mp4").write_bytes(b"v" * 2048)
    (root / "raw_scenes").mkdir()
    (root / "raw_scenes" / "scene_001.png").write_bytes(b"raw")
    (root / "scenes").mkdir()
    (root / "scenes" / "scene_001.png").write_bytes(b"clean")
    (root / "flow_prompts.md").write_text("# prompts\n", encoding="utf-8")
    (root / "publish_pack.md").write_text("# pack\n", encoding="utf-8")
    (root / "thumbnail_recommended.jpg").write_bytes(b"jpg")
    (root / "thumbnail_cover.png").write_bytes(b"png")  # secondary -> must be deleted

    # Junk folders
    for d in ("audio", "images", "raw_thumb", "temp", "temp_zip_extract"):
        p = root / d
        p.mkdir()
        (p / "junk.bin").write_bytes(b"x" * 1024)

    # Junk files
    for f in (
        "audio_edit_directive.md",
        "flow_agent_master_prompt.md",
        "flow_prompts.txt",
        "publishing_pack.txt",
        "story_script.json",
        "subtitles.ass",
        f"{slug}_compact.mp4",
        "draft.tmp",
        "old.bak",
    ):
        (root / f).write_bytes(b"j" * 128)

    if include_clips:
        cdir = root / "clips"
        cdir.mkdir()
        (cdir / "clip_01.mp4").write_bytes(b"c" * 512)
        (cdir / "clip_01_compact.mp4").write_bytes(b"dup")
        (cdir / "notes.txt").write_text("junk", encoding="utf-8")


class TestOutputCleaner(unittest.TestCase):
    def test_strict_whitelist_deletes_all_junk_and_scratch_dir(self):
        with tempfile.TemporaryDirectory() as td:
            work_root = Path(td) / "tmp"
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo", include_clips=False)
            scratch = work_root / "sf_work_demo"
            scratch.mkdir(parents=True)
            (scratch / "cache.wav").write_bytes(b"w" * 512)

            with patch("subprocess.run", return_value=_ok_probe()):
                res = clean_project_output(bundle, slug="demo", work_root=work_root)

            self.assertFalse(res["skipped"])
            remaining = sorted(p.name for p in bundle.iterdir())
            self.assertEqual(
                remaining,
                [
                    "demo.mp4",
                    "flow_prompts.md",
                    "publish_pack.md",
                    "raw_scenes",
                    "scenes",
                    "thumbnail_recommended.jpg",
                ],
            )
            self.assertFalse(scratch.exists())
            self.assertGreater(res["freed_bytes"], 0)

    def test_thumbnail_cover_kept_when_no_recommended_jpg(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo", include_clips=False)
            (bundle / "thumbnail_recommended.jpg").unlink()

            with patch("subprocess.run", return_value=_ok_probe()):
                clean_project_output(bundle, slug="demo", work_root=Path(td) / "tmp")

            self.assertTrue((bundle / "thumbnail_cover.png").is_file())
            self.assertFalse((bundle / "images").exists())

    def test_clips_preserved_only_when_present_and_junk_stripped(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo", include_clips=True)

            with patch("subprocess.run", return_value=_ok_probe()):
                clean_project_output(
                    bundle, slug="demo", export_clips=True, work_root=Path(td) / "tmp"
                )

            self.assertTrue((bundle / "clips").is_dir())
            self.assertEqual([p.name for p in (bundle / "clips").iterdir()], ["clip_01.mp4"])

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo", include_clips=True)

            with patch("subprocess.run", return_value=_ok_probe()):
                clean_project_output(
                    bundle, slug="demo", export_clips=False, work_root=Path(td) / "tmp"
                )

            self.assertFalse((bundle / "clips").exists())

    def test_aborts_if_mp4_missing_or_corrupt_or_frame_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo")
            (bundle / "demo.mp4").unlink()

            with self.assertRaises(OutputCleanupError):
                clean_project_output(bundle, slug="demo", work_root=Path(td) / "tmp")
            self.assertTrue((bundle / "audio").is_dir())  # untouched

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo")

            bad_probe = MagicMock(returncode=1, stdout="", stderr="moov atom not found")
            with patch("subprocess.run", return_value=bad_probe):
                with self.assertRaises(OutputCleanupError):
                    clean_project_output(bundle, slug="demo", work_root=Path(td) / "tmp")
            self.assertTrue((bundle / "temp").is_dir())  # untouched

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo")

            no_audio = MagicMock(
                returncode=0,
                stdout=json.dumps({
                    "streams": [{"codec_type": "video", "codec_name": "hevc", "nb_read_packets": "300"}],
                    "format": {"duration": "10.0"},
                }),
                stderr="",
            )
            with patch("subprocess.run", return_value=no_audio):
                with self.assertRaises(OutputCleanupError):
                    clean_project_output(bundle, slug="demo", work_root=Path(td) / "tmp")
            self.assertTrue((bundle / "story_script.json").is_file())

        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo")

            with patch("subprocess.run", return_value=_ok_probe(frames=299)):
                with self.assertRaises(OutputCleanupError):
                    clean_project_output(
                        bundle, slug="demo", expected_frames=300, work_root=Path(td) / "tmp"
                    )
            self.assertTrue((bundle / "images").is_dir())

    def test_keep_intermediates_and_dry_run_do_not_delete(self):
        with tempfile.TemporaryDirectory() as td:
            bundle = Path(td) / "demo"
            _populate_junk_bundle(bundle, slug="demo")
            before = sorted(p.name for p in bundle.iterdir())

            res = clean_project_output(bundle, slug="demo", keep_intermediates=True)
            self.assertTrue(res["skipped"])
            self.assertEqual(sorted(p.name for p in bundle.iterdir()), before)

            with patch("subprocess.run", return_value=_ok_probe()):
                dry = clean_project_output(
                    bundle, slug="demo", dry_run=True, work_root=Path(td) / "tmp"
                )
            self.assertTrue(dry["dry_run"])
            self.assertEqual(sorted(p.name for p in bundle.iterdir()), before)
            self.assertIn("audio/", dry["removed"])


if __name__ == "__main__":
    unittest.main()
