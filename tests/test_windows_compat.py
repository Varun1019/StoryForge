"""Cross-platform Windows 10/11 + Linux compatibility tests for StoryForge."""

from __future__ import annotations

import ast
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from storyforge.gpu_compositor import rgb_to_nv12_bt709
from storyforge.output_cleaner import _remove_entry
from storyforge.project_layout import ProjectLayout

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "storyforge"


class TestWindowsCompatibility(unittest.TestCase):
    def test_no_hardcoded_tmp_or_unguarded_triton_imports(self):
        tmp_rx = re.compile(r"""["']/tmp(?:/|["'])""")
        for py_file in sorted(PKG_DIR.glob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            self.assertIsNone(
                tmp_rx.search(src),
                f"Hardcoded /tmp path found in {py_file.name}",
            )
            tree = ast.parse(src, filename=str(py_file))
            for node in tree.body:
                # Top-level unguarded triton import is forbidden
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name == "triton" or alias.name.startswith("triton."),
                            f"Unguarded top-level triton import in {py_file.name}:{node.lineno}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module == "triton" or node.module.startswith("triton."),
                        f"Unguarded top-level triton import in {py_file.name}:{node.lineno}",
                    )

    def test_text_io_specifies_utf8_encoding(self):
        missing = []
        for py_file in sorted(PKG_DIR.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name = None
                if isinstance(node.func, ast.Name) and node.func.id == "open":
                    name = "open"
                elif isinstance(node.func, ast.Attribute) and node.func.attr in ("read_text", "write_text"):
                    name = node.func.attr
                if not name:
                    continue
                if name == "open":
                    mode = ""
                    if len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str):
                        mode = node.args[1].value
                    for kw in node.keywords:
                        if kw.arg == "mode" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            mode = kw.value.value
                    if "b" in mode:
                        continue
                if not any(kw.arg == "encoding" for kw in node.keywords):
                    missing.append(f"{py_file.name}:{node.lineno} ({name})")
        self.assertEqual(missing, [], f"Text I/O missing encoding=: {missing}")

    def test_project_layout_uses_tempfile_gettempdir(self):
        with tempfile.TemporaryDirectory() as td:
            custom_tmp = Path(td)
            with patch("storyforge.project_layout.tempfile.gettempdir", return_value=str(custom_tmp)):
                layout = ProjectLayout("demo_story", workspace_dir=custom_tmp)
                self.assertEqual(layout.work_root, custom_tmp.resolve())
                self.assertTrue(layout.work_dir.name.startswith("sf_work_"))

    def test_remove_entry_retries_on_permission_error(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "locked.txt"
            target.write_text("✓ utf-8 payload", encoding="utf-8")
            self.assertEqual(target.read_text(encoding="utf-8"), "✓ utf-8 payload")

            orig_unlink = Path.unlink
            attempts = {"n": 0}

            def flaky_unlink(self_path, *args, **kwargs):
                if self_path == target and attempts["n"] < 2:
                    attempts["n"] += 1
                    raise PermissionError("simulated Windows Explorer lock")
                return orig_unlink(self_path, *args, **kwargs)

            with patch.object(Path, "unlink", flaky_unlink):
                _remove_entry(target, retries=4, delay_s=0.01)

            self.assertFalse(target.exists())
            self.assertEqual(attempts["n"], 2)

    def test_rgb_to_nv12_pytorch_fallback_and_triton_parity(self):
        import torch
        from storyforge.gpu_compositor import GpuCompositor
        from storyforge.gpu_kernels import TRITON_AVAILABLE

        # 1. Verify GpuCompositor runs cleanly when Triton is mocked unavailable
        with patch("storyforge.gpu_compositor.TRITON_AVAILABLE", False):
            comp_pt = GpuCompositor(width=64, height=64, fps=30, allow_cpu=True)
            try:
                self.assertFalse(comp_pt._use_triton)
                expected_backend = "PyTorch CUDA" if comp_pt.is_cuda else "CPU"
                self.assertEqual(comp_pt.gpu_backend, expected_backend)
            finally:
                comp_pt.unload()

        # 2. Verify rgb_to_nv12_bt709 numerical parity vs Triton fused kernel on CUDA
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gen = torch.Generator(device="cpu").manual_seed(7)
        rgb_u8 = torch.randint(0, 256, (64, 64, 3), dtype=torch.uint8, generator=gen).to(device)
        rgb_f = rgb_u8.permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
        nv12_pt = rgb_to_nv12_bt709(rgb_f)
        self.assertEqual(nv12_pt.shape, (1, 96, 64))
        self.assertEqual(nv12_pt.dtype, torch.uint8)

        if torch.cuda.is_available() and TRITON_AVAILABLE:
            comp = GpuCompositor(width=64, height=64, fps=30, allow_cpu=True, use_fp16=False)
            try:
                src_dev = rgb_u8.contiguous()
                nv12_tr = comp._render_still_batch_triton(
                    src_u8_dev=src_dev,
                    depth_t=None,
                    cam_params=[(1.0, 0.0, 0.0)],
                    p_shifts=None,
                    parallax_vert=False,
                    grade=None,
                    atmos="none",
                    fx_names=[],
                    t_list=[0.0],
                    f_idxs=[0],
                    gt_list=[0.0],
                    dur_s=1.0,
                    trans_in=None,
                    trans_out=None,
                    flash_col="white",
                    beat_sprites=[],
                )
                max_diff = int((nv12_tr.to(torch.int16) - nv12_pt.to(torch.int16)).abs().max().item())
                self.assertLessEqual(max_diff, 1, f"Triton vs PyTorch NV12 max diff={max_diff} > 1")
            finally:
                comp.unload()


if __name__ == "__main__":
    unittest.main()
