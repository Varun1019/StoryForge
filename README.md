

<div align="center">

# StoryForge

**Local-first, GPU-accelerated automated storytelling video engine built for consumer 6 GB NVIDIA GPUs.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/CUDA%20%2F%20NVENC-RTX%203050%206GB%20Tuned-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/nvenc)
[![Triton](https://img.shields.io/badge/Triton-Fused%20NV12%20Kernels-EE4C2C)](https://github.com/triton-lang/triton)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20Windows-0078D6?logo=linux&logoColor=white)](https://www.kernel.org/)

https://github.com/user-attachments/assets/60fe574c-814a-4484-872d-66fa2c1bbbe9

</div>

---

## Why StoryForge?

- **Zero cloud rendering bills:** Synthesizes narration, aligns word-level captions, composites video, and encodes final MP4s entirely on your own machine.
- **No CPU encoding bottlenecks:** Fused PyTorch + Triton kernels render straight to packed BT.709 `NV12` on GPU and stream directly to hardware `hevc_nvenc` (with `h264_nvenc` fallback).
- **Consumer 6 GB VRAM friendly:** `vram_guard.py` enforces a 3.5 GB free-VRAM floor, auto-scales render batches from `8` down to `4` under pressure, and sequentially unloads models between stages.
- **Visually lossless, bandwidth-saving output:** Hardware `hevc_nvenc` (`hvc1`, `bt709`, `cq 25`) slashes file sizes by ~60% at `SSIM 0.9965` versus standard H.264 — ideal for fast uploads.
- **Clean deliverables every run:** `ffprobe`-gated post-render cleanup removes bulky intermediates automatically and keeps only production assets.

---

## Architecture

```mermaid
flowchart LR
    A["Script / Scene Bundle"] --> B["Local TTS + SHA-256 Beat Cache<br/>(narration.py)"]
    B --> C["Faster-Whisper Alignment<br/>& ASS Captions"]
    C --> D["Triton Fused NV12 BT.709 Compositor<br/>(gpu_compositor.py + gpu_kernels.py)"]
    D --> E["Direct NVENC Encode<br/>hevc_nvenc / h264_nvenc"]
    E --> F["ffprobe Gate + Strict Output Cleaner<br/>(output_cleaner.py)"]
```

Every heavy GPU stage is bracketed by `vram_guard.py` (`require_gpu` → execute → `unload_gpu_stage`), so TTS, Faster-Whisper, and the compositor never contend for VRAM on a 6 GB card.

---

## Real-World Benchmarks

Measured on an **RTX 3050 Laptop GPU (6 GB VRAM)**, ~2-minute 1080p30 reel:

| Metric | Standard H.264 | StoryForge HEVC (`hevc_nvenc`) | Delta |
| :--- | :---: | :---: | :---: |
| File size (~2 min, 1080p30) | `144.54 MB` | `57.52 MB` | **`-60.2%` smaller** |
| Encode time | — | `16s` | `cq 25`, `hvc1`, `bt709` |
| Quality (`SSIM` vs. H.264) | baseline | **`0.9965`** | Above `0.985` visually-lossless bar |
| Post-render intermediate clutter | ~1 GB+ retained | Cleared after `ffprobe` pass | Only 6 deliverables kept |

---

## Key Features

| Feature | Module | What It Does |
| :--- | :--- | :--- |
| **Fused Triton NV12 Compositor** | `gpu_compositor.py`, `gpu_kernels.py` | Batched `F.grid_sample` motion + GPU RGB→NV12 (BT.709) conversion, pinned host ring buffer (`ring_size=4`), async 3-stage pipe (`F_SETPIPE_SZ` 1 MB boost). |
| **Hardware NVENC Lock + Fallback** | `vram_guard.py` | Defaults to `hevc_nvenc` (`-tag:v hvc1`, `bt709`, `cq 25`). Switch cleanly to `h264_nvenc` via `--codec h264`, or bypass GPU lock with `--allow-cpu`. |
| **6 GB VRAM Safety Guard** | `vram_guard.py` | Checks `nvidia-smi` before GPU stages (3,584 MB floor), names offending GPU PIDs, caps CPU threads (`4` default, `2` with `--low-cpu`), and unloads stages cleanly. |
| **SHA-256 Beat-Level TTS Cache** | `narration.py` | Hashes normalized text, voice key, engine, and speed (24-char SHA-256 key) so re-renders skip unchanged narration beats automatically. |
| **Zero-Reencode Stream-Copy** | `compiler.py` | Uniform `15360` video timescale lets multi-part movie compiles and 45–90s cliffhanger clip exports run via `-c:v copy -c:a copy`. |
| **Standalone GPU Compressor** | `cli.py` (`compress`) | Re-encodes any MP4 with `hevc_nvenc`/`h264_nvenc`, optional `--cq` override, and `--in-place` replacement gated on `ffprobe`. |
| **`ffprobe`-Gated Output Cleaner** | `output_cleaner.py` | Whitelists only final deliverables and deletes `audio/`, `images/`, `temp/`, `story_script.json`, `subtitles.ass`, and `<tempdir>/sf_work_<slug>/` only after `ffprobe` verifies the MP4. |
| **Optional Integrations** | `voicestudio_client.py`, `flow_clean.py` | Works cleanly with local GPT-SoVITS / VoiceStudio TTS, Google Flow asset bundles, and optional external cleaners via env vars rather than hardcoded paths. |

---

## Prerequisites

| Requirement | Notes |
| :--- | :--- |
| **OS** | **Linux** (Triton CUDA kernels + `F_SETPIPE_SZ` pipe optimization) or **Windows 10/11** (automatic vectorized PyTorch CUDA fallback + NVENC) |
| **GPU** | NVIDIA GPU with NVENC support (tuned for 6 GB VRAM cards such as RTX 3050) |
| **Python** | `3.10+` |
| **FFmpeg / ffprobe** | Built with `hevc_nvenc` and `h264_nvenc` (`winget install Gyan.FFmpeg` on Windows) |
| **PyTorch + CUDA** | Matching your installed NVIDIA driver (Linux also installs Triton automatically) |
| **Optional TTS backends** | Local VoiceStudio (`VOICESTUDIO_DIR`), GPT-SoVITS (`GPTSOVITS_DIR`), Kokoro (`pip install kokoro`), or `edge-tts` |

Verify FFmpeg NVENC support before installing:

```bash
# Linux
ffmpeg -encoders | grep -E "hevc_nvenc|h264_nvenc"
```

```powershell
# Windows (PowerShell)
ffmpeg -encoders | Select-String -Pattern "hevc_nvenc|h264_nvenc"
```

---

## Quickstart

### Linux

```bash
git clone https://github.com/<your-username>/StoryForge.git
cd StoryForge
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
storyforge doctor
```

### Windows (PowerShell)

```powershell
winget install Gyan.FFmpeg
git clone https://github.com/<your-username>/StoryForge.git
cd StoryForge
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install -e .
storyforge doctor
```

> **GPU Backend Note:** Linux uses fused **Triton CUDA** kernels automatically. Windows 10/11 automatically falls back to vectorized **PyTorch CUDA** kernels with identical BT.709 TV-range NV12 math and hardware `hevc_nvenc`/`h264_nvenc` encoding (zero CPU encoding fallback).

### Run core workflows

**Ingest & render a scene bundle (16:9 `main` or 9:16 `shorts`):**

```bash
# Default HEVC (hevc_nvenc, cq 25, hvc1, bt709)
storyforge ingest demo_story /path/to/scene_bundle.zip --channel main

# Universal H.264 fallback (h264_nvenc) for platforms that prefer AVC
storyforge ingest demo_story /path/to/scene_bundle.zip --channel shorts --codec h264

# Low-thermal background mode (2 CPU threads, smaller render batch)
storyforge ingest demo_story /path/to/scene_bundle.zip --channel main --low-cpu --render-batch 4
```

**Compress any existing MP4 with NVENC:**

```bash
# Writes input_compact.mp4 using hevc_nvenc (default quality: high)
storyforge compress input.mp4

# Override codec, CQ, and replace in-place only after ffprobe passes
storyforge compress input.mp4 --codec h264 --cq 23 --in-place
```

**Preview or run strict post-render cleanup:**

```bash
storyforge clean-output demo_story --dry-run
storyforge clean-output demo_story
```

**Try the included sample script:**

```bash
storyforge adapt examples/sample_script.txt --title "Signal Zero" --genre "Sci-Fi"
```

---

## Clean Output Folder Structure

After `ffprobe` validates the final render, `output_cleaner.py` keeps **only** these 6 deliverables inside `output/<slug>/`:

```text
output/<slug>/
├── <slug>.mp4                 # Final NVENC-encoded video
├── raw_scenes/                # Original source scenes
├── scenes/                    # Cleaned scenes
├── flow_prompts.md            # Generated scene prompt manifest
├── publish_pack.md            # Titles, description, chapters & hashtags
└── thumbnail_recommended.jpg  # Single thumbnail (or thumbnail_cover.png)
```

*(A `clips/` directory is retained only when `--export-clips` is passed.)*

---

## Optional Local Voice Setup

Drop a clean, mono, 5–10 second `.wav` reference clip into `assets/voices/refs/` (see [assets/voices/refs/README.md](assets/voices/refs/README.md)) and register it:

```bash
storyforge voice-setup --add narrator=assets/voices/refs/narrator.wav
storyforge voice-list
storyforge voice-test --voice narrator
```

Optional environment variables:

| Variable | Purpose |
| :--- | :--- |
| `STORYFORGE_HOME` | Override settings directory (default: `~/.storyforge`) |
| `VOICESTUDIO_DIR` | Path to optional local VoiceStudio runtime |
| `GPTSOVITS_DIR` | Path to optional local GPT-SoVITS installation |
| `STORYFORGE_WHISPER_PYTHON` | Custom Python binary providing `faster-whisper` |
| `ELEVENLABS_API_KEY` | Optional ElevenLabs API key (set in `.env`) |

---

## Project Layout

```text
StoryForge/
├── assets/
│   ├── licenses.json             # Asset licensing registry
│   └── voices/
│       ├── profiles.json         # Portable voice profile definitions
│       └── refs/README.md        # Guide for adding local reference WAVs
├── examples/
│   └── sample_script.txt         # Original 30s sci-fi demo script
├── storyforge/                   # 50 Python modules
│   ├── cli.py                    # Unified CLI entrypoint & subcommands
│   ├── settings.py               # Channel presets (main, shorts, longform_30m, feelgood_15m)
│   ├── vram_guard.py             # GPU-only guard, VRAM floor, NVENC arg builder
│   ├── gpu_compositor.py         # Batched PyTorch CUDA compositor + NV12 pipe
│   ├── gpu_kernels.py            # Fused Triton NV12 rendering & overlay kernels
│   ├── narration.py              # TTS orchestration, SHA-256 beat cache, ASS timing
│   ├── compiler.py               # Stream-copy multi-part compiler & clip slicer
│   ├── output_cleaner.py         # ffprobe-gated strict output whitelist cleaner
│   ├── voice_prep.py             # Reference WAV prep & voice profile manager
│   ├── voicestudio_client.py     # Optional VoiceStudio HTTP client
│   └── wmclean.py / flow_clean.py# Optional image cleanup utilities
├── tests/                        # 23 unittest modules
├── .env.example
├── pyproject.toml
└── requirements.txt
```

---

## CLI Reference

| Command | Summary |
| :--- | :--- |
| `storyforge ingest <slug> <zip_paths...>` | Ingest scene archive/folder, synthesize narration, render, verify, and clean output |
| `storyforge compress <input_mp4>` | Standalone NVENC compressor (`hevc`/`h264`, `--cq`, `--in-place`) |
| `storyforge clean-output <slug>` | Strict `ffprobe`-gated cleanup (`--dry-run`, `--export-clips`) |
| `storyforge assemble --bundle <dir>` | Assemble/render an existing project bundle (alias: `render`) |
| `storyforge compile-movie` | Join multiple part bundles using stream-copy where compatible |
| `storyforge patch <slug> --beat N --image FILE` | Replace a single beat image and re-render |
| `storyforge adapt <script>` | Adapt a plain-text script into a structured project plan |
| `storyforge doctor` | Check FFmpeg, NVENC, CUDA, and optional tool availability |
| `storyforge settings` | View or update persistent defaults (`--set key=value`) |
| `storyforge voice-setup` / `voice-list` / `voice-test` / `voice-server` | Manage optional local voice profiles and server |

<details>
<summary><b>Advanced flags for <code>ingest</code>, <code>assemble</code>, and <code>compress</code></b></summary>

| Flag | Applies To | Description |
| :--- | :--- | :--- |
| `--channel {shorts_9_16,longform_30m,feelgood_15m,main,shorts}` | `ingest`, `assemble`, `run` | Select aspect ratio & packaging preset |
| `--tone {standard,feelgood}` | `ingest`, `assemble`, `run` | Packaging and story tone preset |
| `--aspect-ratio`, `-a {9:16,16:9}` | `ingest`, `assemble`, `run` | Override channel aspect ratio |
| `--quality {draft,high,max}` | `ingest`, `assemble`, `compress` | NVENC preset: `draft` (p3/cq30), `high` (p5/cq25 hevc or cq23 h264), `max` (p7) |
| `--codec {hevc,h264}` | `ingest`, `assemble`, `compress` | `hevc` (default `hevc_nvenc`, `hvc1`) or `h264` (`h264_nvenc`) |
| `--cq <int>` | `compress` | Explicit NVENC constant quality value |
| `--in-place` | `compress` | Replace input only after `ffprobe` validation passes |
| `--render-batch <int>` | `ingest`, `assemble` | CUDA compositor mini-batch size (default `8`; auto-scales to `4` if free VRAM < 3.0 GB) |
| `--low-cpu` | `ingest`, `assemble` | Cap CPU threads to `2` (default `4`) |
| `--allow-cpu` | `ingest`, `assemble` | Explicitly bypass GPU-only guard for CPU fallback |
| `--parallax {off,hero,all}` | `ingest`, `assemble` | 2.5D depth parallax mode (default `hero`) |
| `--tts-engine {gpt-sovits,omnivoice}` | `ingest`, `assemble` | Select TTS engine |
| `--auto-free-voicestudio` | `ingest`, `assemble` | Stop local TTS worker after synthesis if free VRAM < 3.5 GB |
| `--rust-cleaner <path>` | `ingest`, `patch` | Optional external Rust cleaner binary (disabled by default) |
| `--export-clips` | `ingest`, `clean-output` | Export and keep 45–90s cliffhanger clips in `clips/` |
| `--export-srt` | `ingest` | Export `.srt` subtitle file |
| `--keep-intermediates` | `ingest`, `assemble` | Skip strict post-render cleanup for debugging |
| `--keep-temp` | `ingest` | Keep `/tmp/sf_work_<slug>/` after render |
| `--dry-run` | `ingest`, `assemble`, `clean-output` | Validate without rendering or deleting |

</details>

---

## Troubleshooting FAQ

**`Free VRAM < 3.5 GB` abort before render?**
`vram_guard.py` stops early instead of OOM-crashing. Close GPU-heavy apps listed in the error message, pass `--auto-free-voicestudio` when using local TTS, or lower batch size with `--render-batch 4`.

**Web uploader rejects HEVC `.mp4`?**
Re-run with `--codec h264`, or transcode an existing file via:
```bash
storyforge compress output/demo_story/demo_story.mp4 --codec h264 --output output/demo_story/demo_story_h264.mp4
```

**`hevc_nvenc` / `h264_nvenc` not found?**
Confirm NVIDIA drivers are loaded (`nvidia-smi`) and your FFmpeg build includes NVENC (`ffmpeg -encoders | grep nvenc`). As a last resort, pass `--allow-cpu` to bypass the GPU guard.

**Local VoiceStudio / GPT-SoVITS not running?**
Voice backends are optional. Point `VOICESTUDIO_DIR` or `GPTSOVITS_DIR` to your local install, or install `kokoro` / `edge-tts` for an alternate local/CLI synthesizer.

---

## Running Tests

```bash
python3 -m unittest discover -s tests
```

---

## Contributing & License

Pull requests and issues are welcome. Keep changes scoped, preserve GPU-first behavior, and ensure `python3 -m unittest discover -s tests` passes before opening a PR.

Released under the [MIT License](LICENSE).
