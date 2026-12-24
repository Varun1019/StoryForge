"""Hard GPU-only execution guard, VRAM safety, CPU thread caps, and NVENC encode builder.

Enforces an Always-GPU (RTX 3050 6 GB) & Low-CPU architecture across StoryForge:
- Aborts loudly if CUDA or FFmpeg ``h264_nvenc`` is unavailable (unless ``--allow-cpu``).
- Queries ``nvidia-smi`` before GPU stages and aborts cleanly if free VRAM < 3.5 GB,
  listing offending GPU processes and commands to free them.
- Provides ``unload_gpu_stage()`` for strict sequential VRAM unloading between stages.
- Centralizes ``h264_nvenc`` encode flags and CPU thread caps (4 default, 2 with ``--low-cpu``).
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

MIN_FREE_VRAM_MB = 3584  # 3.5 GB safety floor for 6 GB RTX 3050
DEFAULT_CPU_THREADS = 4
LOW_CPU_THREADS = 2
DEFAULT_QUALITY = "high"
DEFAULT_CODEC = "hevc"
DEFAULT_AUDIO_BITRATE = "128k"
DEFAULT_RENDER_BATCH = 8
VIDEO_TRACK_TIMESCALE = 15360  # Uniform timescale for zero-CPU `-c copy` compiles

SUPPORTED_CODECS: Dict[str, str] = {
    "hevc": "hevc_nvenc",
    "h264": "h264_nvenc",
}

_CODEC_ALIASES: Dict[str, str] = {
    "hevc": "hevc",
    "h265": "hevc",
    "hevc_nvenc": "hevc",
    "h264": "h264",
    "avc": "h264",
    "h264_nvenc": "h264",
}

CODEC_PROFILES: Dict[str, Dict[str, Any]] = {
    "hevc": {
        "encoder": "hevc_nvenc",
        "tag_args": ["-tag:v", "hvc1"],
        "presets": {
            "draft": {"preset": "p3", "cq": "30", "maxrate": "6M", "bufsize": "12M", "bf": "3", "b_ref_mode": "middle", "lookahead": "20", "gop": "60", "spatial_aq": "1"},
            "high": {"preset": "p5", "cq": "25", "maxrate": "6M", "bufsize": "12M", "bf": "3", "b_ref_mode": "middle", "lookahead": "20", "gop": "60", "spatial_aq": "1"},
            "max": {"preset": "p7", "cq": "21", "maxrate": "10M", "bufsize": "20M", "bf": "3", "b_ref_mode": "middle", "lookahead": "20", "gop": "60", "spatial_aq": "1"},
        },
    },
    "h264": {
        "encoder": "h264_nvenc",
        "tag_args": [],
        "presets": {
            "draft": {"preset": "p3", "cq": "30", "maxrate": "8M", "bufsize": "16M", "bf": "3", "b_ref_mode": "middle", "lookahead": "20", "gop": "60", "spatial_aq": "1"},
            "high": {"preset": "p5", "cq": "23", "maxrate": "8M", "bufsize": "16M", "bf": "3", "b_ref_mode": "middle", "lookahead": "20", "gop": "60", "spatial_aq": "1"},
            "max": {"preset": "p7", "cq": "19", "maxrate": "12M", "bufsize": "24M", "bf": "3", "b_ref_mode": "middle", "lookahead": "20", "gop": "60", "spatial_aq": "1"},
        },
    },
}

_PROBED_DROPPED_FLAGS: Dict[str, List[str]] = {}
_PROBE_OPTIONAL_FLAGS: Tuple[str, ...] = ("-b_ref_mode", "-rc-lookahead", "-spatial-aq", "-bf", "-tune")

QUALITY_PRESETS: Dict[str, Dict[str, str]] = {
    "draft": {
        "preset": "p3",
        "cq": "30",
        "maxrate": "6M",
        "bufsize": "12M",
        "bf": "3",
        "aq": "1",
        "cpu_preset": "veryfast",
        "cpu_crf": "30",
    },
    "high": {
        "preset": "p5",
        "cq": "25",
        "maxrate": "6M",
        "bufsize": "12M",
        "bf": "3",
        "aq": "1",
        "cpu_preset": "medium",
        "cpu_crf": "25",
    },
    "max": {
        "preset": "p7",
        "cq": "21",
        "maxrate": "10M",
        "bufsize": "20M",
        "bf": "3",
        "aq": "1",
        "cpu_preset": "slow",
        "cpu_crf": "21",
    },
}

_QUALITY_ALIASES: Dict[str, str] = {
    "draft": "draft",
    "fast": "draft",
    "preview": "draft",
    "high": "high",
    "default": "high",
    "balanced": "high",
    "max": "max",
    "master": "max",
    "ultra": "max",
}

_RUNTIME_FLAGS: Dict[str, Any] = {
    "allow_cpu": False,
    "low_cpu": False,
    "quality": DEFAULT_QUALITY,
    "codec": DEFAULT_CODEC,
    "ffmpeg_threads": DEFAULT_CPU_THREADS,
    "render_batch": DEFAULT_RENDER_BATCH,
    "tts_engine": None,
    "auto_free_voicestudio": False,
}

_UNLOAD_HISTORY: List[str] = []
_UNLOAD_LISTENERS: List[Callable[[str], None]] = []


class GpuGuardError(RuntimeError):
    """Raised when strict GPU-only pre-flight checks fail without ``--allow-cpu``."""


def normalize_quality_preset(quality: Optional[str]) -> str:
    """Normalize quality preset name into ``draft``, ``high``, or ``max``."""
    key = str(quality or DEFAULT_QUALITY).strip().lower()
    return _QUALITY_ALIASES.get(key, DEFAULT_QUALITY)


def normalize_codec(codec: Optional[str]) -> str:
    """Normalize video codec to ``hevc`` or ``h264``; strictly reject ``libx264``/``libx265``."""
    if codec is None or str(codec).strip() == "":
        return DEFAULT_CODEC
    key = str(codec).strip().lower()
    if key in _CODEC_ALIASES:
        return _CODEC_ALIASES[key]
    raise ValueError(
        f"Forbidden or unsupported codec '{codec}'. "
        "StoryForge v4.3 allows only NVENC 'hevc' or 'h264' (libx264/libx265 strictly rejected)."
    )


def set_runtime_flags(
    allow_cpu: bool = False,
    low_cpu: bool = False,
    quality: str = DEFAULT_QUALITY,
    codec: Optional[str] = None,
    render_batch: Optional[int] = None,
    tts_engine: Optional[str] = None,
    auto_free_voicestudio: Optional[bool] = None,
) -> Dict[str, Any]:
    """Store process-wide GPU/CPU runtime flags configured by CLI or tests."""
    threads = LOW_CPU_THREADS if low_cpu else DEFAULT_CPU_THREADS
    _RUNTIME_FLAGS["allow_cpu"] = bool(allow_cpu)
    _RUNTIME_FLAGS["low_cpu"] = bool(low_cpu)
    _RUNTIME_FLAGS["quality"] = normalize_quality_preset(quality)
    if codec is not None:
        _RUNTIME_FLAGS["codec"] = normalize_codec(codec)
    _RUNTIME_FLAGS["ffmpeg_threads"] = threads
    if render_batch is not None:
        _RUNTIME_FLAGS["render_batch"] = max(1, int(render_batch))
    if tts_engine is not None:
        _RUNTIME_FLAGS["tts_engine"] = str(tts_engine).strip().lower()
    else:
        _RUNTIME_FLAGS["tts_engine"] = None
    if auto_free_voicestudio is not None:
        _RUNTIME_FLAGS["auto_free_voicestudio"] = bool(auto_free_voicestudio)
    os.environ["STORYFORGE_FFMPEG_THREADS"] = str(threads)
    return dict(_RUNTIME_FLAGS)


def get_runtime_flags() -> Dict[str, Any]:
    """Return a copy of the active runtime flags."""
    return dict(_RUNTIME_FLAGS)


def apply_cpu_thread_caps(low_cpu: bool = False) -> int:
    """Apply hard CPU thread caps across BLAS/OpenMP/PyTorch/FFmpeg env vars."""
    n = LOW_CPU_THREADS if low_cpu else DEFAULT_CPU_THREADS
    s = str(n)
    os.environ["OMP_NUM_THREADS"] = s
    os.environ["MKL_NUM_THREADS"] = s
    os.environ["OPENBLAS_NUM_THREADS"] = s
    os.environ["TORCH_NUM_THREADS"] = s
    os.environ["STORYFORGE_FFMPEG_THREADS"] = s
    _RUNTIME_FLAGS["low_cpu"] = bool(low_cpu)
    _RUNTIME_FLAGS["ffmpeg_threads"] = n
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].set_num_threads(n)
        except Exception:
            pass
    return n


def get_ffmpeg_threads(low_cpu: Optional[bool] = None) -> int:
    """Return FFmpeg ``-threads`` cap (2 in low-cpu mode, 4 default)."""
    if low_cpu is not None:
        return LOW_CPU_THREADS if low_cpu else DEFAULT_CPU_THREADS
    env_val = os.environ.get("STORYFORGE_FFMPEG_THREADS")
    if env_val and env_val.isdigit():
        return max(1, int(env_val))
    return int(_RUNTIME_FLAGS.get("ffmpeg_threads", DEFAULT_CPU_THREADS))


def check_cuda_available() -> bool:
    """Return True if PyTorch CUDA is available."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def check_nvenc_available(codec: Optional[str] = None) -> bool:
    """Return True if FFmpeg exposes NVENC hardware encoder (``hevc_nvenc``/``h264_nvenc``)."""
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode != 0:
            return False
        out = res.stdout or ""
        if codec is not None:
            enc = SUPPORTED_CODECS[normalize_codec(codec)]
            return enc in out
        return ("hevc_nvenc" in out) or ("h264_nvenc" in out)
    except Exception:
        return False


def _drop_flag_pair(flags: List[str], flag_name: str) -> List[str]:
    """Return a copy of ``flags`` omitting ``flag_name`` and its value token."""
    out: List[str] = []
    skip = False
    for tok in flags:
        if skip:
            skip = False
            continue
        if tok == flag_name:
            skip = True
            continue
        out.append(tok)
    return out


def probe_nvenc_flags(codec: Optional[str] = None, force: bool = False) -> List[str]:
    """Run a 1-second synthetic NVENC probe and auto-drop any single rejected flag.

    Returns the list of dropped flag names (empty when RTX 3050 accepts all flags).
    """
    import tempfile

    c_key = normalize_codec(codec or _RUNTIME_FLAGS.get("codec", DEFAULT_CODEC))
    encoder = SUPPORTED_CODECS[c_key]
    if not force and encoder in _PROBED_DROPPED_FLAGS:
        return list(_PROBED_DROPPED_FLAGS[encoder])

    spec = CODEC_PROFILES[c_key]["presets"]["high"]
    base_flags = [
        "-c:v", encoder,
        "-preset", spec["preset"],
        "-tune", "hq",
        "-rc", "vbr",
        "-cq", spec["cq"],
        "-b:v", "0",
        "-maxrate", spec["maxrate"],
        "-bufsize", spec["bufsize"],
        "-spatial-aq", spec["spatial_aq"],
        "-bf", spec["bf"],
        "-b_ref_mode", spec["b_ref_mode"],
        "-rc-lookahead", spec["lookahead"],
        "-g", spec["gop"],
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        *CODEC_PROFILES[c_key]["tag_args"],
        "-movflags", "+faststart",
    ]

    def _try_encode(test_flags: List[str]) -> bool:
        with tempfile.TemporaryDirectory() as td:
            out_path = os.path.join(td, "probe.mp4")
            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=1",
                *test_flags,
                out_path,
            ]
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
                return res.returncode == 0
            except Exception:
                return False

    dropped: List[str] = []
    if not _try_encode(base_flags):
        current = list(base_flags)
        for flag in _PROBE_OPTIONAL_FLAGS:
            candidate = _drop_flag_pair(current, flag)
            if _try_encode(candidate):
                dropped.append(flag)
                print(f"  [NVENC PROBE] {encoder}: auto-dropped unsupported flag '{flag}'")
                current = candidate
                break
        else:
            # Drop individually if multiple flags are rejected
            for flag in _PROBE_OPTIONAL_FLAGS:
                candidate = _drop_flag_pair(current, flag)
                if candidate != current:
                    if not _try_encode(_drop_flag_pair(base_flags, flag)):
                        continue
                    dropped.append(flag)
                    print(f"  [NVENC PROBE] {encoder}: auto-dropped unsupported flag '{flag}'")
                    current = candidate
            if not _try_encode(current):
                for flag in _PROBE_OPTIONAL_FLAGS:
                    if flag not in dropped:
                        current = _drop_flag_pair(current, flag)
                        dropped.append(flag)
                        print(f"  [NVENC PROBE] {encoder}: auto-dropped unsupported flag '{flag}'")
                        if _try_encode(current):
                            break

    _PROBED_DROPPED_FLAGS[encoder] = dropped
    return list(dropped)


def get_dropped_nvenc_flags(codec: Optional[str] = None) -> List[str]:
    """Return cached dropped NVENC flags for the requested codec."""
    c_key = normalize_codec(codec or _RUNTIME_FLAGS.get("codec", DEFAULT_CODEC))
    return list(_PROBED_DROPPED_FLAGS.get(SUPPORTED_CODECS[c_key], []))


def query_free_vram_mb() -> Tuple[Optional[int], Optional[int]]:
    """Query ``nvidia-smi`` for ``(free_mib, total_mib)`` on GPU 0."""
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                return int(float(parts[0])), int(float(parts[1]))
    except Exception:
        pass
    return None, None


def _suggest_kill_command(process_name: str, pid: str) -> str:
    low = process_name.lower()
    if "llama-server" in low or "llama" in low:
        return "pkill -f llama-server"
    if "voicestudio" in low or "voice_studio" in low or "omnivoice" in low:
        return "pkill -f VoiceStudio || kill " + pid
    return f"kill {pid}"


def list_gpu_processes() -> List[Dict[str, str]]:
    """List processes currently holding GPU VRAM with suggested free commands."""
    procs: List[Dict[str, str]] = []
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            for raw in res.stdout.strip().splitlines():
                parts = [p.strip() for p in raw.split(",")]
                if len(parts) >= 3 and parts[0].isdigit():
                    pid, name, mem = parts[0], parts[1], parts[2]
                    procs.append({
                        "pid": pid,
                        "name": name,
                        "used_mb": mem,
                        "kill_cmd": _suggest_kill_command(name, pid),
                    })
    except Exception:
        pass

    # Augment with llama-server / VoiceStudio check if nvidia-smi didn't list names clearly
    known_names = " ".join(p["name"].lower() for p in procs)
    for label, pattern, kill_cmd in (
        ("llama-server", "llama-server", "taskkill /F /IM llama-server.exe" if os.name == "nt" else "pkill -f llama-server"),
        ("VoiceStudio", "VoiceStudio", "taskkill /F /FI \"WINDOWTITLE eq VoiceStudio*\"" if os.name == "nt" else "pkill -f VoiceStudio"),
    ):
        if label.lower() in known_names:
            continue
        try:
            if os.name == "nt":
                chk = subprocess.run(
                    ["tasklist", "/FI", f"IMAGENAME eq {pattern}.exe", "/NH"],
                    capture_output=True, text=True, timeout=3,
                )
                if chk.returncode == 0 and pattern.lower() in chk.stdout.lower():
                    parts = chk.stdout.strip().splitlines()[0].split()
                    first_pid = parts[1] if len(parts) > 1 else "unknown"
                    procs.append({
                        "pid": first_pid,
                        "name": label,
                        "used_mb": "unknown",
                        "kill_cmd": kill_cmd,
                    })
            else:
                chk = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True, timeout=3)
                if chk.returncode == 0 and chk.stdout.strip():
                    first_pid = chk.stdout.strip().splitlines()[0].split()[0]
                    procs.append({
                        "pid": first_pid,
                        "name": label,
                        "used_mb": "unknown",
                        "kill_cmd": kill_cmd,
                    })
        except Exception:
            pass
    return procs


def format_vram_error(
    stage: str,
    free_mb: int,
    total_mb: Optional[int],
    min_free_vram_mb: int,
    procs: List[Dict[str, str]],
) -> str:
    """Format an actionable error listing offending GPU processes and kill commands."""
    total_str = f" / {total_mb} MiB" if total_mb is not None else ""
    lines = [
        f"[GPU GUARD] ABORTED before '{stage}': insufficient free VRAM "
        f"({free_mb} MiB{total_str} free; requires >= {min_free_vram_mb} MiB / "
        f"{min_free_vram_mb / 1024:.1f} GB)."
    ]
    if procs:
        lines.append("Offending GPU processes:")
        seen_cmds = set()
        for p in procs:
            lines.append(f"  - PID {p['pid']} ({p['name']}, {p['used_mb']} MiB)  ->  {p['kill_cmd']}")
            seen_cmds.add(p["kill_cmd"])
        lines.append("Free VRAM and retry, e.g.:")
        for cmd in sorted(seen_cmds):
            lines.append(f"  {cmd}")
    else:
        lines.append("Close other GPU apps (e.g. `pkill -f llama-server`) and retry.")
    return "\n".join(lines)


def require_gpu(
    stage: str = "pipeline",
    allow_cpu: Optional[bool] = None,
    min_free_vram_mb: int = MIN_FREE_VRAM_MB,
    check_vram: bool = True,
) -> Dict[str, Any]:
    """Enforce CUDA + NVENC availability and >= 3.5 GB free VRAM before a GPU stage.

    Raises ``GpuGuardError`` immediately if checks fail and ``allow_cpu`` is False.
    """
    use_cpu_fallback = _RUNTIME_FLAGS["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
    if use_cpu_fallback:
        print(f"  [!] --allow-cpu enabled for stage '{stage}'; GPU-only guard bypassed.")
        return {
            "mode": "cpu",
            "allow_cpu": True,
            "stage": stage,
            "cuda": check_cuda_available(),
            "nvenc": check_nvenc_available(),
            "free_vram_mb": None,
            "total_vram_mb": None,
        }

    cuda_ok = check_cuda_available()
    if not cuda_ok:
        raise GpuGuardError(
            f"[GPU GUARD] ABORTED before '{stage}': CUDA is NOT available in PyTorch "
            f"(torch.cuda.is_available() == False). Silent CPU fallback is forbidden. "
            f"Install CUDA PyTorch in .venv or pass --allow-cpu explicitly."
        )

    nvenc_ok = check_nvenc_available()
    if not nvenc_ok:
        raise GpuGuardError(
            f"[GPU GUARD] ABORTED before '{stage}': FFmpeg NVENC encoder ('hevc_nvenc' / 'h264_nvenc') is NOT available. "
            f"Silent CPU libx264/libx265 fallback is forbidden. "
            f"Check NVIDIA drivers/FFmpeg NVENC support or pass --allow-cpu explicitly."
        )

    free_mb: Optional[int] = None
    total_mb: Optional[int] = None
    if check_vram:
        free_mb, total_mb = query_free_vram_mb()
        if free_mb is not None and free_mb < min_free_vram_mb:
            procs = list_gpu_processes()
            raise GpuGuardError(format_vram_error(stage, free_mb, total_mb, min_free_vram_mb, procs))

    return {
        "mode": "gpu",
        "allow_cpu": False,
        "stage": stage,
        "cuda": True,
        "nvenc": True,
        "free_vram_mb": free_mb,
        "total_vram_mb": total_mb,
    }


def register_unload_listener(fn: Callable[[str], None]) -> None:
    """Register a callback invoked whenever ``unload_gpu_stage`` runs (useful for telemetry/tests)."""
    _UNLOAD_LISTENERS.append(fn)


def get_unload_history() -> List[str]:
    """Return names of stages unloaded via ``unload_gpu_stage`` in order."""
    return list(_UNLOAD_HISTORY)


def clear_unload_history() -> None:
    """Reset recorded unload history (for tests)."""
    _UNLOAD_HISTORY.clear()


def unload_gpu_stage(stage_name: str, *objects: Any) -> None:
    """Explicitly release references, collect garbage, and purge CUDA allocator/IPC caches."""
    # Drop local tuple references after deleting mutable attributes if any
    for obj in objects:
        if isinstance(obj, dict):
            obj.clear()
        elif isinstance(obj, list):
            obj.clear()
    del objects

    gc.collect()
    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception:
            pass

    _UNLOAD_HISTORY.append(stage_name)
    for listener in list(_UNLOAD_LISTENERS):
        try:
            listener(stage_name)
        except Exception:
            pass


def unload_tts_and_guard_vram(
    stage_name: str = "gpt_sovits_tts",
    unload_fn: Optional[Callable[[], Any]] = None,
    stop_workers_fn: Optional[Callable[[], Any]] = None,
    auto_free_voicestudio: Optional[bool] = None,
    allow_cpu: Optional[bool] = None,
    min_free_vram_mb: int = MIN_FREE_VRAM_MB,
    wait_timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Strict 6 GB RTX 3050 post-TTS VRAM handoff guard.

    1. Calls the TTS server's unload endpoint (if provided) and waits up to 5s for VRAM to drop.
    2. Checks free VRAM via ``nvidia-smi``.
    3. If free VRAM < 3.5 GB:
       - When ``auto_free_voicestudio`` is True, stops local TTS worker processes and re-checks.
       - Otherwise aborts with ``GpuGuardError`` instructing the user to unload or run
         ``pkill -f -i voicestudio`` — zero silent CPU fallback.
    """
    import time

    eff_allow_cpu = _RUNTIME_FLAGS["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
    eff_auto_free = (
        bool(_RUNTIME_FLAGS.get("auto_free_voicestudio", False))
        if auto_free_voicestudio is None
        else bool(auto_free_voicestudio)
    )

    if unload_fn is not None:
        try:
            unload_fn()
        except Exception:
            pass

    unload_gpu_stage(stage_name)

    if eff_allow_cpu:
        return {"ok": True, "mode": "cpu", "free_vram_mb": None, "auto_freed": False}

    def _wait_for_vram(timeout_s: float) -> Tuple[Optional[int], Optional[int]]:
        deadline = time.time() + max(0.0, timeout_s)
        free_mb, total_mb = query_free_vram_mb()
        while free_mb is not None and free_mb < min_free_vram_mb and time.time() < deadline:
            time.sleep(0.35)
            free_mb, total_mb = query_free_vram_mb()
        return free_mb, total_mb

    free_mb, total_mb = _wait_for_vram(wait_timeout_s)
    auto_freed = False

    if free_mb is not None and free_mb < min_free_vram_mb:
        if eff_auto_free:
            auto_freed = True
            if stop_workers_fn is not None:
                try:
                    stop_workers_fn()
                except Exception:
                    pass
            else:
                try:
                    from storyforge.voice_prep import stop_local_tts_workers
                    stop_local_tts_workers()
                except Exception:
                    pass
            free_mb, total_mb = _wait_for_vram(wait_timeout_s)

        if free_mb is not None and free_mb < min_free_vram_mb:
            total_str = f" / {total_mb} MiB" if total_mb is not None else ""
            raise GpuGuardError(
                f"[GPU GUARD] ABORTED after '{stage_name}': free VRAM is still {free_mb} MiB{total_str} "
                f"(< {min_free_vram_mb} MiB / {min_free_vram_mb / 1024:.1f} GB). "
                "Unload the TTS model in VoiceStudio or run `pkill -f -i voicestudio` "
                "(and `pkill -f api_v2.py` if GPT-SoVITS is running), then resume. "
                "Zero CPU fallback is enforced."
            )

    return {
        "ok": True,
        "mode": "gpu",
        "free_vram_mb": free_mb,
        "total_vram_mb": total_mb,
        "auto_freed": auto_freed,
    }


def build_video_encode_args(
    quality: Optional[str] = None,
    fps: int = 30,
    allow_cpu: Optional[bool] = None,
    ffmpeg_threads: Optional[int] = None,
    include_threads: bool = True,
    codec: Optional[str] = None,
    cq: Optional[int] = None,
    probe_flags: bool = False,
) -> List[str]:
    """Build standardized FFmpeg NVENC encode arguments (default ``hevc_nvenc``, fallback ``h264_nvenc``).

    Strictly rejects ``libx264``/``libx265`` via ``normalize_codec``.
    Only emits legacy CPU ``libx264`` when ``allow_cpu=True`` is explicitly passed.
    """
    use_cpu = _RUNTIME_FLAGS["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
    c_key = normalize_codec(codec if codec is not None else _RUNTIME_FLAGS.get("codec", DEFAULT_CODEC))
    q_key = normalize_quality_preset(quality or _RUNTIME_FLAGS.get("quality", DEFAULT_QUALITY))
    threads = int(ffmpeg_threads) if ffmpeg_threads is not None else get_ffmpeg_threads()

    args: List[str] = []
    if include_threads:
        args.extend(["-threads", str(threads)])

    if use_cpu:
        cpu_spec = QUALITY_PRESETS[q_key]
        eff_crf = str(int(cq)) if cq is not None else cpu_spec["cpu_crf"]
        args.extend([
            "-c:v", "libx264",
            "-preset", cpu_spec["cpu_preset"],
            "-crf", eff_crf,
            "-pix_fmt", "yuv420p",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            "-color_range", "tv",
            "-video_track_timescale", str(VIDEO_TRACK_TIMESCALE),
            "-movflags", "+faststart",
            "-r", str(int(fps)),
        ])
        return args

    profile = CODEC_PROFILES[c_key]
    encoder = profile["encoder"]
    spec = profile["presets"][q_key]
    eff_cq = str(int(cq)) if cq is not None else spec["cq"]

    if probe_flags:
        dropped = set(probe_nvenc_flags(c_key))
    else:
        dropped = set(_PROBED_DROPPED_FLAGS.get(encoder, ()))

    enc_args: List[str] = [
        "-c:v", encoder,
        "-preset", spec["preset"],
        "-tune", "hq",
        "-rc", "vbr",
        "-cq", eff_cq,
        "-b:v", "0",
        "-maxrate", spec["maxrate"],
        "-bufsize", spec["bufsize"],
        "-spatial-aq", spec["spatial_aq"],
        "-bf", spec["bf"],
        "-b_ref_mode", spec["b_ref_mode"],
        "-rc-lookahead", spec["lookahead"],
        "-g", spec["gop"],
    ]
    for flag in dropped:
        enc_args = _drop_flag_pair(enc_args, flag)

    args.extend(enc_args)
    args.extend([
        "-pix_fmt", "yuv420p",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-color_range", "tv",
        *profile["tag_args"],
        "-video_track_timescale", str(VIDEO_TRACK_TIMESCALE),
        "-movflags", "+faststart",
        "-r", str(int(fps)),
    ])
    return args


def build_audio_encode_args(
    bitrate: str = DEFAULT_AUDIO_BITRATE,
    sample_rate: int = 48000,
    channels: int = 2,
) -> List[str]:
    """Build consistent AAC audio encode arguments (default 48 kHz stereo 128k)."""
    return [
        "-c:a", "aac",
        "-b:a", str(bitrate),
        "-ar", str(int(sample_rate)),
        "-ac", str(int(channels)),
    ]
