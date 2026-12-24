"""Automated reference voice preparation, profile registry, and GPT-SoVITS HTTP client.

Prepares raw audio/video files into studio-ready 32 kHz mono 16-bit PCM WAV reference
clips (3.5s–10.0s, smart speech-window slicing aligned to pause boundaries), generates
exact reference transcripts using StoryForge's GPU Faster-Whisper (immediately unloading
VRAM before TTS), manages ``assets/voices/profiles.json``, and communicates with the
local GPT-SoVITS ``api_v2.py`` server (port 9880) used by VoiceStudio's ``gpt-sovits``
backend.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VOICES_DIR = PROJECT_ROOT / "assets" / "voices"
REFS_DIR = VOICES_DIR / "refs"
PROFILES_PATH = VOICES_DIR / "profiles.json"

DEFAULT_GPTSOVITS_URL = (
    os.environ.get("GPTSOVITS_BASE_URL")
    or os.environ.get("OMNIVOICE_GPTSOVITS_URL")
    or "http://127.0.0.1:9880"
)
DEFAULT_VOICESTUDIO_URL = os.environ.get("VOICESTUDIO_BASE_URL", "http://127.0.0.1:3900")
DEFAULT_GPTSOVITS_DIR = Path(os.environ.get("GPTSOVITS_DIR", str(Path.home() / "GPT-SoVITS")))

SUPPORTED_MEDIA_EXTS = {".wav", ".mp3", ".m4a", ".opus", ".ogg", ".flac", ".mp4", ".webm"}
TARGET_SAMPLE_RATE = 32000
MIN_REF_DURATION_S = 3.5
MAX_REF_DURATION_S = 10.0
TARGET_WINDOW_MIN_S = 6.0
TARGET_WINDOW_MAX_S = 9.0

DEFAULT_STABILITY_PARAMS: Dict[str, Any] = {
    "language": "en",
    "speed": 1.05,
    "temperature": 0.75,
    "top_p": 0.75,
    "top_k": 15,
}

VOICE_TEST_TEXT = (
    "Subject fourteen... floor ninety-five. Code: four nine one two. "
    "The heavy steel door clicked unlocked—and whatever you do, do not look behind that curtain."
)


def normalize_profile_name(name: str) -> str:
    """Convert a user-supplied voice name into a safe filesystem/CLI slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(name or "").strip().lower())
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    if not cleaned:
        raise ValueError(f"Invalid voice profile name: {name!r}")
    return cleaned


def get_audio_duration(file_path: Path | str) -> float:
    """Return audio duration in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def clean_reference_audio(input_path: Path | str, output_wav: Path | str) -> float:
    """Convert any audio/video file to clean mono 16-bit PCM WAV 32000 Hz.

    Applies gentle ``highpass=f=80``, trims leading/trailing dead silence, and runs
    ``loudnorm=I=-16:TP=-1.5:LRA=11``. Returns cleaned duration in seconds.
    """
    src = Path(input_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Reference source file not found: {src}")
    if src.suffix.lower() not in SUPPORTED_MEDIA_EXTS:
        raise ValueError(
            f"Unsupported reference format '{src.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_MEDIA_EXTS))}"
        )

    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    af_with_trim = (
        "highpass=f=80,"
        "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-42dB:detection=peak,"
        "areverse,"
        "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-42dB:detection=peak,"
        "areverse,"
        "loudnorm=I=-16:TP=-1.5:LRA=11"
    )
    af_fallback = "highpass=f=80,loudnorm=I=-16:TP=-1.5:LRA=11"

    for af in (af_with_trim, af_fallback):
        cmd = [
            "ffmpeg", "-y",
            "-i", str(src),
            "-vn",
            "-ac", "1",
            "-ar", str(TARGET_SAMPLE_RATE),
            "-c:a", "pcm_s16le",
            "-af", af,
            str(dst),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and dst.is_file() and dst.stat().st_size > 1000:
            dur = get_audio_duration(dst)
            if dur >= 0.5:
                return dur

    raise RuntimeError(f"FFmpeg failed to clean reference audio: {src}")


def detect_silence_intervals(
    wav_path: Path | str,
    noise_db: float = -35.0,
    min_duration_s: float = 0.22,
) -> List[Tuple[float, float]]:
    """Run FFmpeg ``silencedetect`` and return ``[(start_s, end_s), ...]`` intervals."""
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(wav_path),
        "-af", f"silencedetect=noise={noise_db:.1f}dB:d={min_duration_s:.2f}",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    log = (res.stderr or "") + "\n" + (res.stdout or "")

    intervals: List[Tuple[float, float]] = []
    cur_start: Optional[float] = None
    for line in log.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            cur_start = float(m_start.group(1))
            continue
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and cur_start is not None:
            end_s = float(m_end.group(1))
            if end_s > cur_start:
                intervals.append((cur_start, end_s))
            cur_start = None
    return intervals


def _silence_overlap(start_s: float, end_s: float, silences: List[Tuple[float, float]]) -> float:
    total = 0.0
    for s0, s1 in silences:
        lo = max(start_s, s0)
        hi = min(end_s, s1)
        if hi > lo:
            total += hi - lo
    return total


def _score_audio_window(
    samples: Any,
    sr: int,
    start_s: float,
    end_s: float,
    silences: List[Tuple[float, float]],
) -> float:
    """Score candidate reference window for continuous clean speech without clipping."""
    dur = end_s - start_s
    if dur <= 0:
        return -1e9

    sil_ratio = _silence_overlap(start_s, end_s, silences) / dur
    speech_ratio = max(0.0, 1.0 - sil_ratio)
    # Prefer sweet spot around 7.5s inside 6.0-9.0s
    dur_score = 1.0 - min(1.0, abs(dur - 7.5) / 2.5)
    # Penalize very start (often intro SFX/hook bed) lightly
    intro_penalty = 0.15 if start_s < 1.5 else 0.0

    # Penalize any single long internal pause (> 0.9s)
    max_inner_sil = 0.0
    for s0, s1 in silences:
        lo = max(start_s + 0.15, s0)
        hi = min(end_s - 0.15, s1)
        if hi > lo:
            max_inner_sil = max(max_inner_sil, hi - lo)
    pause_penalty = max(0.0, max_inner_sil - 0.8) * 0.4

    rms_score = 0.0
    clip_penalty = 0.0
    if samples is not None and sr > 0:
        import numpy as np

        i0 = max(0, int(start_s * sr))
        i1 = min(len(samples), int(end_s * sr))
        seg = samples[i0:i1]
        if len(seg) > 0:
            rms = float(np.sqrt(np.mean(seg * seg)))
            # Ideal normalized speech RMS sits around 0.08 - 0.22
            if 0.05 <= rms <= 0.28:
                rms_score = 0.4
            elif rms > 0.02:
                rms_score = 0.2
            else:
                rms_score = -0.5
            clip_frac = float(np.mean(np.abs(seg) >= 0.985))
            clip_penalty = clip_frac * 5.0

    return (speech_ratio * 2.0) + (dur_score * 0.6) + rms_score - intro_penalty - pause_penalty - clip_penalty


def _build_speech_boundaries(
    total_duration: float,
    silences: List[Tuple[float, float]],
) -> Tuple[List[float], List[float]]:
    """Return candidate speech start and end timestamps anchored on pause boundaries."""
    starts: List[float] = [0.0]
    ends: List[float] = [total_duration]
    for s0, s1 in silences:
        # Leave small 40ms breath cushion around pause cuts
        pad = 0.04
        if s0 > 0.2:
            ends.append(min(total_duration, s0 + pad))
        if s1 < total_duration - 0.2:
            starts.append(max(0.0, s1 - pad))
    return sorted(set(round(x, 3) for x in starts)), sorted(set(round(x, 3) for x in ends))


def select_best_speech_window(
    wav_path: Path | str,
    total_duration: float,
    target_min_s: float = TARGET_WINDOW_MIN_S,
    target_max_s: float = TARGET_WINDOW_MAX_S,
) -> Tuple[float, float]:
    """Select cleanest continuous ``6.0s–9.0s`` speech window aligned to pauses.

    Clips already within ``3.5s–10.0s`` are returned untouched as ``(0.0, total_duration)``.
    """
    if total_duration <= MAX_REF_DURATION_S:
        return 0.0, float(total_duration)

    samples = None
    sr = 0
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(wav_path), dtype="float32")
        samples = np.mean(data, axis=1) if data.ndim > 1 else data
    except Exception:
        samples = None
        sr = 0

    best_window: Optional[Tuple[float, float]] = None
    best_score = -1e9
    used_silences: List[Tuple[float, float]] = []

    for noise_db, min_sil in ((-35.0, 0.22), (-30.0, 0.18), (-26.0, 0.15)):
        silences = detect_silence_intervals(wav_path, noise_db=noise_db, min_duration_s=min_sil)
        if not used_silences:
            used_silences = silences
        starts, ends = _build_speech_boundaries(total_duration, silences)
        for st in starts:
            for en in ends:
                dur = en - st
                if dur < target_min_s or dur > target_max_s:
                    continue
                score = _score_audio_window(samples, sr, st, en, silences)
                if score > best_score:
                    best_score = score
                    best_window = (st, en)
        if best_window is not None:
            return best_window

    # Fallback: slide a 7.5s window across the clip and snap edges to lowest local energy
    win_len = min(7.5, max(target_min_s, total_duration * 0.5))
    step = 0.5
    t = 0.0
    while t + win_len <= total_duration:
        score = _score_audio_window(samples, sr, t, t + win_len, used_silences)
        if score > best_score:
            best_score = score
            best_window = (t, t + win_len)
        t += step

    if best_window is None:
        return 0.0, min(target_max_s, total_duration)

    st, en = best_window
    if samples is not None and sr > 0:
        import numpy as np

        def _snap_to_quiet(target_t: float, radius_s: float = 0.35) -> float:
            hop = max(1, int(0.02 * sr))
            lo = max(0, int((target_t - radius_s) * sr))
            hi = min(len(samples) - hop, int((target_t + radius_s) * sr))
            if hi <= lo:
                return target_t
            best_idx = int(target_t * sr)
            min_e = 1e9
            for idx in range(lo, hi, hop):
                seg = samples[idx:idx + hop]
                e = float(np.mean(seg * seg))
                if e < min_e:
                    min_e = e
                    best_idx = idx + hop // 2
            return round(best_idx / float(sr), 3)

        st_s = _snap_to_quiet(st)
        en_s = _snap_to_quiet(en)
        if MIN_REF_DURATION_S <= (en_s - st_s) <= MAX_REF_DURATION_S:
            return st_s, en_s

    return round(st, 3), round(en, 3)


def slice_audio_window(
    input_wav: Path | str,
    output_wav: Path | str,
    start_s: float,
    end_s: float,
) -> float:
    """Slice ``[start_s, end_s]`` cleanly into a mono 32 kHz 16-bit PCM WAV with gentle edge fades."""
    dur = max(0.1, float(end_s) - float(start_s))
    fade_out_st = max(0.0, dur - 0.015)
    dst = Path(output_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{max(0.0, start_s):.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(input_wav),
        "-ac", "1",
        "-ar", str(TARGET_SAMPLE_RATE),
        "-c:a", "pcm_s16le",
        "-af", f"afade=t=in:ss=0:d=0.012,afade=t=out:st={fade_out_st:.3f}:d=0.015,loudnorm=I=-16:TP=-1.5:LRA=11",
        str(dst),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return get_audio_duration(dst)


def find_existing_transcript(
    source_path: Path | str,
    voice_name: str,
    refs_dir: Path = REFS_DIR,
) -> Optional[Tuple[str, Path]]:
    """Return ``(text, path)`` if a matching ``.txt`` transcript already exists."""
    src = Path(source_path)
    candidates = [
        Path(refs_dir) / f"{voice_name}.txt",
        src.with_suffix(".txt"),
    ]
    for cand in candidates:
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8").strip()
            if txt:
                return re.sub(r"\s+", " ", txt), cand
    return None


def _get_whisper_python() -> Optional[str]:
    """Find a Python interpreter that can import ``faster_whisper``."""
    try:
        import faster_whisper  # type: ignore  # noqa: F401
        return sys.executable
    except ImportError:
        pass
    env_py = os.environ.get("STORYFORGE_WHISPER_PYTHON")
    vs_root = Path(os.environ.get("VOICESTUDIO_DIR", Path.home() / ".config" / "VoiceStudio" / "runtime" / "project"))
    for cand in (
        *([env_py] if env_py else []),
        str(vs_root / ".venv" / "bin" / "python"),
        str(Path.home() / ".local" / "share" / "pipx" / "venvs" / "faster-whisper" / "bin" / "python"),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _resolve_whisper_model_path(model_size: str) -> str:
    """Resolve ``large-v3-turbo`` to the cached local CTranslate2 snapshot if present."""
    if os.path.isdir(model_size):
        return model_size
    hub_candidates = [
        Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub",
    ]
    if model_size == "large-v3-turbo":
        for hub_dir in hub_candidates:
            for repo in (
                "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo",
                "models--deepdml--faster-whisper-large-v3-turbo-ct2",
            ):
                snap_root = hub_dir / repo / "snapshots"
                if snap_root.is_dir():
                    for snap in sorted(snap_root.iterdir()):
                        if (snap / "model.bin").is_file():
                            return str(snap)
    return model_size


def transcribe_reference_audio(
    wav_path: Path | str,
    model_size: str = "large-v3-turbo",
    language: str = "en",
    allow_cpu: bool = False,
) -> str:
    """Transcribe reference WAV using GPU Faster-Whisper and immediately unload VRAM."""
    from storyforge.vram_guard import require_gpu, unload_gpu_stage

    require_gpu("faster_whisper", allow_cpu=allow_cpu, check_vram=not allow_cpu)
    whisper_py = _get_whisper_python()
    if not whisper_py:
        raise RuntimeError(
            "faster-whisper is required for reference voice transcription, but no capable Python was found."
        )

    resolved_model = _resolve_whisper_model_path(model_size)
    device = "cpu" if allow_cpu else "cuda"

    # Ensure CUDA 12 cuBLAS/cuDNN runtime libs are discoverable when StoryForge .venv uses CUDA 13 torch
    sub_env = os.environ.copy()
    sub_env.setdefault("HF_HUB_OFFLINE", "1")
    extra_lib_dirs: List[str] = []
    vs_root = Path(os.environ.get("VOICESTUDIO_DIR", Path.home() / ".config" / "VoiceStudio" / "runtime" / "project"))
    vs_site = vs_root / ".venv" / "lib"
    if vs_site.is_dir():
        for lib_dir in sorted(vs_site.glob("python*/site-packages/nvidia/*/lib")):
            if lib_dir.is_dir():
                extra_lib_dirs.append(str(lib_dir))
    if extra_lib_dirs:
        cur_ld = sub_env.get("LD_LIBRARY_PATH", "")
        sub_env["LD_LIBRARY_PATH"] = ":".join(extra_lib_dirs + ([cur_ld] if cur_ld else []))

    script = (
        "import sys, gc, json\n"
        "from faster_whisper import WhisperModel\n"
        "wav_path, model_size, device, lang = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]\n"
        "model = None\n"
        "parts = []\n"
        "try:\n"
        "    model = WhisperModel(model_size, device=device, compute_type='int8', local_files_only=True)\n"
        "    segments, _ = model.transcribe(wav_path, language=lang, vad_filter=True, beam_size=5)\n"
        "    for seg in segments:\n"
        "        t = (seg.text or '').strip()\n"
        "        if t:\n"
        "            parts.append(t)\n"
        "finally:\n"
        "    del model\n"
        "    gc.collect()\n"
        "    try:\n"
        "        import torch\n"
        "        if torch.cuda.is_available():\n"
        "            torch.cuda.empty_cache()\n"
        "            if hasattr(torch.cuda, 'ipc_collect'):\n"
        "                torch.cuda.ipc_collect()\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps({'text': ' '.join(parts)}))\n"
    )
    try:
        res = subprocess.run(
            [whisper_py, "-c", script, str(wav_path), resolved_model, device, language],
            env=sub_env,
            capture_output=True,
            text=True,
            check=True,
            timeout=300,
        )
        raw_out = (res.stdout or "").strip().splitlines()
        payload = json.loads(raw_out[-1]) if raw_out else {"text": ""}
        text = re.sub(r"\s+", " ", str(payload.get("text") or "")).strip()
        return text
    except subprocess.CalledProcessError as exc:
        stderr_tail = (exc.stderr or "")[-500:]
        raise RuntimeError(
            f"Faster-Whisper ({model_size}, {device}, int8) failed on {wav_path}: {stderr_tail}"
        ) from exc
    finally:
        unload_gpu_stage("faster_whisper")


def default_omnivoice_fallback() -> Dict[str, Any]:
    """Return fallback OmniVoice profile entry for ``assets/voices/profiles.json``."""
    return {
        "engine": "omnivoice",
        "model": "omnivoice",
        "voice_id": "6f7af622",
        "ref_audio": "",
        "ref_text_path": "",
        "ref_text": "",
        "language": "en",
        "speed": 0.90,
        "temperature": 0.75,
        "top_p": 0.75,
        "top_k": 15,
    }


def load_voice_profiles(profiles_path: Path | str = PROFILES_PATH) -> Dict[str, Any]:
    """Load ``assets/voices/profiles.json`` returning a normalized registry dict."""
    path = Path(profiles_path)
    if not path.is_file():
        return {"default_voice": None, "profiles": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"default_voice": None, "profiles": {}}
    if not isinstance(data, dict):
        return {"default_voice": None, "profiles": {}}
    if "profiles" not in data or not isinstance(data["profiles"], dict):
        return {"default_voice": None, "profiles": {}}
    return data


def save_voice_profiles(registry: Dict[str, Any], profiles_path: Path | str = PROFILES_PATH) -> Path:
    """Persist ``assets/voices/profiles.json`` atomically with readable formatting."""
    path = Path(profiles_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def resolve_voice_profile(
    voice_name: Optional[str] = None,
    profiles_path: Path | str = PROFILES_PATH,
    engine_filter: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Resolve a profile dict (with ``name`` injected) from ``profiles.json``.

    Accepts exact names, space/underscore-normalized slugs, or ``None``/``"default"``
    to resolve ``default_voice``.
    """
    registry = load_voice_profiles(profiles_path)
    profiles = registry.get("profiles") or {}
    if not profiles:
        return None

    target_key: Optional[str] = None
    raw = str(voice_name or "").strip()
    if not raw or raw.lower() in ("default", "permanent"):
        dv = registry.get("default_voice")
        if dv and dv in profiles:
            target_key = dv
    elif raw in profiles:
        target_key = raw
    else:
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", raw.lower()).strip("_-")
        for key in profiles:
            if key.lower() == raw.lower() or key.lower() == slug:
                target_key = key
                break
        if target_key is None:
            for key, prof in profiles.items():
                if isinstance(prof, dict) and str(prof.get("voice_id") or "").lower() == raw.lower():
                    target_key = key
                    break

    if target_key is None:
        return None

    entry = dict(profiles[target_key])
    entry.setdefault("name", target_key)
    if engine_filter and str(entry.get("engine") or "").lower() != engine_filter.lower():
        return None
    return entry


def has_active_gpt_sovits_profile(profiles_path: Path | str = PROFILES_PATH) -> bool:
    """Return True if ``profiles.json`` has at least one usable ``gpt-sovits`` profile."""
    registry = load_voice_profiles(profiles_path)
    profiles = registry.get("profiles") or {}
    for prof in profiles.values():
        if not isinstance(prof, dict):
            continue
        if str(prof.get("engine") or "").lower() != "gpt-sovits":
            continue
        ref_audio = str(prof.get("ref_audio") or "").strip()
        if ref_audio and Path(ref_audio).is_file():
            return True
    return False


def get_default_gpt_sovits_voice_name(profiles_path: Path | str = PROFILES_PATH) -> Optional[str]:
    """Return ``default_voice`` if it points to a valid ``gpt-sovits`` profile."""
    registry = load_voice_profiles(profiles_path)
    dv = registry.get("default_voice")
    if dv:
        prof = resolve_voice_profile(dv, profiles_path=profiles_path, engine_filter="gpt-sovits")
        if prof and prof.get("ref_audio") and Path(str(prof["ref_audio"])).is_file():
            return str(prof["name"])
    for name, raw in (registry.get("profiles") or {}).items():
        if (
            isinstance(raw, dict)
            and str(raw.get("engine") or "").lower() == "gpt-sovits"
            and raw.get("ref_audio")
            and Path(str(raw["ref_audio"])).is_file()
        ):
            return name
    return None


class GPTSoVITSClient:
    """HTTP client for local GPT-SoVITS ``api_v2.py`` server (default port 9880)."""

    def __init__(
        self,
        base_url: str = DEFAULT_GPTSOVITS_URL,
        gpt_sovits_dir: Path | str = DEFAULT_GPTSOVITS_DIR,
    ):
        self.base_url = base_url.rstrip("/")
        self.gpt_sovits_dir = Path(gpt_sovits_dir)
        self._started_by_us = False

    def is_available(self, timeout: float = 2.0) -> bool:
        """Check if GPT-SoVITS ``api_v2.py`` answers ``GET /tts`` with 200/400/405 (rejecting 404)."""
        probe_url = f"{self.base_url}/tts?text=&text_lang=en&prompt_lang=en"
        req = urllib.request.Request(probe_url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status in (200, 400, 405)
        except urllib.error.HTTPError as exc:
            return exc.code in (400, 405)
        except Exception:
            return False

    def probe_endpoints(self, timeout: float = 3.0) -> Dict[str, Any]:
        """Probe ``/openapi.json`` on GPT-SoVITS server and report discovered routes."""
        info: Dict[str, Any] = {"base_url": self.base_url, "reachable": False, "routes": []}
        try:
            req = urllib.request.Request(f"{self.base_url}/openapi.json", method="GET")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                spec = json.loads(resp.read().decode("utf-8"))
                info["reachable"] = True
                info["routes"] = sorted((spec.get("paths") or {}).keys())
                info["title"] = (spec.get("info") or {}).get("title")
        except Exception as exc:
            info["error"] = str(exc)
        return info

    def ensure_running(self, max_wait_s: float = 90.0) -> bool:
        """Start local GPT-SoVITS ``api_v2.py`` server if offline and wait until ready."""
        if self.is_available(timeout=1.5):
            return True

        venv_py = self.gpt_sovits_dir / "venv" / "bin" / "python"
        api_script = self.gpt_sovits_dir / "api_v2.py"
        if not (venv_py.is_file() and api_script.is_file()):
            return False

        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = str(parsed.port or 9880)

        env = os.environ.copy()
        env.setdefault("PYTHONUNBUFFERED", "1")
        cmd = [str(venv_py), str(api_script), "-a", host, "-p", port]
        popen_kwargs: Dict[str, Any] = {
            "cwd": str(self.gpt_sovits_dir),
            "env": env,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if os.name == "nt":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True
        try:
            subprocess.Popen(cmd, **popen_kwargs)
            self._started_by_us = True
        except Exception:
            return False

        deadline = time.time() + max_wait_s
        while time.time() < deadline:
            if self.is_available(timeout=1.5):
                return True
            time.sleep(1.0)
        return False

    def shutdown_if_started(self, timeout: float = 5.0) -> bool:
        """Stop ``api_v2.py`` only if this client instance started it, and reset flag."""
        if not self._started_by_us:
            return True
        try:
            stopped = self.unload_model(timeout=timeout)
            if not stopped:
                stopped = self.force_stop_workers(timeout=4.0)
            return stopped
        finally:
            self._started_by_us = False

    def synthesize(
        self,
        text: str,
        output_path: Path | str,
        ref_audio_path: Path | str,
        prompt_text: str,
        language: str = "en",
        speed: float = 1.05,
        temperature: float = 0.75,
        top_p: float = 0.75,
        top_k: int = 15,
        seed: int = -1,
        repetition_penalty: float = 1.35,
        timeout: float = 180.0,
    ) -> float:
        """Synthesize text using GPT-SoVITS ``POST /tts`` and return WAV duration in seconds."""
        if not self.is_available(timeout=1.5):
            if not self.ensure_running():
                raise RuntimeError(
                    f"GPT-SoVITS server not reachable at {self.base_url}. "
                    "Start it with: systemctl --user start gptsovits.service "
                    "or cd ~/GPT-SoVITS && venv/bin/python api_v2.py -a 127.0.0.1 -p 9880"
                )

        ref_path = str(Path(ref_audio_path).expanduser().resolve())
        lang = str(language or "en").lower()
        body: Dict[str, Any] = {
            "text": text,
            "text_lang": lang,
            "ref_audio_path": ref_path,
            "prompt_text": prompt_text or "",
            "prompt_lang": lang,
            "top_k": int(top_k),
            "top_p": float(top_p),
            "temperature": float(temperature),
            "text_split_method": "cut0",
            "batch_size": 1,
            "split_bucket": False,
            "speed_factor": float(speed),
            "fragment_interval": 0.25,
            "seed": int(seed),
            "media_type": "wav",
            "streaming_mode": False,
            "parallel_infer": True,
            "use_cuda_graph": False,
            "repetition_penalty": float(repetition_penalty),
        }

        req = urllib.request.Request(
            f"{self.base_url}/tts",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                audio_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"GPT-SoVITS /tts failed (HTTP {exc.code}): {err_body}") from exc

        if not audio_bytes or len(audio_bytes) < 100:
            raise RuntimeError("GPT-SoVITS /tts returned empty audio payload.")
        out_path.write_bytes(audio_bytes)
        return get_audio_duration(out_path)

    def unload_model(self, timeout: float = 5.0) -> bool:
        """Ask GPT-SoVITS ``api_v2.py`` to exit cleanly via ``/control?command=exit``."""
        if not self.is_available(timeout=1.0):
            return True
        try:
            req = urllib.request.Request(f"{self.base_url}/control?command=exit", method="GET")
            urllib.request.urlopen(req, timeout=2.0).close()
        except Exception:
            # Connection drop is expected when api_v2 exits immediately on SIGTERM.
            pass
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.is_available(timeout=0.5):
                return True
            time.sleep(0.35)
        return not self.is_available(timeout=0.5)

    def force_stop_workers(self, timeout: float = 4.0) -> bool:
        """Terminate local GPT-SoVITS ``api_v2.py`` and VoiceStudio worker processes."""
        stop_local_tts_workers(timeout=timeout)
        return not self.is_available(timeout=0.5)


def stop_local_tts_workers(timeout: float = 4.0) -> List[int]:
    """Terminate local GPT-SoVITS (``api_v2.py``) and VoiceStudio processes to free VRAM."""
    pids = set()
    my_pid = os.getpid()
    for port in (9880, 3900):
        try:
            out = subprocess.check_output(["lsof", "-ti", f":{port}"], text=True, stderr=subprocess.DEVNULL)
            for tok in out.strip().split():
                if tok.isdigit() and int(tok) != my_pid:
                    pids.add(int(tok))
        except Exception:
            pass
    try:
        out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            low = line.lower()
            if (
                ("api_v2.py" in low or "voicestudio" in low or "voice_studio" in low)
                and "grep" not in low
                and "unittest" not in low
            ):
                parts = line.strip().split()
                if parts and parts[0].isdigit() and int(parts[0]) != my_pid:
                    pids.add(int(parts[0]))
    except Exception:
        pass

    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

    deadline = time.time() + timeout
    while time.time() < deadline:
        alive = []
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.append(pid)
            except OSError:
                pass
        if not alive:
            break
        time.sleep(0.25)

    force_sig = getattr(signal, "SIGKILL", signal.SIGTERM)
    for pid in pids:
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
            else:
                os.kill(pid, force_sig)
        except OSError:
            pass
    return sorted(pids)


def _try_register_with_voicestudio(
    profile_name: str,
    ref_wav: Path,
    ref_text: str,
    base_url: str = DEFAULT_VOICESTUDIO_URL,
) -> Optional[str]:
    """If VoiceStudio (:3900) is live and exposes a profile registration endpoint, cache its voice_id."""
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/profiles", method="GET")
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            existing = json.loads(resp.read().decode("utf-8"))
        if isinstance(existing, list):
            for p in existing:
                if str(p.get("name") or "").strip().lower() == profile_name.lower() and p.get("id"):
                    return str(p["id"])
    except Exception:
        return None
    return None


def prepare_voice(
    name: str,
    source_path: Path | str,
    refs_dir: Path = REFS_DIR,
    profiles_path: Path = PROFILES_PATH,
    make_default: bool = False,
    register: bool = True,
    allow_cpu: bool = False,
    language: str = "en",
) -> Dict[str, Any]:
    """End-to-end automated prep for one GPT-SoVITS reference voice.

    1. Converts/cleans audio to mono 16-bit PCM WAV 32000 Hz (highpass=80, loudnorm -16 LUFS).
    2. Guards duration to 3.5s–10.0s, slicing the cleanest pause-aligned 6.0s–9.0s window if longer.
    3. Saves to ``assets/voices/refs/<slug>.wav`` and exact transcript to ``<slug>.txt``
       (reusing existing ``.txt`` or transcribing with GPU Faster-Whisper and immediately unloading).
    4. Updates ``assets/voices/profiles.json`` and optionally caches any VoiceStudio ``voice_id``.
    """
    slug = normalize_profile_name(name)
    src = Path(source_path).expanduser().resolve()
    refs_dir = Path(refs_dir)
    refs_dir.mkdir(parents=True, exist_ok=True)
    profiles_path = Path(profiles_path)

    tmp_clean = refs_dir / f".{slug}.clean_tmp.wav"
    final_wav = refs_dir / f"{slug}.wav"
    final_txt = refs_dir / f"{slug}.txt"

    raw_dur = clean_reference_audio(src, tmp_clean)
    try:
        if raw_dur > MAX_REF_DURATION_S:
            st, en = select_best_speech_window(tmp_clean, raw_dur)
            final_dur = slice_audio_window(tmp_clean, final_wav, st, en)
            window_info = {"sliced": True, "start_s": round(st, 3), "end_s": round(en, 3), "source_duration_s": round(raw_dur, 3)}
        else:
            shutil.move(str(tmp_clean), str(final_wav))
            final_dur = raw_dur
            window_info = {"sliced": False, "start_s": 0.0, "end_s": round(raw_dur, 3), "source_duration_s": round(raw_dur, 3)}
    finally:
        if tmp_clean.exists():
            try:
                tmp_clean.unlink()
            except OSError:
                pass

    existing = find_existing_transcript(src, slug, refs_dir=refs_dir)
    if existing is not None:
        ref_text, _ = existing
        transcript_source = "existing"
    else:
        ref_text = transcribe_reference_audio(final_wav, language=language, allow_cpu=allow_cpu)
        transcript_source = "faster_whisper"
    final_txt.write_text(ref_text + "\n", encoding="utf-8")

    registry = load_voice_profiles(profiles_path)
    profiles = registry.setdefault("profiles", {})
    prev_entry = profiles.get(slug) if isinstance(profiles.get(slug), dict) else {}

    voice_id = prev_entry.get("voice_id") or f"gptsovits:{slug}"
    if register:
        vs_id = _try_register_with_voicestudio(slug, final_wav, ref_text)
        if vs_id:
            voice_id = vs_id

    entry: Dict[str, Any] = {
        "engine": "gpt-sovits",
        "model": "gpt-sovits-v2",
        "voice_id": voice_id,
        "ref_audio": str(final_wav.resolve()),
        "ref_text_path": str(final_txt.resolve()),
        "ref_text": ref_text,
        "language": language,
        "speed": float(DEFAULT_STABILITY_PARAMS["speed"]),
        "temperature": float(DEFAULT_STABILITY_PARAMS["temperature"]),
        "top_p": float(DEFAULT_STABILITY_PARAMS["top_p"]),
        "top_k": int(DEFAULT_STABILITY_PARAMS["top_k"]),
    }
    profiles[slug] = entry

    if "omnivoice" not in profiles:
        profiles["omnivoice"] = default_omnivoice_fallback()

    if make_default or not registry.get("default_voice"):
        registry["default_voice"] = slug

    save_voice_profiles(registry, profiles_path)
    return {
        "name": slug,
        "duration_s": round(final_dur, 3),
        "window": window_info,
        "transcript_source": transcript_source,
        "profile": entry,
        "profiles_path": str(profiles_path.resolve()),
    }


def synthesize_voice_test(
    voice_name: str,
    out_dir: Optional[Path] = None,
    profiles_path: Path = PROFILES_PATH,
    text: str = VOICE_TEST_TEXT,
    client: Optional[GPTSoVITSClient] = None,
) -> Dict[str, Any]:
    """Synthesize a realistic narration preview WAV to ``<tempdir>/sf_voice_test_<name>.wav``."""
    out_dir = Path(out_dir) if out_dir is not None else Path(tempfile.gettempdir())
    prof = resolve_voice_profile(voice_name, profiles_path=profiles_path)
    if not prof:
        raise ValueError(f"Voice profile '{voice_name}' not found in {profiles_path}")
    if str(prof.get("engine") or "").lower() != "gpt-sovits":
        raise ValueError(f"Profile '{prof['name']}' uses engine '{prof.get('engine')}', not gpt-sovits.")

    slug = prof["name"]
    out_wav = Path(out_dir) / f"sf_voice_test_{slug}.wav"
    tts = client or GPTSoVITSClient()
    dur = tts.synthesize(
        text=text,
        output_path=out_wav,
        ref_audio_path=prof["ref_audio"],
        prompt_text=prof.get("ref_text", ""),
        language=prof.get("language", "en"),
        speed=float(prof.get("speed", 1.05)),
        temperature=float(prof.get("temperature", 0.75)),
        top_p=float(prof.get("top_p", 0.75)),
        top_k=int(prof.get("top_k", 15)),
    )
    return {"name": slug, "output_wav": str(out_wav), "duration_s": round(dur, 3)}
