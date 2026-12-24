from __future__ import annotations

"""Narration and synchronized short-chunk subtitle generation for StoryForge."""

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional


DEFAULT_VOICE = "en-US-AndrewMultilingualNeural"
DEFAULT_RATE = "+0%"
DEFAULT_PITCH = "-2Hz"

# Dramatic and suspense keywords for selective yellow highlighting
DRAMATIC_KEYWORDS = {
    # Numbers and time
    "30th", "30", "9:40", "nine-forty", "tonight", "midnight", "seconds", "minutes", "zero",
    # Physical/Suspense nouns
    "floor", "phone", "phones", "water", "shadow", "shadows", "blood", "stairwell", "stairs",
    "lock", "locks", "door", "doors", "knife", "blade", "window", "smoke", "fire", "alarm",
    "dead", "death", "body", "hallway", "corridor", "flat", "building", "elevator", "trap",
    "sound", "noise", "breath", "breathing", "footsteps", "silence", "darkness", "dark",
    # Action verbs
    "screams", "screaming", "locked", "scream", "running", "run", "chase", "chasing", "fell",
    "fall", "falling", "stops", "stopped", "knock", "knocking", "banging", "breaks", "broken",
    "drowning", "drown", "freeze", "freezing", "frozen", "kills", "killed", "escaped", "escape",
    # Intense adjectives
    "worst", "terrified", "silent", "cold", "alone", "trapped", "hollow", "unseen", "empty"
}


def get_best_subtitle_font() -> str:
    """Detect the cleanest bold modern sans-serif available on the system."""
    candidates = [
        "Montserrat",
        "Google Sans Flex",
        "Inter",
        "Poppins",
        "Roboto",
        "Open Sans",
        "DejaVu Sans",
        "Arial",
    ]
    try:
        res = subprocess.run(["fc-list", ":family"], capture_output=True, text=True, timeout=5)
        if res.returncode == 0:
            system_fonts = {f.strip().lower() for line in res.stdout.splitlines() for f in line.split(",")}
            for c in candidates:
                if any(c.lower() in sf for sf in system_fonts):
                    return c
    except Exception:
        pass
    return "Google Sans Flex"


def get_audio_duration(file_path: Path) -> float:
    """Return duration of audio file in seconds using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        str(file_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())


def extract_scripted_pause(text: str) -> Tuple[str, float]:
    """Detect and extract scripted pause durations (e.g. '(Pause 2 full seconds)') from narration text.
    
    Returns:
        (cleaned_text, pause_duration_seconds)
    """
    if not text:
        return "", 0.0

    pause_s = 0.0

    def _extract_pause(m):
        nonlocal pause_s
        content = m.group(1).lower()
        if any(w in content for w in ["pause", "silence", "wait", "gap", "hold"]):
            if "half" in content or "0.5" in content:
                pause_s = max(pause_s, 0.5)
            else:
                num_m = re.search(r"(\d+(?:\.\d+)?)", content)
                if num_m:
                    pause_s = max(pause_s, float(num_m.group(1)))
                elif "second" in content:
                    pause_s = max(pause_s, 1.0)
            return ""
        return m.group(0)

    # Check parenthetical and bracketed notes
    cleaned = re.sub(r"\(([^)]+)\)", _extract_pause, text)
    cleaned = re.sub(r"\[([^\]]+)\]", _extract_pause, cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned, pause_s


def sanitize_narration_text(text: str) -> str:
    """Detect and strip accidental visual/camera prompts, bracketed cues, and direction leakages."""
    if not text:
        return ""
    # Strip bracketed cues: [0:00 - 0:10], [Camera zooms], [SFX: vinyl crackle]
    cleaned = re.sub(r"\[.*?\]", "", text)

    # Strip parenthetical directions containing visual/camera/stage keywords
    def _strip_parenthetical_direction(match):
        content = match.group(0)
        lower = content.lower()
        if any(k in lower for k in [
            "cut", "zoom", "camera", "angle", "close-up", "closeup", "fade", "pan", "shot",
            "pacing", "motion", "sfx", "audio", "music", "beat", "image cue", "wide", "tilt",
            "pause", "wait", "silence", "gap", "hold", "voiceover", "vo note"
        ]):
            return ""
        return content

    cleaned = re.sub(r"\(.*?\)", _strip_parenthetical_direction, cleaned)

    # Strip common standalone direction lines or phrases
    direction_patterns = [
        r"(?i)\bcamera\s+(?:angle|zooms?|pans?|moves?|tilts?)[^\.\n]*[\.\n]?",
        r"(?i)\bclose-?ups?\s+of[^\.\n]*[\.\n]?",
        r"(?i)\bcut\s+(?:to|right\s+on)[^\.\n]*[\.\n]?",
        r"(?i)\bwide\s+shot\s+of[^\.\n]*[\.\n]?",
        r"(?i)\bpacing:\s*[^\n]+",
        r"(?i)\bmotion:\s*[^\n]+",
        r"(?i)\baudio/sfx:\s*[^\n]+",
        r"(?i)\bimage\s+cues?\s*\(\d+[^)]*\):?",
    ]
    for pat in direction_patterns:
        cleaned = re.sub(pat, "", cleaned)

    # Normalize whitespace and spacing before punctuation
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = re.sub(r'\s+([,\.\?!;:])', r'\1', cleaned)
    return cleaned


PRONUNCIATION_MAP_PATH = Path(__file__).resolve().parent / "pronunciation_map.json"


def load_pronunciation_map(map_path: Optional[Path] = None) -> Dict[str, str]:
    """Load editable pronunciation overrides from `storyforge/pronunciation_map.json`."""
    target = Path(map_path) if map_path else PRONUNCIATION_MAP_PATH
    merged: Dict[str, str] = {}
    if not target.is_file():
        return merged
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for key, val in raw.items():
                if isinstance(val, dict):
                    for sub_k, sub_v in val.items():
                        if isinstance(sub_v, str) and sub_k:
                            merged[str(sub_k)] = sub_v
                elif isinstance(val, str) and key:
                    merged[str(key)] = val
    except Exception:
        pass
    return merged


def _int_to_words(n: int) -> str:
    """Convert non-negative integer (< 1,000,000,000) into spoken English words."""
    if n == 0:
        return "zero"
    ones = [
        "", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ]
    tens = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]

    def _under_1000(num: int) -> str:
        parts: List[str] = []
        if num >= 100:
            parts.append(f"{ones[num // 100]} hundred")
            num %= 100
        if num >= 20:
            t = tens[num // 10]
            r = ones[num % 10]
            parts.append(f"{t}-{r}" if r else t)
        elif num > 0:
            parts.append(ones[num])
        return " ".join(parts)

    chunks: List[str] = []
    for unit_val, unit_name in ((1_000_000, "million"), (1_000, "thousand"), (1, "")):
        if n >= unit_val:
            q, n = divmod(n, unit_val)
            w = _under_1000(q)
            chunks.append(f"{w} {unit_name}".strip())
    return " ".join(chunks)


def normalize_text_for_tts(
    text: str,
    pronunciation_map: Optional[Dict[str, str]] = None,
) -> str:
    """Convert clean display text into VoiceStudio-optimized spoken `tts_text`.

    - Strips visual/camera prompt leakages.
    - Expands currency ($500 -> five hundred dollars), times (3:00 AM -> three A.M.),
      percentages (45% -> forty-five percent), and standalone numbers.
    - Applies abbreviations and phonetic overrides from `pronunciation_map.json`.
    """
    cleaned = sanitize_narration_text(text)
    if not cleaned:
        return ""

    pmap = pronunciation_map if pronunciation_map is not None else load_pronunciation_map()

    # 1. Apply explicit overrides longest-key-first (case-sensitive for acronyms/titles)
    for src_tok in sorted(pmap.keys(), key=len, reverse=True):
        dst_tok = pmap[src_tok]
        if not src_tok or not dst_tok:
            continue
        if src_tok.endswith("."):
            pat = re.compile(r"(?<!\w)" + re.escape(src_tok) + r"(?!\w)")
        else:
            pat = re.compile(r"\b" + re.escape(src_tok) + r"\b")
        cleaned = pat.sub(dst_tok, cleaned)

    # 2. Times: e.g. 3:00 AM, 11:30 PM, 3:05 am
    def _repl_time(m: re.Match) -> str:
        hr = int(m.group(1))
        mn = int(m.group(2))
        mer = m.group(3).upper().replace(".", "")
        mer_spoken = "A.M." if mer == "AM" else "P.M."
        hr_w = _int_to_words(hr)
        if mn == 0:
            return f"{hr_w} {mer_spoken}"
        if mn < 10:
            return f"{hr_w} oh {_int_to_words(mn)} {mer_spoken}"
        return f"{hr_w} {_int_to_words(mn)} {mer_spoken}"

    cleaned = re.sub(
        r"\b(\d{1,2}):(\d{2})\s*([AaPp]\.?[Mm]\.?)\b",
        _repl_time,
        cleaned,
    )

    # 3. Currency: e.g. $500, $1,200, $12.50
    def _repl_currency(m: re.Match) -> str:
        dollars_raw = m.group(1).replace(",", "")
        cents_raw = m.group(2)
        d_val = int(dollars_raw)
        d_word = _int_to_words(d_val)
        unit = "dollar" if d_val == 1 else "dollars"
        if cents_raw is not None:
            c_val = int(cents_raw)
            if c_val > 0:
                c_word = _int_to_words(c_val)
                c_unit = "cent" if c_val == 1 else "cents"
                return f"{d_word} {unit} and {c_word} {c_unit}"
        return f"{d_word} {unit}"

    cleaned = re.sub(r"\$(\d[\d,]*)(?:\.(\d{2}))?\b", _repl_currency, cleaned)

    # 4. Percentages: e.g. 45% -> forty-five percent
    def _repl_pct(m: re.Match) -> str:
        return f"{_int_to_words(int(m.group(1)))} percent"

    cleaned = re.sub(r"\b(\d{1,3})%", _repl_pct, cleaned)

    # 5. Standalone integers (up to 9 digits)
    def _repl_int(m: re.Match) -> str:
        raw_num = m.group(0).replace(",", "")
        if len(raw_num) > 9:
            return m.group(0)
        return _int_to_words(int(raw_num))

    cleaned = re.sub(r"\b\d{1,3}(?:,\d{3})+\b|\b\d+\b", _repl_int, cleaned)

    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def build_beat_text_fields(
    beat: Dict[str, Any],
    pronunciation_map: Optional[Dict[str, str]] = None,
) -> Tuple[str, str]:
    """Return `(subtitle_text, tts_text)` for a story beat."""
    subtitle_text = str(
        beat.get("subtitle_text")
        or beat.get("narration")
        or beat.get("narration_line")
        or ""
    ).strip()
    explicit_tts = str(beat.get("tts_text") or "").strip()
    tts_text = explicit_tts if explicit_tts else normalize_text_for_tts(subtitle_text, pronunciation_map)
    return subtitle_text, tts_text


def synthesize_scene_narration(
    text: str,
    out_audio: Path,
    out_vtt: Path,
    voice: str = "default",
    rate: str = DEFAULT_RATE,
    pitch: str = DEFAULT_PITCH,
    emotion: Optional[str] = None,
    tension_level: Optional[int] = None,
    base_speed: Optional[float] = None,
    delivery_style: Optional[str] = None,
) -> float:
    """Generate audio and subtitle file for scene, returning duration in seconds."""
    text = sanitize_narration_text(text)
    out_audio.parent.mkdir(parents=True, exist_ok=True)
    out_vtt.parent.mkdir(parents=True, exist_ok=True)

    if out_audio.is_file() and out_audio.stat().st_size > 0 and out_vtt.is_file() and out_vtt.stat().st_size > 0:
        return get_audio_duration(out_audio)

    # 1. Primary check: VoiceStudio Permanent Narrator integration
    from storyforge.voicestudio_client import VoiceStudioClient, get_scene_delivery_params
    vs_client = VoiceStudioClient()
    v_lower = voice.lower()
    hex_id = bool(re.match(r"^[0-9a-f]{8}$", v_lower))

    is_voicestudio_target = (
        voice in ["default", "permanent", DEFAULT_VOICE, "voicestudio", "candidate", "rooftop", "midnight_thrift", "option_b", "thrift"]
        or v_lower.startswith("voicestudio")
        or v_lower.startswith("vs:")
        or hex_id
    )

    if is_voicestudio_target:
        if not vs_client.is_available():
            vs_client.ensure_running()
        if not vs_client.is_available():
            raise RuntimeError(
                f"VoiceStudio is required for profile '{voice}' but the VoiceStudio service is not available on port 3900. "
                "Per user policy: StoryForge will not silently switch to another TTS provider. Start VoiceStudio to proceed."
            )

        if ":" in voice:
            vs_voice = voice.split(":", 1)[1].strip()
        elif hex_id:
            vs_voice = v_lower
        elif v_lower in ["permanent", "default", "candidate", "rooftop", "rooftop_survivor", "option_a"]:
            vs_voice = "6f7af622"
        elif v_lower in ["documentarian"]:
            vs_voice = "b77c1cca"
        elif v_lower in ["midnight_thrift", "option_b", "midnight_noir", "thrift"]:
            vs_voice = "f40a915e"
        else:
            vs_voice = "6f7af622"
        if not vs_voice:
            vs_voice = "6f7af622"

        delivery = get_scene_delivery_params(
            emotion=emotion,
            tension_level=tension_level,
            base_speed=base_speed,
            delivery_style=delivery_style,
        )
        try:
            dur = vs_client.generate_speech(
                text=text,
                output_path=out_audio,
                voice=vs_voice,
                speed=delivery["speed"],
                instructions=delivery["instructions"],
                response_format="wav",
            )
        except Exception as err:
            raise RuntimeError(
                f"VoiceStudio synthesis failed for profile '{vs_voice}': {err}. "
                "Per user policy: StoryForge will not silently switch to another TTS provider."
            ) from err

        def _fmt_vtt_ts(secs: float) -> str:
            h = int(secs // 3600)
            m = int((secs % 3600) // 60)
            s = secs % 60
            return f"{h:02d}:{m:02d}:{s:06.3f}"

        words_list = text.split()
        total_words = len(words_list)
        chunk_size = 4
        chunks = [words_list[i:i + chunk_size] for i in range(0, total_words, chunk_size)]
        n_chunks = max(1, len(chunks))
        with open(out_vtt, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
            for ci, chunk in enumerate(chunks):
                t_start = ci * dur / n_chunks
                t_end = (ci + 1) * dur / n_chunks
                f.write(f"{_fmt_vtt_ts(t_start)} --> {_fmt_vtt_ts(t_end)}\n")
                f.write(" ".join(chunk) + "\n\n")
        return dur

    # Check for Kokoro voice integration
    v_clean = voice.lower().replace("kokoro_", "").strip()
    from storyforge.kokoro_engine import ALL_TEST_VOICES
    if v_clean in ALL_TEST_VOICES or voice.lower().startswith("kokoro_"):
        from storyforge.kokoro_engine import KokoroEngine
        engine = KokoroEngine()
        voice_id = v_clean if v_clean in ALL_TEST_VOICES else "am_onyx"
        dur = engine.synthesize(text=text, output_wav=out_audio, voice=voice_id)

        def _fmt_vtt_ts(secs: float) -> str:
            h = int(secs // 3600)
            m = int((secs % 3600) // 60)
            s = secs % 60
            return f"{h:02d}:{m:02d}:{s:06.3f}"

        words_list = text.split()
        total_words = len(words_list)
        chunk_size = 4
        chunks = [words_list[i:i + chunk_size] for i in range(0, total_words, chunk_size)]
        n_chunks = max(1, len(chunks))
        with open(out_vtt, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
            for ci, chunk in enumerate(chunks):
                t_start = ci * dur / n_chunks
                t_end = (ci + 1) * dur / n_chunks
                f.write(f"{_fmt_vtt_ts(t_start)} --> {_fmt_vtt_ts(t_end)}\n")
                f.write(" ".join(chunk) + "\n\n")
        return dur

    # Check for ElevenLabs voice integration
    v_clean = voice.lower().replace("eleven_", "").strip()
    from storyforge.elevenlabs_client import ElevenLabsClient, CURATED_NARRATIVE_VOICES
    el_client = ElevenLabsClient()

    if el_client.is_configured() and (v_clean in CURATED_NARRATIVE_VOICES or len(voice) >= 20):
        voice_id = CURATED_NARRATIVE_VOICES[v_clean]["voice_id"] if v_clean in CURATED_NARRATIVE_VOICES else voice
        el_client.generate_narration(text=text, output_path=out_audio, voice_id=voice_id)
        dur = get_audio_duration(out_audio)
        # Write a proper word-distributed VTT as fallback (Whisper will override this in generate_scene_ass_dialogues)
        # Use correct H:MM:SS.mmm timestamp format to avoid malformed VTT when dur > 60s
        def _fmt_vtt_ts(secs: float) -> str:
            h = int(secs // 3600)
            m = int((secs % 3600) // 60)
            s = secs % 60
            return f"{h:02d}:{m:02d}:{s:06.3f}"

        # Distribute text into ~4-word sentence chunks evenly across duration
        words_list = text.split()
        total_words = len(words_list)
        chunk_size = 4
        chunks = [words_list[i:i + chunk_size] for i in range(0, total_words, chunk_size)]
        n_chunks = len(chunks)
        with open(out_vtt, "w", encoding="utf-8") as f:
            f.write("WEBVTT\n\n")
            for ci, chunk in enumerate(chunks):
                t_start = ci * dur / n_chunks
                t_end = (ci + 1) * dur / n_chunks
                f.write(f"{_fmt_vtt_ts(t_start)} --> {_fmt_vtt_ts(t_end)}\n")
                f.write(" ".join(chunk) + "\n\n")
        return dur

    edge_bin = shutil.which("edge-tts") or str(Path.home() / ".local" / "bin" / "edge-tts")
    cmd = [
        edge_bin,
        "--voice", voice,
        "--rate", rate,
        "--pitch", pitch,
        "--text", text,
        "--write-media", str(out_audio),
        "--write-subtitles", str(out_vtt),
    ]

    import time
    last_err = ""
    for attempt in range(4):
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode == 0 and out_audio.is_file() and out_audio.stat().st_size > 0:
            return get_audio_duration(out_audio)
        last_err = res.stderr or res.stdout
        time.sleep(1.2 * (attempt + 1))

    raise RuntimeError(f"edge-tts failed after 4 retries:\n{last_err}")


def _get_whisper_python() -> Optional[str]:
    """Find python interpreter capable of running faster-whisper."""
    try:
        import faster_whisper  # type: ignore
        return sys.executable
    except ImportError:
        pass

    env_py = os.environ.get("STORYFORGE_WHISPER_PYTHON")
    vs_root = Path(os.environ.get("VOICESTUDIO_DIR", Path.home() / ".config" / "VoiceStudio" / "runtime" / "project"))
    candidates = [
        *([env_py] if env_py else []),
        str(vs_root / ".venv" / "bin" / "python"),
        str(Path.home() / ".local" / "share" / "pipx" / "venvs" / "faster-whisper" / "bin" / "python"),
    ]
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def check_llama_server_running() -> bool:
    """Return True if a `llama-server` process is currently active (potential GPU VRAM contention)."""
    try:
        if os.name == "nt":
            res = subprocess.run(
                ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"],
                capture_output=True, text=True,
            )
            return res.returncode == 0 and "llama-server.exe" in res.stdout.lower()
        res = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True)
        return res.returncode == 0 and bool(res.stdout.strip())
    except Exception:
        return False


def check_gpu_vram_warning(min_free_mib: int = 1800) -> Optional[str]:
    """Return warning message if ``llama-server`` is active or GPU free VRAM is low."""
    warnings: List[str] = []
    if check_llama_server_running():
        warnings.append("`llama-server` is running and occupying GPU VRAM.")
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            free_mib = int(res.stdout.strip().splitlines()[0].strip())
            if free_mib < min_free_mib:
                warnings.append(f"Low GPU VRAM: {free_mib} MiB free (< {min_free_mib} MiB recommended).")
    except Exception:
        pass
    if warnings:
        msg = " ".join(warnings) + " Stop heavy GPU apps before VoiceStudio/Whisper to avoid CPU fallback."
        print(f"  [!] Warning: {msg}")
        return msg
    return None


def master_voiceover(
    input_wav: Path,
    output_wav: Path,
    target_lufs: float = -15.0,
    true_peak: float = -1.5,
) -> Path:
    """Master narration WAV: high-pass, vocal presence EQ, soft comp/de-ess, and loudnorm (-14..-16 LUFS)."""
    input_wav = Path(input_wav)
    output_wav = Path(output_wav)
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    af = (
        "highpass=f=85,"
        "equalizer=f=380:t=q:w=1.4:g=-2.0,"
        "equalizer=f=3200:t=q:w=1.2:g=2.0,"
        "equalizer=f=6800:t=q:w=2.0:g=-2.5,"
        "acompressor=threshold=0.16:ratio=2.8:attack=15:release=110,"
        f"loudnorm=I={target_lufs:.1f}:TP={true_peak:.1f}:LRA=8"
    )
    tmp_out = output_wav.with_suffix(".master_tmp.wav") if output_wav == input_wav else output_wav
    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_wav),
        "-af", af,
        "-ar", "48000",
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(tmp_out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    if tmp_out != output_wav:
        shutil.move(str(tmp_out), str(output_wav))
    return output_wav


def extract_word_timestamps(
    audio_path: Path,
    model_size: str = "large-v3-turbo",
    batch_size: int = 8,
    allow_cpu: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Extract word-level timestamps using faster-whisper ``large-v3-turbo`` on CUDA (int8, vad_filter, batch_size=8).

    Never silently falls back to CPU unless ``allow_cpu=True`` is explicitly set.
    Immediately unloads the model and purges CUDA caches when finished.
    """
    from storyforge.vram_guard import get_runtime_flags, require_gpu, unload_gpu_stage

    words_file = Path(audio_path).with_suffix(".words.json")
    if words_file.is_file():
        try:
            with open(words_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if data:
                    return data
        except Exception:
            pass

    eff_allow_cpu = get_runtime_flags()["allow_cpu"] if allow_cpu is None else bool(allow_cpu)
    require_gpu("faster_whisper", allow_cpu=eff_allow_cpu)

    whisper_py = _get_whisper_python()
    if not whisper_py:
        if eff_allow_cpu:
            return []
        raise RuntimeError(
            "faster-whisper is required for word alignment but no capable Python interpreter was found."
        )

    device = "cpu" if eff_allow_cpu else "cuda"
    script = (
        "import sys, json, gc\n"
        "from faster_whisper import WhisperModel\n"
        "audio_path, model_size, device, batch_size = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])\n"
        "model = None\n"
        "pipe = None\n"
        "words = []\n"
        "try:\n"
        "    model = WhisperModel(model_size, device=device, compute_type='int8', local_files_only=True)\n"
        "    try:\n"
        "        from faster_whisper import BatchedInferencePipeline\n"
        "        pipe = BatchedInferencePipeline(model=model)\n"
        "        segments, _ = pipe.transcribe(audio_path, batch_size=batch_size, vad_filter=True, word_timestamps=True)\n"
        "    except Exception:\n"
        "        segments, _ = model.transcribe(audio_path, vad_filter=True, word_timestamps=True)\n"
        "    for segment in segments:\n"
        "        for word in (segment.words or []):\n"
        "            words.append({'word': word.word.strip(), 'start': float(round(word.start, 2)), 'end': float(round(word.end, 2))})\n"
        "finally:\n"
        "    del pipe, model\n"
        "    gc.collect()\n"
        "    try:\n"
        "        import torch\n"
        "        if torch.cuda.is_available():\n"
        "            torch.cuda.empty_cache()\n"
        "            if hasattr(torch.cuda, 'ipc_collect'):\n"
        "                torch.cuda.ipc_collect()\n"
        "    except Exception:\n"
        "        pass\n"
        "print(json.dumps(words))\n"
    )
    try:
        res = subprocess.run(
            [whisper_py, "-c", script, str(audio_path), str(model_size), device, str(int(batch_size))],
            capture_output=True,
            text=True,
            check=True,
            timeout=600,
        )
        data = json.loads(res.stdout)
        if data:
            try:
                with open(words_file, "w", encoding="utf-8") as f:
                    json.dump(data, f)
            except Exception:
                pass
            return data
        return []
    except Exception as e:
        if not eff_allow_cpu:
            stderr_tail = getattr(e, "stderr", "") or ""
            raise RuntimeError(
                f"Faster-Whisper ({model_size}, device={device}, compute_type=int8) failed: {e}\n{stderr_tail[-400:]}"
            ) from e
        print(f"[Subtitles] Whisper extraction failed under --allow-cpu ({e}), falling back to proportional timing")
        return []
    finally:
        unload_gpu_stage("faster_whisper")


def _format_ass_time(seconds: float) -> str:
    """Format seconds into ASS timestamp: H:MM:SS.cs with exact centisecond precision."""
    total_cs = max(0, int(round(seconds * 100)))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:d}:{m:02d}:{s:02d}.{cs:02d}"


def _parse_ass_time(ts: str) -> float:
    """Parse ASS timestamp H:MM:SS.cs into seconds."""
    parts = ts.strip().split(":")
    if len(parts) != 3:
        return 0.0
    h = int(parts[0])
    m = int(parts[1])
    s = float(parts[2])
    return h * 3600.0 + m * 60.0 + s


def _sanitize_word_timestamps(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Clean word stream to enforce strictly non-overlapping, positive duration words."""
    clean_words = []
    for w in words:
        txt = w.get("word", "").strip()
        if not txt:
            continue
        try:
            st = float(w["start"])
            en = float(w["end"])
        except (KeyError, ValueError, TypeError):
            continue
        clean_words.append({"word": txt, "start": max(0.0, st), "end": max(0.0, en)})

    if not clean_words:
        return []

    # Sort by start timestamp
    clean_words.sort(key=lambda x: (x["start"], x["end"]))

    # Enforce strictly monotonic, non-overlapping timestamps
    for i in range(len(clean_words)):
        w = clean_words[i]
        if i > 0:
            prev_end = clean_words[i - 1]["end"]
            if w["start"] < prev_end:
                w["start"] = prev_end
        if w["end"] <= w["start"]:
            w["end"] = w["start"] + 0.08
        if i < len(clean_words) - 1:
            next_start = clean_words[i + 1]["start"]
            if w["end"] > next_start:
                if next_start > w["start"] + 0.04:
                    w["end"] = next_start
                else:
                    clean_words[i + 1]["start"] = w["end"]
                    if clean_words[i + 1]["end"] <= clean_words[i + 1]["start"]:
                        clean_words[i + 1]["end"] = clean_words[i + 1]["start"] + 0.08

    return clean_words


def _smart_chunk_words(words: List[Dict[str, Any]], max_words: int = 4) -> List[List[Dict[str, Any]]]:
    """Group word stream into natural 2-4 (max 5) word subtitle events broken at pauses."""
    words = _sanitize_word_timestamps(words)
    if not words:
        return []

    # 1. Partition by sentence boundaries
    sentences = []
    curr_sent = []
    for w in words:
        curr_sent.append(w)
        if re.search(r"[.!?]$", w["word"]):
            sentences.append(curr_sent)
            curr_sent = []
    if curr_sent:
        sentences.append(curr_sent)

    all_chunks = []
    for sent in sentences:
        # 2. Sub-divide sentence by commas, colons, or dashes
        clauses = []
        curr_clause = []
        for w in sent:
            curr_clause.append(w)
            if re.search(r"[,;—:–]$", w["word"]):
                clauses.append(curr_clause)
                curr_clause = []
        if curr_clause:
            clauses.append(curr_clause)

        # 3. Partition clause evenly into chunks of <= max_words
        for clause in clauses:
            n = len(clause)
            if n <= max_words:
                all_chunks.append(clause)
            else:
                num_parts = (n + max_words - 1) // max_words
                k, m = divmod(n, num_parts)
                idx = 0
                for i in range(num_parts):
                    part_len = k + (1 if i < m else 0)
                    all_chunks.append(clause[idx:idx + part_len])
                    idx += part_len

    return all_chunks


def _chunk_to_word_level_ass_dialogues(
    chunk: List[Dict[str, Any]],
    time_offset: float = 0.0,
    next_chunk_start: Optional[float] = None,
) -> List[str]:
    """Generate word-by-word highlighted ASS dialogue events for a 2-4 word chunk."""
    if not chunk:
        return []

    # Dynamic font sizing based on chunk length
    total_chars = sum(len(w.get("word", "")) for w in chunk)
    if total_chars <= 14:
        size_tag = "{\\fs52}"
    elif total_chars > 28:
        size_tag = "{\\fs44}"
    else:
        size_tag = "{\\fs48}"

    chunk_start = chunk[0]["start"] + time_offset
    chunk_end = chunk[-1]["end"] + time_offset
    if chunk_end - chunk_start < 0.35:
        proposed_end = chunk_start + 0.35
        if next_chunk_start is None or proposed_end <= next_chunk_start:
            chunk_end = proposed_end
        elif next_chunk_start > chunk_start:
            chunk_end = next_chunk_start

    dialogues = []
    n = len(chunk)

    # Track quote/dialogue status across words in chunk
    is_dialogue_map = []
    in_quote = False
    for w in chunk:
        w_text = w.get("word", "").strip()
        starts_quote = bool(re.match(r'^[“"‘\']', w_text))
        ends_quote = bool(re.search(r'[”"’\']$', w_text))

        if in_quote:
            is_dialogue_map.append(True)
            if ends_quote or '"' in w_text:
                in_quote = False
        else:
            if starts_quote and ends_quote and len(re.findall(r'["”“]', w_text)) >= 2:
                is_dialogue_map.append(True)
            elif starts_quote or '"' in w_text:
                in_quote = True
                is_dialogue_map.append(True)
            else:
                is_dialogue_map.append(False)

    for active_idx in range(n):
        w_start = chunk[active_idx]["start"] + time_offset
        if active_idx < n - 1:
            w_end = chunk[active_idx + 1]["start"] + time_offset
            if w_end <= w_start:
                w_end = w_start + 0.05
        else:
            w_end = chunk_end
            if next_chunk_start is not None and w_end > next_chunk_start:
                w_end = next_chunk_start
            if w_end <= w_start:
                w_end = w_start + 0.05

        # Active word styling: Bright Cyan (&H00FFE500&) for spoken dialogue/quotes, Bold Bright Yellow (&H0000E6FF&) for narration
        active_is_dialogue = is_dialogue_map[active_idx] if active_idx < len(is_dialogue_map) else False
        active_color = "&H00FFE500&" if active_is_dialogue else "&H0000E6FF&"

        # Build words with active word highlighted dynamically
        formatted_words = []
        for idx, w in enumerate(chunk):
            word_text = w["word"]
            clean = re.sub(r"[^a-zA-Z0-9]", "", word_text).lower()
            is_dramatic = clean in DRAMATIC_KEYWORDS or clean.isdigit() or any(c in word_text for c in ["$", "€", "£"])

            m = re.match(r"^([^a-zA-Z0-9]*)(.*?)([^a-zA-Z0-9]*)$", word_text)
            lead, core, trail = m.groups() if m else ("", word_text, "")

            if idx == active_idx:
                # Active word: pop scale + dynamic active color with bold pop
                formatted_words.append(f"{lead}{{\\fscx108\\fscy108\\c{active_color}\\b1}}{core}{{\\fscx100\\fscy100\\c&H00FFFFFF&\\b0}}{trail}")
            elif is_dramatic:
                # Selective keyword emphasis in light gold/italic/bold
                formatted_words.append(f"{lead}{{\\c&H0028A0DF&\\b1}}{core}{{\\c&H00FFFFFF&\\b0}}{trail}")
            else:
                formatted_words.append(f"{lead}{core}{trail}")

        # Wrap to two lines only if text is genuinely long (> 28 chars or >= 5 words)
        if len(formatted_words) >= 5 or total_chars > 28:
            mid = len(formatted_words) // 2
            line1 = " ".join(formatted_words[:mid])
            line2 = " ".join(formatted_words[mid:])
            line_text = f"{size_tag}{line1}\\N{line2}"
        else:
            line_text = f"{size_tag}{' '.join(formatted_words)}"

        start_str = _format_ass_time(w_start)
        end_str = _format_ass_time(w_end)
        dialogues.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{line_text}")

    return dialogues


def _chunk_to_ass_dialogue(chunk: List[Dict[str, Any]], time_offset: float = 0.0) -> str:
    """Format a 3-5 word chunk into an ASS dialogue line with yellow keyword styling."""
    dialogues = _chunk_to_word_level_ass_dialogues(chunk, time_offset=time_offset)
    return dialogues[0] if dialogues else ""


def generate_scene_ass_dialogues(audio_path: Path, vtt_path: Path, time_offset: float) -> List[str]:
    """Generate high-precision short-chunk subtitle dialogues for an audio file."""
    words = extract_word_timestamps(audio_path)
    if words:
        chunks = _smart_chunk_words(words, max_words=4)
        dialogues = []
        for idx, c in enumerate(chunks):
            if c:
                next_c_start = (chunks[idx + 1][0]["start"] + time_offset) if idx < len(chunks) - 1 and chunks[idx + 1] else None
                dialogues.extend(_chunk_to_word_level_ass_dialogues(c, time_offset=time_offset, next_chunk_start=next_c_start))
        return dialogues

    # Fallback to VTT parsing if whisper was unavailable
    return _vtt_to_ass_dialogues(vtt_path, time_offset=time_offset)


def clean_audio_edges(
    input_path: Path,
    output_path: Path,
    fade_in_ms: float = 15.0,
    fade_out_ms: float = 20.0,
    silence_threshold_db: float = -50.0,
) -> float:
    """Trim leading/trailing digital silence and apply smooth edge fades (15ms in, 20ms out).
    
    Eliminates all pops, clicks, or DC offset jumps at boundary cuts.
    Returns duration of cleaned audio file in seconds.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        import soundfile as sf
        import numpy as np

        data, sr = sf.read(str(input_path))
        if data.ndim > 1:
            mono = np.mean(data, axis=1)
        else:
            mono = data

        # Detect active speech region above silence threshold (-50dB default)
        threshold_amp = 10.0 ** (silence_threshold_db / 20.0)
        active_indices = np.where(np.abs(mono) > threshold_amp)[0]

        if len(active_indices) > 0:
            # Leave a tiny 4ms safety cushion around speech boundaries before fading
            cushion = int(0.004 * sr)
            start_idx = max(0, active_indices[0] - cushion)
            end_idx = min(len(data), active_indices[-1] + cushion)
            data = data[start_idx:end_idx]

        # Apply 15ms fade-in
        fade_in_samples = min(int(fade_in_ms * 0.001 * sr), len(data))
        if fade_in_samples > 0:
            fade_in_curve = np.linspace(0.0, 1.0, fade_in_samples, dtype=np.float32)
            if data.ndim > 1:
                fade_in_curve = fade_in_curve[:, np.newaxis]
            data[:fade_in_samples] *= fade_in_curve

        # Apply 20ms fade-out
        fade_out_samples = min(int(fade_out_ms * 0.001 * sr), len(data))
        if fade_out_samples > 0:
            fade_out_curve = np.linspace(1.0, 0.0, fade_out_samples, dtype=np.float32)
            if data.ndim > 1:
                fade_out_curve = fade_out_curve[:, np.newaxis]
            data[-fade_out_samples:] *= fade_out_curve

        sf.write(str(output_path), data, sr)
        return float(len(data)) / float(sr)

    except Exception:
        # Robust FFmpeg fallback if soundfile/numpy encounter unreadable codecs
        dur = get_audio_duration(input_path)
        out_dur = max(0.05, dur - 0.02)
        cmd = [
            "ffmpeg", "-y",
            "-i", str(input_path),
            "-af", f"afade=t=in:ss=0:d={fade_in_ms/1000.0:.3f},afade=t=out:st={max(0, out_dur - fade_out_ms/1000.0):.3f}:d={fade_out_ms/1000.0:.3f}",
            str(output_path)
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return get_audio_duration(output_path)


def resolve_tts_engine(
    requested_engine: Optional[str] = None,
    profiles_path: Optional[Path] = None,
) -> str:
    """Resolve active TTS engine: ``gpt-sovits`` if configured in ``profiles.json``, else ``omnivoice``."""
    from storyforge.settings import resolve_tts_engine as _resolve_engine
    return _resolve_engine(requested_engine=requested_engine, profiles_path=profiles_path)


def split_text_into_sentence_chunks(
    text: str,
    max_sentences: int = 2,
    max_words: int = 38,
) -> List[str]:
    """Split narration text cleanly into 1–2 sentence synthesis chunks on natural boundaries.

    Preserves common abbreviations (Mr., Dr., Mrs., Ms., St., U.S., A.M., P.M.) and avoids
    sending giant paragraphs to GPT-SoVITS at once.
    """
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return []

    abbrevs = ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Jr.", "Sr.", "vs.", "U.S.")
    protected = cleaned
    for idx, tok in enumerate(abbrevs):
        protected = re.sub(r"(?<!\w)" + re.escape(tok), f"__ABBR{idx}__", protected)
    # Protect internal dots of A.M. / P.M. while still allowing sentence break after the final period
    protected = re.sub(r"(?<!\w)([AP])\.M\.", r"__MER_\1M__.", protected)

    # Split after sentence-ending punctuation followed by whitespace (keeping ellipses together)
    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“‘\[])|(?<=\.{3})\s+(?=[A-Z0-9\"'“‘\[])", protected)
    sentences: List[str] = []
    for part in raw_parts:
        restored = part.strip()
        for idx, tok in enumerate(abbrevs):
            restored = restored.replace(f"__ABBR{idx}__", tok)
        restored = restored.replace("__MER_AM__.", "A.M.").replace("__MER_PM__.", "P.M.")
        if restored:
            sentences.append(restored)

    if not sentences:
        return [cleaned]

    chunks: List[str] = []
    buf: List[str] = []
    buf_words = 0
    for sent in sentences:
        w_cnt = len(sent.split())
        if buf and (len(buf) >= max(1, max_sentences) or (buf_words + w_cnt) > max_words):
            chunks.append(" ".join(buf).strip())
            buf = []
            buf_words = 0
        buf.append(sent)
        buf_words += w_cnt
    if buf:
        chunks.append(" ".join(buf).strip())
    return chunks


def trim_internal_dead_air(
    input_path: Path,
    output_path: Path,
    max_silence_ms: float = 380.0,
    threshold_db: float = -45.0,
) -> float:
    """Shorten internal dead-air pauses longer than ``max_silence_ms`` (350–450 ms range)."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(input_path), dtype="float32")
        mono = np.mean(data, axis=1) if data.ndim > 1 else data
        thresh = 10.0 ** (threshold_db / 20.0)
        is_silent = np.abs(mono) < thresh
        max_sil_samples = int(max_silence_ms * 0.001 * sr)
        if len(data) == 0 or max_sil_samples <= 0:
            if output_path != input_path:
                shutil.copy2(input_path, output_path)
            return float(len(data)) / float(sr) if sr else 0.0

        keep_segments = []
        n = len(mono)
        i = 0
        while i < n:
            if not is_silent[i]:
                j = i
                while j < n and not is_silent[j]:
                    j += 1
                keep_segments.append(data[i:j])
                i = j
            else:
                j = i
                while j < n and is_silent[j]:
                    j += 1
                # Keep interior silence capped at max_sil_samples
                run_len = j - i
                if run_len > max_sil_samples and i > 0 and j < n:
                    keep_segments.append(data[i:i + max_sil_samples])
                else:
                    keep_segments.append(data[i:j])
                i = j
        trimmed = np.concatenate(keep_segments) if keep_segments else data
        sf.write(str(output_path), trimmed, sr)
        return float(len(trimmed)) / float(sr)
    except Exception:
        if output_path != input_path:
            shutil.copy2(input_path, output_path)
        return get_audio_duration(output_path)


def group_beats_into_chunks(
    beats: List[Dict[str, Any]],
    max_chunk_words: int = 50,
    default_voice: Optional[str] = None,
    split_by_voice: bool = False,
    max_sentences: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Group consecutive scene/beat items into full natural narrative sections/sentences.

    Only splits TTS calls at natural act breaks, explicit scripted pauses, voice switches
    (when ``split_by_voice=True``), or sentence/word limits. When ``max_sentences`` is set
    (e.g. ``2`` for GPT-SoVITS), long beats are further split into 1–2 sentence chunks.
    """
    chunks: List[Dict[str, Any]] = []
    current_chunk_beats: List[Dict[str, Any]] = []
    current_words_count = 0
    current_voice: Optional[str] = None

    pmap = load_pronunciation_map()
    for i, b in enumerate(beats):
        raw_sub = str(b.get("subtitle_text") or b.get("narration") or b.get("narration_line") or "").strip()
        raw_explicit_tts = str(b.get("tts_text") or "").strip()
        raw_for_pause = raw_explicit_tts or raw_sub
        _, pause_detected = extract_scripted_pause(raw_for_pause)
        subtitle_text, tts_raw = build_beat_text_fields(b, pronunciation_map=pmap)
        clean_text, pause_detected2 = extract_scripted_pause(tts_raw)
        clean_text = sanitize_narration_text(clean_text)

        pause_ms = float(b.get("pause_after_ms") or 0.0) / 1000.0
        pause_after = max(float(b.get("pause_after_s", 0.0)), pause_ms, pause_detected, pause_detected2)
        b["pause_after_s"] = pause_after
        if pause_after > 0.0 and not b.get("pause_after_ms"):
            b["pause_after_ms"] = int(round(pause_after * 1000))
        b["subtitle_text"] = subtitle_text or b.get("narration", "")
        b["tts_text"] = clean_text
        b["clean_narration"] = clean_text

        if not clean_text:
            continue

        beat_voice = str(b.get("voice") or default_voice or "").strip() or None

        # Flush previous chunk if voice switches between consecutive beats
        if split_by_voice and current_chunk_beats and beat_voice != current_voice:
            combined_text = " ".join(item["clean_narration"] for item in current_chunk_beats)
            combined_text = re.sub(r"\s+", " ", combined_text).strip()
            chunks.append({
                "chunk_index": len(chunks) + 1,
                "beats": list(current_chunk_beats),
                "beat_indices": [
                    item.get("beat_idx", item.get("scene_index", idx + 1))
                    for idx, item in enumerate(current_chunk_beats)
                ],
                "text": combined_text,
                "voice": current_voice,
                "pause_after_s": float(current_chunk_beats[-1].get("pause_after_s", 0.0)),
                "is_silence_drop": False,
            })
            current_chunk_beats = []
            current_words_count = 0

        current_voice = beat_voice
        current_chunk_beats.append(b)
        words = clean_text.split()
        current_words_count += len(words)

        is_last_beat = (i == len(beats) - 1)
        next_voice = (
            str(beats[i + 1].get("voice") or default_voice or "").strip() or None
            if not is_last_beat
            else None
        )
        voice_changes_next = split_by_voice and (not is_last_beat) and (next_voice != current_voice)
        has_pause = pause_after > 0.0
        bgm_act = str(b.get("bgm_action", "")).lower()
        is_twist = bool(b.get("is_twist_reveal") or b.get("is_twist"))
        is_silence_drop = (bgm_act in ["drop_to_silence", "silence", "mute"]) or is_twist
        ends_sentence = any(clean_text.rstrip().endswith(p) for p in [".", "!", "?", "—", "..."])
        ends_clause = any(clean_text.rstrip().endswith(p) for p in [",", ";", ":"])
        is_word_limit = (
            (current_words_count >= max_chunk_words and (ends_sentence or ends_clause))
            or current_words_count >= max_chunk_words + 10
        )

        if is_last_beat or voice_changes_next or has_pause or is_silence_drop or is_word_limit:
            combined_text = " ".join(item["clean_narration"] for item in current_chunk_beats)
            combined_text = re.sub(r"\s+", " ", combined_text).strip()
            chunks.append({
                "chunk_index": len(chunks) + 1,
                "beats": list(current_chunk_beats),
                "beat_indices": [
                    item.get("beat_idx", item.get("scene_index", idx + 1))
                    for idx, item in enumerate(current_chunk_beats)
                ],
                "text": combined_text,
                "voice": current_voice,
                "pause_after_s": pause_after,
                "is_silence_drop": is_silence_drop,
            })
            current_chunk_beats = []
            current_words_count = 0

    if max_sentences is not None:
        split_chunks: List[Dict[str, Any]] = []
        for ch in chunks:
            parts = split_text_into_sentence_chunks(
                ch["text"],
                max_sentences=max_sentences,
                max_words=max(24, max_chunk_words),
            )
            if len(parts) <= 1:
                ch["chunk_index"] = len(split_chunks) + 1
                split_chunks.append(ch)
            else:
                for p_idx, part_txt in enumerate(parts):
                    is_last_part = (p_idx == len(parts) - 1)
                    split_chunks.append({
                        "chunk_index": len(split_chunks) + 1,
                        "beats": list(ch["beats"]) if is_last_part else [],
                        "beat_indices": list(ch["beat_indices"]) if is_last_part else [],
                        "text": part_txt,
                        "voice": ch.get("voice"),
                        "pause_after_s": ch["pause_after_s"] if is_last_part else 0.0,
                        "is_silence_drop": ch["is_silence_drop"] if is_last_part else False,
                    })
        return split_chunks

    return chunks


def align_beats_to_word_timestamps(
    beats: List[Dict[str, Any]],
    words: List[Dict[str, Any]],
    total_audio_duration: float,
) -> List[Dict[str, Any]]:
    """Map all visual image beats onto real spoken word start/end timestamps,
    honoring specific cut cues and scripted silence drops.
    """
    if not beats:
        return []

    if not words:
        curr = 0.0
        slot = total_audio_duration / max(1, len(beats))
        for b in beats:
            b["start_time"] = round(curr, 3)
            b["end_time"] = round(curr + slot, 3)
            b["duration"] = round(slot, 3)
            curr += slot
        return beats

    NUM_WORDS = {
        'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
        'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9',
        'ten': '10', 'twenty': '20', 'thirty': '30', 'forty': '40',
        'fifty': '50', 'sixty': '60', 'seventy': '70', 'eighty': '80',
        'ninety': '90', 'hundred': '100', 'thousand': '1000'
    }

    def clean(s):
        w = re.sub(r"[^a-z0-9]", "", str(s).lower())
        return NUM_WORDS.get(w, w)

    whisper_toks = [clean(w["word"]) for w in words]
    n_words = len(words)
    n_beats = len(beats)

    beat_tok_counts = [
        len([clean(w) for w in b.get("clean_narration", b.get("narration", "")).split() if clean(w)])
        for b in beats
    ]

    curr_w = 0
    aligned = []

    for i, (b, count) in enumerate(zip(beats, beat_tok_counts)):
        cut_cue = b.get("cut_cue") or b.get("instruction") or ""
        cut_match = re.search(r'cut\s+on\s+["\']?([a-z0-9]+)["\']?', cut_cue.lower())
        target_cut_word = clean(cut_match.group(1)) if cut_match else None

        if i == n_beats - 1:
            end_w = n_words - 1
        else:
            target_end = min(curr_w + max(1, count) - 1, n_words - 1)
            next_first = (
                clean(beats[i + 1].get("clean_narration", beats[i + 1].get("narration", "")).split()[0])
                if beats[i + 1].get("clean_narration", beats[i + 1].get("narration", "")).split()
                else ""
            )

            # Check if cut cue word matches directly in search window
            matched_end = None
            if target_cut_word:
                for cand in range(curr_w, min(n_words, curr_w + count + 3)):
                    if whisper_toks[cand] == target_cut_word:
                        matched_end = cand
                        break

            if matched_end is not None:
                end_w = matched_end
            else:
                best_split = target_end + 1
                best_score = -100

                search_min = max(curr_w + 1, target_end - 3)
                search_max = min(n_words, target_end + 5)
                for cand in range(search_min, search_max):
                    w_cand = whisper_toks[cand] if cand < n_words else ""
                    score = 0
                    if next_first and (next_first == w_cand or next_first in w_cand):
                        score += 15
                    score -= abs(cand - (target_end + 1))
                    if score > best_score:
                        best_score = score
                        best_split = cand

                end_w = max(curr_w, best_split - 1)

        t_speech_start = words[curr_w]["start"] if curr_w < n_words else 0.0
        t_speech_end = words[end_w]["end"] if end_w < n_words else t_speech_start

        b["speech_start"] = round(t_speech_start, 3)
        b["speech_end"] = round(t_speech_end, 3)
        b["speech_duration"] = round(max(0.2, t_speech_end - t_speech_start), 3)
        aligned.append(b)
        curr_w = min(n_words - 1, end_w + 1)

    # Establish continuous visual timeline boundaries (no frame gaps)
    for idx, b in enumerate(aligned):
        if idx == 0:
            b["start_time"] = 0.0
        else:
            b["start_time"] = aligned[idx - 1]["end_time"]

        if idx < len(aligned) - 1:
            next_speech_start = aligned[idx + 1]["speech_start"]
            b["end_time"] = round(max(b["start_time"] + 0.4, next_speech_start), 3)
        else:
            b["end_time"] = round(max(b["start_time"] + 0.4, total_audio_duration), 3)

        b["duration"] = round(b["end_time"] - b["start_time"], 3)
        b["beat_timeline_duration"] = b["duration"]

    # If 0.4s minimum floors pushed the timeline past total_audio_duration, rescale proportionally to fit
    if aligned and aligned[-1]["end_time"] > total_audio_duration + 0.05 and total_audio_duration > 0:
        scale = total_audio_duration / aligned[-1]["end_time"]
        for idx, b in enumerate(aligned):
            b["start_time"] = 0.0 if idx == 0 else aligned[idx - 1]["end_time"]
            b["end_time"] = round(total_audio_duration, 3) if idx == len(aligned) - 1 else round(b["end_time"] * scale, 3)
            b["duration"] = round(max(0.2, b["end_time"] - b["start_time"]), 3)
            b["beat_timeline_duration"] = b["duration"]

    return aligned


def build_subtitle_words_from_beats(
    aligned_scenes: List[Dict[str, Any]],
    whisper_words: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Map clean `subtitle_text` tokens onto each beat's Whisper-aligned speech window.

    VoiceStudio speaks `tts_text` (e.g. 'five hundred dollars'), Faster-Whisper aligns the
    spoken audio, and on-screen captions render clean `subtitle_text` (e.g. '$500').
    """
    if not aligned_scenes:
        return whisper_words

    has_dual = any(
        sc.get("subtitle_text") and sc.get("tts_text") and sc.get("subtitle_text") != sc.get("tts_text")
        for sc in aligned_scenes
    )
    if not has_dual and whisper_words:
        return whisper_words

    mapped_words: List[Dict[str, Any]] = []
    for sc in aligned_scenes:
        sub_txt = sanitize_narration_text(
            str(sc.get("subtitle_text") or sc.get("narration") or "")
        )
        tokens = [t for t in sub_txt.split() if t]
        if not tokens:
            continue
        t_start = float(sc.get("speech_start", sc.get("start_time", 0.0)))
        t_end = float(sc.get("speech_end", sc.get("end_time", t_start + 0.5)))
        if t_end <= t_start:
            t_end = t_start + max(0.3, len(tokens) * 0.25)

        beat_whisper = [
            w for w in whisper_words
            if float(w.get("end", 0.0)) >= t_start - 0.05 and float(w.get("start", 0.0)) <= t_end + 0.05
        ]
        if len(beat_whisper) == len(tokens):
            for tok, w_item in zip(tokens, beat_whisper):
                mapped_words.append({
                    "word": tok,
                    "start": float(w_item["start"]),
                    "end": float(w_item["end"]),
                })
        else:
            step = (t_end - t_start) / float(len(tokens))
            for idx, tok in enumerate(tokens):
                w_s = round(t_start + idx * step, 2)
                w_e = round(t_start + (idx + 1) * step, 2)
                if w_e <= w_s:
                    w_e = round(w_s + 0.05, 2)
                mapped_words.append({"word": tok, "start": w_s, "end": w_e})

    return mapped_words if mapped_words else whisper_words


def generate_full_narration(
    scenes: List[Dict[str, Any]],
    output_dir: Path,
    voice: str = DEFAULT_VOICE,
    rate: str = DEFAULT_RATE,
    pitch: str = DEFAULT_PITCH,
    aspect_ratio: str = "16:9",
    base_speed: Optional[float] = None,
    delivery_style: Optional[str] = None,
    work_dir: Optional[Path] = None,
    export_srt: bool = True,
    voiceover_out_path: Optional[Path] = None,
    master_audio: bool = True,
    allow_cpu: Optional[bool] = None,
    tts_engine: Optional[str] = None,
    auto_free_voicestudio: Optional[bool] = None,
    profiles_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Path, Path]:
    """Generate continuous section-level narration for all scenes, clean chunk edges,
    trim dead air while preserving ``pause_after_ms`` silences, master voiceover to
    -15 LUFS (-1.5 dBTP), enforce strict post-TTS VRAM unload/guard, and align all visual
    beats to Faster-Whisper word timestamps mapped strictly back to ``subtitle_text``.

    Supports default VoiceStudio **GPT-SoVITS** (via ``assets/voices/profiles.json``,
    including per-beat ``"voice"`` switching and 1–2 sentence chunking) as well as
    ``--tts-engine omnivoice`` fallback.

    Returns:
        (updated_scenes_with_timings, merged_audio_path, merged_ass_path)
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = Path(work_dir) if work_dir is not None else output_dir
    chunks_dir = scratch_root / "tts_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    merged_audio = Path(voiceover_out_path) if voiceover_out_path is not None else (output_dir / "full_narration.wav")
    merged_audio.parent.mkdir(parents=True, exist_ok=True)
    merged_ass = (scratch_root / "subtitles.ass") if work_dir is not None else (output_dir / "subtitles.ass")
    subtitles_srt = output_dir / "subtitles.srt"

    ass_candidates = [
        merged_ass,
        output_dir / "subtitles.ass",
        output_dir.parent / "subtitles.ass",
        output_dir.parent / "subtitles" / "subtitles.ass",
    ]
    existing_ass = next((p for p in ass_candidates if p.is_file()), None)

    # Fast path: If full audio and subtitles already exist, reload and align
    if merged_audio.is_file() and merged_audio.stat().st_size > 50000 and existing_ass is not None:
        if not merged_ass.is_file():
            shutil.copy2(existing_ass, merged_ass)
        total_audio_duration = get_audio_duration(merged_audio)
        words = extract_word_timestamps(merged_audio, allow_cpu=allow_cpu)
        aligned_scenes = align_beats_to_word_timestamps(scenes, words, total_audio_duration)
        return aligned_scenes, merged_audio, merged_ass

    # 0. Pre-TTS script & pronunciation linter (Upgrade #5)
    from storyforge.script_linter import lint_script_beats
    lint_report = lint_script_beats(scenes, auto_fix=True)
    if lint_report.issues:
        print(f"  [*] {lint_report.format_summary()}")

    # Warn if llama-server or low VRAM before launching VoiceStudio / Whisper
    check_gpu_vram_warning()

    # 1. Resolve TTS engine (default: gpt-sovits whenever profiles.json has an active profile)
    from storyforge.settings import get_setting
    from storyforge.voice_prep import (
        GPTSoVITSClient,
        PROFILES_PATH as DEFAULT_PROFILES_PATH,
        get_default_gpt_sovits_voice_name,
        resolve_voice_profile,
    )
    from storyforge.voicestudio_client import VoiceStudioClient, shutdown_voicestudio
    from storyforge.vram_guard import get_runtime_flags, unload_tts_and_guard_vram

    rt_flags = get_runtime_flags()
    eff_allow_cpu = bool(rt_flags.get("allow_cpu", False)) if allow_cpu is None else bool(allow_cpu)
    eff_auto_free = (
        bool(rt_flags.get("auto_free_voicestudio", False))
        if auto_free_voicestudio is None
        else bool(auto_free_voicestudio)
    )
    eff_engine_req = tts_engine if tts_engine is not None else rt_flags.get("tts_engine")
    eff_profiles_path = Path(profiles_path) if profiles_path else DEFAULT_PROFILES_PATH
    active_engine = resolve_tts_engine(eff_engine_req, profiles_path=eff_profiles_path)
    use_gpt_sovits = active_engine == "gpt-sovits"

    default_profile_voice = (
        (get_default_gpt_sovits_voice_name(eff_profiles_path) if voice in ("default", "permanent", DEFAULT_VOICE, None, "") else voice)
        if use_gpt_sovits
        else voice
    )

    # Group beats into natural chunks (1–2 sentence chunks & beat-level voice switches for GPT-SoVITS)
    chunks = group_beats_into_chunks(
        scenes,
        max_chunk_words=38 if use_gpt_sovits else 25,
        default_voice=default_profile_voice,
        split_by_voice=True,
        max_sentences=2 if use_gpt_sovits else None,
    )

    # 2. Synthesize beats in strict VRAM-safe sequential passes:
    #    Pass A: GPT-SoVITS primary beats -> stop api_v2.py & free VRAM
    #    Pass B: OmniVoice secondary character beats (only if >= 1 beat routes to OmniVoice) -> free VRAM
    #    Pass C: Stitch all beats in exact original order at 48 kHz + trim + pauses + master
    beats_dir = scratch_root / "tts_beats"
    beats_dir.mkdir(parents=True, exist_ok=True)
    tts_cache_dir = scratch_root / "tts_cache"
    tts_cache_dir.mkdir(parents=True, exist_ok=True)

    def _beat_cache_path(text: str, voice_key: str, engine: str, speed_val: float) -> Path:
        import hashlib
        payload = json.dumps(
            {
                "text": str(text),
                "voice": str(voice_key),
                "engine": str(engine),
                "speed": round(float(speed_val), 4),
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
        return tts_cache_dir / f"{digest}.wav"

    def _restore_from_cache(cache_wav: Path, dst_wav: Path) -> bool:
        if cache_wav.is_file() and cache_wav.stat().st_size > 1000:
            shutil.copy2(cache_wav, dst_wav)
            return True
        return False

    def _store_in_cache(src_wav: Path, cache_wav: Path) -> None:
        if src_wav.is_file() and src_wav.stat().st_size > 1000:
            tmp_cache = cache_wav.with_name(f".{cache_wav.name}.tmp.{os.getpid()}")
            shutil.copy2(src_wav, tmp_cache)
            os.replace(tmp_cache, cache_wav)

    tts_cache_hits = 0
    tts_cache_misses = 0
    auto_stop = get_setting("auto_stop_voicestudio", default=True)
    gsv_client = GPTSoVITSClient()
    vs_client = VoiceStudioClient()
    v_lower = str(voice).lower()
    hex_id = bool(re.match(r"^[0-9a-f]{8}$", v_lower))
    is_vs = (not use_gpt_sovits) and (
        voice in ["default", "permanent", DEFAULT_VOICE, "voicestudio", "candidate", "rooftop", "midnight_thrift", "option_b", "thrift"]
        or v_lower.startswith("voicestudio")
        or v_lower.startswith("vs:")
        or hex_id
    )

    def _classify_chunk(ch: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]], str]:
        c_voice = str(ch.get("voice") or default_profile_voice or voice or "").strip()
        if not use_gpt_sovits:
            return "omnivoice", None, c_voice
        prof = resolve_voice_profile(c_voice, profiles_path=eff_profiles_path)
        if prof is not None:
            eng = str(prof.get("engine") or "gpt-sovits").lower()
            if eng == "omnivoice":
                return "omnivoice", prof, str(prof.get("voice_id") or "f40a915e")
            return "gpt-sovits", prof, str(prof.get("name") or c_voice)
        if c_voice.lower() in ("secondary", "omnivoice"):
            return "omnivoice", None, "f40a915e"
        fallback_prof = resolve_voice_profile(
            default_profile_voice,
            profiles_path=eff_profiles_path,
            engine_filter="gpt-sovits",
        )
        return "gpt-sovits", fallback_prof, str((fallback_prof or {}).get("name") or c_voice)

    classified_chunks = [(c, *_classify_chunk(c)) for c in chunks]
    gsv_items = [(c, prof, target_v) for (c, eng, prof, target_v) in classified_chunks if eng == "gpt-sovits"]
    omni_items = [(c, prof, target_v) for (c, eng, prof, target_v) in classified_chunks if eng == "omnivoice"]

    def _resample_to_48k_mono(data_arr: Any, src_sr: int, target_sr: int = 48000) -> Any:
        import numpy as np

        arr = np.mean(data_arr, axis=1) if data_arr.ndim > 1 else data_arr
        arr = arr.astype(np.float32)
        if src_sr == target_sr or len(arr) == 0:
            return arr
        try:
            import torch
            import torchaudio

            tensor = torch.from_numpy(arr).unsqueeze(0)
            resamp = torchaudio.functional.resample(tensor, src_sr, target_sr)
            return resamp.squeeze(0).numpy().astype(np.float32)
        except Exception:
            out_len = max(1, int(round(len(arr) * float(target_sr) / float(src_sr))))
            x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
            x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
            return np.interp(x_new, x_old, arr).astype(np.float32)

    chunk_audio_map: Dict[int, Tuple[Path, float, float]] = {}

    # ── Pass A: GPT-SoVITS beats ─────────────────────────────────────────────
    if gsv_items:
        started_gsv = False
        if not gsv_client.is_available(timeout=1.5):
            if not gsv_client.ensure_running():
                raise RuntimeError(
                    f"GPT-SoVITS server not reachable at {gsv_client.base_url}. "
                    "Start it with: .venv/bin/python -m storyforge.cli voice-server start"
                )
            started_gsv = True
        try:
            for c, prof, target_v in gsv_items:
                c_idx = c["chunk_index"]
                c_text = c["text"]
                raw_beat_wav = beats_dir / f"beat_{c_idx:03d}.wav"
                trimmed_chunk_wav = chunks_dir / f"trim_chunk_{c_idx:03d}.wav"
                clean_chunk_wav = chunks_dir / f"chunk_{c_idx:03d}.wav"
                gsv_speed = float(base_speed if base_speed is not None else ((prof or {}).get("speed", 1.05)))
                cache_wav = _beat_cache_path(c_text, target_v, "gpt-sovits", gsv_speed)

                if _restore_from_cache(cache_wav, raw_beat_wav):
                    tts_cache_hits += 1
                else:
                    tts_cache_misses += 1
                    if not prof:
                        raise RuntimeError(
                            f"No GPT-SoVITS profile found for voice '{target_v}' in {eff_profiles_path}."
                        )
                    last_err = None
                    for attempt in range(3):
                        try:
                            gsv_client.synthesize(
                                text=c_text,
                                output_path=raw_beat_wav,
                                ref_audio_path=prof["ref_audio"],
                                prompt_text=prof.get("ref_text", ""),
                                language=prof.get("language", "en"),
                                speed=gsv_speed,
                                temperature=float(prof.get("temperature", 0.75)),
                                top_p=float(prof.get("top_p", 0.75)),
                                top_k=int(prof.get("top_k", 15)),
                            )
                            last_err = None
                            break
                        except Exception as err:
                            last_err = err
                            if attempt == 2:
                                raise
                            import time as _time
                            gsv_client.force_stop_workers()
                            _time.sleep(2.0)
                            gsv_client.ensure_running(max_wait_s=90.0)
                            started_gsv = True
                    if last_err is not None:
                        raise last_err
                    _store_in_cache(raw_beat_wav, cache_wav)

                trim_internal_dead_air(raw_beat_wav, trimmed_chunk_wav, max_silence_ms=380.0, threshold_db=-45.0)
                clean_dur = clean_audio_edges(trimmed_chunk_wav, clean_chunk_wav, fade_in_ms=12.0, fade_out_ms=15.0)
                chunk_audio_map[c_idx] = (clean_chunk_wav, clean_dur, c["pause_after_s"])
        finally:
            # Always stop GPT-SoVITS if StoryForge started it (or if Pass B OmniVoice needs the GPU)
            must_stop_gsv = started_gsv or bool(omni_items) or eff_auto_free
            if must_stop_gsv:
                unload_tts_and_guard_vram(
                    stage_name="gptsovits",
                    unload_fn=gsv_client.unload_model,
                    stop_workers_fn=gsv_client.force_stop_workers,
                    auto_free_voicestudio=True if (started_gsv or bool(omni_items)) else eff_auto_free,
                    allow_cpu=eff_allow_cpu,
                )
            else:
                unload_tts_and_guard_vram(
                    stage_name="gptsovits",
                    unload_fn=None,
                    stop_workers_fn=gsv_client.force_stop_workers,
                    auto_free_voicestudio=eff_auto_free,
                    allow_cpu=eff_allow_cpu,
                )

    # ── Pass B: OmniVoice secondary/fallback beats (only if >= 1 beat routes here) ─
    if omni_items:
        need_vs = is_vs or use_gpt_sovits
        if need_vs:
            vs_client.ensure_running()
        try:
            for c, prof, target_v in omni_items:
                c_idx = c["chunk_index"]
                c_text = c["text"]
                raw_beat_wav = beats_dir / f"beat_{c_idx:03d}.wav"
                trimmed_chunk_wav = chunks_dir / f"trim_chunk_{c_idx:03d}.wav"
                clean_chunk_wav = chunks_dir / f"chunk_{c_idx:03d}.wav"
                omni_speed = float(
                    base_speed
                    if base_speed is not None
                    else ((prof or {}).get("speed", 0.95) if prof else 0.95)
                )
                cache_wav = _beat_cache_path(c_text, target_v, "omnivoice", omni_speed)

                if _restore_from_cache(cache_wav, raw_beat_wav):
                    tts_cache_hits += 1
                else:
                    tts_cache_misses += 1
                    dummy_vtt = chunks_dir / f"raw_chunk_{c_idx:03d}.vtt"
                    last_err = None
                    for attempt in range(3):
                        try:
                            synthesize_scene_narration(
                                c_text,
                                raw_beat_wav,
                                dummy_vtt,
                                voice=target_v,
                                rate=rate,
                                pitch=pitch,
                                base_speed=omni_speed,
                                delivery_style=delivery_style,
                            )
                            last_err = None
                            break
                        except Exception as err:
                            last_err = err
                            if not need_vs or attempt == 2:
                                raise
                            import time as _time
                            shutdown_voicestudio()
                            _time.sleep(3.0)
                            vs_client.ensure_running(max_wait_s=60.0)
                    if last_err is not None:
                        raise last_err
                    _store_in_cache(raw_beat_wav, cache_wav)

                trim_internal_dead_air(raw_beat_wav, trimmed_chunk_wav, max_silence_ms=380.0, threshold_db=-45.0)
                clean_dur = clean_audio_edges(trimmed_chunk_wav, clean_chunk_wav, fade_in_ms=12.0, fade_out_ms=15.0)
                chunk_audio_map[c_idx] = (clean_chunk_wav, clean_dur, c["pause_after_s"])
        finally:
            if auto_stop and need_vs:
                shutdown_voicestudio()
            unload_tts_and_guard_vram(
                stage_name="voicestudio_tts",
                unload_fn=shutdown_voicestudio if (auto_stop and need_vs) else None,
                auto_free_voicestudio=eff_auto_free,
                allow_cpu=eff_allow_cpu,
            )

    # ── Pass C: Stitch exact original beat order at 48 kHz + pauses + master ─
    if tts_cache_hits or tts_cache_misses:
        print(f"  [*] TTS beat cache: {tts_cache_hits} hit(s), {tts_cache_misses} synthesized")
    chunk_audio_files: List[Tuple[Path, float, float]] = [
        chunk_audio_map[c["chunk_index"]] for c in chunks if c["chunk_index"] in chunk_audio_map
    ]

    import soundfile as sf
    import numpy as np

    stitched_samples = []
    target_sr = 48000

    for idx, (c_wav, dur, pause_after) in enumerate(chunk_audio_files):
        data, sr = sf.read(str(c_wav), dtype="float32")
        mono_48k = _resample_to_48k_mono(data, int(sr), target_sr=target_sr)
        stitched_samples.append(mono_48k)

        # Add scripted silence pause or clean natural breath gap (40ms) between chunks
        if pause_after > 0.0:
            gap_samples = int(pause_after * target_sr)
            stitched_samples.append(np.zeros((gap_samples,), dtype=np.float32))
        elif idx < len(chunk_audio_files) - 1:
            gap_samples = int(0.040 * target_sr)
            stitched_samples.append(np.zeros((gap_samples,), dtype=np.float32))

    full_audio = np.concatenate(stitched_samples) if stitched_samples else np.zeros((target_sr,), dtype=np.float32)
    raw_stitched = (scratch_root / "stitched_raw.wav") if master_audio else merged_audio
    sf.write(str(raw_stitched), full_audio, target_sr)
    if master_audio:
        try:
            master_voiceover(raw_stitched, merged_audio, target_lufs=-15.0, true_peak=-1.5)
            total_audio_duration = get_audio_duration(merged_audio)
        except Exception as exc:
            print(f"  [!] Voiceover mastering fallback ({exc}); keeping raw stitched audio.")
            shutil.copy2(raw_stitched, merged_audio)
            total_audio_duration = float(len(full_audio)) / float(target_sr)
    else:
        total_audio_duration = float(len(full_audio)) / float(target_sr)

    # 4. Faster-Whisper word alignment & active karaoke subtitles (mapped back to clean subtitle_text)
    words = extract_word_timestamps(merged_audio, allow_cpu=allow_cpu)
    aligned_scenes = align_beats_to_word_timestamps(scenes, words, total_audio_duration)
    caption_words = build_subtitle_words_from_beats(aligned_scenes, words)

    if caption_words:
        chunks_words = _smart_chunk_words(caption_words, max_words=3)
        dialogues = []
        for idx, c in enumerate(chunks_words):
            if c:
                next_c_start = (chunks_words[idx + 1][0]["start"]) if idx < len(chunks_words) - 1 and chunks_words[idx + 1] else None
                dialogues.extend(_chunk_to_word_level_ass_dialogues(c, time_offset=0.0, next_chunk_start=next_c_start))
        _write_styled_ass(dialogues, merged_ass, aspect_ratio=aspect_ratio)

        # Write matching SRT subtitles ONLY when requested
        if export_srt:
            srt_lines = []
            for idx, c in enumerate(chunks_words, start=1):
                if not c:
                    continue
                c_start = c[0]["start"]
                c_end = c[-1]["end"]
                c_text = " ".join(w["word"] for w in c)
                def _to_srt_time(t):
                    hrs = int(t // 3600)
                    mins = int((t % 3600) // 60)
                    secs = int(t % 60)
                    ms = int(round((t - int(t)) * 1000))
                    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"
                srt_lines.append(f"{idx}\n{_to_srt_time(c_start)} --> {_to_srt_time(c_end)}\n{c_text}\n")
            subtitles_srt.write_text("\n".join(srt_lines), encoding="utf-8")
    else:
        # Fallback empty or proportional ASS
        _write_styled_ass([], merged_ass, aspect_ratio=aspect_ratio)

    # 5. Extract scene audio reference slices into scratch dir only (no loose bloat in output/)
    scene_audios_dir = scratch_root / "scenes"
    scene_audios_dir.mkdir(parents=True, exist_ok=True)
    for idx, sc in enumerate(aligned_scenes, start=1):
        sc_path = scene_audios_dir / f"scene_{idx:02d}.wav"
        sc["audio_path"] = sc_path
        start_samp = int(sc["start_time"] * target_sr)
        end_samp = min(len(full_audio), int(sc["end_time"] * target_sr))
        if end_samp > start_samp:
            sf.write(str(sc_path), full_audio[start_samp:end_samp], target_sr)

    return aligned_scenes, merged_audio, merged_ass


def _merge_scene_audios(scene_audios: List[Tuple[Path, float, float]], out_path: Path):
    """Concatenate scene audios with padded silence buffers."""
    filter_parts = []
    inputs = []
    for idx, (path, dur, pad) in enumerate(scene_audios):
        inputs.extend(["-i", str(path)])
        # Pad each audio stream with pad seconds of silence
        filter_parts.append(f"[{idx}:a]apad=pad_dur={pad:.2f}[a{idx}]")

    concat_inputs = "".join(f"[a{i}]" for i in range(len(scene_audios)))
    filter_complex = f"{';'.join(filter_parts)};{concat_inputs}concat=n={len(scene_audios)}:v=0:a=1[outa]"

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[outa]",
        "-c:a", "pcm_s16le",
        str(out_path)
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def _vtt_to_ass_dialogues(vtt_path: Path, time_offset: float) -> List[str]:
    """Fallback: Parse VTT file and convert cues to short-chunk non-overlapping ASS dialogues."""
    dialogues = []
    if not vtt_path.is_file():
        return dialogues

    content = vtt_path.read_text(encoding="utf-8")
    blocks = re.split(r"\n\s*\n", content.strip())

    time_pat = re.compile(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->\s*(\d{2}):(\d{2}):(\d{2})[,.](\d{3})")

    for block in blocks:
        lines = [l.strip() for l in block.splitlines() if l.strip()]
        if not lines:
            continue

        match = None
        text_lines = []
        for line in lines:
            m = time_pat.search(line)
            if m:
                match = m
            elif match and not line.isdigit() and line != "WEBVTT":
                text_lines.append(line)

        if match and text_lines:
            sh, sm, ss, sms = map(int, match.group(1, 2, 3, 4))
            eh, em, es, ems = map(int, match.group(5, 6, 7, 8))
            start_s = sh * 3600 + sm * 60 + ss + sms / 1000.0 + time_offset
            end_s = eh * 3600 + em * 60 + es + ems / 1000.0 + time_offset

            sub_text = " ".join(text_lines).replace("\n", " ").strip()
            if not sub_text:
                continue

            words = sub_text.split()
            if not words:
                continue

            chunk_size = 4
            word_chunks = [words[i:i + chunk_size] for i in range(0, len(words), chunk_size)]
            total_words = len(words)
            cue_dur = max(0.4, end_s - start_s)

            c_curr = start_s
            for c_idx, c_words in enumerate(word_chunks):
                c_ratio = len(c_words) / total_words
                c_dur = cue_dur * c_ratio
                c_start = c_curr
                c_end = min(end_s, c_start + c_dur)
                if c_idx == len(word_chunks) - 1:
                    c_end = end_s
                if c_end <= c_start:
                    c_end = c_start + 0.10

                phrase_str = " ".join(c_words)
                start_str = _format_ass_time(c_start)
                end_str = _format_ass_time(c_end)
                dialogues.append(f"Dialogue: 0,{start_str},{end_str},Default,,0,0,0,,{{\\fs48}}{phrase_str}")
                c_curr = c_end

    return dialogues


def _sanitize_ass_dialogue_events(dialogues: List[str]) -> List[str]:
    """Parse, sort, de-overlap, and clean ASS Dialogue lines.

    Guarantees:
    1. Strictly non-overlapping events: previous subtitle ends before/at next starts.
    2. Start < End always (no zero-duration or negative events).
    3. Chronological sorting by start timestamp.
    4. Eliminates duplicate simultaneous events.
    """
    if not dialogues:
        return []

    parsed = []
    for line in dialogues:
        line_clean = line.strip()
        if not line_clean.startswith("Dialogue:"):
            continue
        parts = line_clean.split(",", 9)
        if len(parts) < 10:
            continue
        try:
            start_sec = _parse_ass_time(parts[1])
            end_sec = _parse_ass_time(parts[2])
        except (ValueError, IndexError):
            continue

        text = parts[9]
        if not text.strip():
            continue

        parsed.append({
            "start": start_sec,
            "end": end_sec,
            "layer": parts[0],
            "style": parts[3],
            "name": parts[4],
            "margin_l": parts[5],
            "margin_r": parts[6],
            "margin_v": parts[7],
            "effect": parts[8],
            "text": text,
        })

    if not parsed:
        return []

    # Sort strictly by start time
    parsed.sort(key=lambda x: (x["start"], x["end"]))

    # Enforce non-overlapping invariant
    for i in range(len(parsed)):
        s = parsed[i]["start"]
        e = parsed[i]["end"]
        if e <= s:
            e = s + 0.05

        if i < len(parsed) - 1:
            next_s = parsed[i + 1]["start"]
            # If current cue overlaps next cue start, clamp current end to next start
            if e > next_s:
                e = next_s
            # If next start is <= current start
            if next_s <= s:
                parsed[i + 1]["start"] = s + 0.05
                next_s = parsed[i + 1]["start"]
                e = next_s

        if e <= s:
            e = s + 0.05

        parsed[i]["start"] = s
        parsed[i]["end"] = e

    # Format into valid ASS Dialogue lines with precise centiseconds
    result = []
    for ev in parsed:
        s_str = _format_ass_time(ev["start"])
        e_str = _format_ass_time(ev["end"])
        if s_str == e_str:
            e_str = _format_ass_time(ev["start"] + 0.02)
        dlg = (
            f"{ev['layer']},{s_str},{e_str},{ev['style']},{ev['name']},"
            f"{ev['margin_l']},{ev['margin_r']},{ev['margin_v']},{ev['effect']},{ev['text']}"
        )
        result.append(dlg)

    return result


def _write_styled_ass(dialogue_lines: List[str], out_path: Path, aspect_ratio: str = "16:9"):
    """Write stylized dynamic safe-zone ASS subtitles with daylight contrast box/stroke.

    Safe areas:
    - 16:9 (main): PlayResX=1920, PlayResY=1080, MarginV=96, Fontsize=46 (clear of HUDs & player bar)
    - 9:16 (shorts): PlayResX=1080, PlayResY=1920, MarginV=490, MarginR=130, Fontsize=48
      (clear of bottom caption overlay, right-side UI buttons, and upper-third eye line)
    """
    clean_lines = _sanitize_ass_dialogue_events(dialogue_lines)
    font_name = get_best_subtitle_font()
    if aspect_ratio == "16:9":
        header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},46,&H00FFFFFF,&H000000FF,&H00000000,&H99000000,-1,0,0,0,100,100,1.2,0,3,8.0,1.5,2,96,96,96,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    else:
        # 9:16 Shorts/Reels portrait safe-zone: clear of bottom caption, right-side buttons, and eye line
        header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},48,&H00FFFFFF,&H000000FF,&H00000000,&H99000000,-1,0,0,0,100,100,1.2,0,3,8.0,1.5,2,80,130,490,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    content = header + "\n".join(clean_lines) + "\n"
    out_path.write_text(content, encoding="utf-8")
