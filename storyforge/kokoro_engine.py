"""Kokoro TTS Engine for StoryForge: Free, High-Quality Local Narration with GPU/CPU support."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

VOICE_CATEGORIES = {
    "male": ["am_adam", "am_onyx", "am_michael"],
    "female": ["af_heart", "af_bella", "af_sarah"],
}

ALL_TEST_VOICES = VOICE_CATEGORIES["male"] + VOICE_CATEGORIES["female"]

BENCHMARK_TEST_TEXT = (
    "At exactly 2:17 AM, your phone rings.\n\n"
    "The caller ID shows your own name.\n\n"
    "You answer.\n\n"
    "For three seconds, there's only silence.\n\n"
    "Then you hear your own voice whisper...\n\n"
    "Don't open the door."
)


def get_venv_python() -> Path:
    """Return path to isolated venv python interpreter."""
    repo_root = Path(__file__).resolve().parent.parent
    venv_py = repo_root / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return venv_py
    return Path(sys.executable)


def detect_device() -> Tuple[str, Dict[str, Any]]:
    """Detect NVIDIA GPU availability and CUDA support with CPU fallback."""
    venv_py = get_venv_python()
    detect_script = (
        "import json, torch\n"
        "cuda = torch.cuda.is_available()\n"
        "info = {'cuda_available': cuda}\n"
        "if cuda:\n"
        "    info['device_name'] = torch.cuda.get_device_name(0)\n"
        "    info['vram_mb'] = round(torch.cuda.get_device_properties(0).total_memory / (1024*1024))\n"
        "    info['device'] = 'cuda'\n"
        "else:\n"
        "    info['device'] = 'cpu'\n"
        "print(json.dumps(info))\n"
    )
    try:
        res = subprocess.run([str(venv_py), "-c", detect_script], capture_output=True, text=True, timeout=10)
        if res.returncode == 0:
            data = json.loads(res.stdout.strip())
            return data.get("device", "cpu"), data
    except Exception as e:
        pass
    return "cpu", {"cuda_available": False, "device": "cpu"}


class KokoroEngine:
    """Interface to Kokoro-82M TTS running locally in isolated venv."""

    def __init__(self, device: Optional[str] = None):
        self.venv_python = get_venv_python()
        detected_dev, self.hw_info = detect_device()
        self.device = device or detected_dev

    def verify_voices(self) -> Dict[str, bool]:
        """Verify each target voice ID against the installed Kokoro version."""
        script = (
            "import json\n"
            "from kokoro import KPipeline\n"
            "target = ['am_adam', 'am_onyx', 'am_michael', 'af_heart', 'af_bella', 'af_sarah']\n"
            "pipeline = KPipeline(lang_code='a')\n"
            "res = {}\n"
            "for v in target:\n"
            "    try:\n"
            "        pipeline.load_voice(v)\n"
            "        res[v] = True\n"
            "    except Exception as e:\n"
            "        res[v] = False\n"
            "print(json.dumps(res))\n"
        )
        try:
            res = subprocess.run([str(self.venv_python), "-c", script], capture_output=True, text=True, timeout=300)
            if res.returncode == 0:
                for line in reversed(res.stdout.splitlines()):
                    line = line.strip()
                    if line.startswith("{") and line.endswith("}"):
                        return json.loads(line)
        except Exception as e:
            print(f"[Kokoro] Voice verification error: {e}")
        return {v: False for v in ALL_TEST_VOICES}

    def synthesize(
        self,
        text: str,
        output_wav: Path,
        voice: str = "am_adam",
        speed: float = 1.15,
        pause_duration: float = 0.22,
        target_sr: int = 48000,
    ) -> float:
        """Synthesize natural narration into 48kHz WAV audio file and return duration."""
        output_wav = Path(output_wav)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        temp_wav = output_wav.with_suffix(".tmp24k.wav")

        script = (
            "import sys, numpy as np, soundfile as sf\n"
            "from kokoro import KPipeline\n"
            "text = sys.argv[1]\n"
            "out_file = sys.argv[2]\n"
            "voice = sys.argv[3]\n"
            "speed = float(sys.argv[4])\n"
            "pause = float(sys.argv[5])\n"
            "lang = 'b' if voice.startswith('b') else 'a'\n"
            "pipeline = KPipeline(lang_code=lang)\n"
            "if voice == 'puck_calibrated':\n"
            "    v_puck = pipeline.load_voice('am_puck')\n"
            "    v_onyx = pipeline.load_voice('am_onyx')\n"
            "    voice_obj = 0.65 * v_puck + 0.35 * v_onyx\n"
            "else:\n"
            "    voice_obj = voice\n"
            "audio_segments = []\n"
            "paragraphs = [p.strip() for p in text.split('\\n\\n') if p.strip()]\n"
            "if not paragraphs:\n"
            "    paragraphs = [text]\n"
            "silence_gap = np.zeros(int(24000 * max(0.05, pause)), dtype=np.float32)\n"
            "for i, p in enumerate(paragraphs):\n"
            "    for _, _, audio in pipeline(p, voice=voice_obj, speed=speed):\n"
            "        if audio is not None and len(audio) > 0:\n"
            "            audio_segments.append(np.asarray(audio, np.float32))\n"
            "    if i < len(paragraphs) - 1:\n"
            "        audio_segments.append(silence_gap)\n"
            "if audio_segments:\n"
            "    combined = np.concatenate(audio_segments)\n"
            "    sf.write(out_file, combined, 24000)\n"
            "    print(f'{len(combined) / 24000:.3f}')\n"
            "else:\n"
            "    print('0.0')\n"
        )

        res = subprocess.run(
            [str(self.venv_python), "-c", script, text, str(temp_wav), voice, str(speed), str(pause_duration)],
            capture_output=True,
            text=True,
            timeout=600,
        )

        if res.returncode != 0 or not temp_wav.is_file():
            raise RuntimeError(f"Kokoro synthesis failed for voice '{voice}': {res.stderr or res.stdout}")

        # Resample to 48kHz broadcast stereo
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(temp_wav),
                "-ar", str(target_sr), "-ac", "2",
                "-c:a", "pcm_s16le",
                str(output_wav)
            ],
            check=True,
            capture_output=True,
        )

        if temp_wav.exists():
            temp_wav.unlink()

        # Measure accurate duration
        cmd = [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(output_wav)
        ]
        probe_res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return float(probe_res.stdout.strip())
