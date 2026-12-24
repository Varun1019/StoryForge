"""ElevenLabs API client for StoryForge narration and cinematic sound generation.

Supports:
- Text-to-speech with expressive narrative models (eleven_multilingual_v2, eleven_turbo_v2_5)
- Voice discovery and preview metadata
- Sound effect generation via ElevenLabs Sound Effects API
- Safe credential resolution (never logged or exposed)
- Usage and character quota inspection
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Any, List, Optional


ELEVENLABS_BASE_URL = "https://api.elevenlabs.io/v1"

# Curated storytelling voice IDs for cinematic narration
CURATED_NARRATIVE_VOICES = {
    "adam": {
        "voice_id": "pNInz6obpgDQGcFmaJgB",
        "name": "Adam",
        "description": "Deep, gritty, narrative suspense delivery",
        "style": "Horror / Dark Sci-Fi Storyteller",
    },
    "george": {
        "voice_id": "JBFqnCBsd6RMkjVDRZzb",
        "name": "George",
        "description": "Warm, captivating, British intellectual cadence",
        "style": "Documentary / Mystery Narrator",
    },
    "charlie": {
        "voice_id": "IKne3meq5aSn9XLyUdCD",
        "name": "Charlie",
        "description": "Casual, conversational, intimate personal storytelling",
        "style": "Suspense / Thriller Relatable Witness",
    },
    "callum": {
        "voice_id": "N2lVS1w4EtoT3dr4eOWO",
        "name": "Callum",
        "description": "Intense, dramatic edge, fast escalating pace",
        "style": "Survival / High Stakes Action",
    },
}


DEFAULT_BACKUP_KEY = ""
ELEVENLABS_STATE_FILE = Path.home() / ".storyforge" / "elevenlabs_state.json"


class ElevenLabsError(Exception):
    """Custom exception for ElevenLabs API errors without leaking secrets."""
    pass


class ElevenLabsQuotaExceededError(ElevenLabsError):
    """Raised when account characters or credits are completely exhausted."""
    pass


class ElevenLabsClient:
    """Secure client for ElevenLabs TTS and Sound Effects generation with Dual-Key failover."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        backup_api_key: Optional[str] = None,
        workspace_dir: Optional[Path] = None
    ):
        self.workspace_dir = Path(workspace_dir or Path.cwd()).resolve()
        self._primary_key = api_key or self._resolve_api_key("ELEVENLABS_API_KEY")
        self._backup_key = (
            backup_api_key
            or self._resolve_api_key("ELEVENLABS_BACKUP_API_KEY")
            or DEFAULT_BACKUP_KEY
        )
        self._active_key_name = "primary"
        self._state_file = self.workspace_dir / ".elevenlabs_state.json"
        if not api_key:
            self._init_key_state()

    def _init_key_state(self):
        """Restore active key state to avoid retrying exhausted keys."""
        try:
            target_file = self._state_file if self._state_file.exists() else None
            if target_file and target_file.is_file():
                with open(target_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                    if state.get("primary_exhausted") and self._backup_key:
                        self._active_key_name = "backup"
        except Exception:
            pass

    def _save_key_state(self, primary_exhausted: bool = False, backup_exhausted: bool = False):
        state = {
            "primary_exhausted": primary_exhausted,
            "backup_exhausted": backup_exhausted,
            "active_key": self._active_key_name,
        }
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._state_file, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2)
        except Exception:
            pass

    @property
    def _api_key(self) -> Optional[str]:
        if self._active_key_name == "backup" and self._backup_key:
            return self._backup_key
        return self._primary_key or self._backup_key

    def _resolve_api_key(self, env_var_name: str) -> Optional[str]:
        """Locate API key safely from env or local .env file."""
        if env_var_name in os.environ and os.environ[env_var_name].strip():
            return os.environ[env_var_name].strip()

        env_files = [
            self.workspace_dir / ".env",
            self.workspace_dir / "StoryForge" / ".env",
            Path(__file__).resolve().parent.parent / ".env",
            Path.home() / ".env",
            self.workspace_dir.parent / ".env",
        ]

        for ef in env_files:
            if ef.is_file():
                try:
                    with open(ef, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line.startswith(f"{env_var_name}=") and len(line) > len(env_var_name) + 1:
                                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                                if val:
                                    return val
                except Exception:
                    continue
        return None

    def switch_to_backup(self, reason: str = ""):
        """Switch active key from primary to secondary backup key."""
        if self._active_key_name == "backup":
            return
        if not self._backup_key:
            raise ElevenLabsQuotaExceededError("Primary key exhausted and no backup key configured.")
        
        self._active_key_name = "backup"
        self._save_key_state(primary_exhausted=True, backup_exhausted=False)
        masked_backup = f"{self._backup_key[:6]}...{self._backup_key[-4:]}"
        print(f"  [✔] ElevenLabs: Primary key credit limit reached ({reason}). Switched to backup key ({masked_backup}).")

    def is_configured(self) -> bool:
        """Return True if an API key is available."""
        return bool(self._api_key)

    def _get_headers(self) -> Dict[str, str]:
        if not self._api_key:
            raise ElevenLabsError(
                "ELEVENLABS_API_KEY not configured. Set ELEVENLABS_API_KEY in your environment "
                "or create a .env file with ELEVENLABS_API_KEY=your_key."
            )
        return {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def get_subscription_status(self) -> Dict[str, Any]:
        """Check subscription character balance and tier limits."""
        url = f"{ELEVENLABS_BASE_URL}/user/subscription"
        req = urllib.request.Request(url, headers=self._get_headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return {
                    "tier": data.get("tier", "unknown"),
                    "character_count": data.get("character_count", 0),
                    "character_limit": data.get("character_limit", 0),
                    "remaining_characters": max(
                        0, data.get("character_limit", 0) - data.get("character_count", 0)
                    ),
                    "can_extend": data.get("can_extend_character_limit", False),
                }
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8", "replace")[:200]
            raise ElevenLabsError(f"Subscription query failed (HTTP {e.code}): {err_msg}")
        except Exception as e:
            raise ElevenLabsError(f"Subscription query failed: {str(e)}")

    def list_available_voices(self) -> List[Dict[str, Any]]:
        """List all voices accessible to the account with metadata."""
        url = f"{ELEVENLABS_BASE_URL}/voices"
        req = urllib.request.Request(url, headers=self._get_headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                voices = []
                for v in data.get("voices", []):
                    voices.append({
                        "voice_id": v.get("voice_id"),
                        "name": v.get("name"),
                        "category": v.get("category"),
                        "description": v.get("description") or v.get("labels", {}).get("description", ""),
                        "preview_url": v.get("preview_url"),
                    })
                return voices
        except Exception as e:
            raise ElevenLabsError(f"Failed to fetch voices: {str(e)}")

    def _is_quota_error(self, code: int, message: str) -> bool:
        """Distinguish exhausted credits/quota from transient rate limits or server errors."""
        msg_lower = message.lower()
        quota_indicators = [
            "quota_exceeded",
            "insufficient_credits",
            "character_limit",
            "credit_limit",
            "quota exceeded",
            "credit balance is too low",
            "tier limit reached",
        ]
        if any(ind in msg_lower for ind in quota_indicators):
            return True
        if code in [401, 403] and ("quota" in msg_lower or "credit" in msg_lower):
            return True
        return False

    def generate_narration(
        self,
        text: str,
        output_path: Path,
        voice_id: str = "pNInz6obpgDQGcFmaJgB",  # Default to Adam
        model_id: str = "eleven_turbo_v2_5",
        stability: float = 0.25,
        similarity_boost: float = 0.80,
        style: float = 0.55,
        use_speaker_boost: bool = True,
    ) -> Path:
        """Synthesize expressive narration audio via ElevenLabs REST API with dual-key failover."""
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        url = f"{ELEVENLABS_BASE_URL}/text-to-speech/{voice_id}"
        payload = {
            "text": text,
            "model_id": model_id,
            "voice_settings": {
                "stability": stability,
                "similarity_boost": similarity_boost,
                "style": style,
                "use_speaker_boost": use_speaker_boost,
            },
        }

        body = json.dumps(payload).encode("utf-8")

        import time
        max_rate_limit_retries = 3
        rate_limit_attempts = 0

        while True:
            try:
                req = urllib.request.Request(url, data=body, headers=self._get_headers(), method="POST")
                with urllib.request.urlopen(req, timeout=60) as resp:
                    audio_bytes = resp.read()
                    with open(output_path, "wb") as f:
                        f.write(audio_bytes)
                return output_path

            except urllib.error.HTTPError as e:
                err_msg = e.read().decode("utf-8", "replace")[:300]
                
                # Check 1: Definite quota/credit exhaustion -> failover immediately without retrying dead key
                if self._is_quota_error(e.code, err_msg):
                    if self._active_key_name == "primary" and self._backup_key:
                        self.switch_to_backup(reason=err_msg)
                        continue  # Immediate single retry with backup key
                    else:
                        self._save_key_state(primary_exhausted=True, backup_exhausted=True)
                        raise ElevenLabsQuotaExceededError(
                            f"ElevenLabs credit quota exhausted across both keys: HTTP {e.code} - {err_msg}"
                        )

                # Check 2: Transient rate limit (429) or transient gateway issues (500, 502, 503, 504)
                if e.code in [429, 500, 502, 503, 504]:
                    rate_limit_attempts += 1
                    if rate_limit_attempts > max_rate_limit_retries:
                        # If rate limiting persists on primary, attempt failover before failing out
                        if self._active_key_name == "primary" and self._backup_key:
                            self.switch_to_backup(reason=f"Persistent HTTP {e.code} rate limit")
                            rate_limit_attempts = 0
                            continue
                        raise ElevenLabsError(f"TTS synthesis failed after {max_rate_limit_retries} attempts: HTTP {e.code} - {err_msg}")
                    sleep_sec = 2.0 * rate_limit_attempts
                    time.sleep(sleep_sec)
                    continue

                raise ElevenLabsError(f"TTS synthesis failed (HTTP {e.code}): {err_msg}")

            except Exception as e:
                rate_limit_attempts += 1
                if rate_limit_attempts > max_rate_limit_retries:
                    raise ElevenLabsError(f"TTS synthesis failed: {str(e)}")
                time.sleep(2.0 * rate_limit_attempts)

    def generate_sound_effect(
        self,
        prompt: str,
        output_path: Path,
        duration_seconds: float = 2.0,
        prompt_influence: float = 0.3,
        loop: bool = False,
    ) -> Path:
        """Generate a custom cinematic sound effect via ElevenLabs Sound Effects API."""
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        url = f"{ELEVENLABS_BASE_URL}/sound-generation"
        payload = {
            "text": prompt,
            "model_id": "eleven_text_to_sound_v2",
            "duration_seconds": duration_seconds,
            "prompt_influence": prompt_influence,
            "output_format": "mp3_44100_192",
        }
        if loop:
            payload["loop"] = True

        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=self._get_headers(), method="POST")

        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                audio_bytes = resp.read()
                with open(output_path, "wb") as f:
                    f.write(audio_bytes)
            return output_path
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8", "replace")[:300]
            raise ElevenLabsError(f"Sound effect generation failed (HTTP {e.code}): {err_msg}")
        except Exception as e:
            raise ElevenLabsError(f"Sound effect generation failed: {str(e)}")
