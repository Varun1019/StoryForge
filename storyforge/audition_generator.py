"""Audition generator for StoryForge narrator benchmarking."""

from __future__ import annotations

import sys
from pathlib import Path
from storyforge.elevenlabs_client import ElevenLabsClient, CURATED_NARRATIVE_VOICES

AUDITION_TEXT = "This building has twelve floors. So why is there a thirteenth button?"

def generate_auditions():
    client = ElevenLabsClient()
    if not client.is_configured():
        print("[!] ELEVENLABS_API_KEY is not configured yet.")
        print(f"    Add it to {Path(__file__).resolve().parent.parent / '.env'} as:")
        print("    ELEVENLABS_API_KEY=your_key_here")
        return False

    out_dir = Path(__file__).resolve().parent.parent / "output" / "auditions"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[*] ElevenLabs configured. Testing TTS permissions...")
    try:
        sub = client.get_subscription_status()
        print(f"    Tier: {sub['tier']}, Remaining chars: {sub['remaining_characters']}")
    except Exception as e:
        print(f"    [!] Subscription query skipped (restricted key permissions): {e}")

    voices_to_test = ["adam", "george", "charlie"]
    for vname in voices_to_test:
        vinfo = CURATED_NARRATIVE_VOICES[vname]
        out_file = out_dir / f"audition_{vname}.mp3"
        print(f"[*] Synthesizing {vinfo['name']} ({vinfo['style']})...")
        try:
            client.generate_narration(
                text=AUDITION_TEXT,
                output_path=out_file,
                voice_id=vinfo["voice_id"]
            )
            print(f"    [✔] Saved: {out_file.name}")
        except Exception as e:
            print(f"    [X] Failed: {e}")
    return True

if __name__ == "__main__":
    generate_auditions()
