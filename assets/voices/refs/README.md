# Voice Reference Clips

Place clean, mono, noise-free **5–10 second** reference `.wav` clip(s) in this directory for optional local voice cloning (GPT-SoVITS / VoiceStudio).

Example:
```text
assets/voices/refs/
  narrator.wav
  narrator.txt   # Exact verbatim transcript of narrator.wav
```

Register a reference clip with:
```bash
python -m storyforge.cli voice-setup --add narrator=assets/voices/refs/narrator.wav
```

Audio binaries in this directory are excluded by `.gitignore`.
