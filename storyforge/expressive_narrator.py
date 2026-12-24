import os
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import soundfile as sf
import torch
from kokoro import KPipeline, KModel

class ExpressiveNarrator:
    """Expressive Neural Voice Engine with pitch inflection, dynamic pauses, and emotional style steering."""

    def __init__(self, device: Optional[str] = None):
        self.pipeline = KPipeline(lang_code="a")
        self.model: KModel = self.pipeline.model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        
        # Load and pre-cache base voice vectors
        self.v_puck = self.pipeline.load_voice("am_puck").to(self.device)
        self.v_onyx = self.pipeline.load_voice("am_onyx").to(self.device)
        self.v_fenrir = self.pipeline.load_voice("am_fenrir").to(self.device)
        self.v_sky = self.pipeline.load_voice("af_sky").to(self.device)
        self.v_adam = self.pipeline.load_voice("am_adam").to(self.device)

    def get_emotional_voice(self, emotion: str) -> torch.FloatTensor:
        """Compose weighted voice tensor based on emotional state."""
        if emotion == "panic":
            # Terrified, high adrenaline rasp
            return 0.70 * self.v_puck + 0.25 * self.v_fenrir + 0.05 * self.v_sky
        elif emotion == "whisper":
            # Breathy, intimate, horrifying whisper
            return 0.40 * self.v_puck + 0.35 * self.v_onyx + 0.25 * self.v_sky
        elif emotion == "shock":
            # Gut punch, frozen dread
            return 0.50 * self.v_puck + 0.35 * self.v_fenrir + 0.15 * self.v_onyx
        elif emotion == "dread":
            # Subterranean slow dread
            return 0.45 * self.v_puck + 0.50 * self.v_onyx + 0.05 * self.v_fenrir
        else: # "neutral" / "exposition"
            # Calibrated baritone match (106 Hz base)
            return 0.65 * self.v_puck + 0.35 * self.v_onyx

    def synthesize_expressive_segment(
        self,
        phonemes: str,
        voice_pack: torch.FloatTensor,
        speed: float = 1.15,
        pitch_multiplier: float = 1.0,
        pitch_curve: Optional[str] = None, # "rise", "fall", "spike", "none"
        dur_multiplier: float = 1.0,
    ) -> np.ndarray:
        """Synthesize phonemes with direct neural pitch & duration manipulation."""
        ref_s = voice_pack[len(phonemes) - 1].to(self.device)
        input_ids = list(filter(lambda i: i is not None, map(lambda p: self.model.vocab.get(p), phonemes)))
        if not input_ids:
            return np.zeros(0, dtype=np.float32)

        input_ids = torch.LongTensor([[0, *input_ids, 0]]).to(self.device)
        input_lengths = torch.full((input_ids.shape[0],), input_ids.shape[-1], device=self.device, dtype=torch.long)
        text_mask = torch.arange(input_lengths.max()).unsqueeze(0).expand(input_lengths.shape[0], -1).type_as(input_lengths)
        text_mask = torch.gt(text_mask + 1, input_lengths.unsqueeze(1)).to(self.device)

        bert_dur = self.model.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = self.model.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = self.model.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = self.model.predictor.lstm(d)
        duration = self.model.predictor.duration_proj(x)
        duration = (torch.sigmoid(duration).sum(axis=-1) / speed) * dur_multiplier
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze()

        indices = torch.repeat_interleave(torch.arange(input_ids.shape[1], device=self.device), pred_dur)
        pred_aln_trg = torch.zeros((input_ids.shape[1], indices.shape[0]), device=self.device)
        pred_aln_trg[indices, torch.arange(indices.shape[0])] = 1
        pred_aln_trg = pred_aln_trg.unsqueeze(0).to(self.device)
        en = d.transpose(-1, -2) @ pred_aln_trg

        F0_pred, N_pred = self.model.predictor.F0Ntrain(en, s)

        # Apply direct pitch modifications
        if pitch_multiplier != 1.0:
            F0_pred = F0_pred * pitch_multiplier

        if pitch_curve == "rise":
            # Pitch rises over the course of the sentence (fear, question, alarm)
            T = F0_pred.shape[-1]
            ramp = torch.linspace(0.95, 1.35, T, device=self.device)
            F0_pred = F0_pred * ramp
        elif pitch_curve == "fall":
            # Pitch drops into gravel / whisper
            T = F0_pred.shape[-1]
            ramp = torch.linspace(1.10, 0.80, T, device=self.device)
            F0_pred = F0_pred * ramp
        elif pitch_curve == "spike":
            # Pitch spikes in the middle (shock / jump)
            T = F0_pred.shape[-1]
            mid = T // 2
            spike = torch.ones(T, device=self.device)
            spike[max(0, mid - T//4):min(T, mid + T//4)] = 1.30
            F0_pred = F0_pred * spike

        t_en = self.model.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ pred_aln_trg
        audio = self.model.decoder(asr, F0_pred, N_pred, ref_s[:, :128]).squeeze()
        return audio.detach().cpu().numpy()

    def generate_dramatic_narration(
        self,
        beats: List[Dict[str, Any]],
        output_wav: Path,
    ) -> float:
        """Render a sequence of emotional beats into a mastered WAV file."""
        all_chunks = []
        
        for idx, beat in enumerate(beats):
            text = beat["text"]
            emotion = beat.get("emotion", "neutral")
            speed = beat.get("speed", 1.15)
            pause_after = beat.get("pause", 0.25)
            pitch_mult = beat.get("pitch_mult", 1.0)
            pitch_curve = beat.get("pitch_curve", "none")
            dur_mult = beat.get("dur_mult", 1.0)
            gain_db = beat.get("gain_db", 0.0)

            voice_pack = self.get_emotional_voice(emotion)
            _, tokens = self.pipeline.g2p(text)

            segment_audio = []
            for gs, ps, tks in self.pipeline.en_tokenize(tokens):
                if ps:
                    chunk = self.synthesize_expressive_segment(
                        ps,
                        voice_pack,
                        speed=speed,
                        pitch_multiplier=pitch_mult,
                        pitch_curve=pitch_curve,
                        dur_multiplier=dur_mult,
                    )
                    if len(chunk) > 0:
                        segment_audio.append(chunk)

            if segment_audio:
                combined_seg = np.concatenate(segment_audio)
                if gain_db != 0.0:
                    combined_seg = combined_seg * (10 ** (gain_db / 20.0))
                all_chunks.append(combined_seg)

            # Insert dramatic silence pause
            if pause_after > 0:
                silence = np.zeros(int(24000 * pause_after), dtype=np.float32)
                all_chunks.append(silence)

        if not all_chunks:
            return 0.0

        full_raw = np.concatenate(all_chunks)
        raw_path = output_wav.with_suffix(".raw.wav")
        sf.write(raw_path, full_raw, 24000)

        # Studio Mastering via FFmpeg (EQ warmth, presence, compression, -14 LUFS)
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg_filter = (
            "highpass=f=75,"
            "lowshelf=f=210:g=3.2:w=0.7,"
            "equalizer=f=3400:t=q:w=1.2:g=2.2,"
            "acompressor=threshold=-17dB:ratio=3.2:attack=8:release=110:makeup=2.0dB,"
            "loudnorm=I=-14:TP=-1.5:LRA=7"
        )
        cmd = [
            "ffmpeg", "-y", "-i", str(raw_path),
            "-af", ffmpeg_filter,
            "-ar", "48000", "-ac", "2",
            str(output_wav)
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return len(full_raw) / 24000
