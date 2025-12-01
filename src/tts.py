# tts.py
# Convertit texte -> PCM16 16kHz bytes.
import os
import io
import soundfile as sf

import pyttsx3
from pydub import AudioSegment

class LocalTTS:
    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.engine = pyttsx3.init()
        self.mode = "pyttsx3"
        # ensure voice rate etc.
        self.engine.setProperty("rate", 150)

    def synthesize_to_pcm16(self, text: str) -> bytes:
        """
        Retourne bytes PCM16 mono 16kHz (suitable for LiveKit).
        """
        # pyttsx3: write to file via pydub
        tmp = "tmp_tts_pyttsx3.wav"
        # pyttsx3 can save audio by directing to file through engine.save_to_file
        self.engine.save_to_file(text, tmp)
        self.engine.runAndWait()
        try:
            # macOS saves as AIFF/AIFC sometimes despite extension
            seg = AudioSegment.from_file(tmp).set_frame_rate(self.sample_rate).set_channels(1)
        except Exception:
             # Fallback or re-raise
             raise
        out = io.BytesIO()
        seg.export(out, format="wav")
        out.seek(0)
        pcm, sr = sf.read(out)
        pcm16 = (pcm * (2**15 - 1)).astype("int16").tobytes()
        os.remove(tmp)
        return pcm16
