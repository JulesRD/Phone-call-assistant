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
        self.mode = "pyttsx3"
        self.voice_rate = 150

    def _get_engine(self):
        """Create a fresh engine instance for each synthesis.
        
        pyttsx3 on macOS has issues with repeated synthesis,
        so we create a new engine each time.
        """
        engine = pyttsx3.init()
        engine.setProperty("rate", self.voice_rate)
        return engine

    def synthesize_to_pcm16(self, text: str) -> bytes:
        """
        Retourne bytes PCM16 mono 16kHz (suitable for LiveKit).
        """
        if not text or not text.strip():
            return b""
        
        tmp = f"tmp_tts_{os.getpid()}.wav"
        
        try:
            # Create fresh engine for each synthesis (fixes macOS issue)
            engine = self._get_engine()
            engine.save_to_file(text, tmp)
            engine.runAndWait()
            engine.stop()
            
            # Check if file was created
            if not os.path.exists(tmp):
                print(f"TTS Error: File {tmp} was not created")
                return b""
            
            # Check file size
            if os.path.getsize(tmp) == 0:
                print(f"TTS Error: File {tmp} is empty")
                os.remove(tmp)
                return b""
            
            # macOS saves as AIFF/AIFC sometimes despite extension
            seg = AudioSegment.from_file(tmp).set_frame_rate(self.sample_rate).set_channels(1)
            out = io.BytesIO()
            seg.export(out, format="wav")
            out.seek(0)
            pcm, sr = sf.read(out)
            pcm16 = (pcm * (2**15 - 1)).astype("int16").tobytes()
            
            return pcm16
            
        except Exception as e:
            print(f"TTS Error: {e}")
            return b""
        finally:
            # Clean up temp file
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except:
                    pass
