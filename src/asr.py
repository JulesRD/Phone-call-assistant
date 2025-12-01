# Streaming ASR basé sur Vosk.
# Expose: class VoskASR -> .accept_audio(pcm16_bytes) -> yields tuples (is_final, text)

import json
from vosk import Model, KaldiRecognizer

class VoskASR:
    def __init__(self, model_path="models/vosk-model-small-fr", sample_rate=16000):
        self.model = Model(model_path)
        self.rec = KaldiRecognizer(self.model, sample_rate)
        self.sample_rate = sample_rate

    def accept_audio(self, pcm16_bytes: bytes):
        """
        Envoie des bytes PCM16 mono 16kHz à Vosk.
        Retourne None si pas de résultat, ou (is_final, text).
        """
        if len(pcm16_bytes) == 0:
            return None
        if self.rec.AcceptWaveform(pcm16_bytes):
            res = json.loads(self.rec.Result())
            text = res.get("text", "")
            return True, text
        else:
            res = json.loads(self.rec.PartialResult())
            # partial: format {"partial":"..."}
            partial = res.get("partial", "")
            return False, partial

    def finalize(self):
        final = json.loads(self.rec.FinalResult())
        return final.get("text", "")
