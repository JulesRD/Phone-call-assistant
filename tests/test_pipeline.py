# test_client.py
# Petit client local pour tester la pipeline IA
# 1. Charge un wav PCM16/16kHz
# 2. Envoie en websocket (binaire)
# 3. Affiche les partial ASR
# 4. Reçoit la réponse TTS et la sauvegarde en reply.wav

import asyncio
import websockets
import soundfile as sf
import json

WS_URL = "ws://localhost:8765"

AUDIO_FILE = "test.wav"  # ton fichier audio d'entrée
OUTPUT_REPLY = "reply.wav"


async def main():
    print(f"Connexion à {WS_URL}…")
    async with websockets.connect(WS_URL) as ws:
        print("Connecté !")

        # lire fichier PCM16/16kHz mono
        pcm, sr = sf.read(AUDIO_FILE, dtype="int16")
        if sr != 16000:
            raise ValueError("Le wav doit être en 16kHz !")
        if pcm.ndim != 1:
            raise ValueError("Le wav doit être mono !")

        pcm_bytes = pcm.tobytes()

        print(f"Envoi audio : {len(pcm_bytes)} bytes")

        # on envoie l'audio en plusieurs chunks (simule streaming)
        CHUNK = 3200  # 100ms à 16kHz
        for i in range(0, len(pcm_bytes), CHUNK):
            await ws.send(pcm_bytes[i:i + CHUNK])
            # on attend une petite latence
            await asyncio.sleep(0.05)

            # lecture non-bloquante des retours
            try:
                message = await asyncio.wait_for(ws.recv(), timeout=0.01)
                if isinstance(message, bytes):
                    # c’est probablement déjà la réponse TTS !
                    print("Réponse TTS reçue (en avance).")
                    with open(OUTPUT_REPLY, "wb") as f:
                        f.write(message)
                    print("↳ reply.wav écrit.")
                else:
                    # texte JSON (partial ASR)
                    data = json.loads(message)
                    if data.get("type") == "partial_asr":
                        print("Partial ASR:", data["text"])
            except asyncio.TimeoutError:
                pass

        # une fois fini, demander finalisation
        print("Envoi finalize()…")
        await ws.send(json.dumps({"cmd": "finalize"}))

        # attendre réponse finale TTS
        reply_audio = await ws.recv()
        if isinstance(reply_audio, bytes):
            print("Réponse TTS finale reçue ✔")
            with open(OUTPUT_REPLY, "wb") as f:
                f.write(reply_audio)
            print("↳ reply.wav enregistré.")
        else:
            print("Réponse inattendue :", reply_audio)

        print("Test terminé !")


if __name__ == "__main__":
    asyncio.run(main())
