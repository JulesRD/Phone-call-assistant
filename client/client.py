import asyncio
import websockets
import pyaudio
import sys
import json

# Audio configuration
# Must match server expectations: 16kHz, Mono, PCM16
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
CHUNK = 4000  # 0.25s chunks for responsiveness

async def receive_audio(websocket, stream):
    """Ecoute les messages du serveur (Audio TTS ou JSON) et joue l'audio."""
    try:
        async for message in websocket:
            if isinstance(message, bytes):
                # C'est de l'audio (TTS), on le joue
                stream.write(message)
            else:
                # C'est du texte (JSON logs/control)
                print(f"\n[Server]: {message}")
    except websockets.exceptions.ConnectionClosed:
        print("Connexion fermée par le serveur.")

async def send_audio(websocket, stream):
    """Enregistre le micro et envoie au serveur."""
    print("Enregistrement en cours... Parlez maintenant (Ctrl+C pour arrêter)")
    loop = asyncio.get_event_loop()
    try:
        while True:
            # Lecture non-bloquante via executor
            data = await loop.run_in_executor(None, lambda: stream.read(CHUNK, exception_on_overflow=False))
            await websocket.send(data)
            await asyncio.sleep(0.01) 
    except KeyboardInterrupt:
        print("Arrêt de l'enregistrement.")

async def main():
    uri = "ws://localhost:8000/ws"
    p = pyaudio.PyAudio()

    try:
        # Ouverture du flux audio (Input + Output)
        stream = p.open(format=FORMAT,
                        channels=CHANNELS,
                        rate=RATE,
                        input=True,
                        output=True,
                        frames_per_buffer=CHUNK)
    except OSError as e:
        print(f"Erreur audio: {e}")
        print("Assurez-vous d'avoir PortAudio installé (brew install portaudio) et un micro connecté.")
        return

    try:
        async with websockets.connect(uri) as websocket:
            print(f"Connecté à {uri}")
            
            # Tâche pour recevoir l'audio (TTS)
            receiver_task = asyncio.create_task(receive_audio(websocket, stream))
            # Tâche pour envoyer l'audio (Micro)
            sender_task = asyncio.create_task(send_audio(websocket, stream))
            
            # Attendre que l'une des tâches se termine (ou Ctrl+C)
            await asyncio.wait(
                [receiver_task, sender_task],
                return_when=asyncio.FIRST_COMPLETED,
            )
            
            sender_task.cancel()
            receiver_task.cancel()

    except ConnectionRefusedError:
        print("Impossible de se connecter au serveur. Vérifiez qu'il tourne sur localhost:8000.")
    finally:
        print("Fermeture du client.")
        stream.stop_stream()
        stream.close()
        p.terminate()

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
