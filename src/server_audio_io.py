# WebSocket server that receives PCM16 chunks, passes to ASR -> LLM -> TTS and returns PCM16 audio
# Protocol (simple): binary frames = raw PCM16 chunk from client.
# When client sends a text control frame (utf-8 JSON), server may reply similarly.
# IMPORTANT: adapter to LiveKit: LiveKit can be configured to forward audio to a websocket or your ingestion.

import asyncio
import websockets
import json
from .asr import VoskASR
from .llm import LocalLLM, build_prompt
from .tts import LocalTTS

# queues per connection
class ConnectionState:
    def __init__(self):
        self.asr = VoskASR(model_path="models/vosk-model-small-fr", sample_rate=16000)
        self.llm = LocalLLM()
        self.tts = LocalTTS()
        self.context = []  # conversation history

async def handle_ws(websocket):
    print("Client connecté")
    state = ConnectionState()
    try:
        async for message in websocket:
            # check if binary (audio) or text (control)
            if isinstance(message, bytes):
                # pass to ASR
                res = state.asr.accept_audio(message)
                if res:
                    is_final, text = res
                    if is_final:
                        print("ASR final:", text)
                        # append user turn and run llm
                        state.context.append(("User", text))
                        prompt = build_prompt(state.context[-6:], text)
                        reply = state.llm.generate(prompt)
                        state.context.append(("Assistant", reply))
                        # synthesize reply
                        pcm16 = state.tts.synthesize_to_pcm16(reply)
                        # send back as binary chunks (you may chunk further)
                        await websocket.send(pcm16)
                    else:
                        # optional: handle partial (display only)
                        partial = text
                        # you can send back partial text as JSON
                        await websocket.send(json.dumps({"type":"partial_asr","text":partial}))
            else:
                # text message (utf-8) control
                data = json.loads(message)
                if data.get("cmd") == "finalize":
                    final_text = state.asr.finalize()
                    state.context.append(("User", final_text))
                    prompt = build_prompt(state.context[-6:], final_text)
                    reply = state.llm.generate(prompt)
                    state.context.append(("Assistant", reply))
                    pcm16 = state.tts.synthesize_to_pcm16(reply)
                    await websocket.send(pcm16)
                elif data.get("cmd") == "ping":
                    await websocket.send(json.dumps({"type":"pong"}))

    except websockets.exceptions.ConnectionClosed:
        print("Client déconnecté")
