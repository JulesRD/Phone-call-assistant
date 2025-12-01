import asyncio
import server_audio_io
import websockets

async def main():
    print("Démarrage WebSocket sur ws://0.0.0.0:8765")
    server = await websockets.serve(server_audio_io.handle_ws, "0.0.0.0", 8765)
    await server.wait_closed()

if __name__ == "__main__":
    asyncio.run(main())
