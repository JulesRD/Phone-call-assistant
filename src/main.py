import json
import logging
import uuid
from datetime import datetime
from typing import List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from .database import get_db, engine
from .models import Base, CallSession, Log
from .schemas import Session as SessionSchema, Log as LogSchema

# Try to import local AI modules. If they fail (e.g. missing models), we'll handle it gracefully.
try:
    from .server_audio_io import ConnectionState
    from .llm import build_prompt
    AI_AVAILABLE = True
except Exception as e:
    logging.error(f"AI modules could not be imported: {e}")
    AI_AVAILABLE = False
    # Define dummy ConnectionState for the server to start
    class ConnectionState:
        def __init__(self):
            raise ImportError("AI modules not available")

# Initialize DB
Base.metadata.create_all(bind=engine)

from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Phone Call Assistant", version="3.0")

app.mount("/dashboard", StaticFiles(directory="static", html=True), name="dashboard")

app.add_middleware(

    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Phone Call Assistant API is running."}

@app.get("/sessions", response_model=List[SessionSchema])
def get_sessions(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    sessions = db.query(CallSession).order_by(CallSession.start_time.desc()).offset(skip).limit(limit).all()
    return sessions

@app.get("/sessions/{session_id}", response_model=SessionSchema)
def get_session(session_id: str, db: Session = Depends(get_db)):
    session = db.query(CallSession).filter(CallSession.id == session_id).first()
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return session

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, db: Session = Depends(get_db)):
    await websocket.accept()
    
    # Create a new session record
    session_id = str(uuid.uuid4())
    db_session = CallSession(id=session_id, start_time=datetime.utcnow(), client_id=websocket.client.host)
    db.add(db_session)
    db.commit()
    
    print(f"New connection: {session_id}")

    try:
        if not AI_AVAILABLE:
            await websocket.send_text(json.dumps({"error": "AI backend unavailable"}))
            return

        try:
            state = ConnectionState()
        except Exception as e:
            logging.error(f"Failed to initialize AI state: {e}")
            await websocket.send_text(json.dumps({"error": f"AI initialization failed: {str(e)}"}))
            return

        
        # Helper to log events
        def log_event(role: str, content: str):
            log_entry = Log(session_id=session_id, role=role, content=content)
            db.add(log_entry)
            db.commit()

        log_event("system", "Connection established")

        while True:
            message = await websocket.receive()
            
            if "bytes" in message:
                # Audio frame
                data = message["bytes"]
                # Pass to ASR
                res = state.asr.accept_audio(data)
                if res:
                    is_final, text = res
                    if is_final:
                        print(f"ASR Final: {text}")
                        log_event("user", text)
                        
                        # LLM
                        state.context.append(("User", text))
                        prompt = build_prompt(state.context[-6:], text)
                        
                        # Generate reply
                        # Note: synchronous call in async loop might block. Ideally run in executor.
                        reply = state.llm.generate(prompt)
                        print(f"Assistant: {reply}")
                        log_event("agent", reply)
                        state.context.append(("Assistant", reply))
                        
                        # TTS
                        pcm16 = state.tts.synthesize_to_pcm16(reply)
                        await websocket.send_bytes(pcm16)
                    else:
                        # Partial result
                        # await websocket.send_text(json.dumps({"type": "partial", "text": text}))
                        pass
            
            elif "text" in message:
                # Control message
                data_str = message["text"]
                try:
                    data = json.loads(data_str)
                    cmd = data.get("cmd")
                    if cmd == "finalize":
                        final_text = state.asr.finalize()
                        log_event("user", final_text)
                        
                        state.context.append(("User", final_text))
                        prompt = build_prompt(state.context[-6:], final_text)
                        reply = state.llm.generate(prompt)
                        log_event("agent", reply)
                        
                        state.context.append(("Assistant", reply))
                        pcm16 = state.tts.synthesize_to_pcm16(reply)
                        await websocket.send_bytes(pcm16)
                    elif cmd == "ping":
                        await websocket.send_text(json.dumps({"type": "pong"}))
                except json.JSONDecodeError:
                    pass

    except WebSocketDisconnect:
        print(f"Client disconnected: {session_id}")
        db_session.end_time = datetime.utcnow()
        db.commit()
    except Exception as e:
        print(f"Error in websocket: {e}")
        logging.error(e)
        await websocket.close()
