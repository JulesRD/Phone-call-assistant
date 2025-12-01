import json
import logging
import uuid
from datetime import datetime
from typing import List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Depends, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from .database import get_db, engine
from .models import Base, CallSession, Log
from .schemas import Session as SessionSchema, Log as LogSchema

# Import LiveKit utilities
try:
    from .livekit_utils import (
        LiveKitTokenGenerator,
        LiveKitRoomManager,
        generate_room_name,
        generate_participant_identity
    )
    from .config import get_config
    LIVEKIT_AVAILABLE = True
except ImportError as e:
    logging.warning(f"LiveKit utilities not available: {e}")
    LIVEKIT_AVAILABLE = False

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

# Mount static files at both /dashboard and /static
app.mount("/dashboard", StaticFiles(directory="static", html=True), name="dashboard")
app.mount("/static", StaticFiles(directory="static"), name="static")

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


# =============================================================================
# LiveKit API Endpoints
# =============================================================================

class TokenRequest(BaseModel):
    """Request body for token generation."""
    room_name: Optional[str] = None
    identity: Optional[str] = None
    name: Optional[str] = None
    is_agent: bool = False


class TokenResponse(BaseModel):
    """Response containing access token and connection info."""
    token: str
    room_name: str
    identity: str
    livekit_url: str


class RoomResponse(BaseModel):
    """Response containing room information."""
    name: str
    sid: str
    num_participants: int
    creation_time: int


@app.get("/livekit/status")
async def livekit_status():
    """Check if LiveKit is configured and available."""
    if not LIVEKIT_AVAILABLE:
        return JSONResponse(
            status_code=503,
            content={
                "available": False,
                "message": "LiveKit SDK not installed. Run: pip install livekit livekit-api"
            }
        )
    
    try:
        config = get_config()
        if not config.livekit.is_configured:
            return JSONResponse(
                status_code=503,
                content={
                    "available": False,
                    "message": "LiveKit not configured. Set LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET environment variables."
                }
            )
        
        return {
            "available": True,
            "livekit_url": config.livekit.url,
            "message": "LiveKit is configured and ready"
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={
                "available": False,
                "message": f"LiveKit configuration error: {str(e)}"
            }
        )


@app.post("/livekit/token", response_model=TokenResponse)
async def generate_livekit_token(request: TokenRequest):
    """Generate a LiveKit access token for joining a room.
    
    This endpoint generates JWT tokens for participants to join LiveKit rooms.
    Use this to authenticate web clients before connecting to WebRTC calls.
    """
    if not LIVEKIT_AVAILABLE:
        raise HTTPException(
            status_code=503,
            detail="LiveKit is not available. Install with: pip install livekit livekit-api"
        )
    
    try:
        config = get_config()
        if not config.livekit.is_configured:
            raise HTTPException(
                status_code=503,
                detail="LiveKit not configured. Set environment variables."
            )
        
        # Generate or use provided values
        room_name = request.room_name or generate_room_name()
        identity = request.identity or generate_participant_identity()
        
        # Create token generator
        generator = LiveKitTokenGenerator(config.livekit)
        
        # Generate appropriate token
        if request.is_agent:
            token = generator.generate_agent_token(room_name, identity)
        else:
            token = generator.generate_caller_token(
                room_name,
                identity,
                name=request.name
            )
        
        return TokenResponse(
            token=token,
            room_name=room_name,
            identity=identity,
            livekit_url=config.livekit.url
        )
        
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logging.error(f"Token generation error: {e}")
        raise HTTPException(status_code=500, detail=f"Token generation failed: {str(e)}")


@app.get("/livekit/rooms", response_model=List[RoomResponse])
async def list_livekit_rooms():
    """List all active LiveKit rooms."""
    if not LIVEKIT_AVAILABLE:
        raise HTTPException(status_code=503, detail="LiveKit not available")
    
    try:
        config = get_config()
        if not config.livekit.is_configured:
            raise HTTPException(status_code=503, detail="LiveKit not configured")
        
        manager = LiveKitRoomManager(config.livekit)
        rooms = await manager.list_rooms()
        await manager.close()
        
        return [
            RoomResponse(
                name=room.name,
                sid=room.sid,
                num_participants=room.num_participants,
                creation_time=room.creation_time
            )
            for room in rooms
        ]
        
    except Exception as e:
        logging.error(f"Error listing rooms: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/livekit/rooms/{room_name}", response_model=RoomResponse)
async def create_livekit_room(room_name: str):
    """Create a new LiveKit room."""
    if not LIVEKIT_AVAILABLE:
        raise HTTPException(status_code=503, detail="LiveKit not available")
    
    try:
        config = get_config()
        if not config.livekit.is_configured:
            raise HTTPException(status_code=503, detail="LiveKit not configured")
        
        manager = LiveKitRoomManager(config.livekit)
        room = await manager.create_room(room_name)
        await manager.close()
        
        return RoomResponse(
            name=room.name,
            sid=room.sid,
            num_participants=room.num_participants,
            creation_time=room.creation_time
        )
        
    except Exception as e:
        logging.error(f"Error creating room: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/livekit/rooms/{room_name}")
async def delete_livekit_room(room_name: str):
    """Delete a LiveKit room."""
    if not LIVEKIT_AVAILABLE:
        raise HTTPException(status_code=503, detail="LiveKit not available")
    
    try:
        config = get_config()
        if not config.livekit.is_configured:
            raise HTTPException(status_code=503, detail="LiveKit not configured")
        
        manager = LiveKitRoomManager(config.livekit)
        await manager.delete_room(room_name)
        await manager.close()
        
        return {"message": f"Room '{room_name}' deleted successfully"}
        
    except Exception as e:
        logging.error(f"Error deleting room: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/livekit/rooms/{room_name}/participants")
async def list_room_participants(room_name: str):
    """List participants in a LiveKit room."""
    if not LIVEKIT_AVAILABLE:
        raise HTTPException(status_code=503, detail="LiveKit not available")
    
    try:
        config = get_config()
        if not config.livekit.is_configured:
            raise HTTPException(status_code=503, detail="LiveKit not configured")
        
        manager = LiveKitRoomManager(config.livekit)
        participants = await manager.list_participants(room_name)
        await manager.close()
        
        return [
            {
                "sid": p.sid,
                "identity": p.identity,
                "name": p.name,
                "state": p.state,
                "is_publisher": p.is_publisher,
                "joined_at": p.joined_at
            }
            for p in participants
        ]
        
    except Exception as e:
        logging.error(f"Error listing participants: {e}")
        raise HTTPException(status_code=500, detail=str(e))
