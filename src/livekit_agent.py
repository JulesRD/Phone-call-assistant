"""
LiveKit Voice Agent for Phone Call Assistant.

This module implements a real-time voice agent that:
1. Connects to a LiveKit room as a bot participant
2. Receives audio from callers via WebRTC
3. Processes audio through ASR -> LLM -> TTS pipeline
4. Sends synthesized audio back to the caller

Uses the LiveKit Python SDK for real-time audio streaming.
"""

import asyncio
import logging
import os
import uuid
from datetime import datetime
from typing import Optional, List, Tuple
import numpy as np
from scipy import signal as scipy_signal

from livekit import rtc, api
from dotenv import load_dotenv

from .asr import VoskASR
from .llm import LocalLLM, build_prompt
from .tts import LocalTTS
from .config import get_config, AppConfig
from .database import SessionLocal
from .models import CallSession, Log

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("livekit-agent")


class PhoneAssistantAgent:
    """
    LiveKit-based voice agent that handles real-time audio conversations.
    
    This agent connects to a LiveKit room and processes audio in a pipeline:
    Audio In -> ASR (Speech-to-Text) -> LLM (Generate Response) -> TTS (Text-to-Speech) -> Audio Out
    """
    
    def __init__(self, config: Optional[AppConfig] = None):
        """Initialize the phone assistant agent.
        
        Args:
            config: Application configuration. If None, loads from environment.
        """
        self.config = config or get_config()
        self.room: Optional[rtc.Room] = None
        self.audio_source: Optional[rtc.AudioSource] = None
        self.audio_track: Optional[rtc.LocalAudioTrack] = None
        
        # Conversation state
        self.context: List[Tuple[str, str]] = []
        self.session_id: str = str(uuid.uuid4())
        self.is_processing: bool = False
        
        # Database session for logging
        self.db = SessionLocal()
        self.db_session: Optional[CallSession] = None
        self.current_participant: Optional[str] = None
        
        # Audio processing components
        self.asr: Optional[VoskASR] = None
        self.llm: Optional[LocalLLM] = None
        self.tts: Optional[LocalTTS] = None
        
        # Audio buffer for accumulating frames
        self.audio_buffer: bytes = b""
        self.buffer_duration_ms: int = 250  # Process every 250ms of audio
        
        logger.info(f"PhoneAssistantAgent initialized with session {self.session_id}")
    
    def _initialize_ai_components(self):
        """Initialize ASR, LLM, and TTS components."""
        try:
            self.asr = VoskASR(
                model_path=self.config.asr.model_path,
                sample_rate=self.config.asr.sample_rate
            )
            logger.info("ASR (Vosk) initialized")
        except Exception as e:
            logger.error(f"Failed to initialize ASR: {e}")
            raise
        
        try:
            self.llm = LocalLLM(
                model=self.config.llm.model,
                temperature=self.config.llm.temperature,
                host=self.config.llm.host
            )
            logger.info("LLM (Ollama) initialized")
        except Exception as e:
            logger.error(f"Failed to initialize LLM: {e}")
            raise
        
        try:
            self.tts = LocalTTS(sample_rate=self.config.tts.sample_rate)
            logger.info("TTS initialized")
        except Exception as e:
            logger.error(f"Failed to initialize TTS: {e}")
            raise
    
    def _log_to_db(self, role: str, content: str):
        """Log a message to the database.
        
        Args:
            role: Role of the speaker (user, agent, system)
            content: The message content
        """
        if self.db_session is None:
            return
        
        try:
            log_entry = Log(
                session_id=self.db_session.id,
                role=role,
                content=content,
                timestamp=datetime.utcnow()
            )
            self.db.add(log_entry)
            self.db.commit()
        except Exception as e:
            logger.error(f"Failed to log to database: {e}")
            self.db.rollback()
    
    def _start_session(self, participant_identity: str):
        """Start a new database session for a participant.
        
        Args:
            participant_identity: The identity of the participant
        """
        try:
            self.db_session = CallSession(
                id=self.session_id,
                start_time=datetime.utcnow(),
                client_id=participant_identity
            )
            self.db.add(self.db_session)
            self.db.commit()
            self._log_to_db("system", f"LiveKit call started with {participant_identity}")
            logger.info(f"Database session created: {self.session_id}")
        except Exception as e:
            logger.error(f"Failed to create database session: {e}")
            self.db.rollback()
    
    def _end_session(self):
        """End the current database session."""
        if self.db_session:
            try:
                self.db_session.end_time = datetime.utcnow()
                self._log_to_db("system", "Call ended")
                self.db.commit()
                logger.info(f"Database session ended: {self.session_id}")
            except Exception as e:
                logger.error(f"Failed to end database session: {e}")
                self.db.rollback()
    
    async def connect(self, room_name: str, participant_identity: Optional[str] = None):
        """Connect to a LiveKit room.
        
        Args:
            room_name: Name of the room to join.
            participant_identity: Identity for the agent participant.
        """
        if not self.config.livekit.is_configured:
            raise ValueError("LiveKit is not configured. Set LIVEKIT_* environment variables.")
        
        # Initialize AI components
        self._initialize_ai_components()
        
        # Create room instance
        self.room = rtc.Room()
        
        # Set up event handlers
        self._setup_event_handlers()
        
        # Generate access token
        identity = participant_identity or self.config.agent_identity
        token = self._generate_token(room_name, identity)
        
        # Connect to room
        logger.info(f"Connecting to room '{room_name}' as '{identity}'...")
        await self.room.connect(self.config.livekit.url, token)
        logger.info(f"Connected to room: {self.room.name}")
        
        # Publish audio track for sending TTS output
        await self._publish_audio_track()
    
    def _generate_token(self, room_name: str, identity: str) -> str:
        """Generate a LiveKit access token for the agent.
        
        Args:
            room_name: Room to join.
            identity: Participant identity.
            
        Returns:
            JWT access token.
        """
        token = api.AccessToken(
            self.config.livekit.api_key,
            self.config.livekit.api_secret
        )
        token.with_identity(identity)
        token.with_name("Phone Assistant Bot")
        token.with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True
        ))
        
        return token.to_jwt()
    
    def _setup_event_handlers(self):
        """Set up event handlers for room events."""
        
        @self.room.on("participant_connected")
        def on_participant_connected(participant: rtc.RemoteParticipant):
            logger.info(f"Participant joined: {participant.identity}")
            # Start a new session for this participant
            if self.db_session is None:
                self.current_participant = participant.identity
                self._start_session(participant.identity)
        
        @self.room.on("participant_disconnected")
        def on_participant_disconnected(participant: rtc.RemoteParticipant):
            logger.info(f"Participant left: {participant.identity}")
            # End session when participant leaves
            if self.current_participant == participant.identity:
                self._end_session()
                self.db_session = None
                self.current_participant = None
            # Reset conversation context when participant leaves
            self.context = []
        
        @self.room.on("track_subscribed")
        def on_track_subscribed(
            track: rtc.Track,
            publication: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant
        ):
            logger.info(f"Subscribed to {track.kind} track from {participant.identity}")
            
            if track.kind == rtc.TrackKind.KIND_AUDIO:
                # Start processing audio from this participant
                asyncio.ensure_future(self._process_audio_track(track, participant))
        
        @self.room.on("track_unsubscribed")
        def on_track_unsubscribed(
            track: rtc.Track,
            publication: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant
        ):
            logger.info(f"Unsubscribed from {track.kind} track from {participant.identity}")
        
        @self.room.on("disconnected")
        def on_disconnected():
            logger.info("Disconnected from room")
            self._end_session()
    
    async def _publish_audio_track(self):
        """Publish an audio track for sending TTS audio to participants."""
        # Create audio source for TTS output
        # Using 16kHz mono audio to match TTS output
        self.audio_source = rtc.AudioSource(
            sample_rate=self.config.audio_sample_rate,
            num_channels=self.config.audio_channels
        )
        
        # Create local audio track
        self.audio_track = rtc.LocalAudioTrack.create_audio_track(
            "assistant-voice",
            self.audio_source
        )
        
        # Publish the track
        options = rtc.TrackPublishOptions()
        options.source = rtc.TrackSource.SOURCE_MICROPHONE
        
        publication = await self.room.local_participant.publish_track(
            self.audio_track,
            options
        )
        logger.info(f"Published audio track: {publication.sid}")
    
    async def _process_audio_track(
        self,
        track: rtc.Track,
        participant: rtc.RemoteParticipant
    ):
        """Process incoming audio from a participant.
        
        Args:
            track: The audio track to process.
            participant: The participant who owns the track.
        """
        logger.info(f"Starting audio processing for {participant.identity}")
        
        # Create an audio stream to receive frames
        audio_stream = rtc.AudioStream(track)
        
        frame_count = 0
        async for audio_frame_event in audio_stream:
            if self.is_processing:
                # Skip frames while generating a response
                continue
            
            # Get the audio frame
            audio_frame = audio_frame_event.frame
            frame_count += 1
            
            # Log first frame details for debugging
            if frame_count == 1:
                logger.info(f"Audio frame: rate={audio_frame.sample_rate}Hz, "
                           f"channels={audio_frame.num_channels}, "
                           f"samples={audio_frame.samples_per_channel}")
            
            # Get raw audio data as numpy array
            audio_data = np.frombuffer(audio_frame.data, dtype=np.int16)
            
            # Handle stereo -> mono conversion
            if audio_frame.num_channels == 2:
                # Reshape and average channels
                audio_data = audio_data.reshape(-1, 2).mean(axis=1).astype(np.int16)
            
            # Resample from source rate to 16kHz for Vosk
            source_rate = audio_frame.sample_rate
            target_rate = self.config.asr.sample_rate  # 16000
            
            if source_rate != target_rate:
                # Calculate resampling ratio
                num_samples = int(len(audio_data) * target_rate / source_rate)
                audio_data = scipy_signal.resample(audio_data, num_samples).astype(np.int16)
            
            # Convert back to bytes
            audio_bytes = audio_data.tobytes()
            
            # Add to buffer
            self.audio_buffer += audio_bytes
            
            # Calculate buffer duration at 16kHz
            samples_in_buffer = len(self.audio_buffer) // 2  # 2 bytes per sample for int16
            buffer_duration_ms = (samples_in_buffer * 1000) // target_rate
            
            # Process when buffer has enough audio
            if buffer_duration_ms >= self.buffer_duration_ms:
                await self._process_audio_buffer(participant.identity)
    
    async def _process_audio_buffer(self, participant_identity: str):
        """Process accumulated audio buffer through ASR.
        
        Args:
            participant_identity: Identity of the speaking participant.
        """
        if not self.audio_buffer or not self.asr:
            return
        
        # Get current buffer and clear it
        audio_data = self.audio_buffer
        self.audio_buffer = b""
        
        # Send to ASR
        result = self.asr.accept_audio(audio_data)
        
        if result:
            is_final, text = result
            
            if is_final and text.strip():
                logger.info(f"ASR Final [{participant_identity}]: {text}")
                
                # Process through LLM and respond
                await self._generate_response(text)
            elif text.strip():
                # Partial result - could send as data message for real-time transcription
                logger.debug(f"ASR Partial: {text}")
    
    async def _generate_response(self, user_text: str):
        """Generate and speak a response to user input.
        
        Args:
            user_text: The transcribed user speech.
        """
        if not self.llm or not self.tts:
            return
        
        self.is_processing = True
        
        try:
            # Log user message to database
            self._log_to_db("user", user_text)
            
            # Update conversation context
            self.context.append(("User", user_text))
            
            # Build prompt with recent context
            prompt = build_prompt(self.context[-6:], user_text)
            
            # Generate LLM response
            logger.info("Generating LLM response...")
            response = self.llm.generate(prompt, max_tokens=self.config.llm.max_tokens)
            logger.info(f"Assistant: {response}")
            
            # Log assistant response to database
            self._log_to_db("agent", response)
            
            # Update context with response
            self.context.append(("Assistant", response))
            
            # Synthesize and send audio
            await self._speak(response)
            
        except Exception as e:
            logger.error(f"Error generating response: {e}")
            self._log_to_db("system", f"Error: {str(e)}")
        finally:
            self.is_processing = False
    
    async def _speak(self, text: str):
        """Synthesize text to speech and send to room.
        
        Args:
            text: Text to speak.
        """
        if not self.tts or not self.audio_source:
            logger.error("TTS or audio_source not available")
            return
        
        try:
            logger.info(f"Synthesizing TTS for: {text[:50]}...")
            
            # Generate TTS audio (PCM16 bytes)
            pcm16_bytes = self.tts.synthesize_to_pcm16(text)
            
            # Convert bytes to numpy array of int16
            audio_data = np.frombuffer(pcm16_bytes, dtype=np.int16)
            
            logger.info(f"TTS generated {len(audio_data)} samples ({len(audio_data)/self.config.audio_sample_rate:.2f}s)")
            
            # Send audio in frames
            samples_per_frame = (self.config.audio_sample_rate * self.config.audio_frame_duration_ms) // 1000
            total_frames = (len(audio_data) + samples_per_frame - 1) // samples_per_frame
            
            logger.info(f"Sending {total_frames} audio frames...")
            
            for i in range(0, len(audio_data), samples_per_frame):
                frame_data = audio_data[i:i + samples_per_frame]
                
                # Pad last frame if needed
                if len(frame_data) < samples_per_frame:
                    frame_data = np.pad(frame_data, (0, samples_per_frame - len(frame_data)))
                
                # Create audio frame
                audio_frame = rtc.AudioFrame.create(
                    self.config.audio_sample_rate,
                    self.config.audio_channels,
                    samples_per_frame
                )
                
                # Copy data to frame buffer
                frame_buffer = np.frombuffer(audio_frame.data, dtype=np.int16)
                np.copyto(frame_buffer, frame_data.astype(np.int16))
                
                # Send frame
                await self.audio_source.capture_frame(audio_frame)
                
                # Small delay to maintain real-time playback
                await asyncio.sleep(self.config.audio_frame_duration_ms / 1000 * 0.9)
            
            logger.info("Finished sending TTS audio")
            
        except Exception as e:
            logger.error(f"Error speaking: {e}")
            import traceback
            traceback.print_exc()
    
    async def disconnect(self):
        """Disconnect from the room and clean up resources."""
        # End database session
        self._end_session()
        
        if self.room:
            await self.room.disconnect()
            self.room = None
        
        self.audio_source = None
        self.audio_track = None
        self.context = []
        
        # Close database connection
        if self.db:
            self.db.close()
        
        logger.info("Agent disconnected and cleaned up")
    
    async def run(self, room_name: str):
        """Run the agent in a room until disconnected.
        
        Args:
            room_name: Name of the room to join.
        """
        try:
            await self.connect(room_name)
            
            # Keep running until disconnected
            while self.room:
                try:
                    if self.room.connection_state == rtc.ConnectionState.CONN_CONNECTED:
                        await asyncio.sleep(1)
                    else:
                        break
                except Exception:
                    break
                
        except Exception as e:
            logger.error(f"Agent error: {e}")
        finally:
            await self.disconnect()


async def run_agent(room_name: Optional[str] = None):
    """Run the phone assistant agent.
    
    Args:
        room_name: Name of the room to join. Uses default from config if not provided.
    """
    config = get_config()
    room = room_name or config.default_room_name
    
    agent = PhoneAssistantAgent(config)
    await agent.run(room)


if __name__ == "__main__":
    # Run the agent
    asyncio.run(run_agent())
