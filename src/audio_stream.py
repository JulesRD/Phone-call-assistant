"""
Audio Stream Handler for LiveKit integration.

This module provides utilities for handling bidirectional audio streaming
between LiveKit and the ASR/TTS pipeline, including:
- Audio frame buffering and processing
- Sample rate conversion if needed
- Audio level detection for voice activity
- Stream synchronization
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, Callable, Awaitable, List
from collections import deque
import numpy as np

logger = logging.getLogger("audio-stream")


@dataclass
class AudioConfig:
    """Audio stream configuration."""
    sample_rate: int = 16000
    channels: int = 1
    frame_duration_ms: int = 20
    
    @property
    def samples_per_frame(self) -> int:
        """Number of samples per frame."""
        return (self.sample_rate * self.frame_duration_ms) // 1000
    
    @property
    def bytes_per_frame(self) -> int:
        """Number of bytes per frame (16-bit audio)."""
        return self.samples_per_frame * 2 * self.channels


class AudioBuffer:
    """
    Thread-safe audio buffer for accumulating and processing audio data.
    
    Supports:
    - Accumulating audio frames
    - Retrieving audio in chunks
    - Voice activity detection
    """
    
    def __init__(
        self,
        config: Optional[AudioConfig] = None,
        max_duration_ms: int = 30000  # Max 30 seconds of audio
    ):
        """Initialize audio buffer.
        
        Args:
            config: Audio configuration.
            max_duration_ms: Maximum buffer duration in milliseconds.
        """
        self.config = config or AudioConfig()
        self.max_samples = (self.config.sample_rate * max_duration_ms) // 1000
        self._buffer: deque = deque(maxlen=self.max_samples)
        self._lock = asyncio.Lock()
    
    async def write(self, audio_data: bytes) -> None:
        """Write audio data to buffer.
        
        Args:
            audio_data: PCM16 audio bytes.
        """
        async with self._lock:
            # Convert bytes to samples
            samples = np.frombuffer(audio_data, dtype=np.int16)
            for sample in samples:
                self._buffer.append(sample)
    
    async def read(self, num_samples: Optional[int] = None) -> bytes:
        """Read and remove audio data from buffer.
        
        Args:
            num_samples: Number of samples to read. If None, reads all.
            
        Returns:
            PCM16 audio bytes.
        """
        async with self._lock:
            if num_samples is None:
                num_samples = len(self._buffer)
            
            samples = []
            for _ in range(min(num_samples, len(self._buffer))):
                samples.append(self._buffer.popleft())
            
            if not samples:
                return b""
            
            return np.array(samples, dtype=np.int16).tobytes()
    
    async def peek(self, num_samples: Optional[int] = None) -> bytes:
        """Read audio data without removing from buffer.
        
        Args:
            num_samples: Number of samples to peek. If None, peeks all.
            
        Returns:
            PCM16 audio bytes.
        """
        async with self._lock:
            if num_samples is None:
                samples = list(self._buffer)
            else:
                samples = list(self._buffer)[:num_samples]
            
            if not samples:
                return b""
            
            return np.array(samples, dtype=np.int16).tobytes()
    
    async def clear(self) -> None:
        """Clear the buffer."""
        async with self._lock:
            self._buffer.clear()
    
    @property
    def duration_ms(self) -> float:
        """Current buffer duration in milliseconds."""
        return (len(self._buffer) * 1000) / self.config.sample_rate
    
    @property
    def is_empty(self) -> bool:
        """Check if buffer is empty."""
        return len(self._buffer) == 0


class VoiceActivityDetector:
    """
    Simple voice activity detection based on audio energy levels.
    
    Uses a sliding window to detect speech based on RMS energy thresholds.
    """
    
    def __init__(
        self,
        sample_rate: int = 16000,
        frame_duration_ms: int = 20,
        energy_threshold: float = 0.01,
        speech_pad_ms: int = 300
    ):
        """Initialize VAD.
        
        Args:
            sample_rate: Audio sample rate.
            frame_duration_ms: Frame duration for analysis.
            energy_threshold: RMS energy threshold for speech detection.
            speech_pad_ms: Padding around detected speech in milliseconds.
        """
        self.sample_rate = sample_rate
        self.frame_duration_ms = frame_duration_ms
        self.energy_threshold = energy_threshold
        self.speech_pad_ms = speech_pad_ms
        
        self._is_speaking = False
        self._silence_frames = 0
        self._speech_frames_needed = speech_pad_ms // frame_duration_ms
    
    def process(self, audio_data: bytes) -> bool:
        """Process audio frame and detect voice activity.
        
        Args:
            audio_data: PCM16 audio bytes.
            
        Returns:
            True if speech is detected, False otherwise.
        """
        # Convert to numpy array
        samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
        
        # Normalize to [-1, 1]
        samples = samples / 32768.0
        
        # Calculate RMS energy
        rms = np.sqrt(np.mean(samples ** 2))
        
        # Detect speech
        if rms > self.energy_threshold:
            self._is_speaking = True
            self._silence_frames = 0
        else:
            if self._is_speaking:
                self._silence_frames += 1
                if self._silence_frames >= self._speech_frames_needed:
                    self._is_speaking = False
        
        return self._is_speaking
    
    def reset(self) -> None:
        """Reset VAD state."""
        self._is_speaking = False
        self._silence_frames = 0


@dataclass
class AudioStreamStats:
    """Statistics for audio stream monitoring."""
    frames_received: int = 0
    frames_sent: int = 0
    bytes_received: int = 0
    bytes_sent: int = 0
    dropped_frames: int = 0
    avg_rms: float = 0.0
    peak_rms: float = 0.0
    
    def update_rms(self, rms: float) -> None:
        """Update RMS statistics."""
        self.avg_rms = (self.avg_rms * self.frames_received + rms) / (self.frames_received + 1)
        self.peak_rms = max(self.peak_rms, rms)


class AudioStreamHandler:
    """
    Handles bidirectional audio streaming with buffering and processing.
    
    This class manages:
    - Incoming audio from LiveKit (for ASR)
    - Outgoing audio to LiveKit (from TTS)
    - Audio processing callbacks
    - Stream statistics
    """
    
    def __init__(
        self,
        config: Optional[AudioConfig] = None,
        on_audio_received: Optional[Callable[[bytes], Awaitable[None]]] = None,
        enable_vad: bool = True
    ):
        """Initialize audio stream handler.
        
        Args:
            config: Audio configuration.
            on_audio_received: Callback for received audio data.
            enable_vad: Whether to enable voice activity detection.
        """
        self.config = config or AudioConfig()
        self.on_audio_received = on_audio_received
        
        # Buffers
        self.input_buffer = AudioBuffer(self.config)
        self.output_buffer = AudioBuffer(self.config)
        
        # VAD
        self.vad = VoiceActivityDetector(
            sample_rate=self.config.sample_rate,
            frame_duration_ms=self.config.frame_duration_ms
        ) if enable_vad else None
        
        # Statistics
        self.stats = AudioStreamStats()
        
        # State
        self._is_running = False
        self._process_task: Optional[asyncio.Task] = None
    
    async def start(self) -> None:
        """Start the audio stream handler."""
        if self._is_running:
            return
        
        self._is_running = True
        self._process_task = asyncio.create_task(self._process_loop())
        logger.info("Audio stream handler started")
    
    async def stop(self) -> None:
        """Stop the audio stream handler."""
        self._is_running = False
        
        if self._process_task:
            self._process_task.cancel()
            try:
                await self._process_task
            except asyncio.CancelledError:
                pass
        
        await self.input_buffer.clear()
        await self.output_buffer.clear()
        
        logger.info("Audio stream handler stopped")
    
    async def write_input(self, audio_data: bytes) -> None:
        """Write incoming audio data.
        
        Args:
            audio_data: PCM16 audio bytes from LiveKit.
        """
        await self.input_buffer.write(audio_data)
        
        self.stats.frames_received += 1
        self.stats.bytes_received += len(audio_data)
        
        # Update VAD
        if self.vad:
            self.vad.process(audio_data)
    
    async def write_output(self, audio_data: bytes) -> None:
        """Write outgoing audio data.
        
        Args:
            audio_data: PCM16 audio bytes for TTS output.
        """
        await self.output_buffer.write(audio_data)
        
        self.stats.frames_sent += 1
        self.stats.bytes_sent += len(audio_data)
    
    async def read_output(self, num_samples: Optional[int] = None) -> bytes:
        """Read outgoing audio data.
        
        Args:
            num_samples: Number of samples to read.
            
        Returns:
            PCM16 audio bytes to send to LiveKit.
        """
        return await self.output_buffer.read(num_samples)
    
    async def _process_loop(self) -> None:
        """Main processing loop for audio data."""
        process_interval = self.config.frame_duration_ms / 1000
        
        while self._is_running:
            try:
                # Check if we have enough audio to process
                if self.input_buffer.duration_ms >= self.config.frame_duration_ms * 10:
                    # Read accumulated audio
                    audio_data = await self.input_buffer.read()
                    
                    # Calculate RMS for statistics
                    if audio_data:
                        samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
                        rms = np.sqrt(np.mean((samples / 32768.0) ** 2))
                        self.stats.update_rms(rms)
                        
                        # Call callback if provided
                        if self.on_audio_received:
                            await self.on_audio_received(audio_data)
                
                await asyncio.sleep(process_interval)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in audio processing loop: {e}")
                await asyncio.sleep(process_interval)
    
    @property
    def is_speaking(self) -> bool:
        """Check if speech is currently detected."""
        return self.vad.process(b"") if self.vad else False
    
    def get_stats(self) -> AudioStreamStats:
        """Get stream statistics."""
        return self.stats


def resample_audio(
    audio_data: bytes,
    source_rate: int,
    target_rate: int
) -> bytes:
    """Resample audio from source to target sample rate.
    
    Args:
        audio_data: PCM16 audio bytes.
        source_rate: Source sample rate.
        target_rate: Target sample rate.
        
    Returns:
        Resampled PCM16 audio bytes.
    """
    if source_rate == target_rate:
        return audio_data
    
    # Convert to numpy array
    samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32)
    
    # Calculate resampling ratio
    ratio = target_rate / source_rate
    new_length = int(len(samples) * ratio)
    
    # Simple linear interpolation resampling
    indices = np.linspace(0, len(samples) - 1, new_length)
    resampled = np.interp(indices, np.arange(len(samples)), samples)
    
    return resampled.astype(np.int16).tobytes()


def convert_stereo_to_mono(audio_data: bytes) -> bytes:
    """Convert stereo audio to mono.
    
    Args:
        audio_data: Stereo PCM16 audio bytes.
        
    Returns:
        Mono PCM16 audio bytes.
    """
    # Convert to numpy array (interleaved stereo)
    samples = np.frombuffer(audio_data, dtype=np.int16)
    
    # Reshape to [frames, channels]
    samples = samples.reshape(-1, 2)
    
    # Average channels
    mono = samples.mean(axis=1).astype(np.int16)
    
    return mono.tobytes()


def convert_float32_to_int16(audio_data: np.ndarray) -> bytes:
    """Convert float32 audio to int16 PCM.
    
    Args:
        audio_data: Float32 audio array (range -1 to 1).
        
    Returns:
        PCM16 audio bytes.
    """
    # Clip to [-1, 1] range
    clipped = np.clip(audio_data, -1.0, 1.0)
    
    # Convert to int16
    int16_data = (clipped * 32767).astype(np.int16)
    
    return int16_data.tobytes()


def convert_int16_to_float32(audio_data: bytes) -> np.ndarray:
    """Convert int16 PCM audio to float32.
    
    Args:
        audio_data: PCM16 audio bytes.
        
    Returns:
        Float32 audio array (range -1 to 1).
    """
    samples = np.frombuffer(audio_data, dtype=np.int16)
    return samples.astype(np.float32) / 32768.0
