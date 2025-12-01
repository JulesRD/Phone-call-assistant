"""
Configuration module for Phone Call Assistant.
Handles environment variables and settings for LiveKit and other services.
"""

import os
from dataclasses import dataclass
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()


@dataclass
class LiveKitConfig:
    """LiveKit server configuration."""
    url: str
    api_key: str
    api_secret: str
    
    @classmethod
    def from_env(cls) -> "LiveKitConfig":
        """Load LiveKit configuration from environment variables."""
        url = os.getenv("LIVEKIT_URL", "ws://localhost:7880")
        api_key = os.getenv("LIVEKIT_API_KEY", "")
        api_secret = os.getenv("LIVEKIT_API_SECRET", "")
        
        if not api_key or not api_secret:
            raise ValueError(
                "LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set in environment variables"
            )
        
        return cls(url=url, api_key=api_key, api_secret=api_secret)
    
    @property
    def is_configured(self) -> bool:
        """Check if LiveKit is properly configured."""
        return bool(self.url and self.api_key and self.api_secret)


@dataclass
class ASRConfig:
    """ASR (Speech-to-Text) configuration."""
    model_path: str = "models/vosk-model-small-fr"
    sample_rate: int = 16000


@dataclass
class TTSConfig:
    """TTS (Text-to-Speech) configuration."""
    sample_rate: int = 16000
    voice_rate: int = 150


@dataclass
class LLMConfig:
    """LLM (Language Model) configuration."""
    model: str = "llama3.2:3b"
    temperature: float = 0.2
    host: str = "http://localhost:11434"
    max_tokens: int = 256


@dataclass
class AppConfig:
    """Main application configuration."""
    livekit: LiveKitConfig
    asr: ASRConfig
    tts: TTSConfig
    llm: LLMConfig
    
    # Audio settings
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    audio_frame_duration_ms: int = 20  # 20ms frames for real-time audio
    
    # Room settings
    default_room_name: str = "phone-assistant"
    agent_identity: str = "phone-assistant-agent"
    
    @classmethod
    def from_env(cls) -> "AppConfig":
        """Load configuration from environment variables."""
        return cls(
            livekit=LiveKitConfig.from_env(),
            asr=ASRConfig(
                model_path=os.getenv("VOSK_MODEL_PATH", "models/vosk-model-small-fr"),
                sample_rate=int(os.getenv("AUDIO_SAMPLE_RATE", "16000"))
            ),
            tts=TTSConfig(
                sample_rate=int(os.getenv("AUDIO_SAMPLE_RATE", "16000")),
                voice_rate=int(os.getenv("TTS_VOICE_RATE", "150"))
            ),
            llm=LLMConfig(
                model=os.getenv("OLLAMA_MODEL", "llama3.2:3b"),
                temperature=float(os.getenv("LLM_TEMPERATURE", "0.2")),
                host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                max_tokens=int(os.getenv("LLM_MAX_TOKENS", "256"))
            ),
            audio_sample_rate=int(os.getenv("AUDIO_SAMPLE_RATE", "16000")),
            audio_channels=int(os.getenv("AUDIO_CHANNELS", "1")),
            audio_frame_duration_ms=int(os.getenv("AUDIO_FRAME_DURATION_MS", "20")),
            default_room_name=os.getenv("DEFAULT_ROOM_NAME", "phone-assistant"),
            agent_identity=os.getenv("AGENT_IDENTITY", "phone-assistant-agent")
        )


def get_config() -> AppConfig:
    """Get application configuration singleton."""
    try:
        return AppConfig.from_env()
    except ValueError as e:
        # Return a config with empty LiveKit for graceful degradation
        return AppConfig(
            livekit=LiveKitConfig(url="", api_key="", api_secret=""),
            asr=ASRConfig(),
            tts=TTSConfig(),
            llm=LLMConfig(),
            audio_sample_rate=16000,
            audio_channels=1,
            audio_frame_duration_ms=20,
            default_room_name="phone-assistant",
            agent_identity="phone-assistant-agent"
        )
