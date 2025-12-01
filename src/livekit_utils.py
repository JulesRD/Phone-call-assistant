"""
LiveKit Utilities for Phone Call Assistant.

This module provides helper functions for:
- Token generation for participants
- Room management (create, list, delete)
- API interactions with LiveKit server
"""

import logging
import time
from datetime import timedelta
from typing import Optional, List, Dict, Any
from dataclasses import dataclass

from livekit import api
from livekit.api import LiveKitAPI

from .config import get_config, LiveKitConfig

logger = logging.getLogger("livekit-utils")


@dataclass
class RoomInfo:
    """Information about a LiveKit room."""
    name: str
    sid: str
    num_participants: int
    creation_time: int
    metadata: Optional[str] = None


@dataclass
class ParticipantInfo:
    """Information about a room participant."""
    sid: str
    identity: str
    name: Optional[str]
    state: str
    is_publisher: bool
    joined_at: int


class LiveKitTokenGenerator:
    """Generate LiveKit access tokens for participants."""
    
    def __init__(self, config: Optional[LiveKitConfig] = None):
        """Initialize token generator.
        
        Args:
            config: LiveKit configuration. Uses environment if not provided.
        """
        app_config = get_config()
        self.config = config or app_config.livekit
        
        if not self.config.is_configured:
            raise ValueError("LiveKit is not configured")
    
    def generate_token(
        self,
        room_name: str,
        identity: str,
        name: Optional[str] = None,
        ttl: int = 3600,
        can_publish: bool = True,
        can_subscribe: bool = True,
        can_publish_data: bool = True,
        metadata: Optional[str] = None
    ) -> str:
        """Generate an access token for a participant.
        
        Args:
            room_name: Name of the room to join.
            identity: Unique participant identity.
            name: Display name for the participant.
            ttl: Token time-to-live in seconds.
            can_publish: Whether participant can publish audio/video.
            can_subscribe: Whether participant can subscribe to tracks.
            can_publish_data: Whether participant can publish data messages.
            metadata: Optional metadata to attach to participant.
            
        Returns:
            JWT access token.
        """
        token = api.AccessToken(
            self.config.api_key,
            self.config.api_secret
        )
        
        token.with_identity(identity)
        token.with_ttl(timedelta(seconds=ttl))
        
        if name:
            token.with_name(name)
        
        if metadata:
            token.with_metadata(metadata)
        
        token.with_grants(api.VideoGrants(
            room_join=True,
            room=room_name,
            can_publish=can_publish,
            can_subscribe=can_subscribe,
            can_publish_data=can_publish_data
        ))
        
        return token.to_jwt()
    
    def generate_agent_token(
        self,
        room_name: str,
        identity: str = "phone-assistant-agent",
        ttl: int = 86400  # 24 hours for agents
    ) -> str:
        """Generate a token for the AI agent.
        
        Args:
            room_name: Room for the agent to join.
            identity: Agent identity.
            ttl: Token time-to-live in seconds.
            
        Returns:
            JWT access token.
        """
        return self.generate_token(
            room_name=room_name,
            identity=identity,
            name="Phone Assistant Bot",
            ttl=ttl,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True,
            metadata='{"type": "agent", "version": "1.0"}'
        )
    
    def generate_caller_token(
        self,
        room_name: str,
        identity: str,
        name: Optional[str] = None,
        ttl: int = 3600
    ) -> str:
        """Generate a token for a caller (human participant).
        
        Args:
            room_name: Room to join.
            identity: Caller identity.
            name: Caller display name.
            ttl: Token time-to-live in seconds.
            
        Returns:
            JWT access token.
        """
        return self.generate_token(
            room_name=room_name,
            identity=identity,
            name=name or f"Caller {identity[:8]}",
            ttl=ttl,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True,
            metadata='{"type": "caller"}'
        )


class LiveKitRoomManager:
    """Manage LiveKit rooms via the API."""
    
    def __init__(self, config: Optional[LiveKitConfig] = None):
        """Initialize room manager.
        
        Args:
            config: LiveKit configuration.
        """
        app_config = get_config()
        self.config = config or app_config.livekit
        
        if not self.config.is_configured:
            raise ValueError("LiveKit is not configured")
        
        # Convert WebSocket URL to HTTP for API
        http_url = self.config.url.replace("wss://", "https://").replace("ws://", "http://")
        
        self.api = LiveKitAPI(
            http_url,
            self.config.api_key,
            self.config.api_secret
        )
    
    async def create_room(
        self,
        name: str,
        empty_timeout: int = 300,
        max_participants: int = 10,
        metadata: Optional[str] = None
    ) -> RoomInfo:
        """Create a new room.
        
        Args:
            name: Room name.
            empty_timeout: Timeout in seconds before empty room is deleted.
            max_participants: Maximum number of participants.
            metadata: Optional room metadata.
            
        Returns:
            Room information.
        """
        request = api.CreateRoomRequest(
            name=name,
            empty_timeout=empty_timeout,
            max_participants=max_participants,
            metadata=metadata or ""
        )
        
        room = await self.api.room.create_room(request)
        
        return RoomInfo(
            name=room.name,
            sid=room.sid,
            num_participants=room.num_participants,
            creation_time=room.creation_time,
            metadata=room.metadata
        )
    
    async def list_rooms(self, names: Optional[List[str]] = None) -> List[RoomInfo]:
        """List all rooms.
        
        Args:
            names: Optional list of room names to filter.
            
        Returns:
            List of room information.
        """
        request = api.ListRoomsRequest(names=names or [])
        response = await self.api.room.list_rooms(request)
        
        return [
            RoomInfo(
                name=room.name,
                sid=room.sid,
                num_participants=room.num_participants,
                creation_time=room.creation_time,
                metadata=room.metadata
            )
            for room in response.rooms
        ]
    
    async def delete_room(self, room_name: str) -> None:
        """Delete a room.
        
        Args:
            room_name: Name of room to delete.
        """
        request = api.DeleteRoomRequest(room=room_name)
        await self.api.room.delete_room(request)
        logger.info(f"Deleted room: {room_name}")
    
    async def list_participants(self, room_name: str) -> List[ParticipantInfo]:
        """List participants in a room.
        
        Args:
            room_name: Name of the room.
            
        Returns:
            List of participant information.
        """
        request = api.ListParticipantsRequest(room=room_name)
        response = await self.api.room.list_participants(request)
        
        return [
            ParticipantInfo(
                sid=p.sid,
                identity=p.identity,
                name=p.name,
                state=str(p.state),
                is_publisher=p.is_publisher,
                joined_at=p.joined_at
            )
            for p in response.participants
        ]
    
    async def remove_participant(
        self,
        room_name: str,
        identity: str
    ) -> None:
        """Remove a participant from a room.
        
        Args:
            room_name: Name of the room.
            identity: Participant identity.
        """
        request = api.RoomParticipantIdentity(
            room=room_name,
            identity=identity
        )
        await self.api.room.remove_participant(request)
        logger.info(f"Removed participant {identity} from {room_name}")
    
    async def update_participant(
        self,
        room_name: str,
        identity: str,
        metadata: Optional[str] = None,
        name: Optional[str] = None,
        permission: Optional[Dict[str, bool]] = None
    ) -> ParticipantInfo:
        """Update participant properties.
        
        Args:
            room_name: Room name.
            identity: Participant identity.
            metadata: New metadata.
            name: New display name.
            permission: Permission updates.
            
        Returns:
            Updated participant information.
        """
        request = api.UpdateParticipantRequest(
            room=room_name,
            identity=identity,
            metadata=metadata or "",
            name=name or ""
        )
        
        if permission:
            request.permission = api.ParticipantPermission(
                can_subscribe=permission.get("can_subscribe", True),
                can_publish=permission.get("can_publish", True),
                can_publish_data=permission.get("can_publish_data", True)
            )
        
        participant = await self.api.room.update_participant(request)
        
        return ParticipantInfo(
            sid=participant.sid,
            identity=participant.identity,
            name=participant.name,
            state=str(participant.state),
            is_publisher=participant.is_publisher,
            joined_at=participant.joined_at
        )
    
    async def send_data(
        self,
        room_name: str,
        data: bytes,
        destination_identities: Optional[List[str]] = None,
        topic: Optional[str] = None
    ) -> None:
        """Send data to participants in a room.
        
        Args:
            room_name: Room name.
            data: Data to send.
            destination_identities: Specific participants to send to.
            topic: Optional topic for the data.
        """
        request = api.SendDataRequest(
            room=room_name,
            data=data,
            destination_identities=destination_identities or [],
            topic=topic or ""
        )
        await self.api.room.send_data(request)
    
    async def close(self) -> None:
        """Close the API client."""
        await self.api.aclose()


def generate_room_name(prefix: str = "call") -> str:
    """Generate a unique room name.
    
    Args:
        prefix: Prefix for the room name.
        
    Returns:
        Unique room name.
    """
    import uuid
    timestamp = int(time.time())
    unique_id = str(uuid.uuid4())[:8]
    return f"{prefix}-{timestamp}-{unique_id}"


def generate_participant_identity(prefix: str = "user") -> str:
    """Generate a unique participant identity.
    
    Args:
        prefix: Prefix for the identity.
        
    Returns:
        Unique participant identity.
    """
    import uuid
    return f"{prefix}-{uuid.uuid4()}"


async def ensure_room_exists(
    room_name: str,
    manager: Optional[LiveKitRoomManager] = None
) -> RoomInfo:
    """Ensure a room exists, creating it if necessary.
    
    Args:
        room_name: Room name.
        manager: Room manager instance.
        
    Returns:
        Room information.
    """
    if manager is None:
        manager = LiveKitRoomManager()
    
    try:
        # Check if room exists
        rooms = await manager.list_rooms([room_name])
        if rooms:
            return rooms[0]
    except Exception:
        pass
    
    # Create room if it doesn't exist
    return await manager.create_room(room_name)
