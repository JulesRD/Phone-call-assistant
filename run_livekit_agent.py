#!/usr/bin/env python3
"""
LiveKit Agent Runner for Phone Call Assistant.

This script starts the LiveKit agent worker that connects to rooms
and handles real-time voice conversations.

Usage:
    python run_livekit_agent.py [--room ROOM_NAME]
    
Environment Variables:
    LIVEKIT_URL: LiveKit server URL (e.g., wss://your-project.livekit.cloud)
    LIVEKIT_API_KEY: LiveKit API key
    LIVEKIT_API_SECRET: LiveKit API secret
    
Example:
    # Run with default room from config
    python run_livekit_agent.py
    
    # Run in a specific room
    python run_livekit_agent.py --room my-call-room
"""

import argparse
import asyncio
import logging
import signal
import sys
import os

# Add src to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("agent-runner")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the Phone Call Assistant LiveKit agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                          # Run with default room
  %(prog)s --room my-call-room      # Run in specific room
  %(prog)s --watch                  # Watch for new rooms and join
        """
    )
    
    parser.add_argument(
        "--room", "-r",
        type=str,
        help="Room name to join. Uses default from config if not specified."
    )
    
    parser.add_argument(
        "--watch", "-w",
        action="store_true",
        help="Watch for new rooms and automatically join them."
    )
    
    parser.add_argument(
        "--debug", "-d",
        action="store_true",
        help="Enable debug logging."
    )
    
    return parser.parse_args()


async def run_single_room_agent(room_name: str):
    """Run agent in a single room.
    
    Args:
        room_name: Name of the room to join.
    """
    from src.livekit_agent import PhoneAssistantAgent
    from src.config import get_config
    
    config = get_config()
    
    if not config.livekit.is_configured:
        logger.error("LiveKit is not configured. Set LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET.")
        return
    
    agent = PhoneAssistantAgent(config)
    
    # Handle graceful shutdown
    shutdown_event = asyncio.Event()
    
    def signal_handler():
        logger.info("Shutdown signal received...")
        shutdown_event.set()
    
    # Register signal handlers
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)
    
    try:
        logger.info(f"Starting agent in room: {room_name}")
        
        # Connect to room
        await agent.connect(room_name)
        
        logger.info("Agent connected and running. Press Ctrl+C to stop.")
        
        # Import connection state enum
        from livekit import rtc
        
        # Run until shutdown
        while not shutdown_event.is_set():
            if agent.room and agent.room.connection_state == rtc.ConnectionState.CONN_CONNECTED:
                await asyncio.sleep(1)
            else:
                logger.warning("Lost connection to room, attempting to reconnect...")
                try:
                    await agent.connect(room_name)
                except Exception as e:
                    logger.error(f"Reconnection failed: {e}")
                    await asyncio.sleep(5)
        
    except Exception as e:
        logger.error(f"Agent error: {e}")
    finally:
        await agent.disconnect()
        logger.info("Agent stopped.")


async def run_room_watcher():
    """Watch for new rooms and spawn agents for each.
    
    This mode creates a new agent instance for each room that gets created.
    """
    from src.livekit_utils import LiveKitRoomManager
    from src.livekit_agent import PhoneAssistantAgent
    from src.config import get_config
    
    config = get_config()
    
    if not config.livekit.is_configured:
        logger.error("LiveKit is not configured.")
        return
    
    manager = LiveKitRoomManager(config.livekit)
    active_agents = {}  # room_name -> agent
    
    shutdown_event = asyncio.Event()
    
    def signal_handler():
        logger.info("Shutdown signal received...")
        shutdown_event.set()
    
    loop = asyncio.get_event_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, signal_handler)
    
    try:
        logger.info("Starting room watcher mode...")
        
        while not shutdown_event.is_set():
            try:
                # Get current rooms
                rooms = await manager.list_rooms()
                current_room_names = {r.name for r in rooms}
                
                # Check for new rooms
                for room in rooms:
                    if room.name not in active_agents:
                        # New room found, spawn agent
                        logger.info(f"New room detected: {room.name}")
                        
                        agent = PhoneAssistantAgent(config)
                        active_agents[room.name] = agent
                        
                        # Start agent in background
                        asyncio.create_task(
                            run_agent_with_cleanup(agent, room.name, active_agents)
                        )
                
                # Check for rooms that no longer exist
                for room_name in list(active_agents.keys()):
                    if room_name not in current_room_names:
                        logger.info(f"Room removed: {room_name}")
                        if room_name in active_agents:
                            await active_agents[room_name].disconnect()
                            del active_agents[room_name]
                
            except Exception as e:
                logger.error(f"Error in room watcher: {e}")
            
            await asyncio.sleep(5)  # Check every 5 seconds
            
    finally:
        # Cleanup all agents
        for room_name, agent in active_agents.items():
            await agent.disconnect()
        
        await manager.close()
        logger.info("Room watcher stopped.")


async def run_agent_with_cleanup(
    agent,
    room_name: str,
    active_agents: dict
):
    """Run an agent and clean up when done.
    
    Args:
        agent: The agent instance.
        room_name: Room name.
        active_agents: Dictionary of active agents for cleanup.
    """
    try:
        await agent.run(room_name)
    except Exception as e:
        logger.error(f"Agent error in {room_name}: {e}")
    finally:
        if room_name in active_agents:
            del active_agents[room_name]


def main():
    """Main entry point."""
    args = parse_args()
    
    # Set debug logging if requested
    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logging.getLogger("livekit").setLevel(logging.DEBUG)
    
    # Print banner
    print("""
╔══════════════════════════════════════════════════════════════╗
║           Phone Call Assistant - LiveKit Agent               ║
║                                                              ║
║  Real-time voice AI powered by:                              ║
║  • LiveKit (WebRTC)                                          ║
║  • Vosk (ASR)                                                ║
║  • Ollama (LLM)                                              ║
║  • pyttsx3 (TTS)                                             ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Check environment
    if not os.getenv("LIVEKIT_URL"):
        logger.error("LIVEKIT_URL not set. Please configure your .env file.")
        logger.info("Copy .env.example to .env and fill in your LiveKit credentials.")
        sys.exit(1)
    
    if not os.getenv("LIVEKIT_API_KEY") or not os.getenv("LIVEKIT_API_SECRET"):
        logger.error("LIVEKIT_API_KEY or LIVEKIT_API_SECRET not set.")
        sys.exit(1)
    
    # Run appropriate mode
    try:
        if args.watch:
            asyncio.run(run_room_watcher())
        else:
            from src.config import get_config
            config = get_config()
            room_name = args.room or config.default_room_name
            asyncio.run(run_single_room_agent(room_name))
    except KeyboardInterrupt:
        logger.info("Interrupted by user.")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
