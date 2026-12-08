"""Chatbot that connects Gemini (or OpenRouter) to my Smart Campus MCP server.
"""

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from fastmcp import Client

from mcp_chatbot import MCPChatbot

CLIENT_DIR = Path(__file__).resolve().parent

PROVIDERS = {
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "GEMINI_API_KEY",
    ),
    "openrouter": ("https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY"),
}

LOCAL_SERVER_URL = "http://127.0.0.1:8000/mcp"

SYSTEM_PROMPT = (
    "You are the Smart Campus Assistant for North Metropolitan TAFE students at the "
    "East Perth and Northbridge campuses. Use Australian English. "
    "Use the search_rooms tool to find rooms and only use book_room after the student "
    "has given their 8 digit student id, name, day, time slot and purpose. "
    "Never make up room ids, always use the ones the tools return. "
    "If a tool gives an error, explain it simply and say what the student can change. "
    "The room data is sample data for a TAFE assessment, not the real timetable."
)


class CampusChatbot(MCPChatbot):
    """One MCP client (my campus server) plus the LLM settings."""

    def __init__(self, server_url=""):
        provider = os.environ.get("LLM_PROVIDER", "").strip().lower() or "gemini"
        if provider not in PROVIDERS:
            raise ValueError("Set LLM_PROVIDER to gemini or openrouter.")
        api_url, key_name = PROVIDERS[provider]
        self.api_key_name = key_name

        model = os.environ.get("CHAT_MODEL", "").strip()
        if not model:
            if provider == "gemini":
                model = "gemini-2.5-flash-lite"
            else:
                model = "openrouter/free"

        self.server_url = server_url or LOCAL_SERVER_URL

        super().__init__(
            client=Client(self.server_url),
            api_url=api_url,
            api_key=os.environ.get(key_name, "").strip(),
            model=model,
            system_prompt=SYSTEM_PROMPT,
        )

    def validate_settings(self):
        if not self.api_key or self.api_key.startswith("YOUR_"):
            raise ValueError(f"Set {self.api_key_name} in your environment or web_client/.env.")
        super().validate_settings()

    async def connect_and_run(self):
        """Start the terminal chat with the MCP connection open."""
        self.validate_settings()
        async with self.connect_to_server():
            await self.chat_loop()


if __name__ == "__main__":
    load_dotenv(CLIENT_DIR / ".env", override=False)
    bot = CampusChatbot(server_url=os.environ.get("MCP_SERVER_URL", "").strip())
    asyncio.run(bot.connect_and_run())
