"""Shows Gemini's real error message, which web_chat.py hides behind a 502.

Student: Faisal D. Ahmed (20163372)
Start the MCP server first, then run from the web_client folder:
    python gemini_check.py

Test 1: a plain question (checks the key and the model name)
Test 2: the same request the web chat sends, with my MCP tools attached
"""

import asyncio
import os
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastmcp import Client

from mcp_chatbot import tool_schema

load_dotenv(Path(__file__).resolve().parent / ".env", override=False)

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
key = os.environ.get("GEMINI_API_KEY", "").strip()
model = os.environ.get("CHAT_MODEL", "").strip() or "gemini-2.5-flash-lite"
server_url = os.environ.get("MCP_SERVER_URL", "").strip() or "http://127.0.0.1:8000/mcp"

print("LLM_PROVIDER:", os.environ.get("LLM_PROVIDER"))
print("CHAT_MODEL:", model)
print("Key found:", bool(key), "| length:", len(key), "| starts with AIza:", key.startswith("AIza"))


def ask(body, title):
    print("\n---", title)
    response = requests.post(URL, headers={"Authorization": f"Bearer {key}"}, json=body, timeout=60)
    print("Status:", response.status_code)
    if response.status_code == 200:
        message = response.json()["choices"][0]["message"]
        if message.get("tool_calls"):
            call = message["tool_calls"][0]["function"]
            print("Gemini wants to call:", call["name"], call["arguments"])
        else:
            print("Gemini says:", message.get("content"))
    else:
        print("Error from Gemini:")
        print(response.text[:1500])
    return response.status_code


async def get_tools():
    async with Client(server_url) as client:
        tools = await client.list_tools()
    return [{"type": "function", "function": {
        "name": tool.name,
        "description": tool.description or tool.name,
        "parameters": tool_schema(tool),
    }} for tool in tools]


question = [{"role": "user", "content": "Find a room at East Perth for 10 people with a projector."}]
status = ask({"model": model, "messages": question}, "Test 1: plain question, no tools")

if status == 200:
    try:
        tools = asyncio.run(get_tools())
    except Exception as error:
        print("\nCould not get the tools from", server_url, "- is the MCP server running?", error)
    else:
        ask({"model": model, "messages": question, "tools": tools}, "Test 2: with my MCP tools (same as the web chat)")
