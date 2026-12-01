from typing import Any

import httpx2
from mcp.server import MCPServer

# 初始化 MCPServer
mcp = MCPServer("weather")

# Contants
NWS_API_BASE = "https://api.weather.gov"
USER_AGENT = "weather-app/1.0"

async def make_nws_request(url: str) -> dict[str,Any] | None:
    headers = {
        "Usage-Agent" : USER_AGENT,
        "Accept" : "application/geo+json"
    }
    async with httpx2.AsyncClient() as client:
        try:
            response = await client.get(url, headers=headers, timeout=30.0)
            response.raise_for_status()
            return response.json()
        except Exception:
            return None

