from mcp.server import MCPServer
import datetime

# 初始化 MCP Server（2.x）
mcp = MCPServer("1st-server")

@mcp.tool()
def add(a: float, b: float) -> float:
    return a + b

@mcp.resource("greeting://{name}")
def greeting(name:str) -> str:
    """Greet someone by name."""
    return f"Hello, {name}!"

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="127.0.0.1", port=8000)