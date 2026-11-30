from mcp import Client
import asyncio

async def main() -> None:
    async with Client("http://localhost:8000/mcp") as client:
        result = await client.call_tool(
                "add",
                {
                    "a" : 1,
                    "b" : 2
                }
            )
        print(result.structured_content)

asyncio.run(main())