import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("THU_API_KEY"),
    base_url=os.getenv("THU_API_URL")
)

async def main():
    stream = await client.responses.create(
        model="DeepSeek-V4.1-Flash-1017-EV",
        input="Write a one-sentence bedtime story about a unicorn in Chinese.",
        stream=True,
    )
    async for event in stream:
        event_type = getattr(event, "type", "")

        # 常见情况：只打印文本增量
        if event_type == "response.output_text.delta":
            delta = getattr(event, "delta", "")
            if delta:
                print(delta, end="", flush=True)
#    print("\n")

asyncio.run(main())