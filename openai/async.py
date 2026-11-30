import os
from dotenv import load_dotenv
import asyncio
from openai import AsyncOpenAI

load_dotenv()

client = AsyncOpenAI(
    api_key=os.getenv("THU_API_KEY"),
    base_url=os.getenv("THU_API_URL")
)

async def main() -> None:
    response = await client.responses.create(
        model="DeepSeek-V4.1-Flash-1017-EV",
        input="Explain disestablishmentarianism to a smart five year old in Chinese."
    )

    print(response.output_text)

asyncio.run(main())