import os
from dotenv import load_dotenv
import asyncio
from openai import DefaultAioHttpClient, AsyncOpenAI

load_dotenv()

async def main() -> None:
    async with AsyncOpenAI(
        api_key=os.getenv("THU_API_KEY"),
        base_url=os.getenv("THU_API_URL"),
        http_client=DefaultAioHttpClient(),
    ) as client:
        chat_completion = await client.chat.completions.create(
            model="DeepSeek-V4.1-Flash-1017-EV",
            messages=[
                {
                    "role": "user",
                    "content": "Say 阿里巴巴是个内行"
                }
            ]
        )

        print(chat_completion.choices[0].message.content)

asyncio.run(main())