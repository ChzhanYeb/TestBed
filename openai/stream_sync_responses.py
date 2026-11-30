import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("THU_API_KEY"),
    base_url=os.getenv("THU_API_URL")
)

stream = client.responses.create(
    model="DeepSeek-V4.1-Flash-1017-EV",
    input="Write a one-sentence bedtime story about a unicorn in Chinese.",
    stream=True,  # 开启流式输出
)

for event in stream:
    print(event)
