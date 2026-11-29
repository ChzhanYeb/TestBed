import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_API_URL")
)

response = client.chat.completions.create(
    model="deepseek-v4-pro",
    messages=[
        {
            "role" : "system",
            "content" : "You are a helpful assistant."
        },
        {
            "role" : "user",
            "content" : "Hello!"
        }
    ],
    max_tokens=1024,
    stream=False
)

print(response.choices[0].message.content)