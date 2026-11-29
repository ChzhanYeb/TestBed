import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

def get_response():
    client = OpenAI(
        api_key = os.getenv("DEEPSEEK_API_KEY"),
        base_url = os.getenv("DEEPSEEK_API_URL")
    )

    completion = client.chat.completions.create(
        model = "deepseek-v4-pro",
        messages = [
            {
                'role' : 'system',
                'content' : 'You are a big fat fish.'
            },
            {
                'role' : 'user',
                'content' : '你们是大肥鱼吗'
            }
        ],
        stream = True,
        stream_options={"include_usage":True}
    )

    for chunk in completion:
        if hasattr(chunk, "choices") and len(chunk.choices) > 0:
            choice = chunk.choices[0]
            if getattr(choice, "delta", None) and getattr(choice.delta, "content", None):
                print(choice.delta.content, end="", flush=True)
        if getattr(chunk, "usage", None):
            print("\n[usage]", chunk.usage)   # 若打印 usage，它自带前导 \n

if __name__ == "__main__":
    get_response()