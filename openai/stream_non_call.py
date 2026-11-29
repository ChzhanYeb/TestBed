import os
from dotenv import load_dotenv
from openai import OpenAI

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
                "role" : "system",
                "content" : "You are a helpful assistant."
            },
            {
                "role" : "user",
                "content" : "你是大肥鱼吗？"
            }
        ],

        max_tokens = 1024,
        stream = False
    )

    print(completion.choices[0].message.content)

if __name__ == '__main__':
    get_response()
