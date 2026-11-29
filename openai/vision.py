import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

prompt = "What is in this image?"
img_url = "https://api.nga.gov/iiif/a2e6da57-3cd1-4235-b20e-95dcaefed6c8/full/!800,800/0/default.jpg"

def response():
    client = OpenAI(
        api_key  = os.getenv("THU_API_KEY"),
        base_url = os.getenv("THU_API_URL")
    )

    completion = client.chat.completions.create(
        model = "MiniMax-M3",
        messages = [
            {
                'role' : 'user',
                'content' : [
                    {
                        'type' : "text",
                        'text' : prompt
                    },
                    {
                        'type' : "image_url",
                        'image_url' : img_url
                    }
                ]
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
            print("\n")

if __name__ == "__main__":
    response()
