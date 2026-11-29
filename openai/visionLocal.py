import os
import base64
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    api_key=os.getenv("THU_API_KEY"),
    base_url=os.getenv("THU_API_URL"),
)

prompt = "图片里的是什么？"

with open("/home/chzhanyeb/Infra/TestBed/openai/figure_test.jpg", "rb") as image_file:
    b64_image = base64.b64encode(image_file.read()).decode("utf-8")

completion = client.chat.completions.create(
    model="GLM-4.5V",
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                },
            ],
        }
    ],
)

print(completion.choices[0].message.content)