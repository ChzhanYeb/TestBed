import os
import asyncio
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()

async def main():
    client = AsyncOpenAI(
        api_key= os.getenv("THU_API_KEY"),
        base_url=os.getenv("THU_API_URL")
    )

    # 建立实时连接
    async with client.realtime.connect(model="DeepSeek-V4.1-Flash-1017-EV") as connection:
        # 更新会话配置（仅输出文本）
        await connection.session.update(
            session={
                "type" : "realtime",
                "output_modalities" : ["text"]
            }
        )

        # 发送用户消息
        await connection.conversation.item.create(
            item={
                "type" : "message",
                "role" : "user",
                "content" : [
                    {
                        "type" : "input_text",
                        "text" : "Say hello!"
                    }
                ]
            }
        ) 

        # 触发模型响应
        await connection.response.create()

        # 监听实时事件
        async for event in connection:
            if event.type == "response.output_text.delta":
                print(event.delta, flush=True, end="")      # 实时打印文本片段
            elif event.type == "response.output_text.done":
                print()                                     # 响应结束换行
            elif event.type == "response.done":
                break                                       # 终止监听
            elif event.type == 'error':
                # 捕获并处理错误事件（连接不会断开）
                print(f"错误类型：{event.error.type}")
                print(f"错误码：{event.error.code}")
                print(f"错误信息：{event.error.message}")


asyncio.run(main())
