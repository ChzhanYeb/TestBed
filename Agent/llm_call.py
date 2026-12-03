import os
from openai import OpenAI
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv()

class AgentsLLM:
    def __init__(
            self, 
            model : str = None, 
            api_key : str = None,
            base_url : str = None,
            timeout : int = None
            ):
        # 配置基础信息
        try:
            self.model = model or os.getenv("THU_API_MODEL")
            self.api_key = api_key or os.getenv("THU_API_KEY")
            self.base_url = base_url or os.getenv("THU_API_URL")
            self.timeout  = timeout or int(60)
        except ValueError as e:
            raise ValueError("模型ID、API密钥和服务地址必须被提供或在.env文件中定义。") from e

        # 设置 Client
        self.client = OpenAI(
            api_key= self.api_key,
            base_url=self.base_url,
            timeout= self.timeout
        )

    def think(
            self, 
            messages : List[Dict[str,str]],
            temperature : float = 0
            )->str:
        print(f"正在调用 {self.model} 模型")

        try:
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                temperature = temperature,
                stream = True
            )
            # 处理流式响应
            print(f"LLM 响应成功")
            collected_content= []
            for chunk in response:
                if not chunk.choices:
                    continue
                content = chunk.choices[0].delta.content or ""
                print(content, end="", flush = True)
                collected_content.append(content)
            print()
            return "".join(collected_content)

        except Exception as e:
            print(f"调用LLM API时发生错误: {e}")
            return None
        
if  __name__ == "__main__":
    try:
        llm_client = AgentsLLM()

        example_messages = [
            {
                "role" : "system",
                "content" : "You are a helpful assistant that writes Python code."
            },
            {
                "role" : "user",
                "content" : "写一个快速排序算法"
            }
        ]

        print("--调用 LLM --")
        responseText = llm_client.think(example_messages)
        if responseText:
            print("\n\n--- 完整模型响应 ---")
            print(responseText)

    except ValueError as e:
        print(e)

