# 加了滑动窗口的最小上下文记忆

from dotenv import load_dotenv, find_dotenv
import os
from agently import Agently, TriggerFlow, TriggerFlowEventData

load_dotenv(find_dotenv())
agent = Agently.create_agent()

# 使用阿里云百炼（DashScope）的 OpenAI 兼容接口
# agent.set_settings(
#   "OpenAICompatible",
#   {
#     "base_url": os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
#     "api_key": os.environ.get("DASHSCOPE_API_KEY"),
#     "model": "deepseek-v4.1-flash",
#     "request_options": {"thinking": {"type": "disabled"}},
#   }
# )

agent.set_settings(
    "OpenAICompatible",
    {
        "base_url": os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        "api_key": os.environ.get("DEEPSEEK_API_KEY"),
        "model": os.getenv("DEEPSEEK_DEFAULT_MODEL", "deepseek-flash"),
        "request_options": {"thinking": {"type": "disabled"}},
    },
)

result = agent.input('你好，你是哪家公司的模型？').start()
print(result)

flow = TriggerFlow()

@flow.chunk
def user_input(data: TriggerFlowEventData):
    data.set_state("user_input", input("用户："))


@flow.chunk
def model_response(data: TriggerFlowEventData):
    chat_history = data.get_state('chat_history', [])
    context_window = chat_history[-2:] #只取最后两条
    
    print("全量记忆信息：", chat_history)
    print("本次滑动窗口", context_window)
    response = agent.set_chat_history(context_window).input(data.get_state("user_input")).start()
    data.set_state("model_response", response)


@flow.chunk
def print_reply(data: TriggerFlowEventData):
    print("模型：", data.get_state("model_response"))


@flow.chunk
def store_history(data: TriggerFlowEventData):
    chat_history = data.get_state('chat_history', [])
    chat_history.extend([
        {"role": "user", "content": data.get_state("user_input")},
        {"role": "assistant", "content": data.get_state("model_response")}, 
    ])
    data.set_state("chat_history", chat_history)
(
    flow.to(user_input)
    .to(model_response)
    .to(print_reply)
    .to(store_history)
    .to(user_input)
)

flow.start()