# 加了摘要的上下文记忆

from dotenv import load_dotenv, find_dotenv
import os
import json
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

# 全量记忆的持久化，如果不做持久化，不需要保存到外部的文件中
# 理论上 全量记忆、摘要、上下动窗口都需要做持久化
# @flow.chunk
# def init(data: TriggerFlowEventData) :
    # with open("./chat_history.json", "+r") as file:
    #     chat_history = json.loads(file.read().encode("utf-8"))
    # data.set_state("chat_history", chat_history)


@flow.chunk
def user_input(data: TriggerFlowEventData):
    data.set_state("user_input", input("用户："))


@flow.chunk
def model_response(data: TriggerFlowEventData):
    summary = data.get_state("summary", "无摘要")
    context_window = data.get_state("context_window", [])
    print("🗜压缩的会话摘要", summary)
    print("🟩保留的明细记录", context_window)
    new_chat_history = [
        {"role": "assistant", "content": f"之前对话信息的摘要：{summary}"}
    ]
    new_chat_history.extend(context_window)
    response = (
        agent.set_chat_history(new_chat_history)
        .input(data.get_state("user_input"))
        .start()
    )
    data.set_state("model_response", response)


@flow.chunk
def print_reply(data: TriggerFlowEventData):
    print("模型：", data.get_state("model_response"))


# 不考虑摘要上下文是否够用
# @flow.chunk
# def store_history(data: TriggerFlowEventData):
#     chat_history = data.get_state('chat_history', [])
#     chat_history.extend([
#         {"role": "user", "content": data.get_state("user_input")},
#         {"role": "assistant", "content": data.get_state("model_response")}, 
#     ])
#     # 摘要上下文 取除了最后两条之外的数据
#     message_to_compact = chat_history[:-2]
#     context_window = chat_history[-2:] #只取最后两条
#     summary = (
#         agent.input(message_to_compact)
#         .instruct(
#             "请总结以上历史消息的要点，尤其注意保留哪些信息是用户说的，哪些信息是assistant说的。"
#         )
#         .start()
#     )
#     data.set_state("chat_history", chat_history)
#     data.set_state("summary", summary)
#     data.set_state("context_window", context_window)

# 考虑摘要上下文，生成新的摘要上下文
@flow.chunk
def store_history(data: TriggerFlowEventData):
    chat_history = data.get_state('chat_history', [])
    chat_history.extend([
        {"role": "user", "content": data.get_state("user_input")},
        {"role": "assistant", "content": data.get_state("model_response")}, 
    ])
    # 取出了之前的摘要（旧版）
    old_summary = data.get_state("summary", "")
    # 摘要上下文 保留最后4条中的前两条
    try:
        message_to_compact = chat_history[-4:-2]
        #chat_history[:-2][-2:]
    except:
        message_to_compact = []

    # 保留最后2条真实的完整消息（滑动上下文窗口，长度应该是自己定义的）
    context_window = chat_history[-2:] #只取最后两条
    # 生成新的摘要
    new_summary = (
        agent.input({
            "之前的摘要": old_summary,
            "最新需要添加进入摘要的信息": message_to_compact,
        })
        .instruct(
            "请总结以上历史消息的要点，尤其注意保留哪些信息是用户说的，哪些信息是assistant说的。"
            "我们主要是做汽车销售的，仅需要保留与汽车相关的讨论要点，包括但不限于车辆需求，用户自有车辆情况等"
            "上面仅是举例，你应该自己穷尽判断我需要的场景，保留有效信息，摒弃无关信息"
        )
        .start()
    )
    # 写入：
    # 最新的全量消息
    data.set_state("chat_history", chat_history)
    # with open("./chat_history.json", "+w") as file:
    #     file.write(json.dumps(chat_history)) # 保存最新的全量消息到文件中
    # 新生成的摘要（已经把旧的覆盖掉了）（缓慢膨胀）
    data.set_state("summary", new_summary)
    # 新的滑动窗口（已经把旧的覆盖掉了）（就2条，长度几乎不变）
    data.set_state("context_window", context_window)



def learn_skill(data: TriggerFlowEventData):
    # 确定学习的触发机制
    # 每3轮对话发生一次（每轮对话有两条信息）
    chat_history = data.get_state("chat_history", [])
    if len(chat_history) > 0 and len(chat_history) % 6 == 0: 
        # SKILL正文生成
        skill = (
            agent.input(chat_history)
            .instruct(
                "请根据Agent Skill撰写规范生成SKILL.md正文，"
                "要求：从{input}中找到与车辆销售相关的话术，尤其关注下一轮反馈中用户的输入有正反馈的部分，总结成方法"
            )
            .start()
        )
        print("🔨 技能输出:", "\n===============================\n", skill)



(
    flow
    # .to(init)
    .to(user_input)
    .if_condition(lambda data: data.get_state("user_input") != "#exit")
    .to(model_response)
    .to(print_reply)
    .to(store_history)
    .to(learn_skill)
    .to(user_input)
    .end_condition()
)

flow.start()