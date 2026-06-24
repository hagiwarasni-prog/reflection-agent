from dotenv import load_dotenv
load_dotenv()
import os
from typing import Annotated, TypedDict

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_deepseek import ChatDeepSeek
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages


# ============================================================
# 1. 定义 State：贯穿全图的共享数据
#    messages 存对话历史，iteration 记录当前修改到第几轮
# ============================================================
class ReflectionState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iteration: int


# 最多反思修改几轮（防止无限循环）
MAX_ITERATIONS = 3


def build_graph():
    llm = ChatDeepSeek(
        model="deepseek-chat",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        api_base="https://api.deepseek.com",
    )

    # --------------------------------------------------------
    # 节点 A：写手（generator）—— 根据历史写出/改出一版内容
    # --------------------------------------------------------
    def generate(state: ReflectionState):
        system = SystemMessage(content=(
            "你是一位优秀的中文写作者。请根据用户要求写作。"
            "如果对话中包含批评意见，请认真采纳这些意见，重写出更好的版本。"
            "只输出文章正文本身，不要解释你做了哪些修改。"
        ))
        response = llm.invoke([system] + state["messages"])
        print(f"\n--- 第 {state['iteration']} 版草稿 ---\n{response.content}\n")
        # 写手的输出作为 AIMessage 累加进历史
        return {"messages": [response]}

    # --------------------------------------------------------
    # 节点 B：批评者（critic）—— 审查最新草稿并提改进意见
    # 关键技巧：把“写手的 AIMessage”在批评者眼里转成 HumanMessage，
    # 让批评者把它当成“别人交上来的作业”来挑刺。
    # --------------------------------------------------------
    def reflect(state: ReflectionState):
        system = SystemMessage(content=(
            "你是一位严格的写作评审。请审阅用户提交的文章，从结构、表达、"
            "逻辑、感染力等方面提出具体、可执行的改进建议。"
            "如果文章已经足够好、无需再改，请只回复两个字：通过。"
        ))
        # 取最新一版草稿（最后一条消息），翻转角色喂给批评者
        latest_draft = state["messages"][-1].content
        critique = llm.invoke([
            system,
            HumanMessage(content=latest_draft),
        ])
        print(f"--- 第 {state['iteration']} 轮评审意见 ---\n{critique.content}\n")
        # 把批评意见作为 HumanMessage 加回历史，下一轮写手就能看到并采纳
        return {
            "messages": [HumanMessage(content=f"批评意见：{critique.content}")],
            "iteration": state["iteration"] + 1,
            # 顺便把本轮是否“通过”记下来，供条件边判断
            "_passed": "通过" in critique.content,  # 见下方说明
        }

    # --------------------------------------------------------
    # 条件边：决定是继续修改，还是结束
    # --------------------------------------------------------
    def should_continue(state: ReflectionState):
        # 到达最大轮数 → 结束
        if state["iteration"] > MAX_ITERATIONS:
            return END
        # 批评者说“通过” → 结束
        last_msg = state["messages"][-1].content
        if "通过" in last_msg:
            return END
        # 否则回到写手再改一版
        return "generate"

    # --------------------------------------------------------
    # 4. 画图
    # --------------------------------------------------------
    graph = StateGraph(ReflectionState)
    graph.add_node("generate", generate)
    graph.add_node("reflect", reflect)

    graph.add_edge(START, "generate")        # 入口 → 先写一版
    graph.add_edge("generate", "reflect")    # 写完 → 交给批评者
    graph.add_conditional_edges(             # 批评后 → 继续改 or 结束
        "reflect",
        should_continue,
        {"generate": "generate", END: END},
    )

    return graph.compile()


def main():
    print("正在构建 Reflection Agent...")
    app = build_graph()

    print("\n✅ 构建完成！输入你的写作要求（如：写一段介绍杭州西湖的短文）。")
    print("输入 'exit' / 'quit' / '退出' 结束。\n")

    while True:
        try:
            task = input("写作要求: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not task:
            continue
        if task.lower() in ("exit", "quit", "退出", "q"):
            print("再见！")
            break

        try:
            result = app.invoke({
                "messages": [HumanMessage(content=task)],
                "iteration": 1,
            })
            # 历史里最后一条 AIMessage 就是最终定稿
            final = next(
                m.content for m in reversed(result["messages"])
                if isinstance(m, AIMessage)
            )
            print(f"\n========== 最终定稿 ==========\n{final}\n")
        except Exception as e:
            print(f"\n❌ 运行出错: {e}\n")


if __name__ == "__main__":
    main()