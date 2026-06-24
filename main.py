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
# 1. State
# ============================================================
class ReflectionState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    iteration: int


# Max refinement rounds
MAX_ITERATIONS = 5
# Minimum rounds before critic can say "pass"
MIN_ITERATIONS_BEFORE_PASS = 2


def build_graph():
    llm = ChatDeepSeek(
        model='deepseek-chat',
        api_key=os.getenv('DEEPSEEK_API_KEY'),
        api_base='https://api.deepseek.com',
    )

    # --------------------------------------------------------
    # Node A: Writer (generator)
    # --------------------------------------------------------
    def generate(state: ReflectionState):
        system = SystemMessage(content=(
            '你是一位优秀的中文写作者。请根据用户要求写作。'
            '如果对话中包含批评意见，请逐条认真分析这些意见，深入修改文章，'
            '而不是只做表面调整。从结构、用词、逻辑、感染力等多个层面进行'
            '实质性的重写和改进。'
            '只输出文章正文本身，不要解释你做了哪些修改。'
        ))
        response = llm.invoke([system] + state['messages'])
        print(f"\n--- 第 {state['iteration']} 版草稿 ---\n{response.content}\n")
        return {'messages': [response]}

    # --------------------------------------------------------
    # Node B: Critic (reflect)
    # --------------------------------------------------------
    def reflect(state: ReflectionState):
        system = SystemMessage(content=(
            '你是一位极其严苛的专业写作评审专家，你的评审标准远高于普通编辑。'
            '你的使命是帮助作者将文章打磨到接近出版水准，因此你必须认真挑出'
            '每一处可以改进的地方，而不是轻易放行。\n\n'
            '请从以下六个维度逐一审视用户提交的文章：\n'
            '1. 结构与层次：段落划分是否合理？起承转合是否自然？论证是否层层递进？\n'
            '2. 表达与用词：语言是否精准、简洁、生动？有没有陈词滥调、冗余表达或语病？\n'
            '3. 逻辑与连贯性：前后观点是否一致？论证链条有无漏洞？段落之间过渡是否顺畅？\n'
            '4. 感染力与文采：能否引发读者共鸣？有没有令人过目不忘的表达？修辞手段是否恰当且出彩？\n'
            '5. 读者意识：目标读者是否明确？语气、深度、信息密度是否匹配目标受众？\n'
            '6. 创新性与独特性：文章是否有独到的观点或表达？还是停留在人云亦云的水平？\n\n'
            '你必须针对上述维度中表现不足的地方，提出具体、可执行的改进建议。'
            '每条建议都必须明确指出问题所在，并给出修改方向或示例。'
            '即使文章整体不错，也要找出至少 2-3 处可以进一步打磨的细节——'
            '真正完美的文章极其罕见，不要对初次提交的作品轻率放行。\n\n'
            '只有当文章在以上所有维度都真正达到接近出版水准、你反复审视后确实'
            '找不到任何值得改进之处时，才可以回复两个字：通过。其余情况一律'
            '不得使用「通过」二字。'
        ))
        # Take the latest draft, flip role for the critic
        latest_draft = state['messages'][-1].content
        critique = llm.invoke([
            system,
            HumanMessage(content=latest_draft),
        ])
        print(f"--- 第 {state['iteration']} 轮评审意见 ---\n{critique.content}\n")
        # Wrap critique as HumanMessage for the next writer round
        return {
            'messages': [HumanMessage(content=f"批评意见：{critique.content}")],
            'iteration': state['iteration'] + 1,
            '_passed': '通过' in critique.content,
        }

    # --------------------------------------------------------
    # Conditional edge: continue or stop
    # --------------------------------------------------------
    def should_continue(state: ReflectionState):
        # Hit max rounds -> stop
        if state['iteration'] > MAX_ITERATIONS:
            return END
        # Critic says "pass" -> stop (enforce minimum rounds)
        last_msg = state['messages'][-1].content
        if '通过' in last_msg and state['iteration'] > MIN_ITERATIONS_BEFORE_PASS:
            return END
        # Otherwise loop back to writer
        return 'generate'

    # --------------------------------------------------------
    # Build graph
    # --------------------------------------------------------
    graph = StateGraph(ReflectionState)
    graph.add_node('generate', generate)
    graph.add_node('reflect', reflect)

    graph.add_edge(START, 'generate')
    graph.add_edge('generate', 'reflect')
    graph.add_conditional_edges(
        'reflect',
        should_continue,
        {'generate': 'generate', END: END},
    )

    return graph.compile()


def main():
    print('正在构建 Reflection Agent...')
    app = build_graph()

    print('\n✅ 构建完成！输入你的写作要求（如：写一段介绍杭州西湖的短文）。')
    print("输入 'exit' / 'quit' / '退出' 结束。\n")

    while True:
        try:
            task = input('写作要求: ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\n再见！')
            break

        if not task:
            continue
        if task.lower() in ('exit', 'quit', '退出', 'q'):
            print('再见！')
            break

        try:
            result = app.invoke({
                'messages': [HumanMessage(content=task)],
                'iteration': 1,
            })
            # Last AIMessage in history is the final draft
            final = next(
                m.content for m in reversed(result['messages'])
                if isinstance(m, AIMessage)
            )
            print(f'\n========== 最终定稿 ==========\n{final}\n')
        except Exception as e:
            print(f'\n❌ 运行出错: {e}\n')


if __name__ == '__main__':
    main()
