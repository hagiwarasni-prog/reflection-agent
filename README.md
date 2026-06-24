# Reflection Agent Demo

基于 LangGraph 实现的 **反思代理（Reflection Agent）** 演示项目。模拟"写作—评审—修改"的迭代循环，帮助大语言模型产出更高质量的中文写作。

## 架构概览

```
用户写作要求
     │
     ▼
┌──────────┐      ┌──────────┐
│  Writer  │ ───▶ │  Critic  │
│ (generate)│     │ (reflect) │
└──────────┘      └──────────┘
     ▲                  │
     │    评审意见       │
     └──────────────────┘
            │
      说"通过"或达到最大轮数
            │
            ▼
         最终定稿
```

项目使用 **LangGraph** 的 `StateGraph` 构建，包含两个核心节点：

### 1. Writer（写手 / `generate`）

根据用户需求和批评意见进行写作与修改。每轮收到 Critic 的反馈后，写手会逐条分析并深入修改文章，从结构、用词、逻辑、感染力等多个层面进行实质性重写。

### 2. Critic（批评者 / `reflect`）

极其严苛的专业写作评审。从 **六个维度** 审核文章：

| 维度 | 关注点 |
|---|---|
| 结构与层次 | 段落划分、起承转合、论证递进 |
| 表达与用词 | 语言精准度、简洁度、陈词滥调 |
| 逻辑与连贯性 | 观点一致性、论证漏洞、段落过渡 |
| 感染力与文采 | 读者共鸣、修辞手法、出彩表达 |
| 读者意识 | 目标受众、语气深度、信息密度 |
| 创新性与独特性 | 独到观点、与人云亦云的区别 |

**关键设计**：Critic 只接收最新草稿（角色翻转），将其视为"别人交上来的作业"来挑刺，避免自我审查的盲区。

## 循环终止条件

反思循环在以下任一条件满足时停止：

1. **Critic 说"通过"**：即 Critic 认为文章在所有维度已接近出版水准，但必须至少经过 `MIN_ITERATIONS_BEFORE_PASS`（默认 2）轮修改后才允许通过
2. **达到最大轮数**：`MAX_ITERATIONS`（默认 5）轮后强制终止，防止无限循环

## 配置参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `MAX_ITERATIONS` | 5 | 最大反思修改轮数 |
| `MIN_ITERATIONS_BEFORE_PASS` | 2 | 允许通过前的最少轮数，避免一轮即过 |

可在 `main.py` 顶部修改这些常量。

## 快速开始

### 环境要求

- Python >= 3.12
- DeepSeek API Key（[获取地址](https://platform.deepseek.com/)）

### 安装

```bash
# 克隆项目
git clone <repo-url>
cd reflection-agent-demo

# 安装依赖（使用 uv）
uv sync

# 或使用 pip
pip install -e .
```

### 配置 API Key

```bash
# 在项目根目录创建 .env 文件
echo "DEEPSEEK_API_KEY=sk-your-key-here" > .env
```

### 运行

```bash
uv run python main.py
```

运行后进入交互式 REPL，输入写作要求即可：

```
✅ 构建完成！输入你的写作要求（如：写一段介绍杭州西湖的短文）。
输入 'exit' / 'quit' / '退出' 结束。

写作要求: 写一篇300字的文章介绍苏州园林
```

系统会依次输出每轮草稿和评审意见，最后给出最终定稿。

### 退出

输入 `exit`、`quit`、`退出` 或 `q`，或按 `Ctrl+C` / `Ctrl+D`。

## 项目结构

```
reflection-agent-demo/
├── main.py           # 全部源码（State 定义、Graph 构建、REPL 主循环）
├── pyproject.toml    # 项目配置与依赖
├── README.md         # 本文件
└── .env              # API Key（需自行创建，已 gitignore）
```

## 依赖

| 包 | 用途 |
|---|---|
| [langgraph](https://github.com/langchain-ai/langgraph) | StateGraph 构建与循环控制 |
| [langchain-deepseek](https://python.langchain.com/docs/integrations/chat/deepseek/) | DeepSeek Chat 模型接入 |
| [langchain-core](https://github.com/langchain-ai/langchain) | 消息类型（SystemMessage、HumanMessage、AIMessage） |
| [python-dotenv](https://github.com/theskumar/python-dotenv) | 从 .env 加载环境变量 |

## 设计理念

Reflection Agent 的核心思想是通过**角色分离**让同一个 LLM 扮演"创作者"和"评审者"两个角色，利用反馈循环驱动迭代改进。这比单纯的"一次性生成"或"让模型自我修正"更为有效，因为：

- **Critic 只看到草稿本身**，不受用户原始要求的影响，能更客观地评判
- **Writer 逐条采纳批评**，进行实质性的重写而非表面修补
- **强制多轮迭代**，确保文章经过充分打磨后才"通过"
