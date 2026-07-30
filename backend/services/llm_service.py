"""
LLM 服务模块 — RAG系统的"写作助手"

═══════════════════════════════════════════════════════════════════════════

【大模型在 RAG 中的角色】

  很多人误解了 RAG，以为大模型承担了所有工作。
  实际上，大模型在 RAG 中只做一件事：

    「基于给定的参考资料，生成流畅的答案」

  它不是知识库（那是Chrom的事），不是搜索引擎（那是Retriever的事），
  它是一个"读了你提供的资料后写答案"的助手。

  类比：
    检索系统 = 图书馆管理员（帮你找到相关的书）
    大模型   = 研究助理（读了这些书后，帮你写一份总结）


【为什么 RAG 不是把问题直接扔给大模型？】

  不经过检索，直接问 DeepSeek "公司年假怎么算？"

  模型收到的问题：
  ┌──────────────────────────────────────────────┐
  │ "公司年假怎么算？"                            │
  └──────────────────────────────────────────────┘

  模型能怎么办？它没读过你的员工手册。
  它能做的：基于训练时的"常识"猜测 → "一般公司年假5天"
  结果：答案不准确，可能编造（幻觉），无法溯源。

  经过检索后，模型收到的是：
  ┌──────────────────────────────────────────────┐
  │ 【参考资料】                                  │
  │ 入职满1年不满10年：每年5天                     │
  │ 入职满10年不满20年：每年10天                   │
  │ 入职满20年以上：每年15天                       │
  │                                              │
  │ 【用户问题】                                  │
  │ 公司年假怎么算？                              │
  │                                              │
  │ 请基于参考资料回答。                          │
  └──────────────────────────────────────────────┘

  现在模型手里有"标准答案"了，它只需：
  1. 理解用户问什么
  2. 从参考资料中提取相关信息
  3. 组织成一段通顺的回答

  结果：答案准确、有据可查、不会编造。


【为什么选 DeepSeek？】

  - 国产模型，国内访问快（不会像 GPT 那样需要科学上网）
  - API 兼容 OpenAI 格式（用 openai 库就能调，无需额外学习）
  - 中文理解能力强（国产模型的天然优势）
  - 性价比高（deepseek-chat: 输入 ¥1/百万token, 输出 ¥2/百万token）


【关于 temperature 参数】

  temperature 控制模型回答的"创造性"：
    0.0 → 最保守，每次回答几乎一样（适合知识问答）
    0.5 → 中等创造性
    1.0 → 最狂放，每次回答都不同（适合创意写作）

  知识问答场景设为 0.1：我们需要准确、一致、以文档为准的回答。
  如果设太高（如 0.8），模型可能"自由发挥"，偏离检索到的资料。

═══════════════════════════════════════════════════════════════════════════
"""

from typing import List, Generator
from openai import OpenAI

from config import settings
from services.retriever import RetrievalResult


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   Prompt 模板 — RAG 的"说明书"                          ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

# 这是整个 RAG 系统中最重要的"提示词"。
# 它告诉 DeepSeek：你是谁、你有什么参考资料、你应该怎么回答。
#
# 一个好的 Prompt 模板包含5个部分（见下方注释）：
SYSTEM_PROMPT_TEMPLATE = """你是一个专业的知识库问答助手。你的任务是严格基于提供的参考资料来回答用户问题。

## 🔒 核心规则（必须遵守）

1. **只基于参考资料回答**：你的答案必须完全来自下方提供的参考资料。参考资料中没有的信息，绝对不要编造。
2. **不要使用外部知识**：即使你知道答案，如果参考资料中没有，也要说"参考资料中未找到相关信息"。
3. **引用来源**：回答时尽量标注信息来自哪份文档、哪一页。
4. **保持简洁准确**：直接回答问题，不要添加参考资料中没有的额外建议或扩展。

## 📚 参考资料

{context}

## ❓ 用户问题

{question}

## ✏️ 回答要求

- 如果参考资料中包含答案，请清晰、有条理地回答
- 如果参考资料中只有部分信息，请说明"根据现有资料"并给出已有信息
- 如果参考资料中完全没有相关信息，请回复"根据现有参考资料，未找到与您问题相关的信息。建议查阅其他文档或联系相关部门。"
- 使用中文回答"""


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   LLMService — 大模型服务                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class LLMService:
    """
    大语言模型服务 — 基于检索结果生成答案

    【职责】
    1. 把检索结果拼接成"参考资料"
    2. 把参考资料+问题组装成完整的 Prompt
    3. 调用 DeepSeek API 生成答案
    4. 返回给用户

    【使用示例】
        from services.llm_service import LLMService

        llm = LLMService()
        answer = llm.generate_answer(
            question="公司年假怎么算？",
            retrieval_results=[...],  # 来自 Retriever.retrieve()
        )
        print(answer)
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ):
        """
        初始化 LLM 服务，创建 DeepSeek API 客户端

        【认证说明】
        DeepSeek 使用 API Key 认证，兼容 OpenAI SDK 格式。
        API Key 获取：https://platform.deepseek.com/api_keys

        Args:
            api_key: DeepSeek API Key，默认从 .env 文件读取
            base_url: API 地址，默认 https://api.deepseek.com
            model: 模型名称，默认 deepseek-chat
        """
        if api_key is None:
            api_key = settings.DEEPSEEK_API_KEY
        if base_url is None:
            base_url = settings.DEEPSEEK_BASE_URL
        if model is None:
            model = settings.DEEPSEEK_MODEL

        # 检查 API Key 是否已配置
        if not api_key or api_key == "your_api_key_here":
            print("⚠️ 警告：未配置 DeepSeek API Key！")
            print("   请在 backend/.env 文件中设置 DEEPSEEK_API_KEY=你的真实key")
            print("   获取地址：https://platform.deepseek.com/api_keys")
            self.client = None
        else:
            # 创建 OpenAI 兼容客户端
            # DeepSeek 的 API 完全兼容 OpenAI 格式，
            # 只需要把 base_url 指向 DeepSeek 的地址即可
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url,
            )

        self.model = model
        self.base_url = base_url

    def _build_context(self, results: List[RetrievalResult]) -> str:
        """
        将检索结果拼接成 Prompt 中的"参考资料"部分

        【为什么需要拼接？】
        Retriever 返回的是一个列表，每条是一个文档块。
        直接塞给模型会很乱。需要格式化成容易阅读的结构。

        【格式化规则】
        - 每条结果标上序号，方便后续引用
        - 标注来源文件和页码（溯源用）
        - 保留原始内容，不修改（避免篡改证据）

        Args:
            results: 来自 Retriever.retrieve() 的检索结果

        Returns:
            格式化后的参考资料文本
        """
        if not results:
            return "（无参考资料）"

        context_parts = []

        for i, result in enumerate(results, 1):
            # 每条资料包含：序号、来源、页码、内容
            source_info = result.source_info
            content = result.content

            part = (
                f"[参考资料{i}]\n"
                f"来源：{result.source}\n"
                f"页码：第{result.page}页\n"
                f"相关内容：\n{content}\n"
            )
            context_parts.append(part)

        return "\n".join(context_parts)

    def _build_messages(
        self,
        question: str,
        retrieval_results: List[RetrievalResult],
    ) -> List[dict]:
        """
        构建发送给 DeepSeek 的完整消息体

        【消息结构】
        每一条消息是一个 dict，包含 role 和 content：
          - system: 系统指令（告诉模型"你是谁"、"规则是什么"）
          - user: 用户消息（包含参考资料和问题）

        【为什么要分 system 和 user？】
        system 消息在对话的最开头，设置模型的"人设"和行为准则。
        user 消息是具体的任务描述。
        把两者分开可以让模型更一致地遵守规则。

        Args:
            question: 用户问题
            retrieval_results: 检索结果列表

        Returns:
            消息列表，直接传给 openai.chat.completions.create()
        """
        # 拼接参考资料
        context = self._build_context(retrieval_results)

        # 生成 system 消息
        system_content = SYSTEM_PROMPT_TEMPLATE.format(
            context=context,
            question=question,
        )

        # 构建消息列表
        messages = [
            {
                "role": "system",
                "content": system_content,
            },
        ]

        return messages

    def generate_answer(
        self,
        question: str,
        retrieval_results: List[RetrievalResult],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        """
        RAG 的核心方法：基于检索结果生成答案

        【这是整个 RAG 系统的最后一步】
        前面所有步骤（Embedding、Chroma检索）都是为这一个方法服务的。

        【流程】
        RetrievalResult 列表
            ↓ _build_context() 拼接
        参考资料文本
            ↓ _build_messages() 组装
        完整的消息体
            ↓ OpenAI API → DeepSeek
        AI 生成的答案

        Args:
            question: 用户原始问题
            retrieval_results: 来自 Retriever 的检索结果
            temperature: 生成温度（0~1），默认使用 config 中的值
            max_tokens: 最大生成 token 数，默认使用 config 中的值

        Returns:
            AI 生成的答案（纯文本）
        """
        if self.client is None:
            return (
                "❌ 无法生成答案：DeepSeek API Key 未配置。\n"
                "请在 backend/.env 文件中设置 DEEPSEEK_API_KEY=你的真实key\n"
                "获取地址：https://platform.deepseek.com/api_keys"
            )

        if temperature is None:
            temperature = settings.TEMPERATURE
        if max_tokens is None:
            max_tokens = settings.MAX_TOKENS

        # ──── 第1步：组装消息体 ────
        messages = self._build_messages(question, retrieval_results)

        # ──── 第2步：调用 DeepSeek API ────
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except Exception as e:
            # 网络错误、API Key 错误、额度不足等
            return f"❌ 调用 DeepSeek API 失败：{e}"

        # ──── 第3步：提取答案 ────
        # response.choices[0].message.content 就是生成的文本
        answer = response.choices[0].message.content

        # 记录 token 使用量（方便成本统计）
        usage = response.usage
        if usage:
            print(f"\n📊 Token 用量:")
            print(f"   输入 tokens:  {usage.prompt_tokens}")
            print(f"   输出 tokens:  {usage.completion_tokens}")
            print(f"   总计 tokens:  {usage.total_tokens}")

        return answer

    def generate_answer_stream(
        self,
        question: str,
        retrieval_results: List[RetrievalResult],
    ) -> Generator[str, None, None]:
        """
        流式生成答案 — 打字机效果

        【和非流式的区别】
        generate_answer() 是一次性返回完整答案（等模型全部生成完）。
        generate_answer_stream() 是逐字返回（用户看到文字一个个出现）。

        流式适合 UI 展示（打字机效果），非流式适合后端处理。
        """
        if self.client is None:
            yield "❌ 无法生成答案：DeepSeek API Key 未配置。"
            return

        messages = self._build_messages(question, retrieval_results)

        try:
            # stream=True：启用流式输出
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=settings.TEMPERATURE,
                max_tokens=settings.MAX_TOKENS,
                stream=True,
            )

            for chunk in stream:
                # chunk.choices[0].delta.content 是这次推送的"一个字/几个字"
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content

        except Exception as e:
            yield f"\n❌ 调用 DeepSeek API 失败：{e}"


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   Prompt 解析工具                                         ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def explain_prompt(question: str, results: List[RetrievalResult]) -> str:
    """
    解析并展示完整的 Prompt 结构

    这不是功能代码，而是教学工具。
    帮助理解我们发给 DeepSeek 的 Prompt 每一部分的作用。

    Args:
        question: 用户问题
        results: 检索结果

    Returns:
        带有标注的完整 Prompt 文本
    """
    llm = LLMService(api_key="demo_key_for_explanation")
    messages = llm._build_messages(question, results)
    system_content = messages[0]["content"]

    # 拆解 system prompt 的各个部分
    explanation = f"""
╔═══════════════════════════════════════════════════════════════════════╗
║                    📋 完整 Prompt 结构解析                            ║
╠═══════════════════════════════════════════════════════════════════════╣
║                                                                       ║
║  【第1部分：角色设定 (Role)】                                          ║
║  告诉模型"你是谁"。                                                    ║
║  → "你是一个专业的知识库问答助手。"                                    ║
║  作用：让模型进入"问答助手"的思维模式，而不是聊天/写诗/写代码         ║
║                                                                       ║
║  【第2部分：核心规则 (Rules)】                                         ║
║  告诉模型"什么能做、什么不能做"。                                      ║
║  → "只基于参考资料回答"、"不要编造"、"引用来源"                        ║
║  作用：这是 RAG 最关键的控制指令。                                     ║
║        没有这些规则，模型可能忽略参考资料，用自身知识回答。             ║
║                                                                       ║
║  【第3部分：参考资料 (Context)】  ← RAG 的核心！                       ║
║  这是从向量数据库中检索到的文档片段。                                   ║
║  模型的"考试开卷资料"——它只能从这里找答案。                            ║
║                                                                       ║
║  【第4部分：用户问题 (Question)】                                      ║
║  用户原始输入，保持不变。                                               ║
║                                                                       ║
║  【第5部分：回答要求 (Format)】                                        ║
║  规定答案的格式和质量标准。                                             ║
║  → "清晰、有条理"、"使用中文回答"                                      ║
║                                                                       ║
╚═══════════════════════════════════════════════════════════════════════╝

══════════════════════════ 以下是实际 Prompt 内容 ══════════════════════════

{system_content}

═══════════════════════════════════════════════════════════════════════════
"""

    return explanation


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   自测代码                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    """
    自测入口

    直接运行：python services/llm_service.py

    测试：
    1. Prompt 构建（不需要 API Key）
    2. Prompt 结构解析
    3. 如果配置了 API Key，还会测试真实的 API 调用
    """
    from services.retriever import RetrievalResult

    print("=" * 65)
    print("  LLM 服务 — 自测")
    print("=" * 65)

    # 构造模拟检索结果
    mock_results = [
        RetrievalResult(
            content="入职满1年不满10年的员工，每年享受带薪年假5个工作日。"
                    "入职满10年不满20年的员工，每年享受带薪年假10个工作日。"
                    "入职满20年及以上的员工，每年享受带薪年假15个工作日。"
                    "年假按自然年度计算，当年未休完可顺延至次年3月31日。",
            source="公司员工手册_v2024.pdf",
            page=23,
            chunk_id="手册_chunk_015",
            score=0.8234,
        ),
        RetrievalResult(
            content="年假最小使用单位为半天，可分段使用。"
                    "各部门负责人应统筹安排部门内员工的休假计划。",
            source="公司员工手册_v2024.pdf",
            page=24,
            chunk_id="手册_chunk_016",
            score=0.7912,
        ),
        RetrievalResult(
            content="病假须提供二级甲等及以上医院证明。"
                    "3天内由部门主管审批，超过3天须报人力资源部。",
            source="公司员工手册_v2024.pdf",
            page=25,
            chunk_id="手册_chunk_017",
            score=0.6543,
        ),
    ]

    question = "公司年假怎么算？"

    # ──── 测试1：Prompt 解析 ────
    print("\n【测试1】Prompt 结构解析")
    print("-" * 40)
    explanation = explain_prompt(question, mock_results)
    print(explanation)

    # ──── 测试2：真实 API 调用（如果配置了 Key）───
    print("\n【测试2】真实 API 调用")
    print("-" * 40)

    llm = LLMService()

    if llm.client is not None:
        print("正在调用 DeepSeek API...")
        answer = llm.generate_answer(question, mock_results)
        print(f"\n{'='*60}")
        print(f"  🤖 DeepSeek 回答：")
        print(f"{'='*60}")
        print(answer)
        print(f"{'='*60}")
    else:
        print("⚠️ 未配置 API Key，跳过真实调用测试。")

    print("\n" + "=" * 65)
    print("  自测完成！")
    print("=" * 65)
