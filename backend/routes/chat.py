"""
聊天问答接口 — RAG 系统对外的"大门"

═══════════════════════════════════════════════════════════════════════════

【这个文件在整个系统中的位置】

              用户浏览器
                  │
                  │  POST /chat  {"question": "公司年假怎么算？"}
                  ▼
    ┌─────────────────────────────────┐
    │  本文件：routes/chat.py          │  ← HTTP 入口（只做三件事）
    │                                  │
    │  1. 接收请求、校验参数             │
    │  2. 编排调用链（服务层）           │
    │  3. 格式化响应、返回 JSON          │
    └──────────┬──────────────────────┘
               │
               ▼
    ┌─────────────────────────────────┐
    │  服务层（services/）              │
    │  · Retriever.retrieve()  检索   │
    │  · LLMService.generate()  生成  │
    └─────────────────────────────────┘


【一个完整的 POST /chat 请求流程】

  时间线 →

  ① 前端发起请求:
     POST http://localhost:8000/chat
     Content-Type: application/json
     {"question": "公司年假怎么算？"}

  ② FastAPI 接收请求:
     - 解析 HTTP body → JSON
     - 用 ChatRequest 模型校验（question 不为空、长度合规）
     - 校验失败 → 自动返回 422
     - 校验通过 → 进入 chat() 函数

  ③ chat() 函数执行:
     a. 检查知识库是否为空（没上传文档就返回错误提示）
     b. 调用 retriever.retrieve(question) → 检索最相关的文档块
     c. 检查检索结果是否有效（分数太低说明没有相关内容）
     d. 调用 llm.generate_answer(question, results) → 调用 DeepSeek
     e. 组装 ChatResponse → 返回 JSON

  ④ 前端收到响应:
     {
       "question": "公司年假怎么算？",
       "answer": "根据员工手册第23页，入职满1年...",
       "sources": [
         {"source": "员工手册.pdf", "page": 23, "score": 0.82, "preview": "..."}
       ]
     }

═══════════════════════════════════════════════════════════════════════════

【路由函数的设计原则：薄控制器】

  好的 API 路由函数（controller）应该"薄"——只做编排，不做业务。

  ✅ 路由做：
    - 接收参数、校验
    - 调用服务层
    - 组装响应

  ❌ 路由不做：
    - Embedding 计算（那是 embedding_service 的事）
    - 向量检索（那是 vector_store 的事）
    - Prompt 拼接（那是 llm_service 的事）
    - 文档切割（那是 document_processor 的事）

  这样每一层职责清晰，测试和修改都很方便。

═══════════════════════════════════════════════════════════════════════════
"""

# ========== FastAPI 相关导入 ==========
from fastapi import APIRouter, HTTPException

# ========== 项目内部导入 ==========
from models.api_models import ChatRequest, ChatResponse, SourceInfo, ErrorResponse
from services.retriever import Retriever, RetrievalResult
from services.llm_service import LLMService

# ========== 延迟初始化的全局服务实例 ==========
# 为什么用"延迟初始化"（懒加载）？
# 因为 Embedding 模型加载需要 8~30 秒。
# 如果放在文件顶部直接初始化，import 这个模块时就会卡住。
# 延迟初始化 = 第一次收到请求时才加载模型。
# 加载一次后常驻内存，后续请求直接复用。
_retriever: Retriever | None = None
_llm_service: LLMService | None = None


def _get_retriever() -> Retriever:
    """
    获取检索器实例（懒加载）

    第一次调用时加载模型（8~30秒），之后直接返回缓存实例。
    """
    global _retriever
    if _retriever is None:
        from services.embedding_service import EmbeddingService
        from services.vector_store import VectorStore

        print("🔄 首次请求，正在加载 Embedding 模型...")
        # 创建 Embedding 服务（会自动下载/加载 BGE 模型）
        embedder = EmbeddingService()
        # 连接 Chroma 向量数据库
        store = VectorStore(embedder)
        # 创建检索器
        _retriever = Retriever(store)
        print("✅ 检索器就绪！")

    return _retriever


def _get_llm_service() -> LLMService:
    """
    获取 LLM 服务实例（懒加载）
    """
    global _llm_service
    if _llm_service is None:
        _llm_service = LLMService()
    return _llm_service


# ========== 创建路由 ==========
# APIRouter 是 FastAPI 的"模块化路由"工具。
# 每个功能模块（chat、documents、admin）都可以有自己的 router，
# 最后在 main.py 中统一注册。
# prefix="/api/v1" 表示所有接口都以 /api/v1 开头。
# tags=["chat"] 让 Swagger 文档按分组展示。
router = APIRouter(
    prefix="/api/v1",
    tags=["chat"],
    responses={
        400: {"model": ErrorResponse, "description": "请求参数错误"},
        500: {"model": ErrorResponse, "description": "服务器内部错误"},
        503: {"model": ErrorResponse, "description": "知识库为空或服务未就绪"},
    },
)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     POST /api/v1/chat                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="RAG 知识问答",
    description=(
        "向知识库提问，返回基于文档内容的 AI 答案。"
        "系统会先检索相关文档块，然后将检索结果作为上下文发给大模型生成答案。"
    ),
)
def chat(request: ChatRequest):
    """
    RAG 问答接口 — 整个系统的核心 API

    ──────── 请求流程详解 ────────

    【第1步】接收请求
    ───────────────
    用户通过 POST 方法向 /api/v1/chat 发送 JSON：
        {
            "question": "公司年假怎么算？"
        }

    FastAPI 自动完成：
    - 解析 JSON body
    - 用 ChatRequest 模型校验 question 字段
    - question 为空 → 自动返回 422（"question 不能为空"）
    - 校验通过 → question 变量 = "公司年假怎么算？"


    【第2步】获取服务实例
    ───────────────
    _get_retriever() → 返回检索器
    _get_llm_service() → 返回 LLM 服务

    首次调用会加载模型（几秒到几十秒），后续调用直接返回缓存实例。
    这是因为 BGE 模型加载慢，不能每次请求都重新加载。


    【第3步】语义检索
    ───────────────
    retriever.retrieve(question, k=4)

    内部流程：
    "公司年假怎么算？"
        ↓ EmbeddingService（BGE 模型）
    问题向量 [0.01, -0.03, ...512个数字...]
        ↓ VectorStore.search()（Chroma 余弦相似度）
    最相关的 4 个文档块 + 相似度分数
        ↓
    返回 List[RetrievalResult] + RetrievalReport


    【第4步】LLM 生成答案
    ───────────────
    llm.generate_answer(question, retrieval_results)

    内部流程：
    检索结果 → _build_context() → 参考资料文本
        ↓ _build_messages() → 拼接 System Prompt（5部分结构）
    完整消息体
        ↓ OpenAI 兼容 API → DeepSeek
    AI 生成的答案文本


    【第5步】返回响应
    ───────────────
    组装 ChatResponse：
    {
        "question": "公司年假怎么算？",
        "answer": "根据员工手册第23页，...",
        "sources": [
            {"source": "...", "page": 23, "score": 0.82, "preview": "..."}
        ]
    }

    FastAPI 自动将其序列化为 JSON 并返回给前端。


    ──────── 错误处理 ────────

    这个函数可能遇到以下错误情况：

    1. 知识库为空
       原因：还没上传任何文档
       处理：返回 503 + 友好提示
       期望用户操作：先上传文档再提问

    2. 检索结果质量太低
       原因：知识库中没有和问题相关的内容
       处理：返回 200 + 提示（"未找到相关信息"）
       为什么不返回 404？
       因为这不是 HTTP 层面的"资源不存在"，而是业务层面的"没找到答案"。
       HTTP 200 表示请求处理成功，只是答案为空。

    3. DeepSeek API 调用失败
       原因：API Key 无效、网络不通、余额不足等
       处理：返回 500 + 错误详情
       注意：不要在原异常信息中暴露 API Key！
       openai 库的错误消息可能包含敏感信息，要过滤后再返回。
    """

    # ═══════════════════════════════════════════════════════════════════
    # 第1步：检查知识库是否为空
    # ═══════════════════════════════════════════════════════════════════
    retriever = _get_retriever()
    total_docs = retriever.vector_store.count()

    if total_docs == 0:
        # HTTP 503 Service Unavailable — 服务依赖未就绪
        raise HTTPException(
            status_code=503,
            detail={
                "error": "知识库为空",
                "detail": (
                    "知识库中还没有任何文档。"
                    "请先通过 POST /api/v1/documents/upload 上传文档，"
                    "然后再进行问答。"
                ),
            },
        )

    # ═══════════════════════════════════════════════════════════════════
    # 第2步：语义检索 — 找到最相关的文档块
    # ═══════════════════════════════════════════════════════════════════
    retrieval_results, report = retriever.retrieve(request.question, k=4)

    # 如果检索结果为空或质量极低
    if not retrieval_results or report.avg_score < 0.30:
        # 返回 200（请求成功），但告知用户未找到答案
        return ChatResponse(
            question=request.question,
            answer=(
                "根据现有知识库中的文档，未找到与您问题相关的信息。\n\n"
                "建议：\n"
                "1. 尝试换一种方式提问\n"
                "2. 确认相关文档已上传到知识库\n"
                "3. 联系管理员补充相关文档"
            ),
            sources=[],
        )

    # ═══════════════════════════════════════════════════════════════════
    # 第3步：LLM 生成答案 — 把检索结果变成流畅回答
    # ═══════════════════════════════════════════════════════════════════
    llm = _get_llm_service()

    try:
        answer = llm.generate_answer(request.question, retrieval_results)
    except Exception as e:
        # LLM 调用失败时，不要直接把原始错误返回给前端
        # 因为错误信息可能包含 API Key、内部路径等敏感信息
        error_msg = str(e)
        # 过滤掉可能包含 API Key 的模式
        if "sk-" in error_msg.lower():
            error_msg = "API 认证失败，请检查 DeepSeek API Key 配置。"
        elif "connection" in error_msg.lower() or "timeout" in error_msg.lower():
            error_msg = "连接 DeepSeek API 超时，请检查网络连接。"

        raise HTTPException(
            status_code=500,
            detail={
                "error": "LLM 调用失败",
                "detail": error_msg,
            },
        )

    # ═══════════════════════════════════════════════════════════════════
    # 第4步：组装溯源信息
    # ═══════════════════════════════════════════════════════════════════
    sources = []
    for result in retrieval_results:
        sources.append(SourceInfo(
            source=result.source,
            page=result.page if result.page > 0 else 1,
            score=result.score,
            preview=result.preview,
        ))

    # ═══════════════════════════════════════════════════════════════════
    # 第5步：返回响应
    # ═══════════════════════════════════════════════════════════════════
    return ChatResponse(
        question=request.question,
        answer=answer,
        sources=sources,
    )


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     GET /api/v1/health  (问答模块专用健康检查)           ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@router.get(
    "/chat/health",
    summary="问答模块健康检查",
    description="检查知识库和 LLM 服务是否可用",
)
def chat_health():
    """
    问答模块的健康检查 — 检查知识库状态和 LLM 配置

    返回：
    {
        "status": "healthy",
        "knowledge_base_docs": 44,
        "llm_configured": true
    }
    """
    try:
        retriever = _get_retriever()
        llm = _get_llm_service()
    except Exception as e:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "服务初始化失败",
                "detail": str(e),
            },
        )

    return {
        "status": "healthy",
        "knowledge_base_docs": retriever.vector_store.count(),
        "llm_configured": llm.client is not None,
        "embedding_model": "BAAI/bge-small-zh-v1.5",
    }
