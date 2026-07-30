"""
文档相关数据模型

这个模块定义了文档处理过程中用到的数据结构。
使用 Pydantic 的好处：
- 自动数据校验（比如 content 为 None 会报错）
- 自动生成 JSON Schema（FastAPI 可以用来自动生成 API 文档）
- IDE 自动补全和类型检查

Pydantic 模型 = 一个"有规矩的字典"
普通 dict 可以随意写错字段名，Pydantic 会直接报错提醒你。
"""

from pydantic import BaseModel, Field
from enum import Enum
from datetime import datetime


# ============================================================
# 文档处理状态枚举
# ============================================================

class DocStatus(str, Enum):
    """
    文档处理状态

    为什么需要状态？
    - 文档处理不是瞬间完成的（大文档可能需要几秒甚至几分钟）
    - 前端需要知道"这个文档现在能不能用"
    - 出错了需要告诉用户哪里出错了

    状态流转：
    PENDING → PROCESSING → READY
                        ↘ ERROR → (重试) → PROCESSING → READY
    """
    PENDING = "pending"        # 刚上传，等待处理
    PROCESSING = "processing"  # 正在解析和向量化中
    READY = "ready"            # 处理完成，可以检索问答了
    ERROR = "error"            # 处理失败，需要查看错误原因


# ============================================================
# 文档块模型
# ============================================================

class DocumentChunk(BaseModel):
    """
    文档块 — 文档被切割后的最小检索单元

    为什么需要"块"？
    1. LLM 有上下文长度限制，不可能把整本书扔进去
    2. 检索需要粒度适中：太粗（整章）找不准，太细（单句）丢失上下文
    3. 500字是一个经验值：够承载一个完整的观点或段落，又不会太长

    这个模型代表了一个"被切割好的文本片段"，
    之后会被向量化存入 Chroma，检索时根据相似度返回最相关的几个块。
    """

    # chunk_id: 块的唯一标识符
    # 格式如 "人工智能入门.pdf_chunk_003"
    # 为什么不用 UUID？因为它可读：一看就知道是哪个文档的第几块
    chunk_id: str = Field(
        ...,
        description="块的唯一标识，格式：文件名_编号"
    )

    # content: 这个块包含的文本内容
    # 就是切割后的一段原文，是检索和展示的核心内容
    content: str = Field(
        ...,
        min_length=1,
        description="文本块的内容"
    )

    # source: 这个块来自哪个文档
    # 溯源必备——用户问"这个答案出自哪里？"时，就靠这个字段回答
    source: str = Field(
        ...,
        description="来源文件名"
    )

    # chunk_index: 在原文档中的序号（从0开始）
    # 作用：保留原文顺序，方便展示"上文"和"下文"
    chunk_index: int = Field(
        ...,
        ge=0,
        description="块在原文中的序号（从0开始）"
    )

    # page: 这个块来自PDF的第几页（从1开始）
    # 作用：溯源时告诉用户"这个内容在第X页"
    # 可选：因为有些文档类型没有页码概念（如纯文本文件）
    page: int | None = Field(
        default=None,
        ge=1,
        description="来源页码（从1开始），纯文本文件为None"
    )

    # char_count: 这个块有多少个字符
    # 作用：监控分块质量——所有块应该差不多大，太大或太小都需要调整参数
    char_count: int = Field(
        ...,
        ge=1,
        description="块的字符数"
    )

    # metadata: 额外的元信息（预留字段）
    # 比如：文档类型、创建时间、作者等
    # 用 dict 而不是固定字段，因为不同场景可能存不同的东西
    metadata: dict = Field(
        default_factory=dict,
        description="额外元信息"
    )


# ============================================================
# 文档信息模型
# ============================================================

class DocumentInfo(BaseModel):
    """
    文档信息 — 描述一个已上传文档的完整信息

    这个模型用于"知识库管理"页面展示文档列表。
    用户上传一个PDF后，系统记录它的基本信息，前端据此展示状态和详情。
    """

    # doc_id: 文档的唯一标识
    # 用文件名+时间戳生成，保证唯一且可读
    doc_id: str = Field(
        ...,
        description="文档唯一ID"
    )

    # filename: 用户上传的原始文件名
    # 保留原始文件名，用户才能在列表中认出自己上传的文件
    filename: str = Field(
        ...,
        min_length=1,
        description="原始文件名"
    )

    # file_path: 文件在服务器上的存储路径
    file_path: str = Field(
        ...,
        description="服务器上的存储路径"
    )

    # file_size: 文件大小（字节）
    # 前端可以用来展示"这个PDF有多大"
    file_size: int = Field(
        ...,
        ge=0,
        description="文件大小（字节）"
    )

    # status: 当前处理状态
    status: DocStatus = Field(
        default=DocStatus.PENDING,
        description="处理状态"
    )

    # chunk_count: 切割成了多少个块
    # 作用：让用户感知"这个文档被拆成了X段"
    # 可选：处理完成前为 None
    chunk_count: int | None = Field(
        default=None,
        ge=0,
        description="文本块数量"
    )

    # page_count: PDF有多少页
    # 可选：纯文本文件没有页码
    page_count: int | None = Field(
        default=None,
        ge=1,
        description="PDF页数"
    )

    # created_at: 上传时间
    created_at: datetime = Field(
        default_factory=datetime.now,
        description="上传时间"
    )

    # error_message: 如果处理失败，这里记录失败原因
    # 可选：正常情况下为 None
    error_message: str | None = Field(
        default=None,
        description="失败原因（仅ERROR状态时）"
    )
