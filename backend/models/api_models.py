"""
API 请求/响应数据模型

═══════════════════════════════════════════════════════════════════════════

【为什么需要单独定义 API 模型？】

  models/document.py 里的模型是"领域模型"——描述 RAG 系统内部的数据结构
  （DocumentChunk、DocumentInfo），它们是给服务层用的。

  本文件定义的是"接口模型"——描述 HTTP 请求和响应的数据结构，
  它们是给 FastAPI 用的。

  两者的区别：
    领域模型（DocumentChunk）：关心分块逻辑、向量存储
    接口模型（ChatRequest）：关心"用户发来了什么"、"我们要返回什么"

  分离的好处：
    - 内部模型改动不影响 API 接口（解耦）
    - API 文档自动生成（FastAPI 根据 Pydantic 模型生成 OpenAPI/Swagger）
    - 输入校验自动化（FastAPI 自动校验请求体格式）

═══════════════════════════════════════════════════════════════════════════
"""

from pydantic import BaseModel, Field
from typing import List, Optional


# ═══════════════════════════════════════════════════════════════════════════
# 请求模型
# ═══════════════════════════════════════════════════════════════════════════

class ChatRequest(BaseModel):
    """
    POST /chat 的请求体

    【示例】
    {
        "question": "公司年假怎么算？"
    }

    【FastAPI 自动做的事情】
    当你把这个类型写在路由函数参数里：
        def chat(request: ChatRequest):
    框架会自动：
    1. 读取 HTTP 请求的 JSON body
    2. 校验字段：question 必须是 string，不能为空
    3. 如果校验失败，自动返回 422 错误（带详细错误信息）
    4. 如果校验通过，把数据塞进 ChatRequest 实例
    你不需要手动 json.loads() 也不需要手动 if 判空。
    """
    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="用户的问题",
        examples=["公司年假怎么算？"],
    )


# ═══════════════════════════════════════════════════════════════════════════
# 响应模型
# ═══════════════════════════════════════════════════════════════════════════

class SourceInfo(BaseModel):
    """
    答案溯源信息 — 告诉用户"这个答案来自哪里"

    在答案中标注来源有两个好处：
    1. 建立信任：用户知道答案"有据可查"，不是 AI 瞎编的
    2. 方便验证：用户可以翻到对应页码查看原文
    """
    source: str = Field(
        ...,
        description="来源文件名",
        examples=["公司员工手册_v2024.pdf"],
    )
    page: int = Field(
        ...,
        description="PDF页码（从1开始）",
        examples=[23],
    )
    score: float = Field(
        ...,
        description="检索相似度分数（0~1），越高越相关",
        examples=[0.8234],
    )
    preview: str = Field(
        ...,
        description="文档块内容预览（前100字）",
    )


class ChatResponse(BaseModel):
    """
    POST /chat 的响应体

    【示例】
    {
        "question": "公司年假怎么算？",
        "answer": "根据员工手册第23页，入职满1年不满10年的员工...",
        "sources": [
            {
                "source": "公司员工手册_v2024.pdf",
                "page": 23,
                "score": 0.8234,
                "preview": "入职满1年不满10年的员工，每年享受带薪年假5天..."
            }
        ]
    }

    【为什么返回 answer + sources 而不只是 answer？】
    前端需要展示两样东西：
    1. answer：主要回答（给用户看的正文）
    2. sources：溯源引用（给用户点进去验证的链接/信息）
    返回结构化的 sources 让前端可以灵活渲染（高亮、跳转等）。
    """
    question: str = Field(
        ...,
        description="用户原始问题（回显）",
    )
    answer: str = Field(
        ...,
        description="AI 生成的答案",
    )
    sources: List[SourceInfo] = Field(
        default_factory=list,
        description="答案所引用的文档来源列表",
    )


class ErrorResponse(BaseModel):
    """
    错误响应（统一格式）

    所有错误都返回同样的结构，方便前端统一处理。
    """
    error: str = Field(
        ...,
        description="错误类型",
        examples=["未找到相关文档"],
    )
    detail: str = Field(
        ...,
        description="错误详情",
        examples=["知识库中没有与您问题相关的内容，请先上传文档。"],
    )
