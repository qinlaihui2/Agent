# Enterprise RAG 项目说明


## 项目目标

构建企业知识库RAG系统。


## 技术栈

前端:
React18
TypeScript
Vite

后端:
FastAPI
Python

AI:
LangChain

数据库:
Chroma


## 当前完成阶段

V1:
RAG知识库问答

已完成:
- PDF上传
- 文档解析
- 文本切割
- Embedding
- 向量检索

正在开发:
- Agent Tool调用


## 项目目录


backend/

├── main.py
├── rag/
├── document/
├── vector/


frontend/

├── src/
├── components/


## 核心流程


用户问题

↓

Retriever

↓

Vector DB

↓

LLM

↓

回答


## 开发规范

所有代码:
- 使用中文注释
- 函数需要说明
- 保持简单易懂