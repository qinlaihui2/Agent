"""
配置文件 — 整个后端的"设置中心"

把所有配置集中在一个文件的好处：
- 要改配置时不用翻遍所有文件
- 能一眼看清系统用了哪些参数
- 避免硬编码（把数值直接写在代码里）

使用方式：
    from config import settings
    api_key = settings.DEEPSEEK_API_KEY
"""

import os
from dotenv import load_dotenv

# 加载 .env 文件中的环境变量
# .env 文件存放敏感信息（如API Key），不会提交到git
load_dotenv()


class Settings:
    """应用配置类 — 所有配置项都在这里"""

    # ========== 项目路径 ==========
    # 项目根目录（backend文件夹）
    PROJECT_ROOT: str = os.path.dirname(os.path.abspath(__file__))

    # PDF上传文件保存目录
    UPLOAD_DIR: str = os.path.join(PROJECT_ROOT, "uploads")

    # Chroma向量数据库存储目录
    CHROMA_DIR: str = os.path.join(PROJECT_ROOT, "chroma_db")

    # ========== DeepSeek 配置 ==========
    # DeepSeek API Key — 从环境变量读取，安全不会泄露
    DEEPSEEK_API_KEY: str = os.getenv("DEEPSEEK_API_KEY", "")

    # DeepSeek API 地址（兼容OpenAI格式）
    DEEPSEEK_BASE_URL: str = "https://api.deepseek.com"

    # 使用的DeepSeek模型
    # deepseek-chat: 通用对话模型，性价比高
    DEEPSEEK_MODEL: str = "deepseek-chat"

    # ========== Embedding 模型配置 ==========
    # 使用BGE中文Embedding模型
    # BAAI/bge-small-zh-v1.5: 小型中文模型，适合学习和本地运行
    # 向量维度: 512（每条文本最终变成512个数字）
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-zh-v1.5"
    EMBEDDING_DIMENSION: int = 512

    # ========== 文本分块配置 ==========
    # 每个文本块的最大字符数
    # 500字是一般经验值：不会太小导致语义不完整，也不会太大导致检索不准
    CHUNK_SIZE: int = 500

    # 相邻文本块之间的重叠字符数
    # 重叠能防止一个完整句子被从中间切断
    CHUNK_OVERLAP: int = 50

    # ========== 检索配置 ==========
    # 每次检索返回的最相关文档块数量
    # Top-4: 不多不少的经验值，太少可能遗漏信息，太多引入噪音
    TOP_K: int = 4

    # ========== LLM生成配置 ==========
    # 生成温度（0.0-1.0）
    # 0.0 = 最确定、最保守（适合知识问答）
    # 1.0 = 最有创意（适合写作）
    # 我们做知识问答，设为0.1让它以文档为准
    TEMPERATURE: float = 0.1

    # 最大生成token数（回答的最大长度）
    MAX_TOKENS: int = 2048


# 创建全局唯一的配置实例
# 其他地方 import settings 就能直接使用
settings = Settings()
