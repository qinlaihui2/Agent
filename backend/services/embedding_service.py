"""
Embedding（向量化）服务模块 — RAG系统的"翻译官"

═══════════════════════════════════════════════════════════════════════════

【什么是 Embedding？最简单理解】

  文字是人类读的，但计算机只懂数字。

  比如三句话：
    A: "今天天气真好"
    B: "今天阳光明媚"
    C: "公司年假5天"

  人一看就知道 A 和 B 意思接近，C 完全不一样。
  但计算机做不到——它对这三句话一视同仁，都是"看不懂的字符串"。

  Embedding 做的事：把每句话翻译成一串固定长度的数字（向量）。
  翻译后，A的向量和B的向量"距离很近"，和C的向量"距离很远"。
  计算机终于能"理解"语义了——通过比较数字。

  【类比】想象每个词都是一张地图上的城市：
    "年假" 在北京
    "休假" 在天津      ← 离"年假"很近（130公里）
    "工资" 在上海      ← 离"年假"很远（1200公里）
    "苹果" 在纽约      ← 离"年假"更远（11000公里）

  Embedding 模型就是那张"语义地图"。
  输入文字 → 模型告诉你这个文字在地图上的坐标（512个数字）。


【为什么要用 BGE 模型？】

  BGE (BAAI General Embedding) 是智源研究院开源的中文 Embedding 模型。
  选择它的理由：
  - 中文语义理解能力优异（专门针对中文优化）
  - 开源免费，可本地运行（不需要API Key，不产生调用费用）
  - 模型小（bge-small 只有 24MB），CPU也能跑
  - 向量维度 512，存储和计算都很高效


【向量维度的含义】

  bge-small-zh-v1.5 输出 512 维向量。
  "维度"就像描述一个人的特征数量：
    只用 1 个特征 → [180]          → 只知道身高，太粗糙
    用 3 个特征  → [180, 75, 28]  → 身高+体重+年龄，有点模糊
    用 512 个特征 → [0.1, -0.3, 0.8, ...共512个] → 非常精确！

  512 维足够捕获丰富的语义信息，同时计算效率也很高。


【Embedding 在 RAG 中的位置】

  PDF文本块（中文）
      │
      ▼
  Embedding模型（bge-small-zh-v1.5）
      │
      ▼
  向量（512个float数字）
      │
      ▼
  存入Chroma向量数据库 → 等待用户提问时检索

═══════════════════════════════════════════════════════════════════════════
"""

# ========== 标准库导入 ==========
import time
from typing import List

# ========== 第三方库导入 ==========
# sentence_transformers: HuggingFace 出品的 Embedding 库
# 封装了模型下载、加载、推理的全部流程
# 核心类：SentenceTransformer
#   用法：
#     model = SentenceTransformer("模型名")
#     vectors = model.encode(["文本1", "文本2", "文本3"])  → 返回 numpy array
from sentence_transformers import SentenceTransformer

# ========== 项目内部导入 ==========
# 从 config 读取 Embedding 模型名称和维度配置
from config import settings


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   EmbeddingService — 向量化服务类                        ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class EmbeddingService:
    """
    文本向量化服务

    【职责】
    把人类可读的中文文本，翻译成计算机可计算的512维向量。

    【为什么设计成类而不是函数？】
    模型加载很慢（首次下载+加载需要几秒到几十秒）。
    如果每次调用都重新加载模型，性能会非常差。
    用类实例化一次，模型常驻内存，后续调用毫秒级完成。

    【使用示例】
        from services.embedding_service import EmbeddingService

        # 创建服务实例（首次会下载模型，需要几秒）
        embedder = EmbeddingService()

        # 对文本做向量化
        vectors = embedder.embed(["人工智能是...", "机器学习是..."])
        print(vectors.shape)  # (2, 512) — 2条文本，每条512个数字
    """

    def __init__(self, model_name: str | None = None):
        """
        初始化 Embedding 服务，加载模型到内存

        【首次运行注意事项】
        首次调用时，sentence_transformers 会自动从 HuggingFace 下载模型文件。
        模型约 24MB，下载时间取决于网速（一般10-30秒）。
        下载的模型会缓存在本地 ~/.cache/huggingface/ 目录，
        之后再次创建就不会重复下载了。

        Args:
            model_name: HuggingFace 模型名称
                        默认使用 config.py 中配置的 BAAI/bge-small-zh-v1.5
                        可以换成更大的模型来提升精度（但也会更慢）：
                        - BAAI/bge-base-zh-v1.5  (768维，102MB，精度更高)
                        - BAAI/bge-large-zh-v1.5 (1024维，326MB，精度最高)
        """
        if model_name is None:
            model_name = settings.EMBEDDING_MODEL_NAME

        print(f"🤖 正在加载 Embedding 模型: {model_name}...")

        # 记录加载开始时间，让用户感知加载时长
        start_time = time.time()

        # SentenceTransformer: HuggingFace 的 Embedding 封装类
        # 它会自动：
        # 1. 检查本地缓存中是否有模型 → 有就直接加载
        # 2. 没有就从 HuggingFace 下载 → 自动缓存
        # 3. 将模型加载到内存（CPU或GPU）
        # 4. 设置为评估模式（eval mode），关闭 Dropout 等训练专用层
        self.model = SentenceTransformer(model_name)

        load_time = time.time() - start_time

        # 从模型配置中获取向量维度
        # get_sentence_embedding_dimension(): 返回模型输出的向量长度
        # bge-small-zh-v1.5 → 512
        # get_sentence_embedding_dimension() 已改名为 get_embedding_dimension()
        # 兼容两个版本：先试新方法，失败则用旧方法
        try:
            self.dimension = self.model.get_embedding_dimension()
        except AttributeError:
            self.dimension = self.model.get_sentence_embedding_dimension()

        print(f"✅ 模型加载完成！")
        print(f"   模型: {model_name}")
        print(f"   向量维度: {self.dimension}")
        print(f"   加载耗时: {load_time:.1f} 秒")

    def embed(self, texts: List[str], show_progress: bool = False) -> List[List[float]]:
        """
        将一批文本转换成向量

        【功能】
        输入一批中文文本，输出对应的向量列表。
        每条文本变成一个长度为 dimension（默认512）的浮点数列表。

        【输入输出示例】
        输入: ["人工智能是计算机科学的分支", "机器学习是AI的核心"]
        输出: [
                 [0.012, -0.034, 0.891, ...512个数字...],  ← 第1句话的向量
                 [0.015, -0.030, 0.885, ...512个数字...],  ← 第2句话的向量
              ]

        【关于归一化】
        bge-small-zh-v1.5 输出的向量已经归一化（L2归一化）。
        归一化后向量的模长=1，这意味着：
        - 余弦相似度 = 内积（计算更快）
        - 所有向量在"单位球面"上，比较更公平
        不需要手动再做归一化。

        【批量处理】
        encode() 支持批量输入，一次性处理多条文本。
        批量处理比逐条处理快很多：
        - 逐条：每次都要在CPU/GPU和内存之间搬运模型权重
        - 批量：模型权重只加载一次，连续处理多条
        建议一次传入尽量多的文本。

        Args:
            texts: 要向量化的文本列表
                   例如: ["文本1", "文本2", "文本3"]
                   可以是任意长度，空列表会返回空列表

            show_progress: 是否在控制台显示进度条
                          大量文本时（>100条）建议设为 True
                          少量文本设为 False 避免输出噪音

        Returns:
            List[List[float]]: 向量列表
            外层的长度 = len(texts)
            内层的长度 = dimension（512）
            每个元素是一个 float，通常在 [-1.0, 1.0] 之间

        Raises:
            ValueError: texts 为 None 或包含非法元素
        """
        # --- 输入校验 ---
        if texts is None:
            raise ValueError("输入文本列表不能为 None")

        if len(texts) == 0:
            return []

        # 检查是否有非字符串元素
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise ValueError(
                    f"文本列表中第 {i} 个元素不是字符串: {type(text)}\n"
                    f"内容: {text}"
                )

        # --- 执行向量化 ---
        # encode() 是 SentenceTransformer 的核心方法
        #
        # 参数说明：
        #   texts: 输入文本列表
        #   show_progress_bar: 显示进度条（依赖 tqdm 库）
        #   batch_size: 每批处理多少条，默认32
        #     - 太大会占满内存
        #     - 太小会降低效率
        #     - 32 是经验平衡值
        #   normalize_embeddings: 是否做 L2 归一化
        #     - bge 模型训练时已经做了归一化，这里设为 False 避免重复计算
        #
        # 返回值：
        #   numpy.ndarray, shape = (len(texts), dimension)
        #   例如输入3条文本 → shape = (3, 512)
        embeddings_array = self.model.encode(
            texts,
            show_progress_bar=show_progress,
            batch_size=32,
            normalize_embeddings=False,
        )

        # --- 转换为 Python 原生格式 ---
        # encode() 返回 numpy array，但调用方期望 List[List[float]]
        # numpy array → Python list，方便 JSON 序列化和通用性
        # tolist(): numpy 的转换方法，高效地将 array 转为嵌套 list
        return embeddings_array.tolist()

    def embed_single(self, text: str) -> List[float]:
        """
        对单条文本做向量化（便捷方法）

        【使用场景】
        用户提问时只需要对一个问题做向量化，不需要 batch。

        Args:
            text: 单条文本

        Returns:
            List[float]: 该文本的向量（512个浮点数）
        """
        # 调用 embed() 方法，传入单元素列表，取出第一个结果
        results = self.embed([text])
        return results[0]

    def embed_queries(self, queries: List[str]) -> List[List[float]]:
        """
        对用户提问做向量化

        【为什么单独提供这个方法？】
        BGE 模型对"问题"和"文档"的处理方式略有不同。
        bge-small-zh-v1.5 训练时对 passage(文档) 和 query(问题)
        使用了不同的编码指令。对问题加前缀 "为这个句子生成表示以用于检索相关文章："
        可以略微提升检索精度（约1-2%）。

        如果你用的是更新的 BGE 模型（如 bge-m3），
        这个方法需要传递 instruction 参数。当前 v1.5 版本：
        直接调用 embed() 即可，保留此方法是为了未来升级时改动最小。

        Args:
            queries: 用户问题列表

        Returns:
            问题对应的向量列表
        """
        # 当前版本直接调用 embed()
        # 如果将来升级到 BGE-M3 等新模型，在这里加 instruction 即可
        return self.embed(queries)

    def embed_passages(self, passages: List[str]) -> List[List[float]]:
        """
        对文档段落做向量化

        【为什么和 embed_queries 分开？】
        见 embed_queries 方法的注释。
        分离"问题编码"和"文档编码"是好架构的习惯，
        即使当前实现相同，未来改为不同的 instruction 时无需修改调用方。

        Args:
            passages: 文档段落（文本块）列表

        Returns:
            文档段落对应的向量列表
        """
        return self.embed(passages)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   辅助函数 — 向量相似度计算                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    """
    计算两个向量的余弦相似度

    【什么是余弦相似度？】
    两个向量之间的夹角越小 → 余弦值越接近1 → 语义越相似。
    两个向量之间的夹角越大 → 余弦值越接近0 → 语义越不相关。
    两个向量方向相反 → 余弦值接近-1 → 语义相反。

    【公式】
    cos(θ) = (A · B) / (|A| × |B|)
    = (A的各分量乘B的各分量再求和) / (A的长度 × B的长度)

    如果向量已经归一化（模长=1），cos(θ) = A · B（内积），计算极快。

    【值的范围】
    -1.0 ~ 1.0
     1.0 = 方向完全相同（意思一样）
     0.0 = 方向垂直（不相关）
    -1.0 = 方向完全相反（意思相反）

    Args:
        vec_a: 向量A
        vec_b: 向量B

    Returns:
        float: 余弦相似度，范围 [-1.0, 1.0]
    """
    # 内积 = a1×b1 + a2×b2 + ... + a512×b512
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))

    # 模长 = sqrt(a1² + a2² + ... + a512²)
    magnitude_a = sum(a * a for a in vec_a) ** 0.5
    magnitude_b = sum(b * b for b in vec_b) ** 0.5

    # 防止除以零
    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   自测代码                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    """
    自测入口

    直接运行：python services/embedding_service.py

    会测试：
    1. 模型加载
    2. 单条文本向量化
    3. 批量文本向量化
    4. 语义相似度验证（核心测试！）
    """
    print("=" * 60)
    print("  Embedding 服务 — 自测")
    print("=" * 60)

    # 创建 Embedding 服务（首次运行会下载模型）
    service = EmbeddingService()

    # ──── 测试1: 单条文本向量化 ────
    print("\n【测试1】单条文本向量化")
    print("-" * 40)
    text = "人工智能是计算机科学的一个重要分支"
    vec = service.embed_single(text)
    print(f"  输入: {text}")
    print(f"  输出: {len(vec)} 维向量")
    print(f"  前5个分量: [{vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f}, {vec[3]:.4f}, {vec[4]:.4f}]")
    print(f"  值域范围: [{min(vec):.4f}, {max(vec):.4f}]")

    # ──── 测试2: 批量文本向量化 ────
    print("\n【测试2】批量文本向量化")
    print("-" * 40)
    batch_texts = [
        "人工智能正在改变世界",
        "公司年假制度规定员工每年享有5天带薪休假",
        "Python是一种流行的编程语言",
    ]
    vectors = service.embed(batch_texts)
    print(f"  输入: {len(batch_texts)} 条文本")
    print(f"  输出: {len(vectors)} 个向量，每个 {len(vectors[0])} 维")
    print(f"  输出矩阵形状: {len(vectors)} × {len(vectors[0])}")

    # ──── 测试3: 语义相似度验证 ⭐ 核心测试 ────
    print("\n【测试3】语义相似度验证 — 这是 Embedding 的核心价值")
    print("-" * 40)

    # 设计测试用例：相近语义 vs 不同语义
    test_pairs = [
        # (文本A, 文本B, 期望结果)
        ("带薪年假5天", "年假5天", "A和B语义几乎相同 → 相似度应该接近1.0"),
        ("带薪年假5天", "每年可以休息5天", "不同表述但意思相近 → 相似度应该≥0.7"),
        ("带薪年假5天", "年终奖金根据绩效发放", "完全不同的话题 → 相似度应该≤0.5"),
        ("机器学习算法", "深度学习神经网络", "相关但不完全相同 → 相似度应该0.5~0.8"),
        ("机器学习算法", "今天天气很好", "完全不相关 → 相似度应该≤0.4"),
    ]

    for text_a, text_b, description in test_pairs:
        print(f"\n  对比: A='{text_a}'  vs  B='{text_b}'")
        print(f"  预期: {description}")

        # 分别向量化
        vec_a = service.embed_single(text_a)
        vec_b = service.embed_single(text_b)

        # 计算余弦相似度
        similarity = cosine_similarity(vec_a, vec_b)
        print(f"  实际相似度: {similarity:.4f}")

    print("\n" + "=" * 60)
    print("  自测完成！")
    print("  ")
    print("  关键观察：")
    print("  - 意思相近的文本 → 相似度接近 1.0")
    print("  - 意思不相关的文本 → 相似度接近 0.0")
    print("  - 这就是 RAG 检索的基础：通过向量距离找最相关内容")
    print("=" * 60)
