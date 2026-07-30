"""
检索模块 — RAG系统的"搜索引擎"

═══════════════════════════════════════════════════════════════════════════

【本模块在 RAG 中的位置】

  用户提问 "公司年假怎么算？"
       │
       ▼
  ┌─────────────────────────────────────────┐
  │  Retriever.retrieve()  ← 本模块          │
  │                                          │
  │  1. 问题向量化（调用 EmbeddingService）    │
  │  2. 向量相似度搜索（调用 VectorStore）     │
  │  3. 结果质量评估（分析分数、完整性）       │
  │  4. 返回 Top-K 个最相关的文档块            │
  └──────────────┬──────────────────────────┘
                 │
                 ▼
      后续：把检索结果 + 问题 → 拼成 Prompt → 发给 LLM


【核心概念：similarity_search】

  similarity_search 不是搜"关键词"，而是搜"意思"。

  传统搜索（Ctrl+F / SQL LIKE）：
    搜 "休息几天"  →  找不到 "年假5天"
    搜 "放假"      →  找不到 "年假"
    （因为没有一个字是相同的）

  similarity_search（向量相似度搜索）：
    搜 "休息几天"  →  找到 "年假5天" ✅
    搜 "放假政策"  →  找到 "带薪年假制度" ✅
    （虽然用词不同，但语义相近 → 向量距离近 → 被检索到）

  similarity_search 的本质：
    1. 把问题变成向量（512个数字）
    2. 把问题向量和库中所有文档块的向量做余弦相似度计算
    3. 按相似度从高到低排序
    4. 返回前 K 个结果


【核心概念：k 参数】

  k = 返回多少个最相关的结果

  k=3 的含义：
    从几千个文档块中，挑出和用户问题最像的 前3个。

  不同 k 值的效果：
    k=1  → 只给最像的1个（可能遗漏重要上下文）
    k=3  → 通常能覆盖完整答案（推荐）
    k=5  → 覆盖面更广，但可能引入无关内容（噪音）
    k=10 → 几乎不会漏，但LLM处理成本翻倍

  我们的默认值 k=4（在 config.py 的 TOP_K 中配置）
  这是一个经验平衡点。


【如何判断检索结果好不好？】

  三个维度：

  维度1 — 相关性分数（score）：
    相似度 > 0.75 → 🟢 高度相关（直接命中答案）
    相似度 0.55~0.75 → 🟡 相关（同一话题，可能不够精确）
    相似度 0.35~0.55 → 🟠 弱相关（同一大类别但不同子话题）
    相似度 < 0.35 → 🔴 基本不相关（可能是噪音）

  维度2 — 答案完整性：
    你要的答案是否完整出现在检索结果中？
    例：问"年假几天"
      ✅ 好的检索：Top-3包含了全部规则（1年→5天、10年→10天、20年→15天）
      ❌ 差的检索：只找到"5天"但丢了"10天"和"15天"

  维度3 — 分数衰减（区分度）：
    看第1名和第3名的分数差距
      Top-1=0.92, Top-3=0.85 → 差距小，说明这几个块都很相关（好）
      Top-1=0.65, Top-3=0.15 → 差距大，只有Top-1勉强相关（需要优化）

═══════════════════════════════════════════════════════════════════════════
"""

from typing import List, Dict, Optional
from dataclasses import dataclass, field

from services.embedding_service import EmbeddingService, cosine_similarity
from services.vector_store import VectorStore


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     检索结果数据结构                                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

@dataclass
class RetrievalResult:
    """
    单条检索结果

    【字段说明】
    - content:  文档块的原文内容。这是最核心的信息，直接呈现给用户或传入LLM
    - source:   来自哪个文件（如"员工手册.pdf"）
    - page:     来自PDF的第几页（用于答案溯源）
    - chunk_id: 块的唯一ID（格式：文件名_chunk_编号）
    - score:    余弦相似度分数（0~1，越高越相关）
    """
    content: str
    source: str
    page: int
    chunk_id: str
    score: float

    # ── 辅助属性 ──

    @property
    def score_level(self) -> str:
        """
        相似度等级（带颜色标记）

        用于在控制台或前端直观展示相关度。
        注意：这些阈值是基于 bge-small 模型的统计经验，
        不同模型的分数分布可能不同，阈值需要相应调整。
        """
        if self.score >= 0.75:
            return "🟢 高度相关"
        elif self.score >= 0.55:
            return "🟡 相关"
        elif self.score >= 0.35:
            return "🟠 弱相关"
        else:
            return "🔴 不相关"

    @property
    def score_bar(self) -> str:
        """可视化相似度条形图（纯文本版）"""
        bar_length = int(self.score * 20)  # 最高20格
        return "█" * bar_length + "░" * (20 - bar_length)

    @property
    def preview(self) -> str:
        """内容预览（前80字）"""
        if len(self.content) <= 80:
            return self.content
        return self.content[:80] + "..."

    @property
    def source_info(self) -> str:
        """来源信息摘要"""
        page_info = f"第{self.page}页" if self.page and self.page > 0 else "未知页码"
        return f"{self.source} {page_info}"


@dataclass
class RetrievalReport:
    """
    检索质量报告 — 回答"这次检索好不好？"

    一次 retrieval 操作后，不仅返回结果列表，还附带这份质量报告。
    帮助开发者理解检索效果，并在效果不佳时快速定位问题。
    """

    # 检索到的基本信息
    query: str                                    # 用户原始问题
    total_candidates: int                         # 知识库中总共有多少候选块
    results: List[RetrievalResult] = field(default_factory=list)

    # 质量指标
    has_high_quality_match: bool = False            # Top-1 分数是否 ≥ 0.75
    score_dropoff: float = 0.0                    # Top-1 与 Top-K 的分数差距
    avg_score: float = 0.0                        # 所有结果的均分

    # 定性判断
    quality_label: str = ""                       # 🟢优秀 / 🟡一般 / 🔴较差

    def __post_init__(self):
        """报告生成后自动计算质量指标"""
        if not self.results:
            return

        scores = [r.score for r in self.results]
        self.avg_score = sum(scores) / len(scores)
        self.has_high_quality_match = scores[0] >= 0.75 if scores else False

        if len(scores) >= 2:
            self.score_dropoff = scores[0] - scores[-1]

        # 综合定级
        if self.has_high_quality_match and self.score_dropoff < 0.3:
            self.quality_label = "🟢 优秀 — Top-1高度相关，多个结果一致支撑"
        elif self.avg_score >= 0.55:
            self.quality_label = "🟡 一般 — 有相关内容，但可能不够精确或不够完整"
        elif self.avg_score >= 0.35:
            self.quality_label = "🟠 较差 — 结果与问题关联弱，可能需要优化索引或分块策略"
        else:
            self.quality_label = "🔴 不相关 — 知识库中可能不包含该问题的答案"


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     Retriever — 检索器                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class Retriever:
    """
    RAG 检索器 — 对用户问题执行语义搜索

    【职责】
    封装"提问 → 向量化 → 检索"的完整流程，屏蔽底层细节。
    上层（API路由、前端）只需调用 retrieve() 即可获得检索结果和质量报告。

    【为什么需要独立的 Retriever 层？】
    VectorStore.search() 只是裸的数据库查询。
    Retriever 在它之上增加了：
    - 结果格式标准化（RetrievalResult 数据类）
    - 检索质量评估（RetrievalReport）
    - 分数解释和建议
    这样上层代码不需要关心底层是 Chroma 还是其他向量数据库。

    【使用示例】
        from services.retriever import Retriever
        from services.embedding_service import EmbeddingService
        from services.vector_store import VectorStore

        embedder = EmbeddingService()
        store = VectorStore(embedder)
        retriever = Retriever(store)

        results, report = retriever.retrieve("公司年假怎么算？", k=3)

        for r in results:
            print(f"{r.score_level} {r.preview}")
    """

    def __init__(self, vector_store: VectorStore):
        """
        初始化检索器

        Args:
            vector_store: VectorStore 实例（已经加载好数据）
        """
        self.vector_store = vector_store

    def retrieve(
        self,
        query: str,
        k: int = 4,
    ) -> tuple[List[RetrievalResult], RetrievalReport]:
        """
        执行语义检索 — 这是整个 RAG 检索的核心入口

        【流程】
        用户问题文字
            ↓ 交给 VectorStore.search()
        在 Chroma 中做向量相似度搜索
            ↓ 得到原始结果（dict 列表）
        包装成 RetrievalResult 对象
            ↓
        生成 RetrievalReport 质量报告
            ↓
        返回 (结果列表, 质量报告)

        Args:
            query: 用户输入的问题
                   例如: "公司年假是多少？"
                   支持任意中文表达，不需要关键词精确匹配

            k: 返回前几个最相关的结果
               默认4（来自 config.py 的 TOP_K）
               k=3 意味着只返回最相关的前3个文档块

        Returns:
            tuple:
                - List[RetrievalResult]: 检索结果列表，按相似度从高到低排序
                - RetrievalReport: 本次检索的质量报告

        Raises:
            ValueError: query 为空字符串
        """
        # --- 输入校验 ---
        if not query or not query.strip():
            raise ValueError("查询问题不能为空")

        query = query.strip()

        # ──── 核心步骤：调用向量数据库的语义搜索 ────
        # 这里就是 similarity_search 的实际执行
        # VectorStore.search() 内部会：
        #   1. 将问题向量化（BGE Embedding）
        #   2. 在 Chroma 中计算余弦相似度
        #   3. 按相似度从高到低排序
        #   4. 返回 Top-K 结果
        raw_results = self.vector_store.search(query, top_k=k)

        # ──── 包装为结构化对象 ────
        retrieval_results: List[RetrievalResult] = []

        for raw in raw_results:
            result = RetrievalResult(
                content=raw["content"],
                source=raw["source"],
                page=raw.get("page", -1),
                chunk_id=raw.get("chunk_id", ""),
                score=raw["score"],
            )
            retrieval_results.append(result)

        # ──── 生成质量报告 ────
        report = RetrievalReport(
            query=query,
            total_candidates=self.vector_store.count(),
            results=retrieval_results,
        )

        return retrieval_results, report

    def print_results(self, results: List[RetrievalResult], report: RetrievalReport):
        """
        在控制台美观地打印检索结果和质量报告

        【使用场景】
        开发调试时，快速查看检索效果。
        不需要手动拼格式化字符串。

        Args:
            results: retrieve() 返回的结果列表
            report: retrieve() 返回的质量报告
        """
        print(f"\n{'='*65}")
        print(f"  🔍 检索结果")
        print(f"{'='*65}")
        print(f"  问题: {report.query}")
        print(f"  知识库总块数: {report.total_candidates}")
        print(f"  返回结果数: {len(results)}")
        print(f"  质量评级: {report.quality_label}")
        print(f"")

        if not results:
            print(f"  ⚠️ 未找到任何相关结果。")
            print(f"  可能原因：")
            print(f"    1. 知识库中没有该话题的内容")
            print(f"    2. Embedding 模型不匹配（中文内容用英文模型）")
            print(f"    3. 文本分块策略问题（块太大或太小）")
            return

        for rank, result in enumerate(results, 1):
            print(f"  ┌─ 第{rank}名 {result.score_level} ─────────────────────────────┐")
            print(f"  │ 相似度: {result.score:.4f}  {result.score_bar}")
            print(f"  │ 来源:   {result.source_info}")
            print(f"  │ 块ID:   {result.chunk_id}")
            print(f"  │")
            # 逐行打印内容，每行不超过60字
            content = result.content
            print(f"  │ 内容:")
            for j in range(0, min(len(content), 250), 60):
                print(f"  │   {content[j:j+60]}")
            if len(content) > 250:
                print(f"  │   ...(共{len(content)}字，已截断显示前250字)")
            print(f"  └{'─'*58}┘")

        # 质量分析
        print(f"\n  📊 质量分析:")
        print(f"  {'─'*55}")
        scores = [r.score for r in results]

        if len(scores) >= 2:
            # 分数区分度分析
            diff = scores[0] - scores[-1]
            print(f"  分数范围: {scores[0]:.4f} ~ {scores[-1]:.4f}")
            if diff < 0.15:
                print(f"  区分度:   差距较小({diff:.3f}) — 这几个块都很相关，检索质量好")
            elif diff < 0.3:
                print(f"  区分度:   差距中等({diff:.3f}) — Top-1明显最相关，其他支撑")
            else:
                print(f"  区分度:   差距较大({diff:.3f}) — Top-1可能不太相关，检索质量待提升")

        # Top-1 特殊分析
        if scores[0] >= 0.75:
            print(f"  ✅ Top-1 高度相关 — 第1名就是正确答案，检索效果优秀")
        elif scores[0] >= 0.55:
            print(f"  ⚠️ Top-1 中等相关 — 找到了相关内容但可能不够精确")
        else:
            print(f"  ❌ Top-1 弱相关 — 知识库中可能没有直接答案")


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                     自测代码                                             ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    """
    自测入口

    直接运行：python services/retriever.py

    前提：需要先有知识库数据。这里用 vector_store 自测的临时数据。
    """
    import tempfile
    from services.vector_store import VectorStore
    from models.document import DocumentChunk

    print("=" * 65)
    print("  Retriever 检索模块 — 自测")
    print("=" * 65)

    # 构建测试环境
    embedder = EmbeddingService()
    tmp_dir = tempfile.mkdtemp(prefix="retriever_test_")
    store = VectorStore(embedder, collection_name="test_retrieve", persist_dir=tmp_dir)

    # 写入测试数据
    test_chunks = [
        DocumentChunk(chunk_id="手册_chunk_001", content="公司实行弹性工作制，核心工作时间为上午10:00至下午4:00。员工每日工作时长不少于8小时。", source="员工手册.pdf", chunk_index=0, page=12, char_count=52),
        DocumentChunk(chunk_id="手册_chunk_002", content="入职满1年的员工每年享受带薪年假5天。入职满10年的员工每年享受带薪年假10天。入职满20年的员工每年享受带薪年假15天。", source="员工手册.pdf", chunk_index=1, page=23, char_count=62),
        DocumentChunk(chunk_id="手册_chunk_003", content="年终奖金根据公司年度经营业绩和个人年度绩效综合评定。一般员工年终奖为1-3个月基本工资。", source="员工手册.pdf", chunk_index=2, page=31, char_count=48),
        DocumentChunk(chunk_id="手册_chunk_004", content="五险一金依法缴纳。住房公积金缴存比例为12%，公司缴存8%、个人缴存4%。补充商业医疗保险。", source="员工手册.pdf", chunk_index=3, page=35, char_count=55),
        DocumentChunk(chunk_id="手册_chunk_005", content="加班须提前在OA系统提交申请。工作日加班按1.5倍工资计算，休息日按2倍，法定节假日按3倍。", source="员工手册.pdf", chunk_index=4, page=15, char_count=56),
    ]
    store.add_chunks(test_chunks)

    # 创建检索器并测试
    retriever = Retriever(store)

    test_queries = [
        "公司的年假是多少？",
        "年终奖怎么发？",
        "加班费怎么算？",
    ]

    for query in test_queries:
        results, report = retriever.retrieve(query, k=3)
        retriever.print_results(results, report)
        print("\n")  # 分隔

    # 清理
    import shutil
    try:
        shutil.rmtree(tmp_dir)
    except Exception:
        pass

    print("=" * 65)
    print("  自测完成！")
    print("=" * 65)
