"""
Chroma 向量数据库存储模块 — RAG系统的"智能书架"

═══════════════════════════════════════════════════════════════════════════

【传统数据库 vs 向量数据库】

  传统数据库（MySQL、PostgreSQL、SQLite）:
    搜索方式: SELECT * FROM docs WHERE content LIKE '%年假%'
    问题: 只能做精确/模糊关键词匹配
         搜"休息几天"找不到"年假5天"
         搜"放假"也找不到"年假"

  向量数据库（Chroma、Milvus、Pinecone）:
    搜索方式: 把"休息几天"转成向量 → 在向量空间中找距离最近的文本块
    优势: "休息几天"能找到"年假5天"，因为它们在语义空间中距离很近
         即使两个文本用词完全不同，只要意思接近就能匹配


【为什么选 Chroma？】

  ┌──────────────┬────────────┬────────────┬──────────────┐
  │              │   Chroma   │  Milvus    │  Pinecone     │
  ├──────────────┼────────────┼────────────┼──────────────┤
  │ 部署难度      │ ✅ 零配置   │ ⚠️ 需Docker │ ⚠️ 云服务    │
  │ Python集成   │ ✅ 原生API  │ ✅ 好       │ ✅ 好        │
  │ 开源性       │ ✅ Apache2.0│ ✅ 开源     │ ❌ 商业       │
  │ 适合规模      │ 中小项目    │ 大型生产    │ 企业级       │
  │ 学习曲线      │ ✅ 极低     │ ⚠️ 中等    │ ⚠️ 中等     │
  └──────────────┴────────────┴────────────┴──────────────┘

  Chroma 的优势：
  - 零配置，一行 pip install 就能用
  - 数据存储在本地文件夹，不需要额外的服务进程
  - 同时存储向量 + 原始文本 + 元数据，一站式管理
  - Python 原生 API，API 设计直观
  - 对于学习和小中型项目完全够用


【Chroma 的核心概念】

  Collection（集合）= 类似传统数据库中的"表"
  一个 Collection 存储一组相关的文档向量。
  在我们的项目中，所有PDF文档块的向量都存到同一个 Collection 里。

  每个条目包含三部分：
  ┌──────────────────────────────────────────────────┐
  │  id:        "员工手册.pdf_chunk_003"              │  ← 唯一标识
  │  embedding: [0.01, -0.23, 0.87, ...512个...]     │  ← 向量（512维）
  │  document:  "入职满1年的员工每年享受带薪年假5天"    │  ← 原文
  │  metadata:  {"source": "员工手册.pdf",             │  ← 元数据
  │              "page": 23,                          │
  │              "chunk_index": 3}                    │
  └──────────────────────────────────────────────────┘

  检索时，Chroma 会：
  1. 把你的查询问题的向量和库中所有向量做比较
  2. 找出距离最近的 top-K 个向量
  3. 返回它们对应的原文和元数据


【Chroma 的数据存储位置】

  数据默认存在 backend/chroma_db/ 目录下，结构如下：
  chroma_db/
  └── chroma.sqlite3    ← SQLite数据库，存储元数据和索引

  这个文件夹在 .gitignore 中，不会被提交到 Git。
  如果你要删除所有向量数据，删除这个文件夹即可。

═══════════════════════════════════════════════════════════════════════════
"""

# ========== 标准库导入 ==========
import os
import uuid
from pathlib import Path
from typing import List, Dict, Optional

# ========== 第三方库导入 ==========
# chromadb: Chroma 向量数据库的 Python 客户端
# PersistentClient: 数据存到磁盘的客户端（重启后数据还在）
#   vs EphemeralClient: 数据只在内存中（关闭就没了，仅用于测试）
import chromadb
from chromadb import PersistentClient
from chromadb.config import Settings as ChromaSettings

# ========== 项目内部导入 ==========
from config import settings
from models.document import DocumentChunk, DocumentInfo
from services.embedding_service import EmbeddingService


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   VectorStore — Chroma 向量存储管理                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

class VectorStore:
    """
    Chroma 向量数据库管理器

    【职责】
    管理文档向量的存储、检索、删除。
    是 RAG 系统中"记住文档内容"的组件。

    【生命周期】
    1. 创建 VectorStore 实例 → 连接Chrom数据库
    2. add_chunks() → 把文档块的向量存入数据库
    3. search() → 根据用户问题检索最相关的文档块
    4. delete_document() → 删除某个文档的所有块
    5. 服务关闭时，持久化数据在磁盘上

    【使用示例】
        from services.embedding_service import EmbeddingService
        from services.vector_store import VectorStore

        embedder = EmbeddingService()
        store = VectorStore(embedder)

        # 存储
        store.add_document_chunks(document_chunks)

        # 检索
        results = store.search("公司年假多少天？", top_k=4)
    """

    def __init__(
        self,
        embedding_service: EmbeddingService,
        collection_name: str = "knowledge_base",
        persist_dir: str | None = None,
    ):
        """
        初始化向量数据库连接

        【做了什么】
        1. 连接到 Chroma 数据库（数据存储在磁盘上）
        2. 获取或创建指定的 Collection（类似数据库的"表"）
        3. 设置 Embedding 函数（Chroma 可以自动向量化，但我们手动控制更精确）

        Args:
            embedding_service: Embedding 服务实例
                              传入已有的实例，避免重复加载模型
            collection_name: Collection 名称（类似表名）
                             不同项目可以用不同的 collection 隔离数据
                             默认 "knowledge_base"
            persist_dir: 数据持久化目录
                         默认使用 config.py 中的 CHROMA_DIR
                         传这个参数可以用于测试（指向临时目录）
        """
        if persist_dir is None:
            persist_dir = settings.CHROMA_DIR

        # 保存配置
        self.embedding_service = embedding_service
        self.collection_name = collection_name
        self.persist_dir = persist_dir

        # 确保存储目录存在
        Path(persist_dir).mkdir(parents=True, exist_ok=True)

        # 创建 Chroma 持久化客户端
        # PersistentClient: 数据存到磁盘，重启不丢失
        #   Settings: Chroma 的配置对象
        #     anonymized_telemetry=False: 关闭匿名遥测（不上报使用数据）
        #     is_persistent=True: 启用持久化存储
        self.client = PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(
                anonymized_telemetry=False,
                is_persistent=True,
            ),
        )

        # 获取或创建 Collection
        # get_or_create_collection():
        #   - 如果 collection 已存在 → 直接打开（保留已有数据）
        #   - 如果不存在 → 创建一个新的空的 collection
        #
        # metadata={"hnsw:space": "cosine"}: 使用余弦相似度作为距离度量
        #   HNSW (Hierarchical Navigable Small World) 是一种高效的向量索引算法
        #   其他可选距离度量：
        #     "l2"     = 欧几里得距离（直线距离）
        #     "ip"     = 内积（和余弦相似度等价，当向量归一化时）
        #     "cosine" = 余弦相似度（最常用，关注方向而非长度）
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # 统计已有数据量
        existing_count = self.collection.count()
        print(f"📚 向量数据库已连接: {collection_name}")
        print(f"   存储位置: {persist_dir}")
        print(f"   已有数据: {existing_count} 条")

    # ═══════════════════════════════════════════════════════════════════════
    # 核心操作：增、查、删
    # ═══════════════════════════════════════════════════════════════════════

    def add_chunks(
        self,
        chunks: List[DocumentChunk],
        show_progress: bool = False,
    ) -> int:
        """
        将文档块向量化并存入 Chroma

        【流程】
        1. 收集所有 chunk 的文本内容
        2. 调用 EmbeddingService 批量向量化
        3. 将向量 + 原文 + 元数据一起存入 Chroma

        【为什么批量处理？】
        如果有100个文本块，逐条处理需要：
          - Embedding × 100次 → 每次都要搬模型权重，非常慢
          - Chroma写入 × 100次 → 每次都要写磁盘，也很慢

        批量处理只需要：
          - Embedding × 1次（100条一起） → 模型权重只加载一次
          - Chroma写入 × 1次 → 一次写入，效率高10倍以上

        Args:
            chunks: 文档块列表（来自 document_processor.process_document()）
                    每个 chunk 包含 chunk_id、content、source、page 等信息
            show_progress: 是否显示 Embedding 进度条

        Returns:
            int: 成功添加的块数量

        Raises:
            ValueError: chunks 为空
        """
        if not chunks:
            raise ValueError("文档块列表不能为空")

        print(f"\n📝 正在向量化并存储 {len(chunks)} 个文本块...")

        # ──── 第1步：提取所有块的数据 ────
        # Chroma 的 add() 方法接受三个并行列表：
        #   ids:       [id1, id2, ...]
        #   documents: [文本1, 文本2, ...]
        #   metadatas: [{元数据1}, {元数据2}, ...]
        #   embeddings: [[向量1], [向量2], ...]
        #
        # 这三个列表必须一一对应，长度相同

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:
            # 唯一标识：直接用 DocumentChunk 的 chunk_id
            ids.append(chunk.chunk_id)

            # 原文内容：检索时会原样返回
            documents.append(chunk.content)

            # 元数据：附加信息，检索时可以用于过滤
            # 比如只搜某个PDF，或只搜某几页
            metadata = {
                "source": chunk.source,       # 来源文件名
                "chunk_index": chunk.chunk_index,  # 块序号
                "page": chunk.page if chunk.page else -1,  # 页码（-1表示未知）
                "char_count": chunk.char_count,  # 字符数
                # 把 DocumentChunk.metadata 字典打平合并进来
                **chunk.metadata,
            }
            metadatas.append(metadata)

        # ──── 第2步：批量向量化 ────
        # 使用 EmbeddingService 一次性处理所有文本
        # 这里会调用 BGE 模型，将中文文本转为 512 维向量
        embeddings = self.embedding_service.embed_passages(
            documents,
        )

        # ──── 第3步：存入 Chroma ────
        # add() 是 Chroma 的核心写入方法
        # 参数都是列表，一一对应
        # Chroma 内部会构建 HNSW 索引，加速后续检索
        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )

        print(f"✅ 成功存储 {len(chunks)} 个文本块到 Chroma")
        print(f"   Collection 总条目数: {self.collection.count()}")

        return len(chunks)

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> List[dict]:
        """
        根据查询文本检索最相关的文档块

        【这是 RAG 检索的核心方法】

        当用户提问"公司年假怎么算？"时：
        1. 把问题向量化 → [0.13, 0.82, -0.28, ...]
        2. 在 Chroma 中搜索距离最近的 top_k 个向量
        3. 返回这些向量对应的原文内容和元数据

        【内部流程】
        query（问题文字）
            ↓ EmbeddingService.embed_single()
        问题向量
            ↓ Chroma.collection.query()
        最相关的 top_k 个文档块（原文+元数据+相似度分数）

        Args:
            query: 用户的问题
                   例如: "公司年假怎么算？"
                   支持任意长度的中文问题

            top_k: 返回最相关的几个结果
                   默认使用 config.py 中的 TOP_K (4)
                   为什么是4？
                   - 太少（1-2）：可能遗漏重要信息
                   - 太多（10+）：引入噪音，干扰LLM，增加token消耗
                   - 4 是经验平衡值

        Returns:
            List[dict]: 检索结果列表，按相关度从高到低排序
            每个元素包含：
            {
                "content":   "入职满1年的员工每年享受带薪年假5天...",  ← 文档原文
                "source":    "员工手册.pdf",                        ← 来源文件
                "page":      23,                                    ← PDF页码
                "chunk_id":  "员工手册.pdf_chunk_015",               ← 块ID
                "score":     0.9234,                                ← 相似度分数
            }
        """
        if top_k is None:
            top_k = settings.TOP_K

        # 检查是否有数据
        if self.collection.count() == 0:
            print("⚠️ Chroma 中没有任何数据，请先上传文档！")
            return []

        # ──── 第1步：将问题向量化 ────
        query_embedding = self.embedding_service.embed_queries([query])

        # ──── 第2步：在 Chroma 中检索 ────
        # query_embeddings: 查询向量（可以同时查多个）
        # n_results: 返回最相关的前N个结果
        # include: 返回哪些字段
        #   - "documents": 原文内容
        #   - "metadatas": 元数据（来源、页码等）
        #   - "distances": 距离值
        #
        # 注意：因为我们配置了 hnsw:space=cosine，
        # 返回的 distances 是余弦距离 = 1 - 余弦相似度
        # 距离越小 = 越相似
        # 距离 0.05 ≈ 相似度 0.95
        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, self.collection.count()),  # 不能超过已有数据量
            include=["documents", "metadatas", "distances"],
        )

        # ──── 第3步：整理返回格式 ────
        # Chroma 返回的是嵌套列表结构（因为支持批量查询）
        # results["documents"][0] = 第一个查询的结果列表
        # 我们只传了一个查询，所以取 [0]
        formatted_results = []

        # 如果查询没有返回任何结果（不应该发生，除非 collection 是空的）
        if not results["documents"] or len(results["documents"][0]) == 0:
            return []

        for i in range(len(results["documents"][0])):
            document = results["documents"][0][i]      # 原文
            metadata = results["metadatas"][0][i]       # 元数据
            distance = results["distances"][0][i]       # 余弦距离

            # 将余弦距离转换为相似度分数（更直观）
            # 余弦距离 = 1 - 余弦相似度
            # 所以 相似度 = 1 - 距离
            # 距离0.05 → 相似度0.95（非常相关！）
            # 距离0.50 → 相似度0.50（一般相关）
            score = 1.0 - distance

            formatted_results.append({
                "content": document,
                "source": metadata.get("source", "未知"),
                "page": metadata.get("page", -1),
                "chunk_id": results["ids"][0][i],
                "score": round(score, 4),  # 保留4位小数
            })

        return formatted_results

    def delete_document(self, source_name: str) -> int:
        """
        删除指定文档的所有向量数据

        【使用场景】
        用户在知识库管理页面上点击"删除"按钮时调用。
        需要先拿到该文档所有块的 chunk_id 列表。

        【实现方式】
        Chroma 没有"按 source 字段删除"的内置方法，
        所以我们需要先查出该文档的所有 ID，然后批量删除。

        方案：利用 Chroma 的 metadata 过滤功能
        .get(where={"source": "员工手册.pdf"}) → 返回该文档的所有条目
        再调用 .delete(ids=[...]) 批量删除

        Args:
            source_name: 文档文件名（和 DocumentChunk.source 字段对应）
                         例如: "员工手册.pdf"

        Returns:
            int: 删除的块数量。如果文档不存在，返回0。
        """
        # ──── 第1步：查出该文档的所有条目 ────
        # get() 方法按条件查询
        # where={"source": source_name}: 元数据过滤
        # 返回该文档的所有 ID
        existing = self.collection.get(
            where={"source": source_name},
        )

        # 如果没有找到任何条目
        if not existing["ids"]:
            print(f"⚠️ 未找到文档 '{source_name}' 的数据，无需删除")
            return 0

        # ──── 第2步：批量删除 ────
        ids_to_delete = existing["ids"]
        self.collection.delete(ids=ids_to_delete)

        print(f"🗑️ 已删除文档 '{source_name}' 的 {len(ids_to_delete)} 个向量块")
        print(f"   Collection 剩余条目数: {self.collection.count()}")

        return len(ids_to_delete)

    def reset(self) -> None:
        """
        清空 Collection 中的所有数据

        【使用场景】
        开发调试时重置数据库，或完全重建知识库。

        ⚠️ 危险操作！不可恢复！
        ⚠️ 生产环境中应该加确认步骤。
        """
        count_before = self.collection.count()
        if count_before == 0:
            print("Collection 已经是空的，无需重置")
            return

        # 获取所有条目的 ID
        all_ids = self.collection.get()["ids"]
        if all_ids:
            self.collection.delete(ids=all_ids)

        print(f"🔄 已清空 Collection，删除了 {count_before} 条数据")

    def get_document_sources(self) -> List[str]:
        """
        获取知识库中所有不重复的文档名称

        【使用场景】
        前端"知识库管理"页面需要展示已上传的文档列表。

        Returns:
            List[str]: 文档名称列表，如 ["员工手册.pdf", "培训资料.pdf"]
        """
        # 获取所有条目的元数据
        all_data = self.collection.get()
        if not all_data["metadatas"]:
            return []

        # 收集所有 source 字段，去重
        sources = set()
        for metadata in all_data["metadatas"]:
            if "source" in metadata:
                sources.add(metadata["source"])

        return sorted(list(sources))

    def get_document_chunk_count(self, source_name: str) -> int:
        """
        获取某个文档的块数量

        Args:
            source_name: 文档文件名

        Returns:
            int: 块数量
        """
        existing = self.collection.get(
            where={"source": source_name},
        )
        return len(existing["ids"]) if existing["ids"] else 0

    def count(self) -> int:
        """获取 Collection 中的总条目数"""
        return self.collection.count()


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                   自测代码                                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

if __name__ == "__main__":
    """
    自测入口

    直接运行：python services/vector_store.py

    会测试：
    1. 数据库连接
    2. 数据写入
    3. 语义检索（核心测试！）
    4. 数据删除
    """
    import tempfile

    print("=" * 60)
    print("  Chroma 向量数据库 — 自测")
    print("=" * 60)

    # 使用临时目录做测试，不影响实际数据
    with tempfile.TemporaryDirectory() as tmp_dir:
        print(f"📁 测试用临时目录: {tmp_dir}")

        # 创建 Embedding 服务
        embedder = EmbeddingService()

        # 创建向量数据库（指向临时目录）
        store = VectorStore(
            embedding_service=embedder,
            collection_name="test_knowledge",
            persist_dir=tmp_dir,
        )

        # ──── 测试1: 写入数据 ────
        print("\n【测试1】写入文档块")
        print("-" * 40)

        # 构造测试用的 DocumentChunk
        from models.document import DocumentChunk
        test_chunks = [
            DocumentChunk(
                chunk_id="员工手册.pdf_chunk_001",
                content="公司实行弹性工作制，核心工作时间为上午10:00至下午4:00。"
                        "员工每日工作时长不少于8小时。",
                source="员工手册.pdf",
                chunk_index=0,
                page=12,
                char_count=52,
            ),
            DocumentChunk(
                chunk_id="员工手册.pdf_chunk_002",
                content="入职满1年的员工每年享受带薪年假5天。"
                        "入职满10年的员工每年享受带薪年假10天。",
                source="员工手册.pdf",
                chunk_index=1,
                page=23,
                char_count=42,
            ),
            DocumentChunk(
                chunk_id="员工手册.pdf_chunk_003",
                content="年终奖金根据公司年度经营业绩和个人年度绩效综合评定。"
                        "一般员工年终奖为1-3个月基本工资。",
                source="员工手册.pdf",
                chunk_index=2,
                page=31,
                char_count=48,
            ),
        ]
        count = store.add_chunks(test_chunks)
        print(f"✅ 写入了 {count} 个块")

        # ──── 测试2: 语义检索 ⭐ ────
        print("\n【测试2】语义检索 — RAG的核心能力")
        print("-" * 40)

        test_queries = [
            "公司年假怎么算？",
            "年终奖有多少？",
            "几点上班几点下班？",
            "今天天气怎么样？",  # 和文档完全无关的查询
        ]

        for query in test_queries:
            print(f"\n  查询: '{query}'")
            results = store.search(query, top_k=2)

            if results:
                for rank, result in enumerate(results, 1):
                    similar_icon = "🟢" if result["score"] > 0.7 else "🟡" if result["score"] > 0.4 else "🔴"
                    print(f"    {rank}. {similar_icon} 相似度 {result['score']:.4f}")
                    print(f"       来源: {result['source']} 第{result['page']}页")
                    print(f"       内容: {result['content'][:60]}...")
            else:
                print(f"    (无结果)")

        # ──── 测试3: 删除数据 ────
        print(f"\n【测试3】删除文档")
        print("-" * 40)
        deleted = store.delete_document("员工手册.pdf")
        print(f"✅ 删除了 {deleted} 个块")
        print(f"   剩余数据: {store.count()} 条")

    print("\n" + "=" * 60)
    print("  自测完成！")
    print("  ")
    print("  关键观察：")
    print("  - '公司年假怎么算？' → 找到年假相关块（相似度最高）")
    print("  - '年终奖有多少？' → 找到年终奖相关块")
    print("  - '今天天气怎么样？' → 相似度很低或无结果（正确！）")
    print("  ")
    print("  ← 这就是语义检索的力量：不是搜关键词，而是搜意思！")
    print("=" * 60)
