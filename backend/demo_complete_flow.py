"""
完整流程演示 — 从PDF上传到Chroma存储的数据变化

═══════════════════════════════════════════════════════════════════════════
【运行方式】
    cd backend
    .\venv\Scripts\python.exe demo_complete_flow.py

【本脚本做了什么】
    模拟一个"公司员工手册"PDF被上传后的完整处理流程，
    在每一步输出数据的形态变化，让你直观理解整个 RAG 的"入库"过程。

    流程：
      PDF文件 → 文本提取 → 文本切割 → Embedding → 存入Chroma → 检索验证

【每一步数据长什么样】
    第1步：PDF文件（二进制）       → 你看不懂，计算机能解析
    第2步：纯文本（字符串）         → ~5万字的一整段文字
    第3步：文本块（List[str]）     → ~100个500字的段落
    第4步：向量（List[float]）     → 每个块变成512个数字
    第5步：Chroma存储             → 向量+原文+元数据持久化
    第6步：检索验证               → 输入问题，得到相关块
═══════════════════════════════════════════════════════════════════════════
"""

import sys
import os
import random

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings

# ========== 工具函数：生成模拟PDF内容 ==========

def generate_mock_manual(total_pages: int = 100) -> str:
    """
    生成一份模拟的「公司员工手册」文本（100页）

    模拟真实的 PDF 提取后的文本内容。
    包含考勤、年假、薪酬、培训、IT规范等主题。
    """
    random.seed(42)  # 固定随机种子，保证结果可复现

    topics = {
        "考勤制度": [
            "公司实行弹性工作制，核心工作时间为上午10:00至下午4:00。"
            "员工每日工作时长不少于8小时，每周不少于40小时。",
            "迟到处理：每月累计迟到不超过3次且每次不超过30分钟的，不扣工资。"
            "超过次数或时长的，按每分钟1元扣除当月奖金。",
            "加班须提前在企业OA系统提交申请，经直属主管审批后方可执行。"
            "工作日加班按1.5倍工资计算，休息日按2倍，法定节假日按3倍。",
        ],
        "休假制度": [
            "入职满1年不满10年的员工，每年享受带薪年假5个工作日。"
            "入职满10年不满20年的员工，每年享受带薪年假10个工作日。"
            "入职满20年及以上的员工，每年享受带薪年假15个工作日。",
            "年假按自然年度计算，当年未休完可顺延至次年3月31日，逾期作废。"
            "年假最小使用单位为半天，可分段使用。",
            "病假须提供二级甲等及以上医院证明。3天内由部门主管审批，"
            "超过3天须报人力资源部。病假工资按国家规定执行。",
            "婚假3天，符合晚婚条件增加7天。产假98天，难产加15天。"
            "陪产假7天，丧假1-3天。",
        ],
        "薪酬福利": [
            "薪酬由基本工资、岗位工资、绩效工资、年终奖金四部分组成。"
            "基本工资根据学历、经验、专业能力综合评定。",
            "绩效工资与季度考核挂钩：A级120%、B级100%、C级80%、D级50%。",
            "年终奖金根据公司年度业绩和个人绩效综合评定。"
            "普通员工1-3个月，核心骨干3-6个月，部门负责人6-12个月。",
            "五险一金依法缴纳。住房公积金缴存比例12%（公司8%+个人4%）。"
            "补充商业医疗保险和意外伤害保险。年度免费健康体检。",
        ],
        "培训发展": [
            "培训体系：新员工入职培训、专业技能培训、管理能力培训、外部进修。"
            "新员工集中培训一周，涵盖公司文化、规章制度、产品知识、岗位技能。",
            "每季度至少2次专业技术培训。员工每年需完成不少于40学时培训。",
            "职业发展双通道：管理通道（专员→主管→经理→总监→VP）和"
            "专业通道（初级→中级→高级→资深→专家→首席科学家）。",
        ],
        "IT安全": [
            "员工须签署保密协议。离开工位须锁定电脑屏幕。"
            "密码长度不少于8位，须包含大小写字母、数字和特殊字符。",
            "办公网络禁止访问与工作无关的网站。禁止安装未经授权的软件。"
            "移动存储设备须经IT部门批准后方可使用。",
        ],
    }

    pages = []
    for page_num in range(1, total_pages + 1):
        # 根据页码决定主题
        if page_num <= 20:
            topic = "考勤制度"
        elif page_num <= 40:
            topic = "休假制度"
        elif page_num <= 60:
            topic = "薪酬福利"
        elif page_num <= 75:
            topic = "培训发展"
        else:
            topic = "IT安全"

        sentences = topics[topic]
        # 每页选2-3句话
        selected = random.sample(sentences, min(3, len(sentences)))
        page_text = f"第{page_num}页\n\n" + "。".join(selected) + "。"
        pages.append(page_text)

    return "\n\n".join(pages)


# ========== 主演示流程 ==========

def print_section(title: str, icon: str = "📌"):
    """打印分节标题"""
    print(f"\n\n{'='*70}")
    print(f"  {icon} {title}")
    print(f"{'='*70}")


def demo_complete_flow():
    """
    完整流程演示

    模拟一个真实场景：用户上传了一份100页的员工手册，
    系统自动完成文本提取、切割、向量化、存入Chroma的全过程。
    """
    print("=" * 70)
    print("  🚀 RAG 完整入库流程演示")
    print("  从 PDF 到 向量数据库 — 每一步数据发生了什么变化")
    print("=" * 70)

    # ====================================================================
    # 第0步：加载所需组件
    # ====================================================================
    print_section("第0步：加载组件", "🔧")

    from services.embedding_service import EmbeddingService
    from services.vector_store import VectorStore
    from services.document_processor import split_text
    import tempfile

    print("  正在加载 Embedding 模型...")
    embedder = EmbeddingService()

    # 使用临时目录存储测试数据（避免污染正式数据）
    tmp_dir = tempfile.mkdtemp(prefix="rag_demo_")
    print(f"  测试存储目录: {tmp_dir}")
    store = VectorStore(embedder, collection_name="demo_flow", persist_dir=tmp_dir)

    # ====================================================================
    # 第1步：生成模拟PDF → 展示原始数据形态
    # ====================================================================
    print_section("第1步：PDF 文件 → 二进制数据", "📄")

    full_text = generate_mock_manual(total_pages=100)

    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │ 数据形态：二进制字节流（你看到的下面这些是"解码后的文本"，  │
  │ 实际PDF在硬盘上是01010101这样的二进制）                      │
  └─────────────────────────────────────────────────────────────┘

  文件名: 公司员工手册_v2024.pdf
  页数:   100 页
  原始文本总长度: {len(full_text):,} 个字符
  约合Token数:    ~{len(full_text) // 2:,} tokens (中文约2字符=1token)

  📍 原始文本前 400 字预览：
  {'─'*55}
  {full_text[:400]}
  {'─'*55}

  ⚡ 关键数据变化：
  之前: PDF二进制（不能搜索、不能读取、不能理解）
  现在: 纯文本字符串（人类可读，但太大了，不能直接发给LLM）
""")

    # ====================================================================
    # 第2步：文本切割 → 展示切割后的数据形态
    # ====================================================================
    print_section("第2步：文本切割 → 小块文本", "✂️")

    chunks = split_text(full_text, chunk_size=500, chunk_overlap=50)

    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │ 数据形态：List[str] — 文本字符串列表                         │
  │ 每个元素是一段约500字的独立文本块                             │
  └─────────────────────────────────────────────────────────────┘

  切割前: 1 段文本（{len(full_text):,} 字）
  切割后: {len(chunks)} 个文本块
  平均每块: {sum(len(c) for c in chunks) // len(chunks)} 字
  块大小范围: {min(len(c) for c in chunks)} ~ {max(len(c) for c in chunks)} 字

  📍 前3个文本块展示：
""")

    for i, chunk in enumerate(chunks[:3]):
        print(f"  ┌─ 块 {i} ({len(chunk)}字) ─────────────────────────────┐")
        # 分行打印，每行不超过70字
        for j in range(0, len(chunk), 70):
            print(f"  │ {chunk[j:j+70]}")
        print(f"  └{'─'*55}┘")

    # 找一个包含"年假"关键词的块，展示它的完整内容
    print(f"\n  🔍 搜索包含'年假'关键词的块:")
    for i, chunk in enumerate(chunks):
        if "年假" in chunk:
            print(f"\n  ┌─ 块 {i} ({len(chunk)}字) — 这就是将来检索'年假怎么算'时命中的块")
            for j in range(0, min(len(chunk), 300), 70):
                print(f"  │ {chunk[j:j+70]}")
            print(f"  └{'─'*55}┘")
            break

    print(f"""
  ⚡ 关键数据变化：
  之前: 1 段 {len(full_text):,} 字的字符串（太大，无法精确检索）
  现在: {len(chunks)} 个 ~500字的文本块（粒度适中，可以精准定位到相关内容）
""")

    # ====================================================================
    # 第3步：Embedding → 展示向量化的数据形态
    # ====================================================================
    print_section("第3步：Embedding 向量化 → 数学向量", "🔢")

    # 取前3个块做演示（全部100+块向量化太慢）
    demo_chunks = chunks[:3]
    vectors = embedder.embed_passages(demo_chunks)

    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │ 数据形态：List[List[float]] — 嵌套的浮点数列表               │
  │ 每个文本块对应一个512维的浮点数向量                           │
  └─────────────────────────────────────────────────────────────┘

  向量化前: {len(demo_chunks)} 段中文文本
  向量化后: {len(vectors)} 个向量，每个 {len(vectors[0])} 维

  📍 块0 的向量（512个数字）：
""")

    # 展示其中一个向量的前20个和后10个分量
    vec = vectors[0]
    print(f"  前20维: [", end="")
    for v in vec[:8]:
        print(f"{v:+.4f}, ", end="")
    print("...")
    print(f"            ...中间省略 480 个数字...")
    print(f"  后8维:  ..., ", end="")
    for v in vec[-8:]:
        print(f"{v:+.4f}, ", end="")
    print("]")

    print(f"""
  📊 向量统计信息：
     维度:        {len(vec)}
     值域:        [{min(vec):.4f}, {max(vec):.4f}]
     均值:        {sum(vec)/len(vec):.6f}
     正数占比:    {sum(1 for v in vec if v > 0) / len(vec) * 100:.0f}%

  🧮 相似度演示（块0 vs 其他块）：
""")

    from services.embedding_service import cosine_similarity

    for i in range(len(vectors)):
        sim = cosine_similarity(vectors[0], vectors[i])
        bar = "█" * int(sim * 20)
        print(f"  块0 vs 块{i}: 相似度 {sim:.4f} {bar}")
    print(f"  (块0和自己比 = 1.0000, 和其他块比 < 1.0)")

    print(f"""
  ⚡ 关键数据变化：
  之前: "{len(demo_chunks)} 段中文文本"（计算机读不懂含义）
  现在: "{len(vectors)} 个 512 维向量"（计算机可以计算距离、比较相似度！）

  🎯 这就是 Embedding 的核心价值：
     把"语义相似度"这个人类概念，变成了数学上的"向量距离"。
     意思相近 → 向量距离近 → 余弦相似度接近1.0
     意思不同 → 向量距离远 → 余弦相似度接近0.0
""")

    # ====================================================================
    # 第4步：存入 Chroma → 展示数据库中的数据形态
    # ====================================================================
    print_section("第4步：存入 Chroma 向量数据库", "💾")

    # 构造 DocumentChunk 对象
    from models.document import DocumentChunk

    all_doc_chunks = []
    for i, chunk_text in enumerate(chunks[:20]):  # 只存前20块做演示（速度考虑）
        all_doc_chunks.append(DocumentChunk(
            chunk_id=f"员工手册.pdf_chunk_{i:03d}",
            content=chunk_text,
            source="公司员工手册_v2024.pdf",
            chunk_index=i,
            page=i + 1,  # 简化：每块对应一页
            char_count=len(chunk_text),
            metadata={"file_type": "pdf", "topic": "员工手册"},
        ))

    print(f"  正在将 {len(all_doc_chunks)} 个文本块写入 Chroma...")
    store.add_chunks(all_doc_chunks, show_progress=True)

    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │ 数据形态：Chroma Collection（底层是 SQLite + 向量索引）      │
  │ 每一条记录 = 向量 + 原文 + 元数据                            │
  └─────────────────────────────────────────────────────────────┘

  Chroma 中每条记录的结构：
  ┌──────────────────────────────────────────────────────────────┐
  │ id:         "员工手册.pdf_chunk_015"                          │
  │ embedding:  [0.023, -0.081, ..., 0.156]  (512个float)       │
  │ document:   "入职满1年的员工每年享受带薪年假5天..."            │
  │ metadata:   {{"source": "公司员工手册_v2024.pdf",              │
  │              "page": 23,                                     │
  │              "chunk_index": 15,                              │
  │              "char_count": 487}}                             │
  └──────────────────────────────────────────────────────────────┘

  📊 Chroma 数据库状态：
     Collection 名: demo_flow
     总条目数:      {store.count()}
     索引类型:      HNSW（高效近似最近邻搜索）
     距离度量:      余弦相似度
     存储位置:      {tmp_dir}

  ⚡ 关键数据变化：
  之前: 向量和文本分离（两个变量，需要手动对应）
  现在: 向量+原文+元数据一起存到 Chroma（一条龙管理，检索即得原文）
""")

    # ====================================================================
    # 第5步：检索验证 → 输入问题看结果
    # ====================================================================
    print_section("第5步：检索验证 — 模拟用户提问", "🔍")

    test_questions = [
        "公司年假怎么算？",
        "加班费怎么给？",
        "住房公积金交多少？",
    ]

    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │ 用户提问 → Embedding → Chroma检索 → 返回相关块              │
  └─────────────────────────────────────────────────────────────┘
""")

    for question in test_questions:
        print(f"\n  🙋 用户提问: '{question}'")
        print(f"  {'─'*50}")

        # 检索
        results = store.search(question, top_k=3)

        if results:
            for rank, result in enumerate(results, 1):
                # 相似度可视化
                score = result["score"]
                if score > 0.7:
                    icon = "🟢"
                elif score > 0.4:
                    icon = "🟡"
                else:
                    icon = "🔴"

                print(f"  {rank}. {icon} 相似度: {score:.4f}")
                print(f"     来源: {result['source']} 第{result['page']}页")
                print(f"     {result['content'][:100]}...")
        else:
            print(f"  ⚠️ 未找到相关结果（知识库中没有相关内容）")

    # ====================================================================
    # 总结
    # ====================================================================
    print_section("总结：完整数据流变", "📝")

    print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │                                                                 │
  │   PDF文件 (二进制, ~5万字)                                       │
  │     │                                                            │
  │     ▼ PyPDF2 提取                                                │
  │  纯文本 (1个字符串, {len(full_text):,} 字)                               │
  │     │                                                            │
  │     ▼ LangChain RecursiveCharacterTextSplitter                   │
  │  文本块 (List[str], {len(chunks)} 个 ~500字块)                           │
  │     │                                                            │
  │     ▼ BGE Embedding 模型                                         │
  │  向量 (List[List[float]], {len(chunks)} 个 × 512维)                     │
  │     │                                                            │
  │     ▼ Chroma.add()                                               │
  │  向量数据库 (持久化到磁盘, 支持语义检索)                          │
  │     │                                                            │
  │     ▼ 用户提问 → Embedding → Chroma.query() → Top-K块           │
  │  相关文档块 ({settings.TOP_K}个最相关的文本块)                                │
  │     │                                                            │
  │     ▼ 拼入 Prompt → 发给 DeepSeek（阶段2实现）                   │
  │  AI生成的答案                                                     │
  │                                                                 │
  ├─────────────────────────────────────────────────────────────────┤
  │                                                                 │
  │  🎯 每一步数据维度变化:                                          │
  │                                                                 │
  │  PDF二进制       → 不可搜索、不可理解                            │
  │  纯文本           → 可读但太大，无法精确检索                      │
  │  文本块           → 可检索但缺乏语义理解                          │
  │  向量             → 可按语义相似度搜索 ⭐ 质的飞跃                │
  │  Chroma存储       → 持久化 + 高效检索 + 返回原文                 │
  │                                                                 │
  │  💰 成本对比:                                                    │
  │  不用RAG: 每次提问发 {len(full_text):,} 字 ≈ ~{len(full_text)//2:,} tokens                     │
  │  用RAG:   每次提问发 {settings.TOP_K * 500:,} 字 ≈ ~{settings.TOP_K*250:,} tokens                        │
  │          上下文减少 {(1 - settings.TOP_K*500/len(full_text))*100:.0f}% 以上                            │
  │                                                                 │
  └─────────────────────────────────────────────────────────────────┘
""")

    # 清理临时文件
    import shutil
    try:
        shutil.rmtree(tmp_dir)
    except Exception:
        pass

    print("  🎉 完整流程演示结束！")
    print("  ")
    print("  你已经理解了 RAG 入库的完整数据流：")
    print("    PDF → 文本 → 分块 → Embedding → Chroma → 检索")
    print("  ")
    print("  下一阶段：检索问答管线")
    print("    问题向量化 → Chroma检索 → Prompt模板 → DeepSeek生成答案")


if __name__ == "__main__":
    demo_complete_flow()
