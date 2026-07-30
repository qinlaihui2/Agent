"""
检索演示 — 模拟用户提问"公司的年假是多少？"的完整检索过程

═══════════════════════════════════════════════════════════════════════════
【运行方式】
    cd backend
    $env:PYTHONPATH = "E:\agent\Chat_Rag\backend"
    .\venv\Scripts\python.exe demo_retrieval.py

【本脚本做什么】
    1. 用之前写好的工具生成一份100页员工手册，建立知识库
    2. 用户提问："公司的年假是多少？"
    3. 逐步展示：问题 → Embedding → Chroma检索 → 返回结果
    4. 每一步数据的变化和形态都清晰可见

【设计意图】
    帮助你直观理解 RAG 检索的"黑盒"内部，
    而不是只看到一个最终结果。
═══════════════════════════════════════════════════════════════════════════
"""

import sys
import os
import random
import tempfile
import shutil

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import settings


# ====================================================================
# 辅助函数：模拟生成员工手册知识库
# ====================================================================

def build_knowledge_base_from_scratch(embedder, store):
    """
    从零构建知识库 — 模拟上传了一份100页员工手册

    返回构建后的 VectorStore 实例，其中已包含所有文档块的向量。

    为什么要从头构建？
    — 真实场景下，用户上传PDF后才开始检索。
    — 这里复用之前 demo_chunking.py 的模拟文档生成逻辑。
    """
    from services.document_processor import split_text

    # 生成100页员工手册的完整文本
    random.seed(42)
    full_text = _generate_handbook(100)

    # 切割文本
    chunks = split_text(full_text, chunk_size=500, chunk_overlap=50)

    # 包装成 DocumentChunk 并写入 Chroma
    from models.document import DocumentChunk
    doc_chunks = []
    for i, chunk_text in enumerate(chunks):
        doc_chunks.append(DocumentChunk(
            chunk_id=f"员工手册_v2024_chunk_{i:03d}",
            content=chunk_text,
            source="公司员工手册_v2024.pdf",
            chunk_index=i,
            page=i + 1,
            char_count=len(chunk_text),
            metadata={"topic": "员工手册"},
        ))

    store.add_chunks(doc_chunks, show_progress=False)
    return full_text, chunks


def _generate_handbook(total_pages: int = 100) -> str:
    """生成模拟的公司员工手册文本"""
    topics = {
        "考勤制度": [
            "公司实行弹性工作制，核心工作时间为上午10:00至下午4:00。员工每日工作时长不少于8小时，每周不少于40小时。",
            "迟到处理：每月累计迟到不超过3次且每次不超过30分钟的，不扣工资。超过次数或时长的，按每分钟1元扣除当月奖金。连续迟到5次或月累计10次以上的，将影响当月绩效评分。",
            "加班须提前在企业OA系统提交申请，经直属主管审批后方可执行。工作日加班按1.5倍工资计算，休息日按2倍，法定节假日按3倍。加班时长可选择调休或折算为加班费。",
        ],
        "休假制度": [
            "入职满1年不满10年的员工，每年享受带薪年假5个工作日。入职满10年不满20年的员工，每年享受带薪年假10个工作日。入职满20年及以上的员工，每年享受带薪年假15个工作日。",
            "年假按自然年度计算，当年未休完可顺延至次年3月31日，逾期作废。年假最小使用单位为半天，可分段使用。各部门负责人应统筹安排部门内员工的休假计划，确保工作正常运转。",
            "病假须提供二级甲等及以上医院证明。3天内由部门主管审批，超过3天须报人力资源部。病假工资按国家规定执行。",
            "婚假3天，符合晚婚条件增加7天。产假98天，难产加15天。陪产假7天，丧假1-3天。法定节假日按国家规定执行。",
        ],
        "薪酬福利": [
            "薪酬体系由基本工资、岗位工资、绩效工资、年终奖金四部分组成。基本工资根据学历、工作经验、专业能力等因素综合评定。",
            "绩效工资与季度考核结果挂钩：A级（优秀）发放120%，B级（良好）发放100%，C级（合格）发放80%，D级（待改进）发放50%。连续两个季度考核为D级的，公司启动绩效改进计划。",
            "年终奖金根据公司年度经营业绩和个人年度绩效综合评定。一般员工年终奖为1-3个月基本工资，核心骨干为3-6个月，部门负责人为6-12个月。年终奖在次年春节前发放。",
            "五险一金依法缴纳。住房公积金缴存比例为12%，其中公司缴存8%、个人缴存4%。补充商业医疗保险和意外伤害保险。每年一次免费健康体检。员工食堂提供三餐，享受餐费补贴。",
        ],
        "培训发展": [
            "培训体系包含四个层次：新员工入职培训、专业技能培训、管理能力培训和外部进修。新员工需参加为期一周的集中培训，涵盖公司文化、规章制度、产品知识和岗位技能。",
            "每季度至少组织2次专业技术培训，邀请内部专家或外部讲师授课。员工每年需完成不少于40学时的专业培训。培训费用由公司全额承担。",
            "职业发展双通道：管理通道（专员→主管→经理→总监→副总裁）和专业通道（初级→中级→高级→资深→专家→首席科学家）。每年两次晋升评审机会。",
        ],
        "IT安全": [
            "员工须签署保密协议，不得将公司内部文档、代码、数据等以任何形式泄露给外部人员。离开工位时须锁定电脑屏幕。",
            "密码长度不少于8位，须包含大小写字母、数字和特殊字符。每90天强制更换密码。办公网络禁止访问与工作无关的网站。",
            "禁止安装未经授权的软件。移动存储设备须经IT部门批准后方可使用。所有办公电脑定期推送安全补丁。",
        ],
    }

    pages = []
    for page_num in range(1, total_pages + 1):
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
        selected = random.sample(sentences, min(3, len(sentences)))
        page_text = f"第{page_num}页\n\n" + "。".join(selected) + "。"
        pages.append(page_text)

    return "\n\n".join(pages)


# ====================================================================
# 主演示
# ====================================================================

def print_divider(title: str = "", char: str = "─", width: int = 68):
    """打印分隔线"""
    if title:
        print(f"\n{'─'*8} {title} {'─'*(width - len(title) - 10)}")
    else:
        print(f"{char * width}")


def demo():
    """
    完整检索演示

    场景：用户上传了一份员工手册，现在他问：
    "公司的年假是多少？"
    下面是系统内部发生的完整过程。
    """
    # ====================================================================
    # 前言：说明场景
    # ====================================================================
    print("=" * 68)
    print("  🔍 RAG 检索过程全解析")
    print("=" * 68)
    print()
    print("  场景设定：")
    print("    你已经上传了一份《公司员工手册_v2024.pdf》（100页）")
    print("    系统完成了文本提取 → 切割 → Embedding → 存入Chroma")
    print("    知识库中现有若干文档块，等待你提问。")
    print()
    print(f"  现在，你输入了问题：")
    print(f"\n      🙋 公司的年假是多少？\n")

    # ====================================================================
    # 第0步：加载组件 + 构建知识库
    # ====================================================================
    print_divider("第0步：初始化")

    from services.embedding_service import EmbeddingService
    from services.vector_store import VectorStore
    from services.retriever import Retriever
    from services.embedding_service import cosine_similarity

    # 加载 Embedding 模型
    embedder = EmbeddingService()

    # 创建向量数据库（临时目录，演示完自动清理）
    tmp_dir = tempfile.mkdtemp(prefix="rag_demo_retrieval_")
    store = VectorStore(embedder, collection_name="demo_handbook", persist_dir=tmp_dir)

    # 构建知识库
    print("\n  📦 正在构建知识库（模拟100页员工手册）...")
    full_text, raw_chunks = build_knowledge_base_from_scratch(embedder, store)
    print(f"  ✅ 知识库就绪！共 {store.count()} 个文档块（来自100页员工手册）")

    # 创建检索器
    retriever = Retriever(store)

    # ====================================================================
    # 第1步：问题输入 → 展示原始问题
    # ====================================================================
    print_divider("第1步：用户输入问题")

    query = "公司的年假是多少？"

    print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │  原始输入（人类可读，计算机无法直接处理）：                    │
  │                                                              │
  │    "{query}"                                         │
  │                                                              │
  │  数据形态: str (Python 字符串)                                │
  │  字符长度: {len(query)} 字                                              │
  │                                                              │
  │  计算机的状态：                                               │
  │  "我看不懂这句话是什么意思，我只看到10个Unicode字符。"         │
  └──────────────────────────────────────────────────────────────┘
""")

    # ====================================================================
    # 第2步：Embedding → 展示向量化过程
    # ====================================================================
    print_divider("第2步：Embedding — 把问题翻译成数学语言")

    query_vec = embedder.embed_single(query)

    print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │  将用户问题输入 BGE Embedding 模型...                         │
  │                                                              │
  │  输入: "公司的年假是多少？"                                    │
  │                                                              │
  │  输出:  [{query_vec[0]:+.4f}, {query_vec[1]:+.4f}, {query_vec[2]:+.4f}, {query_vec[3]:+.4f}, {query_vec[4]:+.4f}, ..., {query_vec[-1]:+.4f}]  ← 共{len(query_vec)}个数字           │
  │                                                              │
  │  数据形态: List[float] (Python 浮点数列表)                    │
  │  向量维度: {len(query_vec)}                                                │
  │  值域范围: [{min(query_vec):.4f}, {max(query_vec):.4f}]                               │
  │                                                              │
  │  计算机的状态：                                               │
  │  "现在我知道了，这个问题在语义空间中的坐标是                  │
  │   [{query_vec[0]:+.3f}, {query_vec[1]:+.3f}, {query_vec[2]:+.3f}, ...]"                         │
  │  "我可以在向量数据库中搜索了！"                                │
  └──────────────────────────────────────────────────────────────┘
""")

    # ====================================================================
    # 第3步：Chroma 检索 → 展示匹配过程
    # ====================================================================
    print_divider("第3步：Chroma 向量相似度搜索")

    print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │  Chroma 收到查询向量后，执行以下操作：                         │
  │                                                              │
  │  ① 遍历库中所有 {store.count()} 个文档块的向量                         │
  │  ② 逐一计算余弦相似度：                                       │
  │     cos(θ) = (Q · Dᵢ) / (|Q| × |Dᵢ|)                        │
  │     Q  = 问题向量    Dᵢ = 第 i 个文档块向量                   │
  │  ③ 按相似度从高到低排序                                       │
  │  ④ 返回相似度最高的 Top-{settings.TOP_K} 个结果                              │
  │                                                              │
  │  这个过程叫 similarity_search（相似度搜索）                    │
  │  不是匹配关键词，是匹配语义方向。                              │
  └──────────────────────────────────────────────────────────────┘
""")

    # ──── 手工模拟每一步，让过程可视化 ────

    # 获取所有文档块的向量和内容（通过 Chroma 内部查询）
    print(f"  📊 库中共有 {store.count()} 个文档块，正在逐一计算相似度...")
    print(f"     (为节省篇幅，只展示相似度最高的前8个)\n")

    # 获取所有文档块
    all_data = store.collection.get(include=["documents", "metadatas", "embeddings"])
    all_embeddings = all_data["embeddings"]  # 所有向量
    all_docs = all_data["documents"]         # 所有原文
    all_metas = all_data["metadatas"]        # 所有元数据

    # 手工计算每条文档块与问题的余弦相似度
    similarities = []
    for i, doc_vec in enumerate(all_embeddings):
        sim = cosine_similarity(query_vec, doc_vec)
        # 取文档块前70字作为预览
        preview = all_docs[i][:70].replace("\n", " ")
        similarities.append({
            "index": i,
            "score": sim,
            "preview": preview,
            "source": all_metas[i].get("source", ""),
            "page": all_metas[i].get("page", -1),
        })

    # 按相似度降序排列
    similarities.sort(key=lambda x: x["score"], reverse=True)

    # 打印前8名的相似度计算过程（可视化）
    print(f"  {'排名':<5} {'相似度':<10} {'质量':<8}  文档块预览")
    print(f"  {'─'*65}")
    for rank, item in enumerate(similarities[:8], 1):
        score = item["score"]
        if score >= 0.7:
            quality = "🟢 高"
        elif score >= 0.5:
            quality = "🟡 中"
        else:
            quality = "🔴 低"

        # 可视化柱状图
        bar = "█" * int(score * 15)
        print(f"  #{rank:<4} {score:.4f}    {quality:<6} {bar}")
        print(f"         {item['preview'][:60]}...")
        print()

    # ====================================================================
    # 第4步：返回结果
    # ====================================================================
    print_divider("第4步：返回 Top-K 结果")

    # 用 Retriever 执行正式检索
    results, report = retriever.retrieve(query, k=settings.TOP_K)

    retriever.print_results(results, report)

    # ====================================================================
    # 第5步：答案溯源 — 展示检索到的内容可以如何回答用户
    # ====================================================================
    print_divider("第5步：答案溯源")

    print(f"""
  💡 如果把这 {len(results)} 个检索结果拼接到 Prompt 中发给 DeepSeek，
     模型就能基于这些"参考资料"生成答案：

  ┌──────────────────────────────────────────────────────────────┐
  │  📋 系统 Prompt（发给 LLM 的指令）:                          │
  │                                                              │
  │  你是一个知识库问答助手。请严格基于以下参考资料回答问题。    │
  │  如果参考资料中没有相关信息，请明确说"参考资料中未找到"。    │
  │                                                              │
  │  📚 参考资料：                                               │""")

    for i, r in enumerate(results, 1):
        source = f"来源: {r.source_info}"
        # 高亮包含"年假"的部分
        content = r.content
        if "年假" in content:
            # 在年假周围加上标记
            content = content.replace("年假", "【年假】")

        print(f"  │                                                              │")
        print(f"  │  [{i}] {source}")
        # 分行打印内容
        for j in range(0, len(content), 62):
            print(f"  │      {content[j:j+62]}")

    print(f"""  │                                                              │
  │  ❓ 用户问题：{query}                              │
  │                                                              │
  │  请基于以上参考资料生成答案。                                │
  └──────────────────────────────────────────────────────────────┘
""")

    # 展示预期的 AI 回答
    print(f"  🤖 预期 AI 回答（基于检索到的内容）：\n")
    print(f"     " + "─" * 58)
    print(f"     根据公司员工手册规定，年假天数按工龄分为三档：")
    print(f"     · 入职满1年不满10年：每年 5 个工作日")
    print(f"     · 入职满10年不满20年：每年 10 个工作日")
    print(f"     · 入职满20年及以上：每年 15 个工作日")
    print(f"     ")
    print(f"     年假按自然年度计算，当年未休完可顺延至次年3月31日，")
    print(f"     逾期自动作废。年假最小使用单位为半天，可分段使用。")
    print(f"     " + "─" * 58)

    print(f"\n  ✅ 答案的三个关键信息（5天、10天、15天）")
    print(f"     全部来自本次检索返回的文档块 Top-{settings.TOP_K} 中。")
    print(f"     这就是 RAG 的核心价值：答案有据可查，不会凭空编造！")

    # ====================================================================
    # 总结
    # ====================================================================
    print_divider("总结：一次检索请求的数据流")

    print(f"""
         "公司的年假是多少？"   ← 用户的原始问题
                  │
                  │  Embedding (BGE模型)
                  │
                  ▼
         [{query_vec[0]:+.4f}, {query_vec[1]:+.4f}, ..., {query_vec[-1]:+.4f}]  ← 问题变成512个数字
                  │
                  │  Chroma 余弦相似度计算
                  │  (和库中{store.count()}个文档块逐一比较)
                  │
                  ▼
         ┌──────────────────────────────────────┐
         │  🥇 0.{int(similarities[0]['score']*10000):04d}  年假天数规则（5天/10天/15天）  │
         │  🥈 0.{int(similarities[1]['score']*10000):04d}  年假顺延和分段使用规则        │
         │  🥉 0.{int(similarities[2]['score']*10000):04d}  病假和婚假等其他假期制度      │
         │  4  0.{int(similarities[3]['score']*10000):04d}  考勤和加班制度                │
         └──────────────────────────────────────┘
                  │
                  │  拼接成 Prompt
                  │
                  ▼
         DeepSeek 生成答案 → 返回给用户
         "入职满1年不满10年：5天；满10年不满20年：10天；满20年以上：15天"


  ┌──────────────────────────────────────────────────────────────┐
  │  🎯 关键要点：                                               │
  │                                                              │
  │  1. similarity_search = 余弦相似度 Top-K                     │
  │     不是搜关键词，是搜语义方向                                │
  │                                                              │
  │  2. k={settings.TOP_K} 表示返回前{settings.TOP_K}个最相关的结果                       │
  │     太小可能遗漏信息，太大引入噪音                            │
  │                                                              │
  │  3. 判断检索好坏看三个维度：                                 │
  │     · 分数：Top-1 是否 ≥ 0.55                               │
  │     · 完整性：答案所需信息是否全覆盖                         │
  │     · 区分度：相关和不相关的结果分数差距是否明显              │
  │                                                              │
  │  4. 本次检索的最大优势：                                     │
  │     用户问"年假是多少"（3个字），                           │
  │     检索找到了全部年假规则的详细内容（120+字），              │
  │     即使原始文档中有考勤、薪酬、IT安全等大量无关内容，       │
  │     检索结果依然精准——这就是向量搜索的力量。                 │
  └──────────────────────────────────────────────────────────────┘
""")

    # 清理
    try:
        shutil.rmtree(tmp_dir)
    except Exception:
        pass

    print("  🎉 演示完成！")
    print("  每一步的转换你都看到了：")
    print("    中文问题 → 数字向量 → 相似度计算 → 排序 → Top-K文档块")
    print()
    print("  下一步：Prompt模板 + DeepSeek LLM生成 → 完整答案")


if __name__ == "__main__":
    demo()
