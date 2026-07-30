"""
RAG 完整端到端问答演示

═══════════════════════════════════════════════════════════════════════════
【运行方式】
    cd backend
    $env:PYTHONPATH = "E:\agent\Chat_Rag\backend"
    .\venv\Scripts\python.exe demo_rag_qa.py

【前置条件】
    需要在 backend/.env 中配置真实的 DeepSeek API Key：
    DEEPSEEK_API_KEY=sk-xxxxxxxxxxxxxxxx

    获取地址：https://platform.deepseek.com/api_keys

【本脚本做什么】
    一个完整的 RAG 问答案例：
    1. 构建知识库（100页员工手册）
    2. 用户提问："公司年假怎么算？"
    3. 检索相关内容
    4. 展示完整的 Prompt（逐部分标注作用）
    5. 调用 DeepSeek 生成答案
    6. 对比"有RAG"和"没有RAG"的区别

【额外问题】
    还会额外测试几个问题，展示不同场景：
    - 知识库中有答案的问题
    - 知识库中没有答案的问题（验证防幻觉）
═══════════════════════════════════════════════════════════════════════════
"""

import sys
import os
import random
import tempfile
import shutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ====================================================================
# 辅助函数：构建测试知识库
# ====================================================================

def build_test_knowledge_base(embedder, store):
    """构建模拟的100页员工手册知识库"""
    from services.document_processor import split_text
    from models.document import DocumentChunk

    random.seed(42)
    full_text = _generate_handbook(100)
    chunks = split_text(full_text, chunk_size=500, chunk_overlap=50)

    doc_chunks = []
    for i, chunk_text in enumerate(chunks):
        doc_chunks.append(DocumentChunk(
            chunk_id=f"员工手册_chunk_{i:03d}",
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
    """生成模拟员工手册"""
    topics = {
        "考勤制度": [
            "公司实行弹性工作制，核心工作时间为上午10:00至下午4:00。员工每日工作时长不少于8小时，每周不少于40小时。",
            "迟到处理：每月累计迟到不超过3次且每次不超过30分钟的，不扣工资。超过次数或时长的，按每分钟1元扣除当月奖金。连续迟到5次或月累计10次以上的，将影响当月绩效评分。",
            "加班须提前在企业OA系统提交申请，经直属主管审批后方可执行。工作日加班按1.5倍工资计算，休息日按2倍，法定节假日按3倍。加班时长可选择调休或折算为加班费。",
        ],
        "休假制度": [
            "入职满1年不满10年的员工，每年享受带薪年假5个工作日。入职满10年不满20年的员工，每年享受带薪年假10个工作日。入职满20年及以上的员工，每年享受带薪年假15个工作日。",
            "年假按自然年度计算，当年未休完可顺延至次年3月31日，逾期作废。年假最小使用单位为半天，可分段使用。各部门负责人应统筹安排部门内员工的休假计划。",
            "病假须提供二级甲等及以上医院证明。3天内由部门主管审批，超过3天须报人力资源部。病假期间工资按国家相关规定执行。",
            "婚假3天，符合晚婚条件增加7天。产假98天，难产加15天。陪产假7天，丧假1-3天。法定节假日按国家规定执行。",
        ],
        "薪酬福利": [
            "薪酬体系由基本工资、岗位工资、绩效工资、年终奖金四部分组成。基本工资根据学历、工作经验、专业能力综合评定。",
            "绩效工资与季度考核挂钩：A级（优秀）发放绩效工资的120%，B级（良好）发放100%，C级（合格）发放80%，D级（待改进）发放50%。连续两个季度D级的启动绩效改进计划。",
            "年终奖金根据公司年度经营业绩和个人年度绩效综合评定。一般员工年终奖为1-3个月基本工资，核心骨干为3-6个月，部门负责人为6-12个月。年终奖在次年春节前发放。",
            "五险一金依法缴纳。住房公积金缴存比例为12%，其中公司缴存8%、个人缴存4%。另有补充商业医疗保险和意外伤害保险。每年一次免费健康体检。",
        ],
        "培训发展": [
            "培训体系包含四个层次：新员工入职培训、专业技能培训、管理能力培训和外部进修。新员工需参加为期一周的集中培训。",
            "每季度至少组织2次专业技术培训。员工每年需完成不少于40学时的专业培训，费用由公司全额承担。",
            "职业发展双通道：管理通道（专员→主管→经理→总监→副总裁）和专业通道（初级→中级→高级→资深→专家→首席科学家）。每年两次晋升评审。",
        ],
        "IT安全": [
            "员工须签署保密协议。离开工位须锁定屏幕。密码不少于8位，须包含大小写字母、数字和特殊字符，每90天强制更换。",
            "办公网络禁止访问与工作无关的网站。禁止安装未经授权的软件。移动存储设备须经IT部门批准后使用。",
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

def print_phase_header(num: int, title: str):
    """打印阶段标题"""
    print(f"\n{'='*68}")
    print(f"  阶段{num}：{title}")
    print(f"{'='*68}")


def demo():
    # ──────────────── 开场 ────────────────
    print("=" * 68)
    print("  🚀 RAG 完整端到端问答演示")
    print("  从用户提问到 AI 生成答案的全过程")
    print("=" * 68)

    # ──────────────── 阶段0：初始化 ────────────────
    print_phase_header(0, "系统初始化")

    from services.embedding_service import EmbeddingService
    from services.vector_store import VectorStore
    from services.retriever import Retriever
    from services.llm_service import LLMService, explain_prompt

    embedder = EmbeddingService()

    tmp_dir = tempfile.mkdtemp(prefix="rag_qa_demo_")
    store = VectorStore(embedder, collection_name="qa_demo", persist_dir=tmp_dir)
    retriever = Retriever(store)

    print("  正在构建知识库（100页员工手册）...")
    build_test_knowledge_base(embedder, store)
    print(f"  ✅ 知识库就绪：{store.count()} 个文档块\n")

    # ──────────────── 阶段1：用户提问 + 检索 ────────────────
    print_phase_header(1, "用户提问 & 语义检索")

    question = "公司年假怎么算？"

    print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │  🙋 用户问题：                                               │
  │                                                             │
  │     "{question}"                                  │
  │                                                             │
  │  这 8 个字将被向量化，在知识库的 {store.count()} 个文档块中进行语义搜索。   │
  └─────────────────────────────────────────────────────────────┘
""")

    results, report = retriever.retrieve(question, k=4)
    retriever.print_results(results, report)

    # ──────────────── 阶段2：Prompt 构建 ────────────────
    print_phase_header(2, "构建 Prompt（连接检索结果和大模型的关键桥梁）")

    print("""
  Prompt 是 RAG 系统中最重要、也最容易被忽视的部分。
  它由5个部分组成，每一部分都有明确的职责：

  ┌─────────────────────────────────────────────────────────────┐
  │  📋 Prompt 结构（System Message）                            │
  │                                                             │
  │  ┌─────────────────────────────────────────────────────┐    │
  │  │ ① 角色设定                                          │    │
  │  │   "你是一个专业的知识库问答助手"                     │    │
  │  │   作用：锁定模型的行为模式                           │    │
  │  └─────────────────────────────────────────────────────┘    │
  │  ┌─────────────────────────────────────────────────────┐    │
  │  │ ② 核心规则（最重要的部分！）                         │    │
  │  │   · 只基于参考资料回答                               │    │
  │  │   · 不要编造                                        │    │
  │  │   · 引用来源                                        │    │
  │  │   作用：防止幻觉，保证答案可溯源                     │    │
  │  └─────────────────────────────────────────────────────┘    │
  │  ┌─────────────────────────────────────────────────────┐    │
  │  │ ③ 参考资料（RAG 的核心！）                          │    │
  │  │   从 Chroma 检索到的文档块原文                       │    │
  │  │   作用：模型的"开卷资料"，它只能从这里找答案         │    │
  │  └─────────────────────────────────────────────────────┘    │
  │  ┌─────────────────────────────────────────────────────┐    │
  │  │ ④ 用户问题                                          │    │
  │  │   用户原始输入，原样保留                              │    │
  │  │   作用：告诉模型要回答什么                            │    │
  │  └─────────────────────────────────────────────────────┘    │
  │  ┌─────────────────────────────────────────────────────┐    │
  │  │ ⑤ 回答要求                                          │    │
  │  │   格式、语言、质量要求                                │    │
  │  │   作用：规范输出格式，保证一致性                      │    │
  │  └─────────────────────────────────────────────────────┘    │
  └─────────────────────────────────────────────────────────────┘
""")

    # 展示实际 Prompt
    explanation = explain_prompt(question, results)
    print(explanation)

    # ──────────────── 阶段3：调用 DeepSeek ────────────────
    print_phase_header(3, "调用 DeepSeek API 生成答案")

    print("\n  ⏳ 正在将 Prompt 发送给 DeepSeek...")
    print(f"     模型: deepseek-chat")
    print(f"     参考资料块数: {len(results)}")
    print(f"     参考资料总字数: {sum(len(r.content) for r in results)} 字")
    print()

    llm = LLMService()

    if llm.client is None:
        print("=" * 68)
        print()
        print("  ⚠️  未配置 DeepSeek API Key，无法进行真实 API 调用。")
        print()
        print("  配置步骤：")
        print("  1. 访问 https://platform.deepseek.com/api_keys")
        print("  2. 注册/登录，创建一个 API Key")
        print("  3. 打开 backend/.env 文件")
        print("  4. 将 DEEPSEEK_API_KEY=your_api_key_here")
        print("     改为 DEEPSEEK_API_KEY=sk-你的真实key")
        print("  5. 重新运行本脚本")
        print()
        print("  （首次注册通常有免费额度，够做大量测试）")
        print()
        print("=" * 68)
        print()
        print("  以下是模拟回答（基于检索结果手动拼接，不经过LLM）：")
        print()
        _print_simulated_answer(question, results)
    else:
        # 真实调用
        answer = llm.generate_answer(question, results)

        print(f"\n{'='*68}")
        print(f"  🤖 DeepSeek 回答：")
        print(f"{'='*68}")
        for line in answer.split("\n"):
            print(f"  {line}")
        print(f"{'='*68}")

    # ──────────────── 阶段4：对比 RAG vs 无RAG ────────────────
    print_phase_header(4, "对比实验：有RAG vs 没有RAG")

    # 无RAG：直接问 DeepSeek
    if llm.client is not None:
        print("\n  🔬 实验：把同一个问题直接发给 DeepSeek（不带任何参考资料）\n")

        try:
            from openai import OpenAI
            client = OpenAI(
                api_key=settings.DEEPSEEK_API_KEY,
                base_url=settings.DEEPSEEK_BASE_URL,
            )
            direct_response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[{
                    "role": "user",
                    "content": f"请回答以下问题：{question}"
                }],
                temperature=0.1,
                max_tokens=1024,
            )
            direct_answer = direct_response.choices[0].message.content

            print(f"  ┌─ 没有 RAG（直接问模型）────────────────────────────┐")
            for line in direct_answer.split("\n")[:10]:
                print(f"  │ {line}")
            print(f"  └────────────────────────────────────────────────────┘")
            print(f"  ⚠️ 注意：模型给出的是'常识性回答'，不是你公司的实际规定！")
            print(f"     它不知道你的员工手册写了什么——这就是幻觉风险。")

            print(f"\n  ┌─ 有 RAG（先检索手册再回答）─────────────────────┐")
            rag_lines = answer.split("\n")[:10]
            for line in rag_lines:
                print(f"  │ {line}")
            print(f"  └────────────────────────────────────────────────────┘")
            print(f"  ✅ 基于检索结果回答，每条规则都来自员工手册原文。")

            print(f"\n  📊 对比总结：")
            print(f"  {'─'*55}")
            print(f"  | {'':<20} | {'无RAG':<12} | {'有RAG':<12} |")
            print(f"  |{'-'*22}|{'-'*14}|{'-'*14}|")
            print(f"  | {'答案准确性':<18} | {'依赖常识':<12} | {'有据可查':<12} |")
            print(f"  | {'是否幻觉':<18} | {'可能编造':<12} | {'不会编造':<12} |")
            print(f"  | {'来源可溯':<18} | {'无法溯源':<12} | {'标注页码':<12} |")
            print(f"  | {'输入tokens':<18} | {'~30':<12} | {'~{}{}'.format(*divmod(rag_usage_hint := sum(len(r.content)//2 for r in results), 1)):<12} |")

            # 计算成本
            if 'direct_response' in dir() and direct_response.usage:
                print(f"  | {'API成本':<18} | {'~¥0.00003':<12} | {'~¥0.{}{}'.format(*divmod(int(report.total_candidates * 500 / 2 / 1000000 * 1 * 10000), 10000)):<12} |")
        except Exception as e:
            print(f"  对比实验失败：{e}")
    else:
        print("\n  (需要配置 API Key 才能运行对比实验)")
        _print_comparison_table()

    # ──────────────── 阶段5：额外测试 ────────────────
    if llm.client is not None:
        print_phase_header(5, "额外测试：知识库中没有答案的问题")

        # 问一个知识库中没有答案的问题
        out_of_scope = "公司附近有什么好吃的餐厅？"

        print(f"\n  🙋 用户提问：\"{out_of_scope}\"\n")
        print("  这个问题和员工手册完全无关——用来验证模型的'防幻觉'能力。")

        results2, _ = retriever.retrieve(out_of_scope, k=3)
        print(f"\n  检索结果：")
        for r in results2:
            print(f"    相似度 {r.score:.4f} | {r.preview[:50]}...")

        print(f"\n  🤖 DeepSeek 回答：")
        answer2 = llm.generate_answer(out_of_scope, results2)
        for line in answer2.split("\n"):
            print(f"  {line}")

        print(f"\n  ✅ 期望行为：模型应该回复'未找到相关信息'，而不是编造一个餐厅推荐。")

    # ──────────────── 清理 & 总结 ────────────────
    try:
        shutil.rmtree(tmp_dir)
    except Exception:
        pass

    print(f"\n\n{'='*68}")
    print(f"  🎉 演示完成！")
    print(f"{'='*68}")
    print(f"""
  你现在了解了 RAG 问答的完整链路：

    用户问题 → Embedding → Chroma检索 → 构建Prompt → DeepSeek生成 → 答案

  每个环节的职责：
    · Retriever：找到相关文档块（"图书馆管理员"）
    · Prompt：把资料和问题组装成指令（"出题老师"）
    · LLM：基于资料写出流畅答案（"答题学生"）

  关键认知：
    · 大模型不是知识库——它只负责"写作"
    · Prompt 的质量决定了答案的质量
    · RAG = 检索 + 生成，两部分缺一不可
""")


def _print_simulated_answer(question: str, results):
    """展示模拟回答（当没有 API Key 时）"""
    print(f"  ┌──────────────────────────────────────────────────────┐")
    print(f"  │  模拟回答（未经过 LLM，直接拼接检索结果）：           │")
    print(f"  └──────────────────────────────────────────────────────┘")
    print()
    print(f"  根据公司员工手册_v2024.pdf中的规定：")
    print()
    for r in results:
        if "年假" in r.content:
            # 提取包含"年假"的句子
            for sentence in r.content.replace("。", "。\n").split("\n"):
                if "年假" in sentence:
                    print(f"  · {sentence.strip()}")
    print()
    print(f"  （以上信息来自检索结果，未经 LLM 加工）")


def _print_comparison_table():
    """打印对比表（无 API Key 时）"""
    print(f"""
  ┌──────────────────────────────────────────────────────────────┐
  │  对比维度        │  没有 RAG            │  有 RAG             │
  ├──────────────────────────────────────────────────────────────┤
  │  信息来源        │  训练数据（可能过时） │  你的文档（实时）    │
  │  答案准确性      │  常识推测            │  文档原文            │
  │  幻觉风险        │  高（会编造数据）    │  低（严格受限）      │
  │  可溯源性        │  无法溯源            │  标注页码和来源      │
  │  私有知识        │  完全不知道          │  完美掌握            │
  │  上下文大小      │  仅问题（几十字）    │  问题+资料（几千字）  │
  └──────────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    demo()
