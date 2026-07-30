"""
文本切割演示脚本 — 模拟100页PDF切割前后对比

═══════════════════════════════════════════════════════════════════════════
【运行方式】
    cd backend
    .\venv\Scripts\python.exe demo_chunking.py

【本脚本做了什么】
    1. 模拟生成一份"100页员工手册"的文本内容（约5万字）
    2. 展示切割前：原始文本有多大，结构是什么样的
    3. 执行切割：分别用不同 chunk_size 做对比
    4. 展示切割后：生成了多少块，每块长什么样
    5. 重点展示 overlap（重叠）是如何保护边界信息的
═══════════════════════════════════════════════════════════════════════════
"""

import sys
import os

# 确保能导入同目录下的模块
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ========== 模拟数据生成 ==========
# 这里不依赖真实PDF，直接用代码模拟一份100页的"员工手册"

import random
from typing import List


def generate_page_content(page_num: int) -> str:
    """
    为第 page_num 页生成内容

    模拟真实的员工手册：不同章节有不同的主题内容。
    每页大约 500~600 字（模拟真实PDF的一页内容量）。
    """
    # 每一页的内容模板，模拟员工手册的不同章节
    sections = {
        # 第1-10页：公司简介与企业文化
        "company_intro": [
            f"第{page_num}页 第一章 公司简介",
            f"本公司成立于2010年，总部位于上海市浦东新区张江高科技园区。经过十余年的发展，"
            f"公司已从最初的10人创业团队成长为拥有超过2000名员工的行业领军企业。公司秉承"
            f"'创新驱动、科技赋能'的发展理念，致力于为客户提供卓越的产品和服务。",
            f"公司在全国设有北京、广州、成都、武汉四个分公司，并在硅谷和新加坡设有海外研发中心。"
            f"我们的业务覆盖金融科技、人工智能、云计算三大核心领域，服务客户超过500家。",
            f"公司先后获得国家高新技术企业认定、CMMI5级认证、ISO27001信息安全认证等多项权威资质。"
            f"2023年公司营收突破50亿元，连续三年保持30%以上的增长率。",
        ],
        # 第11-25页：考勤与休假制度（重点章节——检索的高频区域）
        "attendance": [
            f"第{page_num}页 第二章 考勤与休假制度",
            f"公司实行弹性工作制，核心工作时间为上午10:00至下午4:00。员工每日工作时长不少于8小时，"
            f"每周工作时长不少于40小时。员工可通过企业微信或钉钉进行每日打卡签到。",
            f"迟到处理规则：每月累计迟到不超过3次且每次不超过30分钟的，不扣工资。每月迟到超过3次"
            f"或单次超过30分钟的，超出部分按每分钟1元扣除。连续迟到5次或月累计10次以上的，"
            f"将影响当月绩效评分。",
            f"加班管理：因项目需要加班的，须提前在企业OA系统提交加班申请，经直属主管审批后方可执行。"
            f"工作日加班按1.5倍工资计算，休息日加班按2倍工资计算，法定节假日加班按3倍工资计算。"
            f"加班时长可选择调休或折算为加班费。",
            f"年假制度——这是全文的重点内容之一。员工入职满1年不满10年的，每年享受带薪年假5个工作日。"
            f"员工入职满10年不满20年的，每年享受带薪年假10个工作日。员工入职满20年及以上的，"
            f"每年享受带薪年假15个工作日。年假按自然年度计算，当年度未休完的年假可顺延至次年3月31日，"
            f"逾期未休的视为自动放弃，公司不予补偿。",
            f"病假管理：员工因病需要休假的，须提供二级甲等及以上医院出具的病假证明。病假在3天以内的，"
            f"由部门主管审批；病假超过3天的，须报人力资源部审批。病假期间工资按国家相关规定执行。",
            f"婚假、产假、陪产假、丧假等法定假期按照国家及上海市最新规定执行。婚假为3天，"
            f"符合晚婚条件的可增加7天。产假为98天，难产的增加15天，多胞胎的每多一个婴儿增加15天。",
        ],
        # 第26-40页：薪酬福利
        "salary": [
            f"第{page_num}页 第三章 薪酬与福利",
            f"公司实行具有市场竞争力的薪酬体系，由基本工资、岗位工资、绩效工资、年终奖金四部分组成。"
            f"基本工资根据员工的学历、工作经验、专业能力等因素综合评定。",
            f"绩效工资与季度考核结果挂钩：考核结果为A级（优秀）的发放绩效工资的120%，B级（良好）的"
            f"发放100%，C级（合格）的发放80%，D级（待改进）的发放50%。连续两个季度考核为D级的，"
            f"公司将启动绩效改进计划。",
            f"年终奖金根据公司年度经营业绩和个人年度绩效综合评定。一般员工年终奖为1-3个月基本工资，"
            f"核心骨干为3-6个月，部门负责人为6-12个月。年终奖在次年春节前发放。",
            f"五险一金：公司依法为员工缴纳养老保险、医疗保险、失业保险、工伤保险、生育保险和住房公积金。"
            f"住房公积金缴存比例为12%，其中公司缴存8%、个人缴存4%。",
            f"补充福利：公司为全体员工购买补充商业医疗保险和意外伤害保险。每年组织一次免费健康体检。"
            f"公司设有员工食堂，提供早中晚三餐，员工可享受餐费补贴。公司提供免费班车服务。",
            f"股权激励：公司设有员工持股计划，对工作满3年且绩效表现优秀的核心员工，经董事会审批后"
            f"可参与股权激励。每年度根据公司估值和个人贡献确定授予额度。",
        ],
        # 第41-55页：培训与发展
        "training": [
            f"第{page_num}页 第四章 培训与职业发展",
            f"公司建立了完善的培训体系，包括新员工入职培训、专业技能培训、管理能力培训和外部进修四个层次。"
            f"新员工入职后需参加为期一周的集中培训，内容涵盖公司文化、规章制度、产品知识和岗位技能。",
            f"专业培训：公司每季度组织至少2次专业技术培训，邀请内部专家或外部讲师授课。员工每年需完成"
            f"不少于40学时的专业培训。培训费用由公司全额承担。",
            f"职业发展双通道：公司实行管理通道和专业通道并行的职业发展体系。管理通道为：专员→主管→"
            f"经理→总监→副总裁；专业通道为：初级工程师→中级工程师→高级工程师→资深工程师→专家→首席科学家。",
        ],
        # 第56-70页：绩效考核
        "performance": [
            f"第{page_num}页 第五章 绩效考核",
            f"公司实行360度绩效考核体系，考核周期为季度考核+年度综合评定。考核内容涵盖工作业绩、"
            f"专业能力、团队协作、创新贡献四个维度，各占25%的权重。",
            f"考核流程：员工自评→同事互评→直属主管评价→部门负责人审核→人力资源部复核。"
            f"每季度末最后一周为考核周，考核结果在下一季度首月10日前公布。",
            f"绩效面谈：每次考核完成后，直属主管须在一周内与员工进行一对一面谈，反馈考核结果，"
            f"明确改进方向，制定下一阶段的绩效目标。面谈记录须双方签字确认后存档。",
        ],
        # 第71-85页：行政与IT
        "admin": [
            f"第{page_num}页 第六章 行政管理与IT规范",
            f"办公用品申领：员工可通过OA系统在线申请办公用品，经部门主管审批后由行政部统一发放。"
            f"月度个人申领额度不超过500元，超出部分需单独说明。",
            f"会议室使用：公司所有会议室通过Outlook日历系统进行预约管理，提前1天预约，"
            f"每次预约时长不超过3小时。如需延长，须在前一预约结束后重新预约。",
            f"信息安全：员工须签署保密协议，不得将公司内部文档、代码、数据等以任何形式泄露给外部人员。"
            f"离开工位时须锁定电脑屏幕，密码长度不少于8位且须包含大小写字母、数字和特殊字符。",
        ],
        # 第86-95页：合规与安全
        "compliance": [
            f"第{page_num}页 第七章 合规与安全生产",
            f"反腐败政策：公司严格遵守国家反腐败法律法规，严禁任何形式的商业贿赂和利益输送。"
            f"员工不得接受供应商或合作伙伴价值超过200元的礼品或宴请。违反者将面临纪律处分直至解除劳动合同。",
            f"安全生产：公司定期开展消防安全培训和应急疏散演练。各部门须指定安全责任人，"
            f"每月进行安全隐患排查。发生安全事故须在30分钟内上报公司安全管理委员会。",
        ],
        # 第96-100页：附则
        "appendix": [
            f"第{page_num}页 第八章 附则",
            f"本手册的解释权归公司人力资源部所有。本手册自发布之日起生效，此前发布的版本同时废止。"
            f"手册内容如与国家法律法规相冲突的，以国家法律法规为准。",
            f"手册修订：人力资源部每年对员工手册进行一次全面审查和修订，修订稿经职工代表大会审议通过后"
            f"发布实施。重大修订须经董事会审批。员工可通过OA系统查阅最新版员工手册。",
        ],
    }

    # 根据页码决定属于哪一章
    if page_num <= 10:
        key = "company_intro"
    elif page_num <= 25:
        key = "attendance"
    elif page_num <= 40:
        key = "salary"
    elif page_num <= 55:
        key = "training"
    elif page_num <= 70:
        key = "performance"
    elif page_num <= 85:
        key = "admin"
    elif page_num <= 95:
        key = "compliance"
    else:
        key = "appendix"

    # 从章节中随机组合内容，模拟每页的多样性
    lines = sections[key]
    # 每页取3-5行，凑够约500-600字
    page_text = ""
    available_lines = [l for l in lines if l.startswith(f"第{page_num}页") or not l.startswith("第")]
    # 简单处理：每页选3-5个段落
    paragraph_pool = [l for l in lines if not l.startswith("第")]

    # 第一行是章节标题
    title_line = [l for l in lines if l.startswith(f"第{page_num}页") or ("第" in l and "章" in l)]
    if not title_line:
        title_line = [f"第{page_num}页"]

    content_lines = random.sample(paragraph_pool, min(4, len(paragraph_pool)))
    # 加上一点随机变化让每页不完全一样
    random.shuffle(content_lines)

    page_text = title_line[0] + "\n\n" + " ".join(content_lines)

    return page_text


def generate_full_document(total_pages: int = 100) -> str:
    """
    生成模拟的完整100页员工手册

    Args:
        total_pages: 总页数，默认100

    Returns:
        完整的文档文本（所有页面拼接在一起）
    """
    all_pages: List[str] = []

    for page_num in range(1, total_pages + 1):
        page_text = generate_page_content(page_num)
        all_pages.append(page_text)

    # 用 \n\n 连接所有页面，模拟 PDF 提取后的完整文本
    full_text = "\n\n".join(all_pages)
    return full_text


# ========== 切割对比分析 ==========

def analyze_chunking(full_text: str, chunk_size: int, chunk_overlap: int, label: str):
    """
    对一个文本执行切割，并打印详细的分析报告

    Args:
        full_text: 要切割的原始文本
        chunk_size: 块大小
        chunk_overlap: 重叠大小
        label: 对比标签（用于输出区分）
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", "。", "！", "？", "，", ".", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    chunks = text_splitter.split_text(full_text)

    # 计算统计信息
    chunk_sizes = [len(c) for c in chunks]
    avg_size = sum(chunk_sizes) / len(chunks) if chunks else 0
    min_size = min(chunk_sizes) if chunks else 0
    max_size = max(chunk_sizes) if chunks else 0

    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"  chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
    print(f"{'='*70}")
    print(f"  原始文本总字数: {len(full_text):,} 字")
    print(f"  切割后块数量:   {len(chunks)} 块")
    print(f"  平均块大小:     {avg_size:.0f} 字")
    print(f"  最小块:         {min_size} 字")
    print(f"  最大块:         {max_size} 字")
    print(f"  理论总字数(含重叠): {sum(chunk_sizes):,} 字")
    print(f"  重叠率:         {(sum(chunk_sizes) - len(full_text)) / len(full_text) * 100:.1f}%")
    print(f"  (重叠率 = 因为overlap产生的重复文字 / 原始文字)")

    # 展示前3块和中间3块的内容
    print(f"\n  {'─'*60}")
    print(f"  📄 前3块内容预览:")
    print(f"  {'─'*60}")
    for i, chunk in enumerate(chunks[:3]):
        print(f"\n  [块 {i}] {len(chunk)}字 | 开头: {chunk[:80]}...")
        print(f"          | 结尾: ...{chunk[-80:]}")

    # 展示中间位置的3块
    mid = len(chunks) // 2
    print(f"\n  {'─'*60}")
    print(f"  📄 中间位置块预览 (块 {mid}~{mid+2}):")
    print(f"  {'─'*60}")
    for i in range(mid, min(mid + 3, len(chunks))):
        chunk = chunks[i]
        print(f"\n  [块 {i}] {len(chunk)}字 | 开头: {chunk[:80]}...")
        print(f"          | 结尾: ...{chunk[-80:]}")


def demonstrate_overlap(full_text: str):
    """
    重点演示 overlap 如何保护边界信息

    模拟一个场景：关键信息恰好横跨两个块的切割边界，
    对比有 overlap 和没有 overlap 的区别。
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print(f"\n\n{'='*70}")
    print(f"  ⭐ 重点演示：overlap 如何保护边界关键信息")
    print(f"{'='*70}")

    # 构造一段特殊文本：关键信息恰好位于切割边界
    boundary_text = (
        "公司考勤制度规定，员工每日工作时间为8小时，每周40小时。"
        "迟到早退累计超过规定次数的将扣除当月全勤奖金。全勤奖金标准为每月500元。"
        "员工如需请假，须提前在OA系统提交请假申请。请假类型包括年假、事假、病假、婚假等。"
        "特别提醒：根据公司2024年修订的最新休假政策，"
        "入职满1年的员工每年享受带薪年假5天，入职满10年的员工每年享受带薪年假10天，"  # ← 关键信息在这里
        "入职满20年的员工每年享受带薪年假15天。年假最小使用单位为半天，可分段使用。"      # ← 延续到下一块
        "员工未休完的年假可顺延至次年3月31日，逾期自动作废。公司鼓励员工合理安排休假，"
        "确保工作与生活的平衡。各部门负责人应统筹安排部门内员工的休假计划。"
    )

    print(f"\n  测试文本（共 {len(boundary_text)} 字）:")
    print(f"  {'─'*60}")
    # 把文本分行展示，方便阅读
    for i in range(0, len(boundary_text), 80):
        print(f"  {boundary_text[i:i+80]}")

    # ──── 对比1: 没有 overlap ────
    splitter_no_overlap = RecursiveCharacterTextSplitter(
        separators=["。", "！", "？", "，", " ", ""],
        chunk_size=120,       # 故意设小，让关键信息被切开
        chunk_overlap=0,      # ← 无重叠
        length_function=len,
        is_separator_regex=False,
    )
    chunks_no = splitter_no_overlap.split_text(boundary_text)

    print(f"\n\n  ┌─────────────────────────────────────────────────────────┐")
    print(f"  │  场景A: chunk_overlap = 0 (无重叠)                      │")
    print(f"  │  观察：关键的年假天数信息是否被切断了？                  │")
    print(f"  └─────────────────────────────────────────────────────────┘")
    for i, chunk in enumerate(chunks_no):
        print(f"\n  [块 {i}] {len(chunk)}字")
        print(f"  {'─'*50}")
        # 逐行打印块的内容
        for j in range(0, len(chunk), 60):
            print(f"  {chunk[j:j+60]}")

    # 检查关键信息是否被截断
    print(f"\n  ⚠️ 检查关键句: '入职满1年的员工每年享受带薪年假5天'")
    found_complete = any("带薪年假5天" in c for c in chunks_no)
    if not found_complete:
        print(f"  ❌ 关键年假信息被打散在不同块中！检索时可能遗漏。")
    else:
        print(f"  ✅ 关键信息完整保存在一个块中。")

    # ──── 对比2: 有 overlap ────
    splitter_with_overlap = RecursiveCharacterTextSplitter(
        separators=["。", "！", "？", "，", " ", ""],
        chunk_size=120,
        chunk_overlap=30,     # ← 有30字重叠
        length_function=len,
        is_separator_regex=False,
    )
    chunks_yes = splitter_with_overlap.split_text(boundary_text)

    print(f"\n\n  ┌─────────────────────────────────────────────────────────┐")
    print(f"  │  场景B: chunk_overlap = 30 (有重叠)                     │")
    print(f"  │  观察：关键信息是否同时出现在两个块中？                  │")
    print(f"  └─────────────────────────────────────────────────────────┘")
    for i, chunk in enumerate(chunks_yes):
        print(f"\n  [块 {i}] {len(chunk)}字")
        print(f"  {'─'*50}")
        for j in range(0, len(chunk), 60):
            # 高亮重叠区域中的关键信息
            line = chunk[j:j+60]
            if "带薪年假" in line:
                print(f"  🔍 {line}  ← 关键信息!")
            else:
                print(f"  {line}")

    # 展示重叠区域
    if len(chunks_yes) >= 2:
        print(f"\n  {'─'*60}")
        print(f"  🔬 重叠区域分析: 块0 和 块1")
        c0 = chunks_yes[0]
        c1 = chunks_yes[1]
        # 找到重叠部分：块0的末尾和块1的开头
        overlap_end = c0[-30:] if len(c0) >= 30 else c0
        overlap_start = c1[:30] if len(c1) >= 30 else c1
        print(f"  块0 最后30字: ...{overlap_end}")
        print(f"  块1 开头30字: {overlap_start}...")
        print(f"  → 块0和块1在这个区域的内容是重复的，这就是重叠")

    print(f"\n  ✅ 结论: 有了 overlap，即使关键信息靠近边界,")
    print(f"     它也会同时出现在相邻的两个块中，检索时不会遗漏。")


def compare_chunk_sizes(full_text: str):
    """
    对比不同 chunk_size 的效果

    帮助理解"太大"和"太小"的实际影响
    """
    print(f"\n\n{'='*70}")
    print(f"  📊 三种 chunk_size 效果对比")
    print(f"  (用同一份员工手册，只改变 chunk_size)")
    print(f"{'='*70}")

    # 取文档的一个子集做对比（节约输出篇幅）
    sample_text = full_text[:10000]  # 取前10000字

    configurations = [
        (150, 15,  "🔴 太小 (150字)"),
        (500, 50,  "🟢 最佳 (500字)"),
        (1500, 150,"🔵 太大 (1500字)"),
    ]

    for chunk_size, overlap, label in configurations:
        analyze_chunking(sample_text, chunk_size, overlap, label)


# ========== 主程序入口 ==========

if __name__ == "__main__":
    print("=" * 70)
    print("  RAG 文本切割演示 — 模拟100页PDF切割前后对比")
    print("=" * 70)

    # ──── 第1步：生成模拟文档 ────
    print("\n🔄 正在生成模拟的100页员工手册...")
    # 固定随机种子，保证每次运行结果一致，方便教学
    random.seed(42)
    full_document = generate_full_document(total_pages=100)
    print(f"✅ 生成完成！")

    # ──── 第2步：展示切割前的原始文档 ────
    print(f"\n{'='*70}")
    print(f"  📖 切割前 — 原始文档概况")
    print(f"{'='*70}")
    print(f"  总页数:     100 页")
    print(f"  总字符数:   {len(full_document):,} 字")
    print(f"  约合Token:  ~{len(full_document) // 2:,} tokens (中文约2字=1token)")
    print(f"")
    print(f"  💰 成本估算:")
    print(f"     如果每次提问都把整本手册发给DeepSeek:")
    print(f"     deepseek-chat 输入价格: ¥1/百万token")
    print(f"     单次问答输入成本: ~{len(full_document) // 2 / 1000000 * 1:.4f} 元")
    print(f"     每天100次问答:   ~{len(full_document) // 2 / 1000000 * 1 * 100:.2f} 元")
    print(f"     每月(22天):      ~{len(full_document) // 2 / 1000000 * 1 * 100 * 22:.0f} 元")
    print(f"")
    print(f"  📍 原始文档前500字预览:")
    print(f"  {'─'*60}")
    for i in range(0, 500, 100):
        print(f"  {full_document[i:i+100]}")

    # 展示文档中包含的关键信息（检索目标）
    print(f"\n  🎯 文档中包含的可检索关键信息示例:")
    print(f"     - '入职满1年的员工每年享受带薪年假5天'")
    print(f"     - '年终奖金根据公司年度经营业绩和个人年度绩效综合评定'")
    print(f"     - '员工每月迟到超过3次的将影响当月绩效评分'")
    print(f"     - '住房公积金缴存比例为12%'")

    # ──── 第3步：默认参数切割演示 ────
    print(f"\n\n{'='*70}")
    print(f"  ✂️  切割后 — 使用默认配置 (chunk_size=500, overlap=50)")
    print(f"{'='*70}")
    print(f"")
    print(f"  切割策略说明:")
    print(f"    1. 切割器优先按段落(\\n\\n)切 → 保持段落完整")
    print(f"    2. 段落太长则按行(\\n)切 → 保持行的完整")
    print(f"    3. 行太长则按句号(。)切 → 保持句子完整")
    print(f"    4. 句子太长则按逗号(，)切 → 保持短语完整")
    print(f"    5. 最后才按字符切 → 兜底策略")
    print(f"    这种方式保证99%的切割点都在语义自然边界上。")

    analyze_chunking(full_document, 500, 50, "🟢 标准配置")

    # ──── 第4步：不同 chunk_size 对比 ────
    compare_chunk_sizes(full_document)

    # ──── 第5步：overlap 重点演示 ────
    demonstrate_overlap(full_document)

    # ──── 第6步：总结 ────
    print(f"\n\n{'='*70}")
    print(f"  📝 总结：文本切割的核心要点")
    print(f"{'='*70}")
    print(f"""
    ┌─────────────────────────────────────────────────────────────────┐
    │                                                                 │
    │  1. 为什么切？                                                  │
    │     → 整本PDF太大，直接发给LLM又贵又慢还不准                     │
    │     → 切成小块后，只检索最相关的几块，精准高效                    │
    │                                                                 │
    │  2. chunk_size 怎么选？                                         │
    │     → 太小(100字): 语义破碎，答案不完整                          │
    │     → 太大(2000字): 检索不准，噪音多，成本高                     │
    │     → 最佳(500字): 恰好承载1-2个完整段落，经验平衡点             │
    │                                                                 │
    │  3. chunk_overlap 为什么重要？                                   │
    │     → 防止关键信息恰好落在切割边界上被"腰斩"                    │
    │     → 边界上的内容同时存在于相邻两个块，检索不会遗漏             │
    │     → 建议设为 chunk_size 的 10%                                │
    │                                                                 │
    │  4. 本演示的实际效果：                                          │
    │     · 100页约5万字的文档 → 切割为约100+个500字块                │
    │     · 每次问答只需检索Top-4块 = 约2000字上下文                   │
    │     · 相比全文发送，上下文减少了 96%                             │
    │     · 单次问答成本从 ~0.025元 降至 ~0.001元                      │
    │                                                                 │
    └─────────────────────────────────────────────────────────────────┘
    """)

    print("  🎉 演示完成！你现在应该理解了文本切割的必要性和参数含义。")
    print("     下一步学习：向量化(Embedding) — 如何把文字变成数学坐标。")
