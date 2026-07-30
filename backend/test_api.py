"""
API 测试脚本 — 验证 POST /chat 接口

═══════════════════════════════════════════════════════════════════════════
【运行方式】

  第一步：启动后端服务
    cd backend
    $env:PYTHONPATH = "E:\agent\Chat_Rag\backend"
    .\venv\Scripts\python.exe main.py

  第二步：新开一个终端，运行本脚本
    cd backend
    $env:PYTHONPATH = "E:\agent\Chat_Rag\backend"
    .\venv\Scripts\python.exe test_api.py


【前置条件】

  1. 知识库中必须有数据。
     如果知识库是空的，先运行本脚本中的 seed 模式：
       .\venv\Scripts\python.exe test_api.py --seed

  2. DeepSeek API Key 已配置（backend/.env）

═══════════════════════════════════════════════════════════════════════════
"""

import sys
import os
import json
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def seed_knowledge_base():
    """
    向知识库中写入测试数据

    模拟用户上传了一份员工手册后，再进行问答。
    这个操作只需执行一次（数据会持久化到 chroma_db/ 目录）。
    """
    print("🌱 正在向知识库写入测试数据...\n")

    from services.embedding_service import EmbeddingService
    from services.vector_store import VectorStore
    from services.document_processor import split_text
    from models.document import DocumentChunk
    import random

    embedder = EmbeddingService()
    store = VectorStore(embedder)

    # 如果已有数据，先清空
    if store.count() > 0:
        print(f"检测到已有 {store.count()} 条数据，正在清空...")
        store.reset()

    # 生成模拟员工手册
    random.seed(42)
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
            "薪酬体系由基本工资、岗位工资、绩效工资、年终奖金四部分组成。",
            "绩效工资与季度考核结果挂钩：A级（优秀）发放120%，B级（良好）发放100%，C级（合格）发放80%，D级（待改进）发放50%。",
            "年终奖金根据公司年度经营业绩和个人年度绩效综合评定。一般员工年终奖为1-3个月基本工资，核心骨干为3-6个月，部门负责人为6-12个月。年终奖在次年春节前发放。",
            "五险一金依法缴纳。住房公积金缴存比例为12%，其中公司缴存8%、个人缴存4%。补充商业医疗保险和意外伤害保险。每年一次免费健康体检。",
        ],
        "培训发展": [
            "培训体系包含四个层次：新员工入职培训、专业技能培训、管理能力培训和外部进修。新员工需参加为期一周的集中培训。",
            "每季度至少组织2次专业技术培训。员工每年需完成不少于40学时的专业培训，费用由公司全额承担。",
            "职业发展双通道：管理通道（专员→主管→经理→总监→副总裁）和专业通道（初级→中级→高级→资深→专家→首席科学家）。",
        ],
        "IT安全": [
            "员工须签署保密协议。离开工位须锁定屏幕。密码不少于8位，须包含大小写字母、数字和特殊字符，每90天强制更换。",
            "办公网络禁止访问与工作无关的网站。禁止安装未经授权的软件。移动存储设备须经IT部门批准后使用。",
        ],
    }

    pages = []
    for page_num in range(1, 101):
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

    full_text = "\n\n".join(pages)
    chunks = split_text(full_text, chunk_size=500, chunk_overlap=50)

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

    store.add_chunks(doc_chunks)
    print(f"✅ 知识库就绪！共 {store.count()} 个文档块\n")


def test_api(base_url: str = "http://localhost:8000"):
    """
    测试 POST /chat 接口

    用法：
        python test_api.py              # 测试 API
        python test_api.py --seed       # 先写数据再测试
    """
    import urllib.request
    import urllib.error

    questions = [
        "公司年假怎么算？",
        "加班费怎么给？",
        "年终奖有多少？",
    ]

    for question in questions:
        print(f"\n{'='*60}")
        print(f"  🙋 提问: {question}")
        print(f"{'='*60}")

        # 构建请求
        url = f"{base_url}/api/v1/chat"
        data = json.dumps({"question": question}).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))

                print(f"\n  🤖 回答:")
                for line in result["answer"].split("\n"):
                    print(f"     {line}")

                print(f"\n  📚 信息来源:")
                for i, src in enumerate(result["sources"], 1):
                    print(f"     {i}. {src['source']} 第{src['page']}页 "
                          f"(相似度: {src['score']:.4f})")
                    print(f"        {src['preview'][:60]}...")

        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            print(f"\n  ❌ HTTP {e.code}: {error_body}")
        except urllib.error.URLError as e:
            print(f"\n  ❌ 连接失败: {e}")
            print(f"     请确保后端服务已启动: python main.py")
            break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG API 测试工具")
    parser.add_argument(
        "--seed",
        action="store_true",
        help="向知识库写入测试数据（首次使用或重置数据时执行）",
    )
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="API 服务地址（默认: http://localhost:8000）",
    )
    args = parser.parse_args()

    if args.seed:
        seed_knowledge_base()
        print("现在可以启动服务并测试 API 了：")
        print("  1. python main.py")
        print("  2. python test_api.py")

    else:
        test_api(args.url)
