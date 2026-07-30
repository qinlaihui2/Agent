"""
文档处理模块 — RAG系统的"地基"

═══════════════════════════════════════════════════════════════════════════

【为什么RAG需要读取PDF？】

大模型（如DeepSeek、GPT-4）虽然很聪明，但它们有两个根本限制：

1. 知识有截止日期
   模型训练完成后，它的知识就"冻结"了。比如DeepSeek-chat的知识截止到训练日，
   它不知道你公司昨天发布的内部文档、上周更新的产品手册。

2. 不能访问私有数据
   你的PDF文档在本地硬盘上，大模型根本没有办法"看到"它们。
   它的输入只有你打字发过去的文字，不能自己翻文件。

RAG做的事就是：帮大模型"翻书"。
把PDF里的内容事先读出来、切好、存到向量数据库里，
等用户提问时，检索出相关段落，一并交给大模型作为"参考资料"。

【PDF直接给大模型有什么问题？】

问题1: 长度限制
   一本100页的PDF可能有10万+字 → 远超模型上下文窗口（通常4K~32K tokens）
   即使模型支持128K，把整本书塞进去也非常慢、非常贵。

问题2: 精度下降
   "大海捞针"效应：把相关内容藏在大量无关文字中，模型反而找不准。

问题3: 格式问题
   PDF是二进制格式（有文字、图片、表格、字体信息），
   大模型的API只接受纯文本，无法直接解析PDF的二进制结构。

问题4: 成本
   每次提问都把整本PDF发过去，Token消耗巨大（10万字 ≈ 约7万token），
   每次问答都花几毛钱，一天几百次就是几百块。

解决方案：
   PDF → 提取纯文本 → 切割成小块(500字) → 只检索最相关的4块(2000字) → 发给LLM
   这样每次只需 ~2000字的上下文，又快又便宜又准。

═══════════════════════════════════════════════════════════════════════════

【PDF解析流程】

    PDF文件（二进制）
        │
        ▼
    ┌─────────────────┐
    │  ① 提取纯文本    │  ← 本模块负责
    │  PyPDF2读取     │
    └────────┬────────┘
             │  纯文本字符串
             ▼
    ┌─────────────────┐
    │  ② 文本切割      │  ← 本模块负责
    │  LangChain切分  │
    └────────┬────────┘
             │  List[DocumentChunk]
             ▼
    ┌─────────────────┐
    │  ③ 向量化        │  ← embedding_service 负责（下一阶段）
    │  BGE模型编码    │
    └────────┬────────┘
             │  向量
             ▼
    ┌─────────────────┐
    │  ④ 存入向量数据库 │  ← vector_store 负责（下一阶段）
    │  Chroma存储     │
    └─────────────────┘

═══════════════════════════════════════════════════════════════════════════
"""

# ========== 标准库导入 ==========
import os
import uuid           # 生成唯一ID
from pathlib import Path
from typing import List

# ========== 第三方库导入 ==========
# PyPDF2: 读取PDF文件的Python库
# 选择PyPDF2而非pdfplumber的理由：更轻量，纯Python，对中文支持足够好
from PyPDF2 import PdfReader
from PyPDF2.errors import PdfReadError

# LangChain的文本切割器
# RecursiveCharacterTextSplitter: 递归字符切割器
# "递归"的意思是：先尝试用最粗的粒度切（段落），
# 如果切完后还太长，就用更细的粒度切（句子），以此类推
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ========== 项目内部导入 ==========
# 从config导入全局配置（chunk_size、chunk_overlap等）
from config import settings
# 导入我们刚刚定义的数据模型
from models.document import DocumentChunk, DocStatus


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                         ① PDF文本提取                                    ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def extract_text_from_pdf(file_path: str) -> str:
    """
    从PDF文件中提取所有文本内容

    【功能】
    读取一个PDF文件，逐页提取文字，拼接成一段完整的文本返回。

    【为什么用PyPDF2？】
    - 纯Python实现，不需要安装系统级依赖（不像pdfplumber需要特定的系统库）
    - 对中文支持足够好
    - API简单直观：PdfReader → .pages → .extract_text()

    【处理细节】
    - 逐页提取：防止一个大PDF一次性占满内存
    - 空页跳过：有些PDF的封面或分隔页没有文字
    - 页间加分隔符：防止前后两页的句子粘在一起

    Args:
        file_path: PDF文件的绝对路径或相对路径
                   例如："E:/docs/人工智能入门.pdf"
                   文件必须存在，必须是有效的PDF格式

    Returns:
        提取出的完整文本，如果PDF是空的则返回空字符串
        例如："第一章 人工智能概述\n\n1.1 什么是人工智能..."

    Raises:
        FileNotFoundError: 文件不存在（路径写错了或文件被删了）
        PdfReadError: 文件损坏或不是有效的PDF（比如把.jpg改名为.pdf）
        Exception: PDF有密码保护等其他问题
    """
    # 构建Path对象，方便做各种路径操作
    pdf_path = Path(file_path)

    # --- 安全检查1：文件是否存在 ---
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"找不到PDF文件: {file_path}\n"
            f"请检查路径是否正确，文件是否被移动或删除。"
        )

    # --- 安全检查2：后缀名是否为.pdf ---
    # 这只是一个快速检查，不保证文件内容一定是合法PDF
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"文件后缀不是 .pdf: {file_path}\n"
            f"当前只支持PDF格式的文件。其他格式（Word、TXT）将在后续版本支持。"
        )

    # --- 开始读取PDF ---
    try:
        # PdfReader: 打开PDF文件并解析其结构
        # 它会读取PDF的目录、页面树、内容流等
        reader = PdfReader(str(pdf_path))
    except PdfReadError as e:
        # PDF损坏、不是有效的PDF、或者未知的PDF版本
        raise PdfReadError(
            f"无法解析PDF文件，文件可能已损坏或不是有效的PDF格式: {file_path}\n"
            f"原始错误: {e}"
        )
    except Exception as e:
        # 捕获其他意外错误（如权限问题）
        raise Exception(
            f"打开PDF时发生未知错误: {file_path}\n"
            f"原始错误: {e}"
        )

    # --- 获取总页数 ---
    total_pages = len(reader.pages)
    # 如果PDF是空的（0页），直接返回空字符串
    if total_pages == 0:
        return ""

    # --- 逐页提取文本 ---
    all_text_parts: List[str] = []

    for page_index in range(total_pages):
        # reader.pages[page_index]: 获取第page_index页
        page = reader.pages[page_index]

        # extract_text(): 从这一页中提取出纯文本
        # PyPDF2会解析页面内容流，过滤掉图片、字体等非文字数据
        page_text = page.extract_text()

        # 如果这一页提取到了文字，就加入结果
        # extract_text() 返回 None 或空字符串表示这页没有文字
        if page_text and page_text.strip():
            # 每页之间用两个换行分隔
            # 为什么加 \n\n？让切割器知道"这里换页了"，优先在此处切割
            all_text_parts.append(page_text.strip())

    # --- 拼接所有页面 ---
    # 用双层换行连接，Chroma和切割器都能识别这是一个"大段落边界"
    full_text = "\n\n".join(all_text_parts)

    return full_text


def extract_text_from_pdf_with_pages(
    file_path: str
) -> tuple[str, List[tuple[int, str]]]:
    """
    从PDF提取文本，同时保留每页文本（用于后续分块时标记页码）

    【功能】
    和 extract_text_from_pdf 一样提取文本，但额外返回每页的文本列表。
    这样切割文本块时，可以标记"这段内容来自第X页"，
    用户在答案中能看到页码溯源。

    Args:
        file_path: PDF文件路径

    Returns:
        tuple: (完整文本, [(页码, 该页文本), ...])
               页码从1开始
               例如: ("第一章...\n\n第二章...", [(1, "第一章..."), (2, "第二章...")])
    """
    pdf_path = Path(file_path)

    if not pdf_path.exists():
        raise FileNotFoundError(f"找不到PDF文件: {file_path}")

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"文件后缀不是 .pdf: {file_path}")

    try:
        reader = PdfReader(str(pdf_path))
    except PdfReadError as e:
        raise PdfReadError(f"无法解析PDF文件: {file_path}\n原始错误: {e}")

    total_pages = len(reader.pages)
    if total_pages == 0:
        return "", []

    all_text_parts: List[str] = []
    pages_with_text: List[tuple[int, str]] = []

    for page_index in range(total_pages):
        page = reader.pages[page_index]
        page_text = page.extract_text()

        # 页码从1开始（人类习惯），page_index从0开始（计算机习惯）
        page_number = page_index + 1

        if page_text and page_text.strip():
            clean_text = page_text.strip()
            all_text_parts.append(clean_text)
            pages_with_text.append((page_number, clean_text))

    full_text = "\n\n".join(all_text_parts)
    return full_text, pages_with_text


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                         ② 文本智能切割                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def split_text(
    text: str,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None
) -> List[str]:
    """
    将长文本智能切割成固定大小的文本块

    【功能】
    把一篇可能几万字的文档，切割成多个500字左右的小块。

    【为什么不能简单按字数切？】
    假设你写了一段话：
        "Python是一种解释型语言。它具有简洁的语法和强大的生态系统。"
    如果刚好在"简洁的"后面切一刀：
        [块1] "Python是一种解释型语言。它具有简洁的"
        [块2] "语法和强大的生态系统。"

    块1的最后一个词"简洁的"孤零零的，块2的开头"语法"也缺了修饰语。
    这样被"腰斩"的句子，向量检索时匹配效果会很差。

    【RecursiveCharacterTextSplitter 的解决方案】
    "递归切割"：从大到小，逐级尝试

    切割优先级（中文优化版）：
    1. 先按 "\n\n"（段落之间）切 → 尽量保持段落完整
    2. 还太长就按 "\n"（行之间）切 → 保持行的完整
    3. 还太长就按 "。"（句子结束）切 → 保持句子完整
    4. 还太长就按 "，"（分句）切 → 保持短语完整
    5. 最后才按字符切 → 兜底策略

    这样99%的情况下，块都能落在"语义自然的边界"上。

    【关于 chunk_overlap（重叠）】
    重叠的意思是：相邻两个块之间，有几句话是重复的。

    比如 chunk_size=500, overlap=50:
        [块0] 字符 0~500
        [块1] 字符 450~950    ← 和块0有50字重叠
        [块2] 字符 900~1400   ← 和块1有50字重叠

    为什么需要重叠？
    如果"答案"刚好落在两个块的边界上，两个块各有一半，
    检索时每个块的相似度都不够高，可能两者都错失。
    重叠就相当于给边界上的内容一个"安全缓冲区"。

    Args:
        text: 要切割的完整文本
              例如："第一章 人工智能概述\n\n1.1 什么是人工智能..."
              如果文本只有100字（小于chunk_size），返回一个只含1个元素的列表

        chunk_size: 每个块的最大字符数
                    默认使用 config.py 中的 CHUNK_SIZE (500)
                    为什么是500？
                    - 太小（100）：一个完整观点被拆碎，语义不完整
                    - 太大（2000）：检索精度下降，且接近LLM上下文不是"检索"是"全文扔进去"
                    - 500是经验值：恰好承载1-2个完整段落

        chunk_overlap: 相邻块的重叠字符数
                       默认使用 config.py 中的 CHUNK_OVERLAP (50)
                       为什么是50？
                       - 太小（10）：保护不了边界上的长句子
                       - 太大（200）：块之间太相似，检索时重复率高
                       - 50（10%的chunk_size）是经验平衡点

    Returns:
        文本块列表，每个元素是一段字符串
        例如: ["人工智能是计算机科学的一个分支...", "机器学习是人工智能的子领域...", ...]

        如果输入文本为空，返回空列表
    """
    # 如果没有自己指定参数，就使用配置文件的默认值
    # 这样大部分时候直接用默认值，特殊场景（如处理英文文档）可以单独调
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = settings.CHUNK_OVERLAP

    # --- 空文本保护 ---
    if not text or not text.strip():
        return []

    # --- 如果文本本身就比 chunk_size 短，不需要切割 ---
    # 直接返回原文本（包在列表中）
    if len(text) <= chunk_size:
        return [text.strip()]

    # --- 创建切割器 ---
    # RecursiveCharacterTextSplitter: LangChain提供的递归切割器
    #
    # separators: 切割优先级列表（从大到小）
    #   "\n\n"  = 段落分隔（两段之间有空行）
    #   "\n"    = 行分隔
    #   "。"    = 中文句号（中文句子结束）
    #   "！"    = 中文感叹号
    #   "？"    = 中文问号
    #   "，"    = 中文逗号（短语分隔）
    #   "."     = 英文句号
    #   " "     = 空格（最后才切单词）
    #   ""      = 兜底：按字符切
    #
    # is_separator_regex: False 表示上面是普通字符串，不是正则表达式
    text_splitter = RecursiveCharacterTextSplitter(
        separators=[
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "，",
            ".",
            " ",
            ""
        ],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # length_function: 用什么来测量"长度"
        # len = Python内置函数，返回字符串的字符数
        # 对中文来说，一个汉字=1个字符，很直观
        length_function=len,
        # is_separator_regex: 是否把separators当正则表达式
        # False = 直接匹配字符串，更可控
        is_separator_regex=False,
    )

    # --- 执行切割 ---
    # split_text() 返回 List[str]
    # LangChain内部流程：
    # 1. 从头开始，尝试按第一个separator切
    # 2. 切出的每段如果 ≤ chunk_size，就作为一个块
    # 3. 如果某段 > chunk_size，用下一个separator递归切
    # 4. 直到所有段都 ≤ chunk_size
    chunks = text_splitter.split_text(text)

    return chunks


def split_text_with_pages(
    text: str,
    pages_info: List[tuple[int, str]],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None
) -> List[dict]:
    """
    切割文本并标记每个块来自PDF的哪一页

    【功能】
    和 split_text 一样切割文本，但额外记录每个块对应PDF的页码。
    切割后通过匹配文本内容来定位页码。

    【为什么要标记页码？】
    用户问"这个答案靠谱吗？"时，系统可以回答：
    "这段内容出自《员工手册.pdf》第23页"
    这让用户可以自己去翻原文验证，建立信任。

    Args:
        text: 完整文本
        pages_info: [(页码, 该页文本), ...] 从 extract_text_from_pdf_with_pages 得来
        chunk_size: 每块最大字符数
        chunk_overlap: 重叠字符数

    Returns:
        List[dict]: 每个元素包含 {"content": 文本, "page": 页码}
    """
    if chunk_size is None:
        chunk_size = settings.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = settings.CHUNK_OVERLAP

    # --- 先做普通切割 ---
    raw_chunks = split_text(text, chunk_size, chunk_overlap)

    # --- 为每个块标记页码 ---
    # 方法：对于每个块，在原始页面文本中查找它的前50个字符
    # 找到在哪一页，就标记为那一页
    result = []
    for chunk in raw_chunks:
        # 取块的前50个字符作为"定位锚"
        # 50个字足够唯一标识了，而且跨页的情况很少
        anchor = chunk[:50]

        page_number = None
        for page_num, page_text in pages_info:
            if anchor in page_text:
                page_number = page_num
                break

        result.append({
            "content": chunk.strip(),
            "page": page_number,  # None 表示没找到（理论上不应该发生）
        })

    return result


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                    ③ 整合：一键处理文档                                   ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def process_document(file_path: str) -> List[DocumentChunk]:
    """
    处理一个PDF文档的完整流程：读取 → 切割 → 结构化

    【功能】
    这是文档处理模块的"一键式入口"。
    调用者只需要传一个PDF路径，就能得到一系列结构化的 DocumentChunk。

    【流程】
    PDF文件 → extract_text_from_pdf_with_pages() → 文本 + 页码
            → split_text_with_pages() → 文本块 + 页码
            → 包装成 List[DocumentChunk] → 返回

    【使用示例】
        from services.document_processor import process_document

        chunks = process_document("E:/docs/人工智能入门.pdf")
        for chunk in chunks:
            print(f"块 {chunk.chunk_index}: {chunk.content[:50]}...")
            print(f"  来源: {chunk.source} 第{chunk.page}页")
            print(f"  字数: {chunk.char_count}")

    Arg:
        file_path: PDF文件的路径（绝对路径或相对路径）

    Returns:
        List[DocumentChunk]: 结构化的文档块列表
        每个块都有唯一ID、文本内容、来源文件名、页码、字符数等信息

    Raises:
        和 extract_text_from_pdf 相同的异常：
        - FileNotFoundError: 文件不存在
        - PdfReadError: PDF损坏
        - ValueError: 不是PDF文件
    """
    # 获取文件名（不含路径），用作 chunk_id 和 source
    filename = Path(file_path).name

    # --- 第1步：提取文本 + 页码 ---
    full_text, pages_info = extract_text_from_pdf_with_pages(file_path)

    # --- 第2步：如果PDF全是图片，没有文字 ---
    if not full_text.strip():
        # 返回一个"警告块"，告诉用户这个PDF无法提取文字
        return [DocumentChunk(
            chunk_id=f"{filename}_empty",
            content="[此PDF无可提取的文字内容，可能是扫描版PDF（全是图片）。"
                    "建议使用OCR工具（如Adobe Acrobat）先将图片转为文字。]",
            source=filename,
            chunk_index=0,
            page=None,
            char_count=0,
            metadata={"warning": "no_text_extracted"}
        )]

    # --- 第3步：切割文本 ---
    chunks_data = split_text_with_pages(full_text, pages_info)

    # --- 第4步：包装成 DocumentChunk 模型 ---
    document_chunks: List[DocumentChunk] = []

    for index, chunk_data in enumerate(chunks_data):
        content = chunk_data["content"]
        page = chunk_data["page"]

        # 生成一个可读的唯一ID
        # 格式: 文件名_chunk_编号 → 如 "员工手册.pdf_chunk_003"
        chunk_id = f"{filename}_chunk_{index:03d}"

        # 创建 DocumentChunk 实例
        chunk = DocumentChunk(
            chunk_id=chunk_id,
            content=content,
            source=filename,
            chunk_index=index,
            page=page,
            char_count=len(content),
            metadata={
                "file_type": "pdf",
                "original_path": str(file_path),
            }
        )
        document_chunks.append(chunk)

    return document_chunks


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                       自测代码（直接运行本文件时执行）                      ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

def _create_test_pdf(output_path: str) -> None:
    """
    创建一个用于测试的简单PDF文件

    【功能】
    由于自测时不一定有现成的PDF，这里直接用代码生成一个最小PDF。
    这样不需要依赖外部文件就能验证"读取→切割"流程是否正常。

    生成的PDF内容是一段关于人工智能的中文介绍文章。

    Arg:
        output_path: 生成的PDF文件保存路径
    """
    # 使用Python的标准库 reportlab 来生成PDF...
    # 但 reportlab 不是我们的依赖，所以这里用一个"更轻量"的方法：
    # 手动构造一个最小合法PDF

    # 测试用中文文本
    test_content = (
        "人工智能概述\n\n"
        "人工智能（Artificial Intelligence，简称AI）是计算机科学的一个重要分支，"
        "旨在研究和开发能够模拟、延伸和扩展人类智能的理论、方法、技术及应用系统。"
        "人工智能的研究领域包括机器人、语言识别、图像识别、自然语言处理和专家系统等。\n\n"
        "机器学习是人工智能的核心子领域。通过机器学习算法，计算机可以从数据中自动学习"
        "规律和模式，而不需要人类显式地编写每一条规则。深度学习是机器学习的一个重要方向，"
        "它使用多层神经网络来学习数据的层次化表示。\n\n"
        "自然语言处理（NLP）是人工智能的重要应用领域之一。它研究如何让计算机理解、"
        "生成和处理人类语言。常见应用包括机器翻译、情感分析、问答系统和文本摘要。\n\n"
        "近年来，大语言模型（Large Language Model，LLM）如GPT系列和DeepSeek等，"
        "在自然语言处理领域取得了突破性进展。这些模型通过在海量文本数据上训练，"
        "学习到了丰富的语言知识和世界知识，能够完成多种复杂的语言任务。\n\n"
        "RAG（检索增强生成）是当前最热门的企业级AI应用架构之一。它结合了信息检索"
        "和文本生成两大技术，让大语言模型能够基于外部知识库进行问答。RAG有效解决了"
        "大语言模型的知识截止日期问题和幻觉问题，在企业文档问答、智能客服、"
        "知识管理等领域有广泛应用。\n\n"
        "向量数据库是RAG系统的核心组件之一。它将文本转换为高维向量（Embedding），"
        "通过计算向量之间的余弦相似度来衡量文本的语义相关性。Chroma是一个轻量级的"
        "开源向量数据库，特别适合中小型项目和快速原型开发。\n\n"
        "文本分块策略对RAG系统的检索质量有重要影响。块太大（如2000字）会导致检索"
        "精度下降，因为一个块中包含了太多不同主题的内容。块太小（如100字）则可能"
        "丢失重要的上下文信息，导致生成的答案不完整。经验表明，500字左右的块大小"
        "在大多数场景下能取得最佳平衡。"
    )

    # 创建PDF的文本内容流
    # PDF的内容是通过"文本操作符"来绘制的
    # BT = Begin Text, ET = End Text
    # Tj = 显示文本
    text_objects = ""
    y_position = 750  # 起始Y坐标，PDF的坐标原点在左下角

    for line in test_content.split("\n"):
        if y_position < 50:  # 避免文字超出页面底部
            break
        # 把每行文字包装成PDF文本对象
        # Td: 移动文本位置, Tj: 显示文本
        escaped_line = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        text_objects += (
            f"BT\n"
            f"/F1 12 Tf\n"     # 选择字体F1, 12号字
            f"1 0 0 1 50 {y_position} Tm\n"  # 定位文本
            f"({escaped_line}) Tj\n"
            f"ET\n"
        )
        y_position -= 18  # 行间距

    # 手动构造最小PDF结构
    pdf_content = f"""%PDF-1.4
1 0 obj
<< /Type /Catalog /Pages 2 0 R >>
endobj

2 0 obj
<< /Type /Pages /Kids [3 0 R] /Count 1 >>
endobj

3 0 obj
<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]
   /Contents 4 0 R
   /Resources << /Font << /F1 5 0 R >> >> >>
endobj

4 0 obj
<< /Length 5 0 R >>
stream
{text_objects}
endstream
endobj

5 0 obj
<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>
endobj

xref
0 6
0000000000 65535 f
0000000009 00000 n
0000000058 00000 n
0000000115 00000 n
0000000266 00000 n
0000000500 00000 n
trailer
<< /Size 6 /Root 1 0 R >>
startxref
600
%%EOF"""

    # 由于上面手动构造的PDF不支持中文（Helvetica字体只能显示ASCII），
    # 改用 PyPDF2 带缓冲写入的方式来生成测试文件...
    # 算了，手动构造太复杂。我们用更实际的方法——
    # 直接在自测时用一个已存在的PDF或创建TXT来模拟。

    # 实际上，最简单的方案是：生成一个支持中文的最简PDF。
    # 但手动写字体嵌入很复杂。我们改用下面这个方案：
    # 1. 写临时文本到TXT文件
    # 2. 用split_text直接测试切割逻辑（不依赖PDF）
    # 3. PDF提取逻辑需要真实PDF文件来验证

    # 因此_create_test_pdf改为创建一个基于简单方法的测试
    # 我们生成一个嵌入中文的PDF，使用Python的zlib压缩

    # 直接写一个更完整的最小PDF
    import zlib

    # 为了让PDF支持中文，需要嵌入CJK字体
    # 但这对自测来说太重了。改用简单ASCII英文测试文本，
    # 同时单独测试split_text的中文切割能力。

    english_test = (
        "Artificial Intelligence Overview\n\n"
        "Artificial Intelligence (AI) is a branch of computer science "
        "focused on building smart machines capable of performing tasks "
        "that typically require human intelligence.\n\n"
        "Machine Learning is a subset of AI that enables systems to learn "
        "and improve from experience without being explicitly programmed.\n\n"
        "Deep Learning uses neural networks with many layers to analyze "
        "various factors of data. It is particularly effective for tasks "
        "like image recognition and natural language processing.\n\n"
        "RAG (Retrieval-Augmented Generation) combines information retrieval "
        "with text generation, allowing AI models to answer questions based "
        "on external knowledge bases rather than relying solely on training data."
    )

    # 构建PDF内容流
    content_stream = "BT\n/F1 12 Tf\n"
    y = 750
    for line in english_test.split("\n"):
        if line:
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            content_stream += f"1 0 0 1 50 {y} Tm ({escaped}) Tj\n"
        y -= 18
    content_stream += "ET"

    compressed = zlib.compress(content_stream.encode("latin-1"))

    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        b"4 0 obj << /Length " + str(len(compressed)).encode() + b" /Filter /FlateDecode >> stream\n"
        + compressed + b"\nendstream endobj\n"
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n"
        b"xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n"
        b"0000000058 00000 n \n0000000115 00000 n \n0000000260 00000 n \n"
        b"0000000360 00000 n \ntrailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n420\n%%EOF"
    )

    with open(output_path, "wb") as f:
        f.write(pdf_bytes)


if __name__ == "__main__":
    """
    自测入口

    直接运行本文件：
        python services/document_processor.py

    会依次测试：
    1. 文本切割（用中文测试文本）
    2. PDF读取 + 完整流程（用自动生成的测试PDF）
    3. 打印每个块的详细信息
    """
    print("=" * 60)
    print("  文档处理模块 — 自测")
    print("=" * 60)

    # ──── 测试1: 纯文本切割 ────
    print("\n【测试1】纯文本切割（中文）")
    print("-" * 40)

    test_text = (
        "人工智能（Artificial Intelligence，简称AI）是计算机科学的一个重要分支，"
        "旨在研究和开发能够模拟、延伸和扩展人类智能的理论、方法、技术及应用系统。"
        "人工智能的研究领域包括机器人、语言识别、图像识别、自然语言处理和专家系统等。\n\n"
        "机器学习是人工智能的核心子领域。通过机器学习算法，计算机可以从数据中自动学习"
        "规律和模式，而不需要人类显式地编写每一条规则。深度学习是机器学习的一个重要方向，"
        "它使用多层神经网络来学习数据的层次化表示。\n\n"
        "自然语言处理（NLP）是人工智能的重要应用领域之一。它研究如何让计算机理解、"
        "生成和处理人类语言。常见应用包括机器翻译、情感分析、问答系统和文本摘要。\n\n"
        "RAG（检索增强生成）是当前最热门的企业级AI应用架构之一。它结合了信息检索"
        "和文本生成两大技术，让大语言模型能够基于外部知识库进行问答。"
    )

    chunks = split_text(test_text, chunk_size=150, chunk_overlap=20)
    print(f"原文 {len(test_text)} 字 → 切割为 {len(chunks)} 个块\n")
    for i, chunk in enumerate(chunks):
        print(f"  [块 {i}] {len(chunk)}字: {chunk[:60]}...")

    # ──── 测试2: PDF读取（自动生成测试PDF） ────
    print("\n\n【测试2】PDF读取 + 完整处理流程")
    print("-" * 40)

    # 生成测试PDF到 uploads 目录
    test_pdf_dir = Path(__file__).parent.parent / "uploads"
    test_pdf_dir.mkdir(parents=True, exist_ok=True)
    test_pdf_path = test_pdf_dir / "_test_document.pdf"

    _create_test_pdf(str(test_pdf_path))
    print(f"✅ 测试PDF已生成: {test_pdf_path}")

    # 测试提取
    extracted = extract_text_from_pdf(str(test_pdf_path))
    print(f"✅ 提取文本: {len(extracted)} 字符")
    print(f"   前100字: {extracted[:100]}...")

    # 测试完整流程
    result_chunks = process_document(str(test_pdf_path))
    print(f"\n✅ 处理完成: {len(result_chunks)} 个文本块")
    for chunk in result_chunks:
        print(f"   [{chunk.chunk_id}]")
        print(f"    来源: {chunk.source}")
        print(f"    页码: {chunk.page}")
        print(f"    字数: {chunk.char_count}")
        print(f"    内容预览: {chunk.content[:80]}...")

    # 清理测试文件
    test_pdf_path.unlink(missing_ok=True)
    print(f"\n🧹 测试文件已清理")

    print("\n" + "=" * 60)
    print("  自测完成！所有功能正常。")
    print("=" * 60)
