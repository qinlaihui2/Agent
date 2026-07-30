/**
 * API 服务层 — 和 FastAPI 后端通信
 *
 * ────────────────────────────────────────────────────────────
 * 【为什么要把 API 调用抽出来？】
 *
 * 不好的写法（API 调用写在组件里）：
 *   function ChatPage() {
 *     const send = async () => {
 *       const resp = await fetch('http://localhost:8000/api/v1/chat', {
 *         method: 'POST',
 *         headers: {...},
 *         body: JSON.stringify({question: '...'})
 *       });
 *       // 如果另一个页面也要调用，就得复制粘贴...
 *     }
 *   }
 *
 * 好的写法（API 调用抽到单独文件）：
 *   // services/api.ts — 所有 API 函数集中管理
 *   export async function sendMessage(question: string) {...}
 *
 *   // 任何组件都能用：
 *   import { sendMessage } from '../services/api';
 *   const result = await sendMessage('公司年假怎么算？');
 *
 * 好处：
 *   1. 修改 API 地址/格式时只改一个文件
 *   2. 组件不需要关心请求细节（POST 还是 GET？header 是什么？）
 *   3. 测试时可以 mock 这个模块，不依赖真实后端
 * ────────────────────────────────────────────────────────────
 */

// 后端 API 地址
// 开发时前端跑在 localhost:5173，后端跑在 localhost:8000
// Vite 的 proxy 配置会把 /api 开头的请求自动转发到后端
// 所以这里写相对路径就行，不用写完整 URL
const API_BASE = '/api/v1';

/**
 * 和后端通信的"信封"格式
 *
 * 这样定义的好处：
 *   - 调用 sendMessage 后，你直接拿到 result.answer、result.sources
 *   - 不需要手动处理 JSON 解析
 *   - TypeScript 会给你自动补全（打 result. 就能看到 .answer）
 */
export interface SourceInfo {
  source: string;   // 来源文件名，如 "公司员工手册_v2024.pdf"
  page: number;     // PDF 页码
  score: number;    // 相似度分数（0~1）
  preview: string;  // 内容预览
}

export interface ChatResult {
  question: string;           // 用户问题（回显）
  answer: string;             // AI 生成的答案
  sources: SourceInfo[];      // 答案引用的文档来源
}

/**
 * 向知识库发送问题，获取 AI 答案
 *
 * 【这是整个前端和后端唯一需要通信的地方】
 *
 * 流程：
 *   ChatPage 组件调用 sendMessage("公司年假怎么算？")
 *     ↓
 *   fetch POST → FastAPI 后端
 *     ↓
 *   后端做了：Embedding → Chroma检索 → Prompt组装 → DeepSeek → 返回答案
 *     ↓
 *   前端拿到 { answer: "入职满1年...", sources: [...] }
 *
 * @param question - 用户输入的问题
 * @returns ChatResult - 包含 AI 答案和来源信息
 * @throws Error - 网络错误或后端返回错误时抛出
 */
export async function sendMessage(question: string): Promise<ChatResult> {
  // ──── 构建 HTTP 请求 ────
  const response = await fetch(`${API_BASE}/chat`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    // 把 JS 对象变成 JSON 字符串发给后端
    body: JSON.stringify({ question }),
  });

  // ──── 错误处理 ────
  if (!response.ok) {
    // HTTP 状态码不是 2xx
    const errorData = await response.json().catch(() => ({}));
    const detail = errorData?.detail?.detail || errorData?.detail || response.statusText;
    throw new Error(
      `请求失败 (${response.status}): ${detail}`
    );
  }

  // ──── 解析响应 ────
  // 把后端的 JSON 字符串转回 JS 对象
  const data: ChatResult = await response.json();
  return data;
}

/**
 * 检查后端服务是否可用
 *
 * 前端启动时会调用这个，在界面上显示连接状态。
 */
export async function checkHealth(): Promise<{
  status: string;
  knowledge_base_docs: number;
  llm_configured: boolean;
}> {
  const response = await fetch(`${API_BASE}/chat/health`);
  if (!response.ok) {
    throw new Error(`健康检查失败: ${response.status}`);
  }
  return response.json();
}
