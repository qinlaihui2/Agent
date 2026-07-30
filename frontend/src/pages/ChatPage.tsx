/**
 * ChatPage — 聊天页面（核心组件）
 *
 * ────────────────────────────────────────────────────────────
 * 【这个组件的职责】
 *   它是整个聊天功能的"大脑"：
 *   1. 管理消息列表（这就是 state！）
 *   2. 调用 API 发送问题、获取答案
 *   3. 把每条消息渲染成 ChatMessage 组件（这就是 props！）
 *
 * 【组件树（从外到内）】
 *   App
 *   └── ChatPage ← 你在这里
 *       ├── 消息列表（用 .map() 遍历 messages state）
 *       │   └── ChatMessage（每条消息渲染一个）
 *       └── ChatInput（输入框+发送按钮）
 *
 * 【State 设计】
 *   messages:  所有聊天记录（用户消息 + AI 回复）
 *   loading:   是否正在等待 AI 回复
 *   error:     是否出错了
 *
 *   state 变化 → 界面自动刷新：这是 React 最核心的概念！
 *
 *   当你调用 setMessages([...messages, newMessage]) 时：
 *   → React 检测到 state 变了
 *   → 自动重新渲染（re-render）组件
 *   → 新消息出现在页面上
 * ────────────────────────────────────────────────────────────
 */

import { useState, useEffect, useRef } from 'react';
import ChatMessage from '../components/ChatMessage';
import ChatInput from '../components/ChatInput';
import { sendMessage, checkHealth, type ChatResult, type SourceInfo } from '../services/api';

/**
 * 定义一条消息的格式
 *
 * TypeScript 的 interface = 给"消息长什么样"画个图纸。
 * 每条消息必须有：
 *   - id: 唯一标识（React 用它判断"哪条消息是新加的"）
 *   - text: 消息文字
 *   - sender: 谁发的
 *   - page/sources: AI 回答才有，溯源用
 */
interface Message {
  id: string;                    // 唯一ID（用时间戳生成）
  text: string;                  // 消息内容
  sender: 'user' | 'ai';        // 发送者
  page?: number;                 // 来源页码（AI 才有）
  score?: number;                // 相似度分数（AI 才有）
  sources?: SourceInfo[];        // 所有来源（AI 才有）
}

function ChatPage() {
  // ═══════════════════════════════════════════════════════════
  // State 定义 — 组件的"记忆"
  // ═══════════════════════════════════════════════════════════

  /** 所有聊天记录。初始为空数组 [] */
  const [messages, setMessages] = useState<Message[]>([]);

  /** 是否正在等待 AI 回复。true = 显示"思考中..." */
  const [loading, setLoading] = useState(false);

  /** 后端是否连接正常 */
  const [backendOnline, setBackendOnline] = useState<boolean | null>(null);

  /** 知识库文档数 */
  const [docCount, setDocCount] = useState(0);

  /** 错误信息（用于显示错误提示）*/
  const [error, setError] = useState<string | null>(null);

  // useRef: 在组件"记住"一个值，但改了不触发重新渲染
  // 这里用它来指向消息列表的底部（自动滚动用）
  const messagesEndRef = useRef<HTMLDivElement>(null);

  // ═══════════════════════════════════════════════════════════
  // useEffect — 组件"副作用"
  // ═══════════════════════════════════════════════════════════
  //
  // useEffect = 在组件渲染后执行一些"额外操作"。
  //
  // 这里用到两个 useEffect：

  /** 组件加载时，检查后端是否在线 */
  useEffect(() => {
    checkHealth()
      .then((data) => {
        setBackendOnline(true);
        setDocCount(data.knowledge_base_docs);
      })
      .catch(() => {
        setBackendOnline(false);
      });
  }, []);  // ← 空数组 = "只在组件第一次加载时执行一次"

  /** 消息列表更新时，自动滚动到底部 */
  useEffect(() => {
    // scrollIntoView: 把元素滚动到可见区域
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages]);  // ← 每次 messages 变化就执行

  // ═══════════════════════════════════════════════════════════
  // 核心逻辑 — 发送消息
  // ═══════════════════════════════════════════════════════════

  /**
   * 用户点击"发送"时调用
   *
   * 流程：
   * 1. 把用户消息加到 messages
   * 2. 设置 loading = true（显示"思考中"）
   * 3. 调用后端 API → 等待 AI 回复
   * 4. 把 AI 回复加到 messages
   * 5. 设置 loading = false
   */
  const handleSend = async (question: string) => {
    // 清除之前的错误
    setError(null);

    // ── 第1步：添加用户消息到列表 ──
    const userMessage: Message = {
      id: `user-${Date.now()}`,
      text: question,
      sender: 'user',
    };

    // 用展开运算符 (...) 把旧消息和新消息拼成一个新数组
    // ❌ messages.push(userMessage) — 错误！不能直接改 state
    // ✅ setMessages([...messages, userMessage]) — 正确！创建新数组
    setMessages((prev) => [...prev, userMessage]);

    // ── 第2步：设置加载状态 ──
    setLoading(true);

    try {
      // ── 第3步：调用 API ──
      const result: ChatResult = await sendMessage(question);

      // ── 第4步：添加 AI 回复 ──
      const aiMessage: Message = {
        id: `ai-${Date.now()}`,
        text: result.answer,
        sender: 'ai',
        // 取 Top-1 来源的页码和分数显示
        page: result.sources.length > 0 ? result.sources[0].page : undefined,
        score: result.sources.length > 0 ? result.sources[0].score : undefined,
        sources: result.sources,
      };

      setMessages((prev) => [...prev, aiMessage]);

    } catch (err) {
      // ── 第5步：错误处理 ──
      const errorMsg = err instanceof Error ? err.message : '未知错误';

      setError(errorMsg);

      // 添加一条错误消息（红色显示）
      const errorMessage: Message = {
        id: `error-${Date.now()}`,
        text: `❌ 出错了：${errorMsg}`,
        sender: 'ai',
      };
      setMessages((prev) => [...prev, errorMessage]);

    } finally {
      // ── 第6步：无论成功或失败，关闭加载状态 ──
      setLoading(false);
    }
  };

  // ═══════════════════════════════════════════════════════════
  // 渲染 — 把数据变成界面
  // ═══════════════════════════════════════════════════════════

  return (
    <div className="chat-page">
      {/* ── 顶部标题栏 ── */}
      <header className="chat-header">
        <h1>📚 企业知识库问答</h1>
        <div className="header-status">
          {backendOnline === null && (
            <span className="status-checking">⏳ 正在连接后端...</span>
          )}
          {backendOnline === true && (
            <span className="status-online">
              🟢 知识库就绪（{docCount} 篇文档）
            </span>
          )}
          {backendOnline === false && (
            <span className="status-offline">
              🔴 后端未连接（请先启动 FastAPI 服务）
            </span>
          )}
        </div>
      </header>

      {/* ── 消息列表区域 ── */}
      <div className="messages-container">
        {/* 空状态：还没有消息时显示提示 */}
        {messages.length === 0 && (
          <div className="empty-state">
            <div className="empty-icon">💬</div>
            <h3>开始提问吧</h3>
            <p>向企业知识库提问，获取基于文档的 AI 回答</p>
            <div className="example-questions">
              <span>试试问：</span>
              <button onClick={() => handleSend('公司年假怎么算？')}>
                公司年假怎么算？
              </button>
              <button onClick={() => handleSend('加班费怎么给？')}>
                加班费怎么给？
              </button>
              <button onClick={() => handleSend('年终奖有多少？')}>
                年终奖有多少？
              </button>
            </div>
          </div>
        )}

        {/* 渲染每条消息 — 这就是 props 的典型用法！
            ChatPage 把每条消息的数据通过 props 传给 ChatMessage */}
        {messages.map((msg) => (
          <ChatMessage
            key={msg.id}          // React 需要 key 来判断"哪条消息变了"
            text={msg.text}        // ← props: 消息文字
            sender={msg.sender}    // ← props: 谁发的
            page={msg.page}        // ← props: 来源页码
            score={msg.score}      // ← props: 相似度
          />
        ))}

        {/* 加载动画：等待 AI 回复时显示 */}
        {loading && (
          <div className="message-row message-row--ai">
            <div className="message-avatar">🤖</div>
            <div className="message-bubble bubble--ai loading-bubble">
              <span className="dot-pulse"></span>
              正在检索知识库并生成答案...
            </div>
          </div>
        )}

        {/* 错误提示横幅 */}
        {error && (
          <div className="error-banner">
            ⚠️ {error}
            <button onClick={() => setError(null)}>✕</button>
          </div>
        )}

        {/* 不可见的锚点 — 自动滚动到这里 */}
        <div ref={messagesEndRef} />
      </div>

      {/* ── 底部输入区域 ── */}
      <ChatInput onSend={handleSend} disabled={loading} />
    </div>
  );
}

export default ChatPage;
