/**
 * ChatMessage — 单条聊天消息气泡
 *
 * ────────────────────────────────────────────────────────────
 * 【这个组件的职责】
 *   显示一条消息（用户提问 或 AI 回答），不关心消息怎么来的。
 *
 * 【Props 说明】
 *   text:   消息的文字内容（必传）
 *   sender: 谁发这条消息？'user'（用户）或 'ai'（AI）
 *   page:   这条回答引用了PDF的第几页（AI消息才有，可选）
 * ────────────────────────────────────────────────────────────
 */

import { Fragment } from 'react';

interface ChatMessageProps {
  text: string;                // 消息内容
  sender: 'user' | 'ai';      // 发送者：用户 或 AI
  page?: number;               // 来源页码（可选，只有 AI 回答才有）
  score?: number;              // 相似度分数（可选）
}

function ChatMessage({ text, sender, page, score }: ChatMessageProps) {
  // 根据 sender 决定样式和位置
  // 用户消息：靠右，蓝色背景
  // AI 消息：靠左，灰色背景
  const isUser = sender === 'user';

  return (
    <div
      className={`message-row ${isUser ? 'message-row--user' : 'message-row--ai'}`}
    >
      {/* 头像区域 */}
      <div className="message-avatar">
        {isUser ? '👤' : '🤖'}
      </div>

      {/* 消息内容区域 */}
      <div className={`message-bubble ${isUser ? 'bubble--user' : 'bubble--ai'}`}>
        {/* 消息正文 — 把换行符渲染成真正的换行 */}
        <div className="message-text">
          {text.split('\n').map((line, i) => (
            <Fragment key={i}>
              {line}
              {i < text.split('\n').length - 1 && <br />}
            </Fragment>
          ))}
        </div>

        {/* 来源标注（只有 AI 回答且提供了页码才显示）*/}
        {!isUser && page && (
          <div className="message-source">
            📄 来源：第 {page} 页
            {score !== undefined && (
              <span className="source-score">
                （相关度：{(score * 100).toFixed(0)}%）
              </span>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default ChatMessage;
