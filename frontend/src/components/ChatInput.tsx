/**
 * ChatInput — 消息输入区域
 *
 * ────────────────────────────────────────────────────────────
 * 【这个组件的职责】
 *   用户输入问题 + 点击发送按钮。它管理输入框的 state，
 *   但发送逻辑交给父组件（ChatPage）处理。
 *
 * 【State vs Props 在这个组件中的体现】
 *   - State（自己管理）: inputValue — 输入框里的文字，每次按键都在变
 *   - Props（父组件传的）: onSend / disabled — 父组件说"怎么发"、"能不能发"
 * ────────────────────────────────────────────────────────────
 */

import { useState, type KeyboardEvent } from 'react';

interface ChatInputProps {
  /**
   * 当用户点击"发送"时，调用这个函数
   * 父组件（ChatPage）负责实现具体的发送逻辑（调 API）
   */
  onSend: (question: string) => void;

  /**
   * 是否禁用输入（正在等待 AI 回复时为 true）
   * true = 输入框变灰 + 按钮变灰，防止用户连发多条
   */
  disabled: boolean;
}

function ChatInput({ onSend, disabled }: ChatInputProps) {
  // ──── State: 输入框里的文字 ────
  // inputValue: 当前用户在输入框里打了什么
  // setInputValue: 修改 inputValue（每次按键都会调用）
  // useState('')：初始值是空字符串
  const [inputValue, setInputValue] = useState('');

  /**
   * 发送消息
   *
   * 做的事：
   * 1. 检查输入是否为空（空白消息不发送）
   * 2. 调用父组件传过来的 onSend 函数
   * 3. 清空输入框
   */
  const handleSend = () => {
    // trim() 去掉首尾空格
    const trimmed = inputValue.trim();
    if (!trimmed) return;   // 空消息不发送

    // 把问题传给父组件（ChatPage 会去调 API）
    onSend(trimmed);

    // 清空输入框 — 这就是 state 的作用！
    // setInputValue('') → 输入框立刻变空
    setInputValue('');
  };

  /**
   * 按下回车键自动发送（不用点鼠标）
   * Shift + Enter 换行（不发送）
   */
  const handleKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();   // 阻止默认行为（默认回车会换行）
      handleSend();         // 发送消息
    }
  };

  return (
    <div className="chat-input-area">
      {/* 多行文本输入框 */}
      <textarea
        className="chat-input"
        value={inputValue}
        onChange={(e) => setInputValue(e.target.value)}
        onKeyDown={handleKeyDown}
        placeholder="输入你的问题，按 Enter 发送..."
        disabled={disabled}
        rows={2}
      />

      {/* 发送按钮 */}
      <button
        className="send-button"
        onClick={handleSend}
        disabled={disabled || !inputValue.trim()}
      >
        {disabled ? '⏳ 思考中...' : '发送'}
      </button>
    </div>
  );
}

export default ChatInput;
