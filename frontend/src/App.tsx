/**
 * App — 根组件（整个应用的"骨架"）
 *
 * ────────────────────────────────────────────────────────────
 * 【App 的职责】
 *   它是最外层的容器，决定页面整体布局。
 *   目前的布局很简单：只有一个 ChatPage。
 *   未来可以扩展：加侧边栏、加多页面路由等。
 * ────────────────────────────────────────────────────────────
 */

import ChatPage from './pages/ChatPage';
import './App.css';

function App() {
  return (
    <div className="app">
      <ChatPage />
    </div>
  );
}

export default App;
