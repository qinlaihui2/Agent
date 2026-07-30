import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // 开发服务器配置
  server: {
    port: 5173,       // 前端开发服务器端口
    // API 代理：把 /api 开头的请求转发到 FastAPI 后端
    // 这样前端写 fetch('/api/v1/chat') 就能直接访问后端
    // 不用写完整的 http://localhost:8000
    // 也避免了跨域（CORS）问题
    proxy: {
      '/api': {
        target: 'http://localhost:8000',
        changeOrigin: true,
      },
    },
  },
})
