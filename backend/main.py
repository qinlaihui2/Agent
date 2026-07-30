r"""
FastAPI 应用入口 — 整个后端的"大门"

这个文件是整个后端服务的起点。
所有HTTP请求都从这里进入，然后被分发到对应的处理函数。

运行方式（在 backend 目录下）：
    .\venv\Scripts\python.exe main.py

或者：
    uvicorn main:app --reload
"""

# ========== 第一步：导入依赖 ==========

# FastAPI() 用来创建Web应用实例
from fastapi import FastAPI

# CORSMiddleware 用来处理跨域问题
# 跨域是什么？后面会解释
from starlette.middleware.cors import CORSMiddleware

# 导入路由模块
from routes.chat import router as chat_router


# ========== 第二步：创建 FastAPI 应用实例 ==========
# 这个 app 对象就是整个后端的核心
# 所有的路由、中间件都挂在这个 app 上
app = FastAPI(
    title="RAG知识库问答系统",   # 项目名称，会在API文档中显示
    version="0.1.0",             # 版本号
    description="基于DeepSeek的智能知识库问答系统"  # 项目描述
)


# ========== 第三步：配置跨域（CORS） ==========
# 问题：前端跑在 localhost:5173，后端跑在 localhost:8000
#       浏览器出于安全考虑，禁止一个端口访问另一个端口
# 解决：告诉浏览器"我允许前端来访问我"
#
# 如果不配置这个，前端请求后端时会报错：
# "Access to fetch at 'http://localhost:8000' from origin
#  'http://localhost:5173' has been blocked by CORS policy"

app.add_middleware(
    CORSMiddleware,
    # allow_origins: 允许哪些前端地址访问
    # ["*"] 表示允许所有地址（开发阶段方便，生产环境要改成具体地址）
    allow_origins=["*"],
    # allow_credentials: 是否允许携带Cookie
    allow_credentials=True,
    # allow_methods: 允许哪些HTTP方法
    # GET=读取, POST=创建, PUT=更新, DELETE=删除
    allow_methods=["*"],
    # allow_headers: 允许哪些请求头
    allow_headers=["*"],
)


# ========== 第四步：定义路由（接口） ==========

@app.get("/")
def root():
    """
    根路径 — 最简单的接口

    作用：验证服务是否正常启动
    访问方式：浏览器打开 http://localhost:8000/
    返回：一个欢迎信息
    """
    return {
        "message": "RAG知识库问答系统已启动",
        "version": "0.1.0"
    }


@app.get("/health")
def health_check():
    """
    健康检查接口

    作用：运维时用来检测服务是否还活着
    访问方式：http://localhost:8000/health

    在企业项目中，这个接口会被监控系统定期访问，
    如果返回不正常，监控系统会自动发告警。
    """
    return {"status": "healthy"}


# ========== 注册路由 ==========
# 将 chat 模块的路由挂载到 app 上
# 路由中已经定义了 prefix="/api/v1"，所以实际路径是 /api/v1/chat
app.include_router(chat_router)


# ========== 第五步：启动入口 ==========
# 这个 if 判断的意思是：
# "如果直接运行这个文件（python main.py），就启动服务器"
# "如果被别人导入（import main），就不要启动，只提供 app 对象"

if __name__ == "__main__":
    # 导入 uvicorn（ASGI服务器）
    # FastAPI 本身不处理网络请求，需要用 uvicorn 来跑
    import uvicorn

    # 启动服务器
    uvicorn.run(
        "main:app",        # "文件名:FastAPI实例变量名"
        host="0.0.0.0",    # 监听所有网络接口（允许其他设备访问）
        port=8000,          # 端口号
        reload=True         # 开发模式：代码改了自动重启
    )
