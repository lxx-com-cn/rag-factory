# ===== src/chat/web_ui_enhanced.py =====
import logging
import json
import asyncio
from pathlib import Path
from typing import Dict, Any, List
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn

from src.utils.request_queue import SmartRequestQueue

logger = logging.getLogger(__name__)

class EnhancedWebUI:
    """增强的Web UI服务器"""
    
    def __init__(self, rag_engine, model_path: str, domain: str, 
                 host: str = "0.0.0.0", port: int = 8000, adapter_path: str = None,
                 max_concurrent: int = 1, max_queue_size: int = 20):
        self.rag_engine = rag_engine
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.domain = domain
        self.host = host
        self.port = port
        
        # 初始化请求队列
        self.request_queue = SmartRequestQueue(
            max_concurrent=max_concurrent,
            max_queue_size=max_queue_size
        )
        
        self.app = FastAPI(title="RAG-Factory Enhanced Web UI")
        self.llm_client = None
        self.session_manager = None
        
        self._setup_routes()
        self._load_components()
        
        # 启动队列处理
        self.queue_task = None
    
    def _load_components(self):
        """加载组件"""
        from src.chat.rag_chat import RAGChatSystem
        from src.chat.session_manager import SessionManager
        
        # 初始化聊天系统
        self.llm_client = RAGChatSystem(
            rag_engine=self.rag_engine,
            model_path=self.model_path,
            domain=self.domain,
            adapter_path=self.adapter_path
        )
        
        # 初始化会话管理器
        self.session_manager = SessionManager()
    
    def _setup_routes(self):
        """设置路由"""
        
        @self.app.get("/", response_class=HTMLResponse)
        async def read_root():
            """主页面"""
            html_path = Path(__file__).parent / "templates" / "index_enhanced.html"
            if html_path.exists():
                return html_path.read_text(encoding='utf-8')
            else:
                return self._get_enhanced_html()
        
        @self.app.get("/api/health")
        async def health_check():
            """健康检查"""
            queue_status = self.request_queue.get_queue_status()
            return {
                "status": "healthy", 
                "domain": self.domain,
                "queue_status": queue_status
            }
        
        @self.app.get("/api/sessions")
        async def get_sessions():
            """获取所有会话"""
            if not self.session_manager:
                return {"sessions": []}
            
            sessions = self.session_manager.get_all_sessions()
            return {
                "sessions": [
                    {
                        "session_id": session.session_id,
                        "created_at": session.created_at,
                        "last_activity": session.last_activity,
                        "message_count": len(session.messages)
                    }
                    for session in sessions
                ]
            }
        
        @self.app.post("/api/sessions/{session_id}/clear")
        async def clear_session(session_id: str):
            """清空会话"""
            if not self.session_manager:
                raise HTTPException(status_code=500, detail="Session manager not initialized")
            
            success = self.session_manager.clear_session(session_id)
            return {"success": success}
        
        @self.app.get("/api/queue/status")
        async def get_queue_status():
            """获取队列状态"""
            return self.request_queue.get_queue_status()
        
        @self.app.websocket("/ws/{session_id}")
        async def websocket_endpoint(websocket: WebSocket, session_id: str):
            """WebSocket 端点"""
            await websocket.accept()
            
            try:
                # 创建或获取会话
                session = self.session_manager.create_session(session_id)
                
                # 发送会话历史
                history = self.session_manager.get_conversation_history(session_id)
                await websocket.send_text(json.dumps({
                    "type": "history",
                    "messages": [
                        {
                            "role": msg.role,
                            "content": msg.content,
                            "timestamp": msg.timestamp
                        }
                        for msg in history
                    ]
                }))
                
                while True:
                    # 接收用户消息
                    data = await websocket.receive_text()
                    message_data = json.loads(data)
                    
                    if message_data["type"] == "user_message":
                        user_message = message_data["content"]
                        
                        # 保存用户消息
                        self.session_manager.add_message(
                            session_id, "user", user_message
                        )
                        
                        # 将请求加入队列
                        await self.request_queue.add_request(
                            websocket, user_message, session_id
                        )
                        
                    elif message_data["type"] == "get_status":
                        # 响应状态请求
                        queue_status = self.request_queue.get_queue_status()
                        await websocket.send_text(json.dumps({
                            "type": "queue_status",
                            "queue_size": queue_status["queue_size"],
                            "active_requests": queue_status["active_requests"],
                            "position": queue_status["queue_size"]  # 简化位置估计
                        }))
                    
                    elif message_data["type"] == "clear_history":
                        self.session_manager.clear_session(session_id)
                        await websocket.send_text(json.dumps({
                            "type": "history_cleared"
                        }))
                        
            except WebSocketDisconnect:
                logger.info(f"WebSocket 断开连接: {session_id}")
            except Exception as e:
                logger.error(f"WebSocket 错误: {e}")
                try:
                    await websocket.send_text(json.dumps({
                        "type": "error",
                        "content": f"连接错误: {str(e)}"
                    }))
                except:
                    pass
        
        # 挂载静态文件
        static_path = Path(__file__).parent / "static"
        if static_path.exists():
            self.app.mount("/static", StaticFiles(directory=static_path), name="static")
    
    async def _process_request(self, request):
        """处理单个请求"""
        try:
            # 生成助手响应
            response, sources = await self.rag_engine.rag_generate(
                query=request.query,
                domain=self.domain,
                llm_client=self.llm_client
            )
            
            # 保存助手响应
            self.session_manager.add_message(
                request.session_id, "assistant", response,
                metadata={"sources": [s.content[:200] for s in sources[:3]]}
            )
            
            # 发送响应
            await request.websocket.send_text(json.dumps({
                "type": "assistant_message",
                "content": response,
                "sources": [
                    {
                        "content": s.content[:200] + "..." if len(s.content) > 200 else s.content,
                        "score": s.score
                    }
                    for s in sources[:3]
                ]
            }))
            
        except Exception as e:
            logger.error(f"生成响应失败: {e}")
            error_msg = f"抱歉，生成响应时出现错误: {str(e)}"
            
            self.session_manager.add_message(
                request.session_id, "assistant", error_msg
            )
            
            await request.websocket.send_text(json.dumps({
                "type": "error",
                "content": error_msg
            }))
    
    async def start_queue_processing(self):
        """启动队列处理"""
        self.queue_task = asyncio.create_task(
            self.request_queue.process_requests(self._process_request)
        )
    
    async def stop_queue_processing(self):
        """停止队列处理"""
        if self.queue_task:
            self.queue_task.cancel()
            try:
                await self.queue_task
            except asyncio.CancelledError:
                pass
    
    def run(self):
        """运行Web服务器"""
        # 启动队列处理
        asyncio.create_task(self.start_queue_processing())
        
        logger.info(f"启动增强Web UI服务器: http://{self.host}:{self.port}")
        uvicorn.run(self.app, host=self.host, port=self.port)
    
    def _get_enhanced_html(self) -> str:
        """获取增强的HTML页面"""
        return """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG-Factory Enhanced Web UI</title>
    <style>
        /* 原有样式 + 增强样式 */
        .queue-status {
            background: #e3f2fd;
            padding: 10px;
            border-radius: 5px;
            margin: 10px 0;
            font-size: 14px;
        }
        .status-indicator {
            display: inline-block;
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-right: 5px;
        }
        .status-idle { background: #4caf50; }
        .status-processing { background: #ff9800; }
        .status-busy { background: #f44336; }
    </style>
</head>
<body>
    <div class="container">
        <div class="chat-container">
            <div class="chat-header">
                <h1>RAG-Factory 智能助手 (增强版)</h1>
                <p>领域: <span id="domain">general</span> | 会话ID: <span id="sessionId">-</span></p>
                <div class="queue-status" id="queueStatus">
                    <span class="status-indicator status-idle"></span>
                    <span id="queueText">队列空闲</span>
                </div>
            </div>
            <!-- 其余HTML内容与之前相同 -->
        </div>
    </div>

    <script>
        // 增强的JavaScript代码
        function updateQueueStatus(queueSize, activeRequests) {
            const queueStatus = document.getElementById('queueStatus');
            const queueText = document.getElementById('queueText');
            const indicator = queueStatus.querySelector('.status-indicator');
            
            // 更新状态指示器
            indicator.className = 'status-indicator';
            if (activeRequests === 0 && queueSize === 0) {
                indicator.classList.add('status-idle');
                queueText.textContent = '队列空闲';
            } else if (queueSize < 5) {
                indicator.classList.add('status-processing');
                queueText.textContent = `处理中... (队列: ${queueSize})`;
            } else {
                indicator.classList.add('status-busy');
                queueText.textContent = `系统繁忙 (队列: ${queueSize})`;
            }
        }
        
        // 定期更新队列状态
        setInterval(() => {
            if (ws && ws.readyState === WebSocket.OPEN) {
                ws.send(JSON.stringify({ type: 'get_status' }));
            }
        }, 2000);
        
        // 其余JavaScript代码...
    </script>
</body>
</html>
        """