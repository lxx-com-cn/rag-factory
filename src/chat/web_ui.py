# ===== src/chat/web_ui.py =====
import logging
import json
import asyncio
from pathlib import Path
from typing import Dict, Any, List
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import uvicorn

logger = logging.getLogger(__name__)

class WebUI:
    """Web UI 服务器"""
    
    def __init__(self, rag_engine, model_path: str, domain: str, 
                 host: str = "0.0.0.0", port: int = 8000, adapter_path: str = None):
        self.rag_engine = rag_engine
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.domain = domain
        self.host = host
        self.port = port
        
        self.app = FastAPI(title="RAG-Factory Web UI")
        self.llm_client = None
        self.session_manager = None
        
        self._setup_routes()
        self._load_components()
    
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
            html_path = Path(__file__).parent / "templates" / "index.html"
            if html_path.exists():
                return html_path.read_text(encoding='utf-8')
            else:
                return self._get_default_html()
        
        @self.app.get("/api/health")
        async def health_check():
            """健康检查"""
            return {"status": "healthy", "domain": self.domain}
        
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
                        
                        # 生成助手响应
                        try:
                            response, sources = self.rag_engine.rag_generate(
                                query=user_message,
                                domain=self.domain,
                                llm_client=self.llm_client
                            )
                            
                            # 保存助手响应
                            self.session_manager.add_message(
                                session_id, "assistant", response,
                                metadata={"sources": [s.content[:200] for s in sources[:3]]}
                            )
                            
                            # 发送响应
                            await websocket.send_text(json.dumps({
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
                                session_id, "assistant", error_msg
                            )
                            
                            await websocket.send_text(json.dumps({
                                "type": "error",
                                "content": error_msg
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
    
    def _get_default_html(self) -> str:
        """获取默认HTML页面"""
        return """
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG-Factory Web UI</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }
        .chat-container {
            background: white;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            overflow: hidden;
            height: 80vh;
            display: flex;
            flex-direction: column;
        }
        .chat-header {
            background: #2c3e50;
            color: white;
            padding: 20px;
            text-align: center;
        }
        .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
        }
        .message {
            margin-bottom: 20px;
            display: flex;
        }
        .message.user { justify-content: flex-end; }
        .message.assistant { justify-content: flex-start; }
        .message-bubble {
            max-width: 70%;
            padding: 12px 18px;
            border-radius: 18px;
            word-wrap: break-word;
        }
        .user .message-bubble {
            background: #007bff;
            color: white;
        }
        .assistant .message-bubble {
            background: #f1f3f5;
            color: #333;
        }
        .sources {
            margin-top: 10px;
            font-size: 12px;
            color: #666;
        }
        .source-item {
            background: #e9ecef;
            padding: 8px;
            margin: 5px 0;
            border-radius: 8px;
            border-left: 3px solid #007bff;
        }
        .chat-input {
            padding: 20px;
            border-top: 1px solid #eee;
            display: flex;
            gap: 10px;
        }
        .chat-input input {
            flex: 1;
            padding: 12px;
            border: 1px solid #ddd;
            border-radius: 25px;
            outline: none;
            font-size: 16px;
        }
        .chat-input button {
            padding: 12px 24px;
            background: #007bff;
            color: white;
            border: none;
            border-radius: 25px;
            cursor: pointer;
            font-size: 16px;
        }
        .chat-input button:hover {
            background: #0056b3;
        }
        .chat-input button:disabled {
            background: #6c757d;
            cursor: not-allowed;
        }
        .typing-indicator {
            display: none;
            padding: 10px;
            color: #666;
            font-style: italic;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="chat-container">
            <div class="chat-header">
                <h1>RAG-Factory 智能助手</h1>
                <p>领域: <span id="domain">general</span> | 会话ID: <span id="sessionId">-</span></p>
            </div>
            <div class="chat-messages" id="chatMessages">
                <div class="message assistant">
                    <div class="message-bubble">
                        您好！我是RAG-Factory智能助手，请问有什么可以帮您的？
                    </div>
                </div>
            </div>
            <div class="typing-indicator" id="typingIndicator">
                助手正在思考...
            </div>
            <div class="chat-input">
                <input type="text" id="messageInput" placeholder="输入您的问题..." autocomplete="off">
                <button onclick="sendMessage()" id="sendButton">发送</button>
            </div>
        </div>
    </div>

    <script>
        let ws = null;
        let sessionId = 'session_' + Date.now();
        
        document.getElementById('sessionId').textContent = sessionId;
        
        function connectWebSocket() {
            const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
            const wsUrl = `${protocol}//${window.location.host}/ws/${sessionId}`;
            
            ws = new WebSocket(wsUrl);
            
            ws.onopen = function() {
                console.log('WebSocket 连接已建立');
            };
            
            ws.onmessage = function(event) {
                const data = JSON.parse(event.data);
                
                if (data.type === 'history') {
                    // 清空现有消息（除了欢迎消息）
                    const chatMessages = document.getElementById('chatMessages');
                    chatMessages.innerHTML = '';
                    
                    // 添加历史消息
                    data.messages.forEach(msg => {
                        addMessage(msg.role, msg.content);
                    });
                }
                else if (data.type === 'assistant_message') {
                    hideTypingIndicator();
                    addMessage('assistant', data.content, data.sources);
                }
                else if (data.type === 'error') {
                    hideTypingIndicator();
                    addMessage('assistant', '错误: ' + data.content);
                }
                else if (data.type === 'history_cleared') {
                    const chatMessages = document.getElementById('chatMessages');
                    chatMessages.innerHTML = '<div class="message assistant"><div class="message-bubble">对话历史已清空</div></div>';
                }
            };
            
            ws.onclose = function() {
                console.log('WebSocket 连接已关闭');
                setTimeout(connectWebSocket, 3000); // 3秒后重连
            };
            
            ws.onerror = function(error) {
                console.error('WebSocket 错误:', error);
            };
        }
        
        function addMessage(role, content, sources = null) {
            const chatMessages = document.getElementById('chatMessages');
            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;
            
            let bubbleHtml = `<div class="message-bubble">${content}</div>`;
            
            if (sources && sources.length > 0) {
                bubbleHtml += `<div class="sources"><strong>参考来源:</strong>`;
                sources.forEach(source => {
                    bubbleHtml += `<div class="source-item">${source.content} (相似度: ${source.score.toFixed(3)})</div>`;
                });
                bubbleHtml += `</div>`;
            }
            
            messageDiv.innerHTML = bubbleHtml;
            chatMessages.appendChild(messageDiv);
            chatMessages.scrollTop = chatMessages.scrollHeight;
        }
        
        function showTypingIndicator() {
            document.getElementById('typingIndicator').style.display = 'block';
        }
        
        function hideTypingIndicator() {
            document.getElementById('typingIndicator').style.display = 'none';
        }
        
        function sendMessage() {
            const input = document.getElementById('messageInput');
            const message = input.value.trim();
            
            if (!message || !ws || ws.readyState !== WebSocket.OPEN) {
                return;
            }
            
            // 添加用户消息
            addMessage('user', message);
            
            // 发送到服务器
            ws.send(JSON.stringify({
                type: 'user_message',
                content: message
            }));
            
            // 清空输入框
            input.value = '';
            
            // 显示输入指示器
            showTypingIndicator();
        }
        
        // 回车发送消息
        document.getElementById('messageInput').addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                sendMessage();
            }
        });
        
        // 初始化连接
        connectWebSocket();
        
        // 获取领域信息
        fetch('/api/health')
            .then(response => response.json())
            .then(data => {
                document.getElementById('domain').textContent = data.domain;
            });
    </script>
</body>
</html>
        """
    
    def run(self):
        """运行Web服务器"""
        logger.info(f"启动Web UI服务器: http://{self.host}:{self.port}")
        uvicorn.run(self.app, host=self.host, port=self.port)