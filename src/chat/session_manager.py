# ===== src/chat/session_manager.py =====
import logging
import json
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class Message:
    """消息数据类"""
    role: str  # user, assistant, system
    content: str
    timestamp: float
    metadata: Dict[str, Any] = None

@dataclass
class ChatSession:
    """聊天会话"""
    session_id: str
    created_at: float
    last_activity: float
    messages: List[Message]
    metadata: Dict[str, Any] = None

class SessionManager:
    """会话管理器"""
    
    def __init__(self, storage_path: str = "sessions"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        self.sessions: Dict[str, ChatSession] = {}
        self._load_sessions()
    
    def _load_sessions(self):
        """加载持久化的会话"""
        try:
            for session_file in self.storage_path.glob("*.json"):
                with open(session_file, 'r', encoding='utf-8') as f:
                    session_data = json.load(f)
                    
                    # 转换消息数据
                    messages = []
                    for msg_data in session_data.get('messages', []):
                        messages.append(Message(
                            role=msg_data['role'],
                            content=msg_data['content'],
                            timestamp=msg_data['timestamp'],
                            metadata=msg_data.get('metadata', {})
                        ))
                    
                    session = ChatSession(
                        session_id=session_data['session_id'],
                        created_at=session_data['created_at'],
                        last_activity=session_data['last_activity'],
                        messages=messages,
                        metadata=session_data.get('metadata', {})
                    )
                    
                    self.sessions[session.session_id] = session
            
            logger.info(f"加载了 {len(self.sessions)} 个会话")
            
        except Exception as e:
            logger.error(f"加载会话失败: {e}")
    
    def create_session(self, session_id: str = None, metadata: Dict[str, Any] = None) -> ChatSession:
        """创建新会话"""
        if session_id is None:
            session_id = f"session_{int(time.time())}_{len(self.sessions)}"
        
        if session_id in self.sessions:
            logger.warning(f"会话已存在: {session_id}")
            return self.sessions[session_id]
        
        session = ChatSession(
            session_id=session_id,
            created_at=time.time(),
            last_activity=time.time(),
            messages=[],
            metadata=metadata or {}
        )
        
        self.sessions[session_id] = session
        self._save_session(session)
        
        logger.info(f"创建新会话: {session_id}")
        return session
    
    def get_session(self, session_id: str) -> Optional[ChatSession]:
        """获取会话"""
        return self.sessions.get(session_id)
    
    def add_message(self, session_id: str, role: str, content: str, metadata: Dict[str, Any] = None) -> bool:
        """添加消息到会话"""
        session = self.get_session(session_id)
        if not session:
            logger.error(f"会话不存在: {session_id}")
            return False
        
        message = Message(
            role=role,
            content=content,
            timestamp=time.time(),
            metadata=metadata or {}
        )
        
        session.messages.append(message)
        session.last_activity = time.time()
        
        self._save_session(session)
        return True
    
    def get_conversation_history(self, session_id: str, max_messages: int = 10) -> List[Message]:
        """获取对话历史"""
        session = self.get_session(session_id)
        if not session:
            return []
        
        # 返回最近的消息
        return session.messages[-max_messages:]
    
    def clear_session(self, session_id: str) -> bool:
        """清空会话"""
        session = self.get_session(session_id)
        if not session:
            return False
        
        session.messages.clear()
        session.last_activity = time.time()
        
        self._save_session(session)
        return True
    
    def delete_session(self, session_id: str) -> bool:
        """删除会话"""
        if session_id not in self.sessions:
            return False
        
        # 删除持久化文件
        session_file = self.storage_path / f"{session_id}.json"
        if session_file.exists():
            session_file.unlink()
        
        del self.sessions[session_id]
        logger.info(f"删除会话: {session_id}")
        return True
    
    def get_all_sessions(self) -> List[ChatSession]:
        """获取所有会话"""
        return list(self.sessions.values())
    
    def cleanup_old_sessions(self, max_age_hours: int = 24) -> int:
        """清理旧会话"""
        current_time = time.time()
        max_age_seconds = max_age_hours * 3600
        
        sessions_to_delete = []
        for session_id, session in self.sessions.items():
            if current_time - session.last_activity > max_age_seconds:
                sessions_to_delete.append(session_id)
        
        for session_id in sessions_to_delete:
            self.delete_session(session_id)
        
        logger.info(f"清理了 {len(sessions_to_delete)} 个旧会话")
        return len(sessions_to_delete)
    
    def _save_session(self, session: ChatSession):
        """保存会话到文件"""
        try:
            session_file = self.storage_path / f"{session.session_id}.json"
            
            # 转换会话数据
            session_data = {
                'session_id': session.session_id,
                'created_at': session.created_at,
                'last_activity': session.last_activity,
                'messages': [
                    {
                        'role': msg.role,
                        'content': msg.content,
                        'timestamp': msg.timestamp,
                        'metadata': msg.metadata or {}
                    }
                    for msg in session.messages
                ],
                'metadata': session.metadata or {}
            }
            
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, ensure_ascii=False, indent=2)
                
        except Exception as e:
            logger.error(f"保存会话失败 {session.session_id}: {e}")