# ===== src/commands/chat_command.py =====
import logging
from src.utils.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class ChatCommand:
    """RAG对话命令 - 支持4-bit量化"""
    
    def __init__(self, args):
        self.args = args
        
    def execute(self) -> bool:
        """执行对话命令 - 支持4-bit量化"""
        try:
            from src.core.rag_engine import RAGEngine
            from src.chat.rag_chat import RAGChatSystem
            
            # 使用统一的ConfigManager
            config_manager = ConfigManager(self.args.config, self.args)
            
            if not config_manager.validate():
                return False

            # 获取配置字典
            config = config_manager.to_dict()
            
            # 确保关键参数正确设置
            config.update({
                'domain': self.args.domain,
                'embedding_model': self.args.embedding_model,
                'enable_rerank': self.args.rerank_model is not None,
                'rerank_model': self.args.rerank_model,
                'enable_query_expansion': self.args.expansion_strategy is not None,
                'expansion_strategy': self.args.expansion_strategy,
                'similarity_threshold': self.args.similarity_threshold,
                'milvus': {
                    'host': self.args.milvus_host,
                    'port': self.args.milvus_port,
                    'collection_name': self.args.milvus_collection or f"rag_documents_{self.args.domain}"
                }
            })
            
            # 初始化RAG引擎
            rag_engine = RAGEngine(config)
            
            # 初始化对话系统 - 启用4-bit量化
            chat_system = RAGChatSystem(
                rag_engine=rag_engine,
                model_path=self.args.model,
                domain=self.args.domain,
                stream=self.args.stream,
                adapter_path=self.args.adapter,
                load_in_4bit=True  # 启用4-bit量化
            )
            
            # 启动对话
            if self.args.web_ui:
                from src.chat.web_ui import WebUI
                web_ui = WebUI(
                    rag_engine=rag_engine,
                    model_path=self.args.model,
                    domain=self.args.domain,
                    host=self.args.web_ui_host,
                    port=self.args.web_ui_port,
                    adapter_path=self.args.adapter,
                    load_in_4bit=True  # 启用4-bit量化
                )
                web_ui.run()
                return True
            else:
                if self.args.stream:
                    return chat_system.stream_chat(session_id=self.args.session_id)
                else:
                    return chat_system.interactive_chat(session_id=self.args.session_id)
            
        except Exception as e:
            logger.error(f"对话命令执行失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False