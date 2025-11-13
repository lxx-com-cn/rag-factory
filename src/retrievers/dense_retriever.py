import logging
from typing import List, Dict, Any
from .base_retriever import BaseRetriever, RetrievalResult

logger = logging.getLogger(__name__)

class DenseRetriever(BaseRetriever):
    """稠密检索器 - 基于向量相似度"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.vector_store = None
        self.embedding_client = None
        self._initialize_components()
    
    def _initialize_components(self):
        """初始化组件"""
        from src.core.vector_store import VectorStore
        from src.core.embedding_client import EmbeddingClient
        
        # 初始化向量数据库
        self.vector_store = VectorStore(
            db_type=self.config.get('vector_db', 'milvus'),
            config=self.config.get('vector_db_config', {})
        )
        
        # 初始化嵌入客户端 - 修复这里
        embedding_model_path = self.config.get('embedding_model')
        if not embedding_model_path:
            logger.error("嵌入模型路径未配置")
            raise ValueError("嵌入模型路径未配置")
            
        self.embedding_client = EmbeddingClient(
            model_path=embedding_model_path,  # 直接使用配置的路径
            device=self.config.get('device', 'cuda')
        )
    
    async def retrieve(self, query: str, domain: str = None, top_k: int = 5) -> List[RetrievalResult]:
        """稠密检索 - 修复为异步方法"""
        try:
            # 生成查询嵌入
            query_embedding = self.embedding_client.embed_single(query)
            
            # 搜索相似文档
            search_results = self.vector_store.search(
                query_embedding=query_embedding,
                domain=domain,
                top_k=top_k
            )
            
            # 转换为标准格式
            retrieval_results = []
            for result in search_results:
                retrieval_results.append(RetrievalResult(
                    content=result.content,
                    metadata=result.metadata,
                    score=result.score,
                    source="dense_retrieval"
                ))
            
            logger.info(f"稠密检索完成: {len(retrieval_results)} 个结果")
            return retrieval_results
            
        except Exception as e:
            logger.error(f"稠密检索失败: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "type": "dense_retriever",
            "embedding_model": self.embedding_client.model_path if self.embedding_client else None,
            "vector_db_type": "milvus",
            "document_count": self.vector_store.get_document_count() if self.vector_store else 0
        }