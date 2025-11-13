# ===== src/retrievers/hybrid_retriever.py =====
import logging
from typing import List, Dict, Any
from .base_retriever import BaseRetriever, RetrievalResult
from .dense_retriever import DenseRetriever

logger = logging.getLogger(__name__)

class HybridRetriever(BaseRetriever):
    """混合检索器 - 结合稠密检索和关键词检索"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.dense_retriever = DenseRetriever(config)
        self.sparse_retriever = None
        self.rerank_client = None
        self._initialize_components()
    
    def _initialize_components(self):
        """初始化组件"""
        # 初始化稀疏检索器（如果启用BM25）
        if self.config.get('enable_bm25', False):
            try:
                from .sparse_retriever import SparseRetriever
                self.sparse_retriever = SparseRetriever(self.config)
                logger.info("BM25稀疏检索器已初始化")
            except ImportError as e:
                logger.warning(f"BM25检索器初始化失败: {e}")
        
        # 初始化重排序客户端
        if self.config.get('enable_rerank', True):
            try:
                from src.core.rerank_client import RerankClient
                rerank_model_path = self.config.get('rerank_model')
                if rerank_model_path:
                    self.rerank_client = RerankClient(
                        model_path=rerank_model_path,
                        device=self.config.get('device', 'cuda')
                    )
                    if self.rerank_client.is_available():
                        logger.info("重排序客户端已初始化")
                    else:
                        logger.warning("重排序客户端初始化失败，将禁用重排序功能")
                        self.rerank_client = None
                else:
                    logger.info("未提供重排序模型路径，重排序功能已禁用")
                    self.rerank_client = None
            except Exception as e:
                logger.warning(f"重排序客户端初始化失败: {e}")
                self.rerank_client = None
    
    def build_indices(self, documents: List[str]):
        """构建混合检索索引"""
        # 构建稀疏检索索引
        if self.sparse_retriever and hasattr(self.sparse_retriever, 'build_index'):
            try:
                self.sparse_retriever.build_index(documents)
                logger.info(f"BM25索引构建完成: {len(documents)} 个文档")
            except Exception as e:
                logger.error(f"BM25索引构建失败: {e}")
        
        # 稠密检索的索引构建在向量数据库中自动完成
        logger.info("稠密检索索引构建完成")
    
    async def retrieve(self, query: str, domain: str = None, top_k: int = 5) -> List[RetrievalResult]:
        """混合检索 - 修复异步调用问题"""
        try:
            # 1. 稠密检索 - 修复：使用await调用异步方法
            dense_results = await self.dense_retriever.retrieve(query, domain, top_k * 2)
            
            # 2. 稀疏检索（如果启用）
            sparse_results = []
            if self.sparse_retriever:
                # 如果稀疏检索器是异步的，使用await
                if hasattr(self.sparse_retriever.retrieve, '__await__'):
                    sparse_results = await self.sparse_retriever.retrieve(query, domain, top_k * 2)
                else:
                    sparse_results = self.sparse_retriever.retrieve(query, domain, top_k * 2)
            
            # 3. 结果融合
            all_results = self._fuse_results(dense_results, sparse_results, top_k * 2)
            
            # 4. 重排序（如果启用）- 修复：使用await调用异步方法
            if self.rerank_client and len(all_results) > 1:
                try:
                    all_results = await self._rerank_results(query, all_results)
                except Exception as rerank_error:
                    logger.error(f"重排序失败，跳过重排序: {rerank_error}")
                    # 重排序失败不影响主要检索功能
            
            # 5. 截断到top_k
            final_results = all_results[:top_k]
            
            logger.info(f"混合检索完成: {len(final_results)} 个结果")
            return final_results
            
        except Exception as e:
            logger.error(f"混合检索失败: {e}")
            return []
    
    def _fuse_results(self, dense_results: List[RetrievalResult], 
                     sparse_results: List[RetrievalResult], 
                     top_k: int) -> List[RetrievalResult]:
        """结果融合 - 使用RRF（Reciprocal Rank Fusion）"""
        fused_results = {}
        
        # 融合稠密检索结果
        for i, result in enumerate(dense_results):
            content_key = result.content[:100]  # 使用内容前100字符作为key
            if content_key not in fused_results:
                fused_results[content_key] = {
                    'result': result,
                    'dense_rank': i + 1,
                    'sparse_rank': float('inf')
                }
            else:
                fused_results[content_key]['dense_rank'] = i + 1
        
        # 融合稀疏检索结果
        for i, result in enumerate(sparse_results):
            content_key = result.content[:100]
            if content_key in fused_results:
                fused_results[content_key]['sparse_rank'] = i + 1
            else:
                fused_results[content_key] = {
                    'result': result,
                    'dense_rank': float('inf'),
                    'sparse_rank': i + 1
                }
        
        # 计算RRF分数
        k = 60  # RRF参数
        scored_results = []
        for key, data in fused_results.items():
            rrf_score = (1 / (k + data['dense_rank'])) + (1 / (k + data['sparse_rank']))
            scored_results.append((data['result'], rrf_score))
        
        # 按RRF分数排序
        scored_results.sort(key=lambda x: x[1], reverse=True)
        
        return [result for result, _ in scored_results[:top_k]]
    
    async def _rerank_results(self, query: str, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """重排序结果 - 修复异步调用"""
        try:
            # 准备重排序数据
            rerank_data = []
            for result in results:
                rerank_data.append({
                    'content': result.content,
                    'metadata': result.metadata,
                    'score': result.score
                })
            
            # 执行重排序 - 修复：使用await调用异步方法
            reranked_data = await self.rerank_client.rerank(query, rerank_data)
            
            # 转换回RetrievalResult格式
            reranked_results = []
            for i, item in enumerate(reranked_data):
                reranked_results.append(RetrievalResult(
                    content=item['content'],
                    metadata=item['metadata'],
                    score=item.get('rerank_score', 1.0 - (i * 0.1)),
                    source=f"hybrid_reranked_{results[i].source}"
                ))
            
            return reranked_results
            
        except Exception as e:
            logger.error(f"异步重排序失败: {e}")
            # 如果异步重排序失败，尝试同步重排序
            try:
                logger.info("尝试同步重排序...")
                rerank_data = []
                for result in results:
                    rerank_data.append({
                        'content': result.content,
                        'metadata': result.metadata,
                        'score': result.score
                    })
                
                reranked_data = self.rerank_client.rerank_sync(query, rerank_data)
                
                reranked_results = []
                for i, item in enumerate(reranked_data):
                    reranked_results.append(RetrievalResult(
                        content=item['content'],
                        metadata=item['metadata'],
                        score=item.get('rerank_score', 1.0 - (i * 0.1)),
                        source=f"hybrid_reranked_sync_{results[i].source}"
                    ))
                
                logger.info("同步重排序成功")
                return reranked_results
            except Exception as sync_e:
                logger.error(f"同步重排序也失败: {sync_e}")
                return results
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        stats = {
            "type": "hybrid_retriever",
            "bm25_enabled": self.sparse_retriever is not None,
            "rerank_enabled": self.rerank_client is not None and self.rerank_client.is_available(),
            "dense_retriever": self.dense_retriever.get_stats() if self.dense_retriever else None
        }
        
        if self.sparse_retriever:
            stats["sparse_retriever"] = self.sparse_retriever.get_stats()
            
        return stats