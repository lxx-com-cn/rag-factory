# ===== src/retrievers/sparse_retriever.py =====
import logging
import numpy as np
from typing import List, Dict, Any
from .base_retriever import BaseRetriever, RetrievalResult

logger = logging.getLogger(__name__)

class SparseRetriever(BaseRetriever):
    """稀疏检索器 - 基于BM25算法"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.tokenized_corpus = []
        self.corpus = []
        self.bm25 = None
        self._initialize_components()
    
    def _initialize_components(self):
        """初始化组件"""
        try:
            # 延迟导入，避免强依赖
            import jieba
            from rank_bm25 import BM25Okapi
            self.jieba = jieba
            self.BM25Okapi = BM25Okapi
            logger.info("BM25组件初始化完成")
        except ImportError as e:
            logger.error(f"BM25依赖库未安装: {e}")
            raise
    
    def build_index(self, documents: List[str]):
        """构建BM25索引"""
        if not documents:
            logger.warning("文档列表为空，无法构建索引")
            return
        
        try:
            self.corpus = documents
            # 分词处理
            self.tokenized_corpus = [list(self.jieba.cut(doc)) for doc in documents]
            # 构建BM25索引
            self.bm25 = self.BM25Okapi(self.tokenized_corpus)
            logger.info(f"BM25索引构建完成: {len(documents)} 个文档")
        except Exception as e:
            logger.error(f"BM25索引构建失败: {e}")
            raise
    
    def retrieve(self, query: str, domain: str = None, top_k: int = 5) -> List[RetrievalResult]:
        """BM25检索"""
        if not self.bm25:
            logger.warning("BM25索引未构建，无法检索")
            return []
        
        try:
            # 查询分词
            tokenized_query = list(self.jieba.cut(query))
            
            # 计算BM25分数
            scores = self.bm25.get_scores(tokenized_query)
            
            # 获取top_k结果
            top_indices = np.argsort(scores)[::-1][:top_k]
            
            # 构建检索结果
            results = []
            for idx in top_indices:
                if scores[idx] > 0:  # 只返回分数大于0的结果
                    results.append(RetrievalResult(
                        content=self.corpus[idx],
                        metadata={'bm25_score': float(scores[idx])},
                        score=float(scores[idx]),
                        source="bm25_retrieval"
                    ))
            
            logger.info(f"BM25检索完成: {len(results)} 个结果")
            return results
            
        except Exception as e:
            logger.error(f"BM25检索失败: {e}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """获取统计信息"""
        return {
            "type": "sparse_retriever",
            "index_built": self.bm25 is not None,
            "document_count": len(self.corpus) if self.corpus else 0,
            "algorithm": "BM25"
        }