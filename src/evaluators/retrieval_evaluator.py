# ===== src/evaluators/retrieval_evaluator.py =====
import logging
import numpy as np
from typing import List, Dict, Any

logger = logging.getLogger(__name__)

class RetrievalEvaluator:
    """检索评估器"""
    
    def __init__(self, config: Dict[str, Any] = None, embedding_model_path: str = None):
        self.config = config or {}
        self.embedding_model_path = embedding_model_path
        self.embedding_client = None
        
        # 只有在提供了embedding_model_path时才初始化embedding_client
        if self.embedding_model_path:
            try:
                from src.core.embedding_client import EmbeddingClient
                self.embedding_client = EmbeddingClient(model_path=self.embedding_model_path)
                logger.info(f"评估器嵌入客户端已初始化: {self.embedding_model_path}")
            except Exception as e:
                logger.warning(f"评估器嵌入客户端初始化失败: {e}")
                self.embedding_client = None
    
    def evaluate(self, queries: List[str], ground_truth: List[List[str]], 
                retrieval_results: List[List[str]]) -> Dict[str, float]:
        """评估检索性能"""
        metrics = {}
        
        # 基础指标
        metrics.update(self._calculate_precision_recall(queries, ground_truth, retrieval_results))
        
        # 高级指标
        metrics.update(self._calculate_ndcg(ground_truth, retrieval_results))
        metrics.update(self._calculate_mrr(ground_truth, retrieval_results))
        
        # 语义相似度指标（只有在embedding_client可用时才计算）
        if self.config.get('enable_semantic_evaluation', True) and self.embedding_client:
            try:
                metrics.update(self._calculate_semantic_similarity(ground_truth, retrieval_results))
            except Exception as e:
                logger.warning(f"语义相似度计算失败: {e}")
                # 不抛出异常，继续其他指标计算
        
        logger.info(f"检索评估完成: {metrics}")
        return metrics
    
    def _calculate_precision_recall(self, queries: List[str], ground_truth: List[List[str]], 
                                  retrieval_results: List[List[str]]) -> Dict[str, float]:
        """计算精确率和召回率"""
        precisions = []
        recalls = []
        f1_scores = []
        
        for i, (gt_docs, ret_docs) in enumerate(zip(ground_truth, retrieval_results)):
            if not gt_docs:
                continue
                
            # 计算匹配的文档数
            matched = 0
            for ret_doc in ret_docs:
                if self._is_relevant(ret_doc, gt_docs):
                    matched += 1
            
            precision = matched / len(ret_docs) if ret_docs else 0
            recall = matched / len(gt_docs) if gt_docs else 0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        # 确保所有值都是Python原生float类型
        return {
            'precision@k': float(np.mean(precisions)),
            'recall@k': float(np.mean(recalls)),
            'f1@k': float(np.mean(f1_scores))
        }
    
    def _calculate_ndcg(self, ground_truth: List[List[str]], 
                       retrieval_results: List[List[str]]) -> Dict[str, float]:
        """计算NDCG"""
        ndcg_scores = []
        
        for gt_docs, ret_docs in zip(ground_truth, retrieval_results):
            if not gt_docs or not ret_docs:
                continue
            
            # 计算DCG
            dcg = 0
            for i, ret_doc in enumerate(ret_docs):
                relevance = 1 if self._is_relevant(ret_doc, gt_docs) else 0
                dcg += relevance / np.log2(i + 2)  # i+2 because i starts from 0
            
            # 计算IDCG
            ideal_relevance = [1] * min(len(gt_docs), len(ret_docs))
            idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevance))
            
            ndcg = dcg / idcg if idcg > 0 else 0
            ndcg_scores.append(ndcg)
        
        # 确保所有值都是Python原生float类型
        return {
            'ndcg@k': float(np.mean(ndcg_scores) if ndcg_scores else 0)
        }
    
    def _calculate_mrr(self, ground_truth: List[List[str]], 
                      retrieval_results: List[List[str]]) -> Dict[str, float]:
        """计算MRR"""
        reciprocal_ranks = []
        
        for gt_docs, ret_docs in zip(ground_truth, retrieval_results):
            if not gt_docs:
                continue
            
            for i, ret_doc in enumerate(ret_docs):
                if self._is_relevant(ret_doc, gt_docs):
                    reciprocal_ranks.append(1 / (i + 1))
                    break
            else:
                reciprocal_ranks.append(0)
        
        # 确保所有值都是Python原生float类型
        return {
            'mrr': float(np.mean(reciprocal_ranks) if reciprocal_ranks else 0)
        }
    
    def _calculate_semantic_similarity(self, ground_truth: List[List[str]], 
                                     retrieval_results: List[List[str]]) -> Dict[str, float]:
        """计算语义相似度"""
        if not self.embedding_client:
            logger.warning("嵌入客户端不可用，跳过语义相似度计算")
            return {}
            
        similarity_scores = []
        
        for gt_docs, ret_docs in zip(ground_truth, retrieval_results):
            if not gt_docs or not ret_docs:
                continue
            
            try:
                # 生成嵌入
                gt_embeddings = self.embedding_client.embed(gt_docs)
                ret_embeddings = self.embedding_client.embed(ret_docs)
                
                # 计算相似度矩阵
                from sklearn.metrics.pairwise import cosine_similarity
                similarity_matrix = cosine_similarity(ret_embeddings, gt_embeddings)
                
                # 取最大相似度作为分数
                max_similarities = np.max(similarity_matrix, axis=1)
                avg_similarity = np.mean(max_similarities)
                similarity_scores.append(avg_similarity)
                
            except Exception as e:
                logger.warning(f"单个查询的语义相似度计算失败: {e}")
                continue
        
        # 确保所有值都是Python原生float类型
        return {
            'semantic_similarity': float(np.mean(similarity_scores) if similarity_scores else 0)
        }
    
    def _is_relevant(self, retrieved_doc: str, ground_truth_docs: List[str]) -> bool:
        """判断检索文档是否相关"""
        # 简单的文本匹配
        retrieved_words = set(retrieved_doc.lower().split())
        
        for gt_doc in ground_truth_docs:
            gt_words = set(gt_doc.lower().split())
            overlap = len(retrieved_words & gt_words)
            
            # 如果重叠度超过阈值，认为是相关文档
            if overlap >= min(3, len(gt_words) * 0.3):  # 至少3个词或30%重叠
                return True
        
        return False