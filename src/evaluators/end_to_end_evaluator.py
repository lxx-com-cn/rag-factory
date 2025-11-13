# ===== src/evaluators/end_to_end_evaluator.py =====
import logging
from typing import List, Dict, Any
from .retrieval_evaluator import RetrievalEvaluator
from .generation_evaluator import GenerationEvaluator

logger = logging.getLogger(__name__)

class EndToEndEvaluator:
    """端到端评估器"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.retrieval_evaluator = RetrievalEvaluator(config)
        self.generation_evaluator = GenerationEvaluator(config)
    
    def evaluate(self, test_data: List[Dict], rag_engine, llm_client) -> Dict[str, Any]:
        """端到端评估"""
        all_predictions = []
        all_references = []
        all_retrieval_results = []
        
        for i, test_case in enumerate(test_data):
            try:
                question = test_case['question']
                reference_answer = test_case.get('answer', '')
                ground_truth_docs = test_case.get('relevant_docs', [])
                
                logger.info(f"评估测试用例 {i+1}/{len(test_data)}: {question}")
                
                # 执行RAG生成
                response, retrieval_results = rag_engine.rag_generate(
                    query=question,
                    domain=self.config.get('domain', 'general'),
                    llm_client=llm_client
                )
                
                # 收集结果
                all_predictions.append(response)
                all_references.append(reference_answer)
                all_retrieval_results.append([r.content for r in retrieval_results])
                
            except Exception as e:
                logger.error(f"测试用例评估失败: {e}")
                continue
        
        # 评估检索性能
        ground_truth_docs_list = [test_case.get('relevant_docs', []) for test_case in test_data]
        retrieval_metrics = self.retrieval_evaluator.evaluate(
            queries=[t['question'] for t in test_data],
            ground_truth=ground_truth_docs_list,
            retrieval_results=all_retrieval_results
        )
        
        # 评估生成质量
        generation_metrics = self.generation_evaluator.evaluate(all_predictions, all_references)
        
        # 综合评分
        overall_score = self._calculate_overall_score(retrieval_metrics, generation_metrics)
        
        results = {
            'retrieval_metrics': retrieval_metrics,
            'generation_metrics': generation_metrics,
            'overall_score': overall_score,
            'total_test_cases': len(test_data),
            'successful_cases': len(all_predictions)
        }
        
        logger.info(f"端到端评估完成: 总体评分 {overall_score:.4f}")
        return results
    
    def _calculate_overall_score(self, retrieval_metrics: Dict[str, float], 
                               generation_metrics: Dict[str, float]) -> float:
        """计算总体评分"""
        # 权重配置
        weights = self.config.get('metric_weights', {
            'retrieval': 0.4,
            'generation': 0.6
        })
        
        # 检索分数（主要看召回率和NDCG）
        retrieval_score = (
            retrieval_metrics.get('recall@k', 0) * 0.5 +
            retrieval_metrics.get('ndcg@k', 0) * 0.3 +
            retrieval_metrics.get('mrr', 0) * 0.2
        )
        
        # 生成分数（主要看ROUGE和BERTScore）
        generation_score = (
            generation_metrics.get('rougeL', 0) * 0.4 +
            generation_metrics.get('bertscore_f1', generation_metrics.get('bleu', 0)) * 0.4 +
            generation_metrics.get('length_ratio', 0.5) * 0.2  # 长度比例接近1最好
        )
        
        # 总体分数
        overall_score = (
            retrieval_score * weights['retrieval'] +
            generation_score * weights['generation']
        )
        
        return overall_score
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """生成评估报告"""
        report = [
            "RAG系统端到端评估报告",
            "=" * 50,
            f"测试用例总数: {results['total_test_cases']}",
            f"成功执行: {results['successful_cases']}",
            f"总体评分: {results['overall_score']:.4f}",
            "",
            "检索指标:",
            f"  - 精确率@K: {results['retrieval_metrics'].get('precision@k', 0):.4f}",
            f"  - 召回率@K: {results['retrieval_metrics'].get('recall@k', 0):.4f}",
            f"  - F1@K: {results['retrieval_metrics'].get('f1@k', 0):.4f}",
            f"  - NDCG@K: {results['retrieval_metrics'].get('ndcg@k', 0):.4f}",
            f"  - MRR: {results['retrieval_metrics'].get('mrr', 0):.4f}",
            "",
            "生成指标:",
            f"  - ROUGE-1: {results['generation_metrics'].get('rouge1', 0):.4f}",
            f"  - ROUGE-2: {results['generation_metrics'].get('rouge2', 0):.4f}",
            f"  - ROUGE-L: {results['generation_metrics'].get('rougeL', 0):.4f}",
            f"  - BLEU: {results['generation_metrics'].get('bleu', 0):.4f}",
            f"  - BERTScore F1: {results['generation_metrics'].get('bertscore_f1', 0):.4f}"
        ]
        
        return "\n".join(report)