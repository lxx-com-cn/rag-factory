# ===== src/evaluators/generation_evaluator.py =====
import logging
import numpy as np
from typing import List, Dict, Any
from .chinese_metrics import ChineseMetricsCalculator

logger = logging.getLogger(__name__)

class GenerationEvaluator:
    """生成评估器 - 支持中文指标和本地BERT"""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        
        # 从配置获取BERT路径，如果没有则使用默认路径
        bert_path = self.config.get('bert_base_chinese_path', '/home/yaoxp/models/bert-base-chinese/')
        self.metrics_calculator = ChineseMetricsCalculator(bert_base_chinese_path=bert_path)
        
        self.supported_metrics = ['rouge', 'bleu', 'bertscore', 'length']
    
    def evaluate(self, predictions: List[str], references: List[str], 
                metrics: List[str] = None) -> Dict[str, float]:
        """评估生成质量"""
        if not predictions or not references:
            logger.error("预测结果或参考结果为空")
            return {}
        
        if len(predictions) != len(references):
            logger.warning(f"预测数量({len(predictions)})和参考数量({len(references)})不匹配")
            # 截取到相同长度
            min_len = min(len(predictions), len(references))
            predictions = predictions[:min_len]
            references = references[:min_len]
        
        # 使用指定的指标或默认支持的所有指标
        metrics_to_calc = metrics or self.supported_metrics
        
        results = {}
        
        try:
            # 计算所有指标
            all_metrics = self.metrics_calculator.calculate_all_metrics(predictions, references)
            
            # 根据请求的指标过滤结果
            for metric in metrics_to_calc:
                if metric == 'rouge':
                    results.update({k: v for k, v in all_metrics.items() if k.startswith('rouge')})
                elif metric == 'bleu':
                    results.update({k: v for k, v in all_metrics.items() if k.startswith('bleu')})
                elif metric == 'bertscore':
                    results.update({k: v for k, v in all_metrics.items() if k.startswith('bertscore')})
                elif metric == 'length':
                    results.update({k: v for k, v in all_metrics.items() if 'length' in k or 'words' in k})
            
            # 如果没有指定具体指标，返回主要指标
            if not metrics:
                main_metrics = {
                    'rouge-1': all_metrics.get('rouge-1', 0),
                    'rouge-2': all_metrics.get('rouge-2', 0),
                    'rouge-l': all_metrics.get('rouge-l', 0),
                    'bleu': all_metrics.get('bleu', 0),
                    'bertscore_f1': all_metrics.get('bertscore_f1', 0)
                }
                results.update(main_metrics)
            
            logger.info(f"生成评估完成: 共计算 {len(results)} 个指标")
            
        except Exception as e:
            logger.error(f"生成评估过程失败: {e}")
            # 返回空指标
            for metric in metrics_to_calc:
                if metric == 'rouge':
                    results.update({'rouge-1': 0.0, 'rouge-2': 0.0, 'rouge-l': 0.0})
                elif metric == 'bleu':
                    results.update({'bleu': 0.0})
                elif metric == 'bertscore':
                    results.update({'bertscore_f1': 0.0})
        
        return results
    
    def evaluate_with_analysis(self, predictions: List[str], references: List[str],
                             questions: List[str] = None) -> Dict[str, Any]:
        """带详细分析的评估"""
        base_metrics = self.evaluate(predictions, references)
        
        # 添加详细分析
        analysis = {
            'metrics': base_metrics,
            'counts': {
                'total_samples': len(predictions),
                'empty_predictions': sum(1 for p in predictions if not p.strip()),
                'empty_references': sum(1 for r in references if not r.strip())
            },
            'examples': self._get_example_comparisons(predictions, references, questions, n_examples=3)
        }
        
        return analysis
    
    def _get_example_comparisons(self, predictions: List[str], references: List[str],
                               questions: List[str] = None, n_examples: int = 3) -> List[Dict]:
        """获取示例比较"""
        examples = []
        
        # 选择几个示例展示
        indices = np.random.choice(len(predictions), min(n_examples, len(predictions)), replace=False)
        
        for idx in indices:
            example = {
                'prediction': predictions[idx],
                'reference': references[idx]
            }
            
            if questions and idx < len(questions):
                example['question'] = questions[idx]
            
            examples.append(example)
        
        return examples