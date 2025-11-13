# ===== src/commands/validate_command.py =====
import os
import json
import logging
import asyncio
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
from src.utils.config_manager import ConfigManager

logger = logging.getLogger(__name__)

class ValidateCommand:
    """知识库验证命令 - 重构版本：支持多领域和数据驱动"""
    
    def __init__(self, args):
        self.args = args
        
    async def execute(self) -> bool:
        """执行验证命令 - 异步版本"""
        try:
            from src.core.rag_engine import RAGEngine
            
            # 使用 ConfigManager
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
            
            # 加载测试查询
            test_queries = await self._load_test_queries()
            if not test_queries:
                logger.error("没有找到测试查询")
                return False
            
            # 执行验证
            results = await self._run_validation(rag_engine, test_queries)
            
            # 计算综合指标
            metrics = self._calculate_metrics(results)
            
            # 保存结果
            self._save_results(results, metrics)
            
            # 生成验证报告
            self._generate_report(results, metrics)
            
            logger.info(f"验证完成: {len(results)} 个测试查询")
            return True
            
        except Exception as e:
            logger.error(f"验证命令执行失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False
    
    async def _load_test_queries(self) -> List[Dict[str, Any]]:
        """加载测试查询 - 支持多领域和数据驱动"""
        test_queries = []
        
        # 1. 优先从指定文件加载
        if self.args.test_queries and Path(self.args.test_queries).exists():
            try:
                test_queries = self._load_from_file(self.args.test_queries)
                logger.info(f"从指定文件加载测试查询: {len(test_queries)} 个")
                return test_queries
            except Exception as e:
                logger.warning(f"加载指定测试查询文件失败: {e}")
        
        # 2. 从领域目录加载
        domain_test_file = Path("evaluation") / self.args.domain / "test_queries.json"
        if domain_test_file.exists():
            try:
                test_queries = self._load_from_file(domain_test_file)
                logger.info(f"从领域文件加载测试查询: {len(test_queries)} 个")
                return test_queries
            except Exception as e:
                logger.warning(f"加载领域测试查询文件失败: {e}")
        
        # 3. 使用默认测试查询
        default_test_file = Path("evaluation") / "general" / "test_queries.json"
        if default_test_file.exists():
            try:
                test_queries = self._load_from_file(default_test_file)
                logger.info(f"从默认文件加载测试查询: {len(test_queries)} 个")
                return test_queries
            except Exception as e:
                logger.warning(f"加载默认测试查询文件失败: {e}")
        
        # 4. 最后的fallback
        if not test_queries:
            test_queries = self._get_fallback_test_queries()
            logger.info(f"使用fallback测试查询: {len(test_queries)} 个")
        
        return test_queries
    
    def _load_from_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """从文件加载测试查询"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # 支持多种文件格式
        if isinstance(data, list):
            return data
        elif isinstance(data, dict):
            if 'queries' in data:
                return data['queries']
            elif 'questions' in data:
                return data['questions']
            else:
                # 如果是单个查询对象，包装成列表
                if 'question' in data:
                    return [data]
        
        logger.warning(f"不支持的测试查询文件格式: {file_path}")
        return []
    
    def _get_fallback_test_queries(self) -> List[Dict[str, Any]]:
        """获取fallback测试查询（最小集）"""
        return [
            {
                "question": "什么是糖尿病？",
                "relevant_docs": ["糖尿病是一种慢性代谢性疾病，主要特征是血糖水平持续升高。"]
            },
            {
                "question": "高血压的治疗方法有哪些？", 
                "relevant_docs": ["高血压的治疗包括生活方式干预和药物治疗。生活方式干预包括低盐饮食、适量运动、控制体重等。"]
            },
            {
                "question": "心脏病的危险因素是什么？",
                "relevant_docs": ["心脏病的危险因素包括高血压、高血脂、糖尿病、吸烟、肥胖、缺乏运动等。"]
            }
        ]
    
    async def _run_validation(self, rag_engine, test_queries: List[Dict]) -> List[Dict[str, Any]]:
        """运行验证测试 - 异步版本"""
        results = []
        
        for i, query_data in enumerate(test_queries):
            try:
                question = query_data['question']
                relevant_docs = query_data.get('relevant_docs', [])
                
                logger.info(f"验证测试 {i+1}/{len(test_queries)}: {question}")
                
                # 执行检索 - 使用await调用异步方法
                retrieval_results = await rag_engine.retrieve(
                    query=question,
                    domain=self.args.domain,
                    top_k=self.args.top_k
                )
                
                # 计算检索指标
                retrieval_metrics = self._calculate_retrieval_metrics(
                    retrieval_results, relevant_docs
                )
                
                # 记录结果
                result = {
                    'query': question,
                    'relevant_docs': relevant_docs,
                    'retrieved_docs': [
                        {
                            'content': r.content[:200] + "..." if len(r.content) > 200 else r.content,
                            'score': r.score,
                            'source': r.source
                        }
                        for r in retrieval_results
                    ],
                    'retrieval_count': len(retrieval_results),
                    'relevant_count': len(relevant_docs),
                    'metrics': retrieval_metrics,
                    'success': retrieval_metrics['recall'] > 0 or retrieval_metrics['precision'] > 0
                }
                
                results.append(result)
                
                logger.info(f"检索指标 - 召回率: {retrieval_metrics['recall']:.3f}, "
                          f"精确率: {retrieval_metrics['precision']:.3f}")
                
            except Exception as e:
                logger.error(f"验证测试失败 '{query_data.get('question', '')}': {e}")
                results.append({
                    'query': query_data.get('question', ''),
                    'error': str(e),
                    'success': False
                })
        
        return results
    
    def _calculate_retrieval_metrics(self, retrieval_results: List, relevant_docs: List[str]) -> Dict[str, float]:
        """计算检索指标"""
        if not retrieval_results or not relevant_docs:
            return {
                'recall': 0.0,
                'precision': 0.0,
                'f1': 0.0,
                'ndcg': 0.0,
                'mrr': 0.0
            }
        
        # 计算召回率和精确率
        retrieved_contents = [r.content for r in retrieval_results]
        matched_count = 0
        
        for rel_doc in relevant_docs:
            for ret_doc in retrieved_contents:
                # 简单的文本匹配（可升级为语义匹配）
                if self._is_relevant(ret_doc, rel_doc):
                    matched_count += 1
                    break
        
        recall = matched_count / len(relevant_docs) if relevant_docs else 0
        precision = matched_count / len(retrieved_contents) if retrieved_contents else 0
        f1 = 2 * recall * precision / (recall + precision) if (recall + precision) > 0 else 0
        
        # 计算NDCG
        ndcg = self._calculate_ndcg(retrieved_contents, relevant_docs)
        
        # 计算MRR
        mrr = self._calculate_mrr(retrieved_contents, relevant_docs)
        
        return {
            'recall': recall,
            'precision': precision,
            'f1': f1,
            'ndcg': ndcg,
            'mrr': mrr
        }
    
    def _is_relevant(self, retrieved_doc: str, relevant_doc: str) -> bool:
        """判断检索文档是否相关"""
        # 简单的文本重叠度计算
        retrieved_words = set(retrieved_doc.lower().split())
        relevant_words = set(relevant_doc.lower().split())
        
        if not relevant_words:
            return False
        
        overlap = len(retrieved_words & relevant_words)
        overlap_ratio = overlap / len(relevant_words)
        
        # 如果重叠度超过30%，认为是相关文档
        return overlap_ratio > 0.3
    
    def _calculate_ndcg(self, retrieved: List[str], relevant: List[str]) -> float:
        """计算NDCG"""
        if not retrieved or not relevant:
            return 0.0
        
        # 计算DCG
        dcg = 0
        for i, ret_doc in enumerate(retrieved):
            relevance = 1 if any(self._is_relevant(ret_doc, rel_doc) for rel_doc in relevant) else 0
            dcg += relevance / np.log2(i + 2)  # i+2 because i starts from 0
        
        # 计算IDCG
        ideal_relevance = [1] * min(len(relevant), len(retrieved))
        idcg = sum(rel / np.log2(i + 2) for i, rel in enumerate(ideal_relevance))
        
        return dcg / idcg if idcg > 0 else 0
    
    def _calculate_mrr(self, retrieved: List[str], relevant: List[str]) -> float:
        """计算MRR"""
        if not retrieved or not relevant:
            return 0.0
        
        for i, ret_doc in enumerate(retrieved):
            if any(self._is_relevant(ret_doc, rel_doc) for rel_doc in relevant):
                return 1 / (i + 1)
        
        return 0.0
    
    def _calculate_metrics(self, results: List[Dict]) -> Dict[str, Any]:
        """计算综合指标"""
        if not results:
            return {}
        
        # 计算平均指标
        metrics_list = [r.get('metrics', {}) for r in results if r.get('metrics')]
        
        if not metrics_list:
            return {}
        
        avg_metrics = {}
        for key in metrics_list[0].keys():
            values = [m[key] for m in metrics_list if key in m]
            avg_metrics[f'avg_{key}'] = np.mean(values) if values else 0
        
        # 计算成功率
        successful_tests = sum(1 for r in results if r.get('success', False))
        total_tests = len(results)
        success_rate = successful_tests / total_tests if total_tests > 0 else 0
        
        return {
            **avg_metrics,
            'total_tests': total_tests,
            'successful_tests': successful_tests,
            'success_rate': success_rate,
            'domain': self.args.domain,
            'knowledge_base': self.args.knowledge_base
        }
    
    def _save_results(self, results: List[Dict[str, Any]], metrics: Dict[str, Any]):
        """保存验证结果"""
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存详细结果
        results_file = output_dir / "validation_results.json"
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump({
                'summary': metrics,
                'detailed_results': results,
                'validation_config': {
                    'domain': self.args.domain,
                    'knowledge_base': self.args.knowledge_base,
                    'embedding_model': self.args.embedding_model,
                    'rerank_model': self.args.rerank_model,
                    'expansion_strategy': self.args.expansion_strategy,
                    'similarity_threshold': self.args.similarity_threshold,
                    'top_k': self.args.top_k,
                    'milvus_host': self.args.milvus_host,
                    'milvus_port': self.args.milvus_port,
                    'milvus_collection': self.args.milvus_collection
                }
            }, f, ensure_ascii=False, indent=2)
        
        logger.info(f"验证结果已保存: {results_file}")
    
    def _generate_report(self, results: List[Dict], metrics: Dict[str, Any]):
        """生成验证报告"""
        output_dir = Path(self.args.output_dir)
        
        # 生成文本报告
        report_file = output_dir / "validation_report.txt"
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("RAG知识库验证报告\n")
            f.write("=" * 60 + "\n")
            f.write(f"生成时间: {self._get_current_time()}\n")
            f.write(f"领域: {self.args.domain}\n")
            f.write(f"知识库: {self.args.knowledge_base}\n")
            f.write(f"嵌入模型: {self.args.embedding_model}\n")
            f.write(f"重排序模型: {self.args.rerank_model or '未启用'}\n")
            f.write(f"查询扩展: {self.args.expansion_strategy or '未启用'}\n")
            f.write(f"相似度阈值: {self.args.similarity_threshold}\n")
            f.write(f"检索数量: {self.args.top_k}\n")
            f.write(f"Milvus地址: {self.args.milvus_host}:{self.args.milvus_port}\n")
            f.write(f"Milvus集合: {self.args.milvus_collection or '默认'}\n")
            f.write("\n")
            
            f.write("验证统计:\n")
            f.write(f"  测试查询总数: {metrics.get('total_tests', 0)}\n")
            f.write(f"  成功测试数: {metrics.get('successful_tests', 0)}\n")
            f.write(f"  成功率: {metrics.get('success_rate', 0):.2%}\n")
            f.write("\n")
            
            f.write("平均指标:\n")
            f.write(f"  平均召回率: {metrics.get('avg_recall', 0):.3f}\n")
            f.write(f"  平均精确率: {metrics.get('avg_precision', 0):.3f}\n")
            f.write(f"  平均F1分数: {metrics.get('avg_f1', 0):.3f}\n")
            f.write(f"  平均NDCG: {metrics.get('avg_ndcg', 0):.3f}\n")
            f.write(f"  平均MRR: {metrics.get('avg_mrr', 0):.3f}\n")
            f.write("\n")
            
            f.write("详细结果:\n")
            for i, result in enumerate(results, 1):
                status = "✓" if result.get('success', False) else "✗"
                metrics = result.get('metrics', {})
                f.write(f"{i}. {status} {result['query']}\n")
                f.write(f"   召回率: {metrics.get('recall', 0):.3f}, "
                       f"精确率: {metrics.get('precision', 0):.3f}, "
                       f"F1: {metrics.get('f1', 0):.3f}\n")
                if not result.get('success', False) and 'error' in result:
                    f.write(f"   错误: {result['error']}\n")
        
        logger.info(f"验证报告已保存: {report_file}")
    
    def _get_current_time(self):
        """获取当前时间"""
        from datetime import datetime
        return datetime.now().strftime('%Y-%m-%d %H:%M:%S')