# ===== src/commands/evaluate_command.py =====
import logging
import json
import asyncio
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
from src.utils.config_manager import ConfigManager

logger = logging.getLogger(__name__)


class EvaluateCommand:
    """RAG系统评估命令 - 支持4-bit量化"""

    def __init__(self, args):
        self.args = args

    async def execute(self) -> bool:
        """执行评估命令 - 支持4-bit量化"""
        try:
            from src.core.rag_engine import RAGEngine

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

            # 加载数据集
            dataset = self._load_dataset(self.args.dataset)
            if not dataset:
                logger.error("没有找到评估数据集")
                return False

            results = {}

            if self.args.task == "retrieval":
                results = await self._evaluate_retrieval_async(config, dataset)
            elif self.args.task == "generation":
                results = await self._evaluate_generation_async(config, dataset)
            elif self.args.task == "end_to_end":
                results = await self._evaluate_end_to_end_async(config, dataset)
            else:
                logger.error(f"不支持的评估任务: {self.args.task}")
                return False

            # 保存结果
            self._save_results(results)

            logger.info(f"{self.args.task} 评估完成")
            return True

        except Exception as e:
            logger.error(f"评估命令执行失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    async def _evaluate_retrieval_async(self, config: Dict, dataset: List[Dict]) -> Dict[str, Any]:
        """异步评估检索性能"""
        from src.core.rag_engine import RAGEngine
        from src.evaluators.retrieval_evaluator import RetrievalEvaluator

        # 初始化RAG引擎
        rag_engine = RAGEngine(config)

        # 传递embedding_model_path给评估器
        evaluator = RetrievalEvaluator(
            config=config,
            embedding_model_path=self.args.embedding_model
        )

        all_queries = []
        all_ground_truth_docs = []
        all_retrieved_docs = []

        logger.info(f"开始检索评估，共 {len(dataset)} 个测试用例")

        for i, item in enumerate(dataset):
            query = item['question']
            ground_truth_docs = item.get('relevant_docs', [])

            try:
                # 异步执行检索
                retrieval_results = await rag_engine.retrieve(
                    query=query,
                    domain=self.args.domain,
                    top_k=5
                )
                retrieved_contents = [r.content for r in retrieval_results]

                all_queries.append(query)
                all_ground_truth_docs.append(ground_truth_docs)
                all_retrieved_docs.append(retrieved_contents)

                if (i + 1) % 5 == 0:
                    logger.info(f"检索评估进度: {i + 1}/{len(dataset)}")

            except Exception as e:
                logger.error(f"检索评估失败 '{query}': {e}")
                all_queries.append(query)
                all_ground_truth_docs.append(ground_truth_docs)
                all_retrieved_docs.append([])

        # 计算指标
        metrics = evaluator.evaluate(all_queries, all_ground_truth_docs, all_retrieved_docs)
        logger.info(f"检索评估完成: {metrics}")
        return metrics

    async def _evaluate_generation_async(self, config: Dict, dataset: List[Dict]) -> Dict[str, Any]:
        """异步评估生成质量 - 支持4-bit量化和中文指标"""
        if not self.args.model:
            logger.error("生成评估需要指定 --model 参数")
            return {}

        from src.core.model_loader import ModelLoader
        from src.evaluators.generation_evaluator import GenerationEvaluator

        # 加载生成模型 - 使用4-bit量化
        model_loader = ModelLoader()
        model, tokenizer = model_loader.load_model(
            self.args.model,
            self.args.adapter,
            load_in_4bit=True  # 启用4-bit量化
        )

        # 使用新的生成评估器
        evaluator = GenerationEvaluator(config)
        all_predictions = []
        all_references = []
        all_questions = []

        logger.info(f"开始生成评估，共 {len(dataset)} 个测试用例，使用4-bit量化和中文指标")

        for i, item in enumerate(dataset):
            # 这里需要实现一个不使用检索、直接生成答案的方法
            # 或者使用数据集提供的上下文
            # 简化实现：假设数据集已提供上下文
            context = " ".join(item.get('relevant_docs', []))
            question = item['question']
            ground_truth = item.get('answer', '')  # 使用answer字段

            # 构建提示词
            prompt = f"根据以下信息回答问题：\n{context}\n\n问题：{question}\n回答："

            # 生成答案 - 在事件循环中运行同步生成
            try:
                generated_answer = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._generate_answer(model, tokenizer, prompt)
                )
                all_predictions.append(generated_answer)
                all_references.append(ground_truth)
                all_questions.append(question)

                if (i + 1) % 3 == 0:
                    logger.info(f"生成评估进度: {i + 1}/{len(dataset)}")

            except Exception as e:
                logger.error(f"生成评估失败 '{question}': {e}")
                all_predictions.append("")
                all_references.append(ground_truth)
                all_questions.append(question)

        # 计算指标 - 使用命令行指定的metrics参数
        requested_metrics = getattr(self.args, 'metrics', ['rouge', 'bleu', 'bertscore'])
        metrics = evaluator.evaluate(all_predictions, all_references, requested_metrics)

        # 添加详细分析
        analysis = evaluator.evaluate_with_analysis(all_predictions, all_references, all_questions)

        logger.info(f"生成评估完成: {metrics}")
        return analysis

    async def _evaluate_end_to_end_async(self, config: Dict, dataset: List[Dict]) -> Dict[str, Any]:
        """异步端到端评估 - 支持4-bit量化"""
        if not self.args.model:
            logger.error("端到端评估需要指定 --model 参数")
            return {}

        from src.core.rag_engine import RAGEngine
        from src.core.model_loader import ModelLoader

        # 初始化RAG引擎和LLM - 使用4-bit量化
        rag_engine = RAGEngine(config)
        model_loader = ModelLoader()
        model, tokenizer = model_loader.load_model(
            self.args.model,
            self.args.adapter,
            load_in_4bit=True  # 启用4-bit量化
        )

        logger.info(f"开始端到端评估，共 {len(dataset)} 个测试用例，使用4-bit量化")

        # 由于EndToEndEvaluator是同步的，我们在线程中运行它
        try:
            from src.evaluators.end_to_end_evaluator import EndToEndEvaluator
            evaluator = EndToEndEvaluator(config)

            # 在线程中运行同步的端到端评估
            loop = asyncio.get_event_loop()
            results = await loop.run_in_executor(
                None,
                lambda: evaluator.evaluate(dataset, rag_engine, (model, tokenizer))
            )
            logger.info(f"端到端评估完成: 总体评分 {results.get('overall_score', 0):.4f}")
            return results

        except Exception as e:
            logger.error(f"端到端评估失败: {e}")
            return {}

    def _generate_answer(self, model, tokenizer, prompt: str) -> str:
        """使用模型生成答案（同步方法）"""
        try:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)

            # 将输入移到模型所在设备
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

            outputs = model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                do_sample=True,
                pad_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 移除提示部分，只返回新生成的内容
            answer = generated_text[len(prompt):].strip()
            return answer
        except Exception as e:
            logger.error(f"生成答案失败: {e}")
            return ""

    def _load_dataset(self, dataset_path: str) -> List[Dict[str, Any]]:
        """加载评估数据集 - 修复格式解析"""
        path = Path(dataset_path)
        if not path.exists():
            logger.error(f"数据集文件不存在: {dataset_path}")
            return []

        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # 支持多种格式
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and 'questions' in data:
                # 处理新的JSON格式，包含questions数组
                questions = data['questions']
                # 确保每个问题都有必要的字段
                for q in questions:
                    if 'question' not in q:
                        logger.warning(f"问题缺少'question'字段: {q}")
                    if 'answer' not in q:
                        logger.warning(f"问题缺少'answer'字段: {q}")
                return questions
            elif isinstance(data, dict) and 'test_cases' in data:
                return data['test_cases']
            else:
                logger.error("数据集格式不正确，应为列表或包含'questions'/'test_cases'键的字典")
                return []
        except Exception as e:
            logger.error(f"加载数据集失败: {e}")
            return []

    def _convert_numpy_types(self, obj):
        """递归转换numpy数据类型为Python原生类型，确保JSON可序列化"""
        if isinstance(obj, dict):
            return {k: self._convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_numpy_types(item) for item in obj)
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64, np.int16, np.int8)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return self._convert_numpy_types(obj.tolist())
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return obj

    def _save_results(self, results: Dict[str, Any]):
        """保存评估结果 - 修复JSON序列化问题"""
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 转换numpy类型为Python原生类型
        serializable_results = self._convert_numpy_types(results)

        results_file = output_dir / f"{self.args.task}_evaluation_results.json"
        try:
            with open(results_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'task': self.args.task,
                    'domain': self.args.domain,
                    'metrics': self.args.metrics,
                    'results': serializable_results,
                    'config': {
                        'model': self.args.model,
                        'adapter': self.args.adapter,
                        'embedding_model': self.args.embedding_model,
                        'rerank_model': self.args.rerank_model,
                        'expansion_strategy': self.args.expansion_strategy,
                        'milvus_host': self.args.milvus_host,
                        'milvus_port': self.args.milvus_port,
                        'milvus_collection': self.args.milvus_collection,
                        'quantization': '4bit'  # 记录量化信息
                    }
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存结果文件失败: {e}")
            # 尝试只保存基本结果
            try:
                with open(results_file, 'w', encoding='utf-8') as f:
                    json.dump({
                        'task': self.args.task,
                        'domain': self.args.domain,
                        'error': f"结果序列化失败: {str(e)}"
                    }, f, ensure_ascii=False, indent=2)
            except:
                pass
            return

        # 生成文本报告
        report_file = output_dir / f"{self.args.task}_evaluation_report.txt"
        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(f"RAG系统评估报告 - {self.args.task}\n")
                f.write("=" * 50 + "\n")
                f.write(f"任务: {self.args.task}\n")
                f.write(f"领域: {self.args.domain}\n")
                f.write(f"数据集: {self.args.dataset}\n")
                f.write(f"指标: {', '.join(self.args.metrics)}\n")
                f.write(f"模型: {self.args.model or '未指定'}\n")
                f.write(f"适配器: {self.args.adapter or '未指定'}\n")
                f.write(f"量化: 4-bit\n")  # 添加量化信息
                f.write(f"Milvus: {self.args.milvus_host}:{self.args.milvus_port}\n")
                f.write(f"集合: {self.args.milvus_collection or '默认'}\n")
                f.write("\n评估结果:\n")

                # 递归打印嵌套的字典结果
                def write_metrics(metrics_dict, indent_level=0):
                    indent = "  " * indent_level
                    for key, value in metrics_dict.items():
                        if isinstance(value, dict):
                            f.write(f"{indent}{key}:\n")
                            write_metrics(value, indent_level + 1)
                        elif isinstance(value, (float, np.float32, np.float64)):
                            f.write(f"{indent}{key}: {float(value):.4f}\n")
                        elif isinstance(value, list):
                            f.write(f"{indent}{key}: [列表，长度={len(value)}]\n")
                        else:
                            f.write(f"{indent}{key}: {value}\n")

                write_metrics(serializable_results)

            logger.info(f"评估报告已保存: {report_file}")
        except Exception as e:
            logger.error(f"保存报告文件失败: {e}")

        logger.info(f"评估结果已保存: {results_file}")