# ===== src/core/rerank_client.py =====
import logging
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Dict, Any, Optional
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

class RerankClient:
    """重排序客户端 - 基于交叉编码器的重排序"""
    
    def __init__(self, model_path: str = None, device: str = None, max_length: int = 512):
        # 如果model_path为空，直接禁用重排序
        if not model_path:
            logger.info("未提供重排序模型路径，重排序功能已禁用")
            self.model = None
            self.tokenizer = None
            self.device = None
            self.is_available_flag = False
            return

        if not os.path.exists(model_path):
            logger.error(f"重排序模型路径不存在: {model_path}")
            self.model = None
            self.tokenizer = None
            self.device = None
            self.is_available_flag = False
            return

        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        self.is_available_flag = False
        
        try:
            self._load_model()
            self.is_available_flag = True
        except Exception as e:
            logger.error(f"重排序模型加载失败: {e}")
            self.model = None
            self.tokenizer = None
            self.is_available_flag = False

    def _load_model(self):
        """加载重排序模型 - 修复Qwen3-Reranker初始化问题"""
        try:
            logger.info(f"加载重排序模型: {self.model_path}")
            # 设置离线模式
            os.environ['TRANSFORMERS_OFFLINE'] = '1'

            # 加载分词器
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                local_files_only=True
            )

            # **关键修复：为Qwen3-Reranker模型处理特殊token**
            if self.tokenizer.pad_token is None:
                if self.tokenizer.eos_token is not None:
                    logger.info("使用 eos_token 作为 pad_token")
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                else:
                    logger.warning("未找到 eos_token，添加新的 pad_token")
                    self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})

            # 加载模型 - 修复Qwen3-Reranker特定配置
            model_kwargs = {
                "trust_remote_code": True,
                "local_files_only": True,
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
            }

            # Tesla T4优化：使用更少的内存
            if self.device == "cuda":
                model_kwargs.update({
                    "device_map": "auto",
                    "low_cpu_mem_usage": True
                })

            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path,
                **model_kwargs
            )

            # 如果tokenizer添加了新token，调整模型词嵌入大小
            if self.tokenizer.pad_token_id is not None and (self.model.config.pad_token_id is None or 
                                                          self.model.config.pad_token_id != self.tokenizer.pad_token_id):
                logger.info("调整模型词嵌入大小以适应新的 pad_token")
                self.model.resize_token_embeddings(len(self.tokenizer))
                self.model.config.pad_token_id = self.tokenizer.pad_token_id

            self.model.eval()
            logger.info("重排序模型加载完成")

        except Exception as e:
            logger.error(f"重排序模型加载失败: {e}")
            raise

    async def rerank(self, query: str, retrieval_results: List[Dict]) -> List[Dict]:
        """对检索结果进行重排序 - 异步版本"""
        if not retrieval_results or len(retrieval_results) <= 1:
            return retrieval_results

        # 如果模型未加载，跳过重排序
        if not self.is_available():
            logger.info("重排序模型未加载，跳过重排序")
            return retrieval_results

        try:
            # 准备查询-文档对
            pairs = []
            original_results = []
            for result in retrieval_results:
                content = result.get('content', '')
                pairs.append([query, content])
                original_results.append(result)

            # 计算相关性分数
            scores = await self._compute_scores(pairs)

            # 将分数与原文档结果关联并排序
            combined = [(original_results[i], scores[i]) for i in range(len(original_results))]
            combined.sort(key=lambda x: x[1], reverse=True)

            # 构建返回结果
            reranked_results = []
            for doc, score in combined:
                new_result = doc.copy()
                new_result['rerank_score'] = float(score)
                reranked_results.append(new_result)

            logger.info(f"重排序完成，共处理 {len(retrieval_results)} 个文档")
            return reranked_results

        except Exception as e:
            logger.error(f"重排序过程失败: {e}")
            return retrieval_results

    async def _compute_scores(self, pairs: List[List[str]]) -> List[float]:
        """计算查询-文档对的相关性分数 - 异步版本"""
        if not pairs:
            return []

        # 使用线程池执行计算密集型任务
        loop = asyncio.get_event_loop()
        with ThreadPoolExecutor(max_workers=1) as executor:
            
            def _compute_batch():
                scores = []
                try:
                    # 批量编码
                    inputs = self.tokenizer(
                        pairs,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                        add_special_tokens=True
                    )

                    # 将输入移到指定设备
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        logits = outputs.logits
                        
                        # Qwen3-Reranker特定处理：获取相关性分数
                        if hasattr(self.model.config, 'problem_type') and self.model.config.problem_type == "regression":
                            # 回归任务，直接使用logits
                            scores = logits.squeeze(-1).cpu().numpy().tolist()
                        else:
                            # 分类任务，使用softmax
                            scores = logits.softmax(dim=-1)[:, -1].squeeze(-1).cpu().numpy().tolist()

                    if isinstance(scores, float):
                        scores = [scores]

                except Exception as e:
                    logger.error(f"批量计算分数失败: {e}")
                    # 回退到逐个处理
                    scores = self._compute_scores_individually(pairs)

                return scores

            # 执行批量计算
            scores = await loop.run_in_executor(executor, _compute_batch)
            return scores

    def _compute_scores_individually(self, pairs: List[List[str]]) -> List[float]:
        """逐个计算查询-文档对的分数，作为批量处理的回退方案"""
        logger.info("使用逐个处理计算重排序分数")
        scores = []
        for pair in pairs:
            try:
                query, doc = pair
                inputs = self.tokenizer(
                    query,
                    doc,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                    add_special_tokens=True
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits
                    
                    # Qwen3-Reranker特定处理
                    if hasattr(self.model.config, 'problem_type') and self.model.config.problem_type == "regression":
                        score = logits.squeeze(-1).cpu().numpy().item()
                    else:
                        score = logits.softmax(dim=-1)[:, -1].squeeze(-1).cpu().numpy().item()

                scores.append(score)

            except Exception as e_individual:
                logger.error(f"单个对计算失败: {e_individual}")
                scores.append(0.0)
        return scores

    def rerank_sync(self, query: str, retrieval_results: List[Dict]) -> List[Dict]:
        """同步版本的重排序（用于兼容性）"""
        import asyncio
        return asyncio.run(self.rerank(query, retrieval_results))

    def is_available(self):
        """检查重排序模型是否可用"""
        return self.is_available_flag and self.model is not None and self.tokenizer is not None