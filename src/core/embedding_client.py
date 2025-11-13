# ===== src/core/embedding_client.py =====
import logging
import torch
import numpy as np
from typing import List, Union
import os

logger = logging.getLogger(__name__)

class EmbeddingClient:
    """Tesla T4优化的嵌入模型客户端"""
    
    def __init__(self, model_path: str, device: str = None, batch_size: int = 8, max_length: int = 512):
        # 添加断言，确保model_path不为空
        if not model_path:
            raise ValueError("model_path 不能为空，请检查 --embedding_model 是否传入")
            
        self.model_path = model_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = None
        self.model = None
        
        self._load_model()
    
    def _load_model(self):
        """加载嵌入模型 - Tesla T4优化版本"""
        try:
            logger.info(f"加载嵌入模型: {self.model_path}")
            
            # 检查模型路径是否存在
            if not os.path.exists(self.model_path):
                logger.error(f"嵌入模型路径不存在: {self.model_path}")
                raise FileNotFoundError(f"嵌入模型路径不存在: {self.model_path}")
            
            # 设置离线模式
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
            os.environ['HF_HUB_OFFLINE'] = '1'
            
            from transformers import AutoTokenizer, AutoModel
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
                local_files_only=True
            )
            
            # Tesla T4优化配置
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16,  # 使用半精度减少内存
                "device_map": "auto",
                "local_files_only": True,
                "low_cpu_mem_usage": True  # 减少CPU内存使用
            }
            
            # 如果GPU内存紧张，可以尝试更保守的设备映射
            if self.device == "cuda":
                model_kwargs.update({
                    "device_map": "balanced_low_0"  # 更平衡的内存分配
                })
            
            self.model = AutoModel.from_pretrained(
                self.model_path,
                **model_kwargs
            )
            
            self.model.eval()
            logger.info(f"嵌入模型加载完成，使用批处理大小: {self.batch_size}")
            
        except Exception as e:
            logger.error(f"嵌入模型加载失败: {e}")
            raise
    
    def embed(self, texts: List[str]) -> List[List[float]]:
        """生成文本嵌入向量 - 内存优化版本"""
        if not texts:
            return []
        
        embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                
                try:
                    # 编码文本 - 限制长度
                    inputs = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,  # 限制输入长度
                        return_tensors="pt"
                    ).to(self.device)
                    
                    # 生成嵌入
                    outputs = self.model(**inputs)
                    
                    # 使用最后一层隐藏状态的均值作为嵌入
                    batch_embeddings = outputs.last_hidden_state.mean(dim=1)
                    
                    # 归一化
                    batch_embeddings = torch.nn.functional.normalize(batch_embeddings, p=2, dim=1)
                    
                    # 立即转移到CPU并释放GPU内存
                    cpu_embeddings = batch_embeddings.cpu().numpy().tolist()
                    embeddings.extend(cpu_embeddings)
                    
                    # 清理中间变量
                    del inputs, outputs, batch_embeddings
                    
                except Exception as e:
                    logger.error(f"嵌入生成失败批次 {i}: {e}")
                    # 为失败的批次添加空嵌入
                    embeddings.extend([[0.0] * 1024] * len(batch_texts))
                
                # 强制清理GPU内存
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        
        logger.info(f"生成 {len(embeddings)} 个嵌入向量")
        return embeddings
    
    def embed_single(self, text: str) -> List[float]:
        """生成单个文本的嵌入"""
        return self.embed([text])[0]