# ===== src/utils/config_manager.py =====
import os
import yaml
import logging
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class ChunkingConfig:
    """分块配置"""
    strategy: str = "dynamic"
    target_chunk_size: int = 500
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1000
    semantic_threshold: float = 0.7
    enable_window_compression: bool = False

@dataclass
class RetrievalConfig:
    """检索配置"""
    top_k: int = 5
    similarity_threshold: float = 0.7
    enable_rerank: bool = False
    rerank_model: Optional[str] = None
    enable_query_expansion: bool = False
    expansion_strategy: Optional[str] = None
    enable_bm25: bool = False

@dataclass
class ModelConfig:
    """模型配置"""
    embedding_model: str = "/home/yaoxp/models/Qwen3-Embedding-06B/"
    llm_model: Optional[str] = None
    adapter_path: Optional[str] = None
    rerank_model: Optional[str] = None
    device: str = "cuda"
    batch_size: int = 8
    max_workers: int = 4
    # 添加BERT中文模型路径配置
    bert_base_chinese_path: str = "/home/yaoxp/models/bert-base-chinese/"

@dataclass
class MilvusConfig:
    """Milvus配置"""
    host: str = "localhost"
    port: int = 19530
    collection_name: Optional[str] = None
    username: Optional[str] = None
    password: Optional[str] = None

@dataclass
class OptimizationConfig:
    """优化配置"""
    enable_cache: bool = False
    max_concurrent: int = 1
    max_queue_size: int = 20

class ConfigManager:
    """统一配置管理器 - 整合所有配置功能"""
    
    def __init__(self, config_path: Optional[str] = None, args=None):
        self.config_path = config_path
        self.chunking = ChunkingConfig()
        self.retrieval = RetrievalConfig()
        self.model = ModelConfig()
        self.milvus = MilvusConfig()
        self.optimization = OptimizationConfig()
        self.domain_configs: Dict[str, Dict[str, Any]] = {}
        
        # 如果提供了args，立即更新配置
        if args:
            self.update_from_args(args)
        
        self._load_configs()
    
    def _load_configs(self):
        """加载配置"""
        # 1. 加载默认配置
        self._load_default_configs()
        
        # 2. 加载配置文件（如果存在）
        if self.config_path and Path(self.config_path).exists():
            self._load_config_file()
        
        # 3. 加载领域特定配置
        self._load_domain_configs()
    
    def _load_default_configs(self):
        """加载默认配置"""
        # Tesla T4优化配置
        self.model.device = "cuda"
        self.model.batch_size = 8
        self.model.max_workers = 2
        
        # 分块默认配置
        self.chunking.strategy = "dynamic"
        self.chunking.target_chunk_size = 400
        self.chunking.chunk_overlap = 80
        
        # 检索默认配置
        self.retrieval.top_k = 5
        self.retrieval.similarity_threshold = 0.75
        
        # Milvus默认配置
        self.milvus.host = "localhost"
        self.milvus.port = 19530
    
    def _load_config_file(self):
        """从文件加载配置"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            self._update_from_dict(config_data)
            logger.info(f"配置文件加载成功: {self.config_path}")
            
        except Exception as e:
            logger.warning(f"配置文件加载失败: {e}")
    
    def _load_domain_configs(self):
        """加载领域特定配置"""
        domain_configs = {
            "medical": {
                "chunking": {
                    "target_chunk_size": 400,
                    "chunk_overlap": 80,
                    "enable_window_compression": True
                },
                "retrieval": {
                    "similarity_threshold": 0.75,
                    "enable_rerank": True,
                    "enable_query_expansion": True,
                    "expansion_strategy": "semantic"
                },
                "milvus": {
                    "collection_name": "rag_medical"
                }
            },
            "legal": {
                "chunking": {
                    "target_chunk_size": 600,
                    "chunk_overlap": 100
                },
                "retrieval": {
                    "similarity_threshold": 0.8
                },
                "milvus": {
                    "collection_name": "rag_legal"
                }
            },
            "finance": {
                "chunking": {
                    "target_chunk_size": 500,
                    "chunk_overlap": 50
                },
                "milvus": {
                    "collection_name": "rag_finance"
                }
            }
        }
        self.domain_configs = domain_configs
    
    def update_from_args(self, args):
        """从命令行参数更新配置 - 统一处理所有命令的参数"""
        # 通用参数
        if hasattr(args, 'log_level'):
            # 日志级别在初始化时已经处理，这里可以跳过
            pass
        
        # 分块配置
        if hasattr(args, 'chunk_strategy'):
            self.chunking.strategy = args.chunk_strategy
        if hasattr(args, 'target_chunk_size'):
            self.chunking.target_chunk_size = args.target_chunk_size
        if hasattr(args, 'chunk_overlap'):
            self.chunking.chunk_overlap = args.chunk_overlap
        if hasattr(args, 'min_chunk_size'):
            self.chunking.min_chunk_size = args.min_chunk_size
        if hasattr(args, 'max_chunk_size'):
            self.chunking.max_chunk_size = args.max_chunk_size
        if hasattr(args, 'semantic_threshold'):
            self.chunking.semantic_threshold = args.semantic_threshold
        if hasattr(args, 'enable_window_compression'):
            self.chunking.enable_window_compression = args.enable_window_compression
        
        # 检索配置
        if hasattr(args, 'top_k'):
            self.retrieval.top_k = args.top_k
        if hasattr(args, 'similarity_threshold'):
            self.retrieval.similarity_threshold = args.similarity_threshold
        if hasattr(args, 'rerank_model'):
            self.retrieval.rerank_model = args.rerank_model
            self.retrieval.enable_rerank = args.rerank_model is not None
        if hasattr(args, 'expansion_strategy'):
            self.retrieval.expansion_strategy = args.expansion_strategy
            self.retrieval.enable_query_expansion = args.expansion_strategy is not None
        if hasattr(args, 'enable_bm25'):
            self.retrieval.enable_bm25 = args.enable_bm25
        
        # 模型配置
        if hasattr(args, 'embedding_model'):
            self.model.embedding_model = args.embedding_model
        if hasattr(args, 'model'):
            self.model.llm_model = args.model
        if hasattr(args, 'adapter'):
            self.model.adapter_path = args.adapter
        if hasattr(args, 'batch_size'):
            self.model.batch_size = args.batch_size
        if hasattr(args, 'max_workers'):
            self.model.max_workers = args.max_workers
        
        # Milvus配置
        if hasattr(args, 'milvus_host'):
            self.milvus.host = args.milvus_host
        if hasattr(args, 'milvus_port'):
            self.milvus.port = args.milvus_port
        if hasattr(args, 'milvus_collection'):
            self.milvus.collection_name = args.milvus_collection
        
        # 优化配置
        if hasattr(args, 'enable_cache'):
            self.optimization.enable_cache = args.enable_cache
        if hasattr(args, 'max_concurrent'):
            self.optimization.max_concurrent = args.max_concurrent
        if hasattr(args, 'max_queue_size'):
            self.optimization.max_queue_size = args.max_queue_size
        
        # 领域配置
        if hasattr(args, 'domain'):
            self.apply_domain_config(args.domain)
    
    def apply_domain_config(self, domain: str):
        """应用领域特定配置"""
        if domain in self.domain_configs:
            domain_config = self.domain_configs[domain]
            self._update_from_dict(domain_config)
            logger.info(f"已应用 {domain} 领域配置")
    
    def _update_from_dict(self, config_dict: Dict[str, Any]):
        """从字典更新配置"""
        for section, values in config_dict.items():
            if hasattr(self, section):
                section_obj = getattr(self, section)
                for key, value in values.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式，供RAG引擎使用"""
        config_dict = {
            "chunking": asdict(self.chunking),
            "retrieval": asdict(self.retrieval),
            "model": asdict(self.model),
            "milvus": asdict(self.milvus),
            "optimization": asdict(self.optimization)
        }
        
        # 添加直接可用的配置项（向后兼容）
        config_dict.update({
            'domain': getattr(self, '_current_domain', 'general'),
            'embedding_model': self.model.embedding_model,
            'rerank_model': self.retrieval.rerank_model,
            'enable_rerank': self.retrieval.enable_rerank,
            'enable_query_expansion': self.retrieval.enable_query_expansion,
            'expansion_strategy': self.retrieval.expansion_strategy,
            'similarity_threshold': self.retrieval.similarity_threshold,
            'top_k': self.retrieval.top_k,
            'chunk_strategy': self.chunking.strategy,
            'target_chunk_size': self.chunking.target_chunk_size,
            'chunk_overlap': self.chunking.chunk_overlap,
            'enable_bm25': self.retrieval.enable_bm25,
            'enable_cache': self.optimization.enable_cache,
            'batch_size': self.model.batch_size,
            'max_workers': self.model.max_workers,
            'vector_db_config': asdict(self.milvus)
        })
        
        return config_dict
    
    def validate(self) -> bool:
        """验证配置"""
        try:
            # 检查必要的模型路径
            if not self.model.embedding_model:
                logger.error("必须指定嵌入模型路径")
                return False
            
            # 验证分块配置
            if self.chunking.min_chunk_size >= self.chunking.max_chunk_size:
                logger.error("最小分块大小必须小于最大分块大小")
                return False
            
            # 验证相似度阈值
            if not (0 <= self.retrieval.similarity_threshold <= 1):
                logger.error("相似度阈值必须在0-1之间")
                return False
            
            # 验证Milvus配置
            if not self.milvus.host:
                logger.error("必须指定Milvus主机地址")
                return False
            if not (0 < self.milvus.port <= 65535):
                logger.error("Milvus端口必须在1-65535之间")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"配置验证失败: {e}")
            return False

    # 添加静态方法替代原来的config.py功能
    @staticmethod
    def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
        """加载配置文件（兼容旧接口）"""
        manager = ConfigManager(config_path)
        return manager.to_dict()
    
    @staticmethod
    def get_default_config() -> Dict[str, Any]:
        """获取默认配置（兼容旧接口）"""
        manager = ConfigManager()
        return manager.to_dict()