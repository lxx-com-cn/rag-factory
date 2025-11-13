# ===== src/retrievers/base_retriever.py =====
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """检索结果数据类"""
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str

class BaseRetriever(ABC):
    """检索器基类"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    @abstractmethod
    def retrieve(self, query: str, domain: str = None, top_k: int = 5) -> List[RetrievalResult]:
        """检索相似文档"""
        pass
    
    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """获取检索器统计信息"""
        pass