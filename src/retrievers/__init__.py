# ===== src/retrievers/__init__.py =====
from .base_retriever import BaseRetriever, RetrievalResult
from .dense_retriever import DenseRetriever
from .hybrid_retriever import HybridRetriever
from .sparse_retriever import SparseRetriever

__all__ = [
    "BaseRetriever",
    "RetrievalResult", 
    "DenseRetriever",
    "HybridRetriever",
    "SparseRetriever"
]