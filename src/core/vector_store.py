# ===== src/core/vector_store.py =====
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
from src.utils.version_compat import get_marshmallow_version

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果数据类"""
    content: str
    metadata: Dict[str, Any]
    score: float
    id: Optional[str] = None


class VectorStore:
    """Milvus向量数据库封装"""

    def __init__(self, db_type: str = "milvus", config: Dict[str, Any] = None):
        self.db_type = db_type
        if db_type != "milvus":
            logger.warning(f"仅支持Milvus数据库，当前配置: {db_type}，强制使用Milvus")
        self.config = config or {}
        self.client = None
        self.collection = None
        self.collection_name = None

        self._initialize_client()

    def _initialize_client(self):
        """初始化Milvus客户端"""
        try:
            self._init_milvus()
            logger.info("Milvus向量数据库客户端初始化完成")

        except Exception as e:
            logger.error(f"Milvus初始化失败: {e}")
            raise

    def _init_milvus(self):
        """初始化Milvus客户端 - Milvus 2.5.x 兼容版本"""
        try:
            from pymilvus import connections, FieldSchema, CollectionSchema, DataType, Collection, utility

            # 检查版本兼容性
            try:
                marshmallow_version = get_marshmallow_version()
                logger.info(f"检测到 marshmallow 版本: {marshmallow_version}")
            except Exception as e:
                logger.warning(f"版本检查失败: {e}")

            # 连接Milvus
            connections.connect(
                alias="default",
                host=self.config.get('host', 'localhost'),
                port=self.config.get('port', 19530)
            )

            self.collection_name = self.config.get('collection_name', 'rag_documents')
            logger.info(f"使用Milvus集合: {self.collection_name}")

            # 检查集合是否存在
            if not utility.has_collection(self.collection_name):
                # 定义字段 - 修复：使用正确的字段定义
                fields = [
                    FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=100),
                    FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1024),  # 假设维度为1024
                    FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=65535),
                    FieldSchema(name="metadata", dtype=DataType.JSON),
                    FieldSchema(name="domain", dtype=DataType.VARCHAR, max_length=50)  # 添加领域字段
                ]

                # 创建集合
                schema = CollectionSchema(fields, description="RAG文档集合")
                self.collection = Collection(self.collection_name, schema)

                # 创建索引 - 修复：使用兼容的索引创建方式
                index_params = {
                    "index_type": "IVF_FLAT",
                    "metric_type": "L2",
                    "params": {"nlist": 128}
                }
                self.collection.create_index("embedding", index_params)
                logger.info(f"创建Milvus集合: {self.collection_name}")
            else:
                self.collection = Collection(self.collection_name)
                logger.info(f"加载现有Milvus集合: {self.collection_name}")

            # 确保集合已加载
            self._ensure_collection_loaded()

        except ImportError:
            logger.error("请安装pymilvus: pip install pymilvus")
            raise

    def _ensure_collection_loaded(self):
        """确保集合已加载到内存 - Milvus 2.5.x 兼容版本"""
        try:
            if not self.collection:
                logger.error("集合未初始化")
                return False
                
            # Milvus 2.5.x 兼容的加载方式
            try:
                self.collection.load()
                logger.info(f"集合加载完成: {self.collection_name}")
                return True
            except Exception as load_error:
                # 如果加载失败，检查是否已经加载
                logger.warning(f"集合加载可能已完成或遇到警告: {load_error}")
                # 尝试执行一个简单的查询来验证集合状态
                try:
                    # 使用兼容的查询方式
                    test_result = self.collection.query(expr="id == 'test'", output_fields=["id"])
                    logger.info(f"集合状态验证成功: {self.collection_name}")
                    return True
                except Exception as query_error:
                    logger.warning(f"集合状态验证失败，尝试重新加载: {query_error}")
                    try:
                        self.collection.load()
                        logger.info(f"集合重新加载完成: {self.collection_name}")
                        return True
                    except Exception as reload_error:
                        logger.error(f"集合重新加载失败: {reload_error}")
                        return False
                
        except Exception as e:
            logger.error(f"确保集合加载失败: {e}")
            return False

    def upsert(self, embeddings: List[List[float]], documents: List[str], metadata: List[Dict], domain: str = "general") -> bool:
        """插入或更新文档嵌入"""
        try:
            return self._milvus_upsert(embeddings, documents, metadata, domain)
        except Exception as e:
            logger.error(f"向量数据库插入失败: {e}")
            return False

    def _milvus_upsert(self, embeddings: List[List[float]], documents: List[str], metadata: List[Dict], domain: str) -> bool:
        """Milvus插入数据 - 兼容版本"""
        try:
            # 确保集合已加载
            if not self._ensure_collection_loaded():
                logger.error("集合未加载，无法插入数据")
                return False

            # 准备数据
            ids = [f"doc_{i}_{hash(doc) % 100000}" for i, doc in enumerate(documents)]

            # 确保嵌入维度一致
            embedding_dim = len(embeddings[0]) if embeddings else 1024
            normalized_embeddings = []
            for emb in embeddings:
                if len(emb) != embedding_dim:
                    # 如果维度不匹配，进行填充或截断
                    if len(emb) > embedding_dim:
                        emb = emb[:embedding_dim]
                    else:
                        emb = emb + [0.0] * (embedding_dim - len(emb))
                normalized_embeddings.append(emb)

            entities = [
                ids,
                normalized_embeddings,
                documents,
                metadata,
                [domain] * len(documents)  # 领域信息
            ]

            # 插入数据 - 使用兼容的插入方式
            self.collection.insert(entities)
            self.collection.flush()

            logger.info(f"Milvus插入成功: {len(documents)} 个文档到领域 '{domain}'")
            return True

        except Exception as e:
            logger.error(f"Milvus插入失败: {e}")
            return False

    def search(self, query_embedding: List[float], domain: str = None, top_k: int = 5) -> List[SearchResult]:
        """搜索相似文档"""
        try:
            return self._milvus_search(query_embedding, domain, top_k)
        except Exception as e:
            logger.error(f"向量搜索失败: {e}")
            return []

    def _milvus_search(self, query_embedding: List[float], domain: str = None, top_k: int = 5) -> List[SearchResult]:
        """Milvus搜索 - 完全兼容 PyMilvus 2.4.x"""
        try:
            # 确保集合已加载
            if not self._ensure_collection_loaded():
                logger.error("集合未加载，无法搜索")
                return []

            # 统一向量维度
            dim = 1024
            if len(query_embedding) != dim:
                if len(query_embedding) > dim:
                    query_embedding = query_embedding[:dim]
                else:
                    query_embedding = query_embedding + [0.0] * (dim - len(query_embedding))

            search_params = {"metric_type": "L2", "params": {"nprobe": 10}}

            # 构造过滤表达式
            expr = None
            if domain:
                expr = f'domain == "{domain}"'

            # 执行搜索
            results = self.collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param=search_params,
                limit=top_k,
                expr=expr,
                output_fields=["content", "metadata", "domain"]
            )

            search_results = []
            for hits in results:
                for hit in hits:
                    try:
                        # 兼容写法：先取字段值，缺失则给默认值
                        content = hit.entity.get("content")
                        if content is None:
                            content = ""

                        metadata = hit.entity.get("metadata")
                        if metadata is None:
                            metadata = {}

                        score = hit.score        # 距离值
                        # 将 L2 距离转相似度（可选）
                        similarity = 1.0 / (1.0 + score)

                        search_results.append(SearchResult(
                            content=content,
                            metadata=metadata,
                            score=similarity,
                            id=getattr(hit, "id", None)
                        ))
                    except Exception as e:
                        logger.warning(f"解析单个 Hit 失败: {e}")
                        continue

            logger.info(f"Milvus搜索完成: {len(search_results)} 个结果")
            return search_results

        except Exception as e:
            logger.error(f"Milvus搜索失败: {e}")
            return []

    def get_document_count(self) -> int:
        """获取文档数量"""
        try:
            return self.collection.num_entities
        except:
            return 0

    def delete_by_domain(self, domain: str) -> bool:
        """删除指定领域的所有文档"""
        try:
            expr = f'domain == "{domain}"'
            result = self.collection.delete(expr)
            logger.info(f"删除领域 '{domain}' 的文档: {result}")
            return True
        except Exception as e:
            logger.error(f"删除文档失败: {e}")
            return False

    def close(self):
        """关闭连接"""
        try:
            if self.collection:
                self.collection.flush()
            logger.info("Milvus连接已关闭")
        except Exception as e:
            logger.warning(f"关闭Milvus连接时出错: {e}")