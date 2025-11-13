# ===== src/commands/collections_command.py =====
import logging
from pymilvus import connections, utility
from pymilvus import Collection

logger = logging.getLogger(__name__)

class CollectionsCommand:
    """Milvus集合管理命令"""
    
    def __init__(self, args):
        self.args = args
    
    def execute(self) -> bool:
        """执行集合管理命令"""
        try:
            # 连接Milvus
            connections.connect(
                alias="default",
                host=self.args.milvus_host,
                port=self.args.milvus_port
            )
            
            if self.args.action == "list":
                return self._list_collections()
            elif self.args.action == "delete":
                return self._delete_collection()
            elif self.args.action == "info":
                return self._get_collection_info()
            elif self.args.action == "stats":
                return self._get_collection_stats()
            else:
                logger.error(f"不支持的操作: {self.args.action}")
                return False
                
        except Exception as e:
            logger.error(f"集合管理失败: {e}")
            return False
    
    def _list_collections(self) -> bool:
        """列出所有集合"""
        try:
            collections = utility.list_collections()
            logger.info(f"Milvus集合列表 ({len(collections)} 个):")
            for collection_name in collections:
                try:
                    collection = Collection(collection_name)
                    entity_count = collection.num_entities
                    logger.info(f"  - {collection_name}: {entity_count} 个实体")
                except Exception as e:
                    logger.info(f"  - {collection_name}: 无法获取信息 ({e})")
            return True
        except Exception as e:
            logger.error(f"列出集合失败: {e}")
            return False
    
    def _delete_collection(self) -> bool:
        """删除集合"""
        if not self.args.collection_name:
            logger.error("删除操作需要指定 --collection_name")
            return False
        
        try:
            if utility.has_collection(self.args.collection_name):
                utility.drop_collection(self.args.collection_name)
                logger.info(f"集合 '{self.args.collection_name}' 已删除")
                return True
            else:
                logger.warning(f"集合 '{self.args.collection_name}' 不存在")
                return False
        except Exception as e:
            logger.error(f"删除集合失败: {e}")
            return False
    
    def _get_collection_info(self) -> bool:
        """获取集合详细信息 - PyMilvus 2.4.0 兼容版本"""
        if not self.args.collection_name:
            logger.error("信息查询需要指定 --collection_name")
            return False
        
        try:
            if utility.has_collection(self.args.collection_name):
                collection = Collection(self.args.collection_name)
                collection.load()
                
                logger.info(f"集合 '{self.args.collection_name}' 详细信息:")
                logger.info(f"  - 实体数量: {collection.num_entities}")
                
                # PyMilvus 2.4.0 兼容版本 - 使用 collection.partitions
                try:
                    partitions = collection.partitions
                    logger.info(f"  - 分区数量: {len(partitions)}")
                    for i, partition in enumerate(partitions):
                        logger.info(f"    * 分区 {i}: {partition.name}")
                except Exception as e:
                    logger.info(f"  - 分区数量: 无法获取 ({e})")
                
                # 获取分片信息
                try:
                    if hasattr(collection, 'num_shards'):
                        logger.info(f"  - 分片数量: {collection.num_shards}")
                except Exception as e:
                    logger.info(f"  - 分片数量: 无法获取 ({e})")
                
                # 获取字段信息
                schema = collection.schema
                logger.info("  - 字段信息:")
                for field in schema.fields:
                    field_info = f"    * {field.name}: {field.dtype} (主键: {field.is_primary})"
                    if hasattr(field, 'params'):
                        field_info += f", 参数: {field.params}"
                    logger.info(field_info)
                
                # 获取索引信息
                try:
                    indexes = collection.indexes
                    logger.info("  - 索引信息:")
                    for index in indexes:
                        index_params = getattr(index, 'params', {})
                        logger.info(f"    * 字段: {index.field_name}, 类型: {index_params}")
                except Exception as e:
                    logger.info(f"  - 索引信息: 无法获取 ({e})")
                
                return True
            else:
                logger.warning(f"集合 '{self.args.collection_name}' 不存在")
                return False
        except Exception as e:
            logger.error(f"获取集合信息失败: {e}")
            return False
    
    def _get_collection_stats(self) -> bool:
        """获取集合统计信息 - PyMilvus 2.4.0 兼容版本"""
        if not self.args.collection_name:
            logger.error("统计查询需要指定 --collection_name")
            return False
        
        try:
            if utility.has_collection(self.args.collection_name):
                collection = Collection(self.args.collection_name)
                collection.load()
                
                logger.info(f"集合 '{self.args.collection_name}' 统计信息:")
                logger.info(f"  - 实体数量: {collection.num_entities}")
                
                # 尝试获取更详细的统计信息
                try:
                    # 对于 PyMilvus 2.4.0，使用集合属性
                    logger.info(f"  - 是否为空: {collection.is_empty}")
                    
                    # 如果有分片信息，显示
                    if hasattr(collection, 'num_shards'):
                        logger.info(f"  - 分片数量: {collection.num_shards}")
                    
                    # 尝试获取分区统计
                    partitions = collection.partitions
                    if partitions:
                        logger.info(f"  - 分区数量: {len(partitions)}")
                        for partition in partitions:
                            logger.info(f"    * {partition.name}")
                            
                except Exception as e:
                    logger.info(f"  - 详细统计: 部分信息无法获取 ({e})")
                
                return True
            else:
                logger.warning(f"集合 '{self.args.collection_name}' 不存在")
                return False
        except Exception as e:
            logger.error(f"获取集合统计失败: {e}")
            return False