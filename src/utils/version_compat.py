# ===== src/utils/version_compat.py =====
import marshmallow
import pkg_resources
import logging
from pymilvus import Collection, utility

logger = logging.getLogger(__name__)

def get_marshmallow_version():
    """安全地获取 marshmallow 版本"""
    try:
        if hasattr(marshmallow, '__version__'):
            version_str = marshmallow.__version__
            version_tuple = tuple(map(int, version_str.split('.')))
            return version_tuple
        else:
            version = pkg_resources.get_distribution("marshmallow").version
            return tuple(map(int, version.split('.')))
    except:
        return (3, 0, 0)

def get_milvus_collection_info(collection_name: str):
    """获取 Milvus 集合信息 - PyMilvus 2.4.0 兼容版本"""
    try:
        collection = Collection(collection_name)
        collection.load()
        
        info = {
            'num_entities': collection.num_entities,
            'schema': collection.schema
        }
        
        # 分区信息 - PyMilvus 2.4.0 使用 collection.partitions
        try:
            partitions = collection.partitions
            info['num_partitions'] = len(partitions)
            info['partitions'] = [partition.name for partition in partitions]
        except Exception as e:
            logger.warning(f"获取分区信息失败: {e}")
            info['num_partitions'] = 0
            info['partitions'] = []
        
        # 分片信息
        try:
            if hasattr(collection, 'num_shards'):
                info['num_shards'] = collection.num_shards
            else:
                info['num_shards'] = 1
        except Exception as e:
            logger.warning(f"获取分片信息失败: {e}")
            info['num_shards'] = 1
        
        # 索引信息
        try:
            indexes = collection.indexes
            info['indexes'] = indexes
        except Exception as e:
            logger.warning(f"获取索引信息失败: {e}")
            info['indexes'] = []
        
        return info
    except Exception as e:
        logger.error(f"获取集合信息失败: {e}")
        return None

def check_milvus_compatibility():
    """检查 Milvus 兼容性"""
    try:
        import pymilvus
        version = pymilvus.__version__
        logger.info(f"PyMilvus 版本: {version}")
        
        # 检查关键方法是否存在
        collection_methods = ['num_entities', 'schema', 'indexes', 'partitions']
        utility_methods = ['list_collections', 'has_collection', 'drop_collection']
        
        all_ok = True
        for method in collection_methods:
            if not hasattr(Collection, method):
                logger.warning(f"Collection 缺少方法: {method}")
                all_ok = False
        
        for method in utility_methods:
            if not hasattr(utility, method):
                logger.warning(f"utility 缺少方法: {method}")
                all_ok = False
        
        # 检查特定于版本的方法
        if version.startswith('2.4.'):
            logger.info("检测到 PyMilvus 2.4.x，使用兼容模式")
            if hasattr(Collection, 'partitions'):
                logger.info("✓ 支持 collection.partitions")
            if hasattr(Collection, 'num_shards'):
                logger.info("✓ 支持 collection.num_shards")
        
        return all_ok, version
    except Exception as e:
        logger.error(f"检查 Milvus 兼容性失败: {e}")
        return False, "unknown"