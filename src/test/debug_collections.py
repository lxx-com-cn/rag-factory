# ===== src/test/debug_collections.py =====
#!/usr/bin/env python3
"""
调试集合命令的脚本
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
from pymilvus import connections, utility, Collection

# 设置详细日志
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)

def debug_collections_command():
    print("=== 调试集合命令 ===")
    
    try:
        # 连接 Milvus
        connections.connect(host='localhost', port=19530)
        print("✓ 连接成功")
        
        # 测试集合列表
        collections = utility.list_collections()
        print(f"集合列表: {collections}")
        
        if 'rag_medical' in collections:
            print("\n=== 测试 rag_medical 集合 ===")
            collection = Collection('rag_medical')
            collection.load()
            
            print(f"实体数量: {collection.num_entities}")
            print(f"分片数量: {collection.num_shards}")
            
            # 测试分区
            partitions = collection.partitions
            print(f"分区数量: {len(partitions)}")
            for partition in partitions:
                print(f"  分区: {partition.name}")
            
            # 测试索引
            indexes = collection.indexes
            print(f"索引数量: {len(indexes)}")
            for index in indexes:
                print(f"  索引字段: {index.field_name}")
            
            print("\n✓ rag_medical 集合信息获取成功")
        
        print("\n=== 调试完成 ===")
        
    except Exception as e:
        print(f"✗ 调试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_collections_command()