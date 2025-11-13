# ===== test_milvus_compatibility.py =====
#!/usr/bin/env python3
"""
Milvus 兼容性测试脚本
用于检查当前环境的 PyMilvus 版本和可用 API
"""

from pymilvus import connections, Collection, utility
import pymilvus

def test_milvus_compatibility():
    print("=" * 60)
    print("Milvus 兼容性测试")
    print("=" * 60)
    
    # 显示版本信息
    print(f"PyMilvus 版本: {pymilvus.__version__}")
    
    try:
        # 连接 Milvus
        connections.connect(host='localhost', port=19530)
        print("✓ Milvus 连接成功")
        
        # 获取集合列表
        collections = utility.list_collections()
        print(f"✓ 集合列表: {collections}")
        
        if collections:
            # 测试第一个集合
            collection_name = collections[0]
            print(f"\n测试集合: {collection_name}")
            
            collection = Collection(collection_name)
            collection.load()
            
            # 测试基本属性
            print(f"✓ 实体数量: {collection.num_entities}")
            print(f"✓ Schema: {collection.schema}")
            
            # 测试可用方法
            print(f"\n集合可用方法:")
            methods = [attr for attr in dir(collection) if not attr.startswith('_')]
            for method in sorted(methods):
                print(f"  - {method}")
            
            # 测试特定方法
            print(f"\n关键方法测试:")
            
            # 测试 partitions
            try:
                partitions = utility.get_partitions(collection_name)
                print(f"✓ 分区数量 (utility): {len(partitions)}")
            except Exception as e:
                print(f"✗ 分区获取失败: {e}")
            
            # 测试 indexes
            try:
                indexes = collection.indexes
                print(f"✓ 索引数量: {len(indexes)}")
            except Exception as e:
                print(f"✗ 索引获取失败: {e}")
            
            # 测试搜索功能
            try:
                # 创建一个随机查询向量进行测试
                import random
                test_vector = [random.random() for _ in range(1024)]
                search_results = collection.search(
                    data=[test_vector],
                    anns_field="embedding", 
                    param={"metric_type": "L2", "params": {"nprobe": 10}},
                    limit=1,
                    output_fields=["content"]
                )
                print(f"✓ 搜索测试成功: {len(search_results)} 个结果集")
            except Exception as e:
                print(f"✗ 搜索测试失败: {e}")
        
        print("\n" + "=" * 60)
        print("兼容性测试完成")
        
    except Exception as e:
        print(f"✗ 测试失败: {e}")

if __name__ == "__main__":
    test_milvus_compatibility()