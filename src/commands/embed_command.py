# ===== src/commands/embed_command.py =====
import os
import logging
import asyncio
from pathlib import Path
from typing import List, Dict, Any
from src.utils.config_manager import ConfigManager
from src.utils.error_handler import ErrorHandler

logger = logging.getLogger(__name__)


class EmbedCommand:
    """主嵌入命令 - 支持语义增强和集合管理"""

    def __init__(self, args):
        self.args = args
        self.config_manager = ConfigManager(args.config, args)

    async def execute(self) -> bool:
        """执行嵌入命令"""
        try:
            # 1. 配置管理
            if not self.config_manager.validate():
                logger.error("配置验证失败")
                return False

            # 2. 集合名称处理
            collection_name = self.args.milvus_collection or f"rag_documents_{self.args.domain}"
            logger.info(f"使用集合: {collection_name}")

            # 3. 检查是否清空现有集合
            if getattr(self.args, 'clear_collection', False):
                await self._clear_collection(collection_name)

            # 4. 初始化RAG引擎
            from src.core.rag_engine import RAGEngine
            rag_config = self.config_manager.to_dict()
            
            # 确保集合名称正确传递
            rag_config['milvus']['collection_name'] = collection_name
            rag_config['embedding_model'] = self.args.embedding_model
            rag_config['rerank_model'] = getattr(self.args, 'rerank_model', None)

            logger.info(f"初始化RAG引擎 - 集合: {collection_name}")

            # 5. 加载文档（使用语义增强）
            documents, metadata = await self._load_documents_async()
            if not documents:
                logger.error("没有找到可处理的文档")
                return False

            logger.info(f"成功加载 {len(documents)} 个增强文档")

            # 6. 初始化RAG引擎并处理文档
            rag_engine = RAGEngine(rag_config)

            # 7. 文档嵌入处理
            success = rag_engine.embed_documents(
                documents=documents,
                domain=self.args.domain,
                metadata=metadata
            )

            if success:
                # 保存统计信息
                await self._save_embedding_stats(len(documents), len(documents), rag_engine, collection_name)
                return True
            else:
                logger.error("文档嵌入失败")
                return False

        except Exception as e:
            logger.error(f"嵌入命令执行失败: {e}")
            import traceback
            logger.debug(traceback.format_exc())
            return False

    async def _load_documents_async(self) -> tuple:
        """异步文档加载 - 使用语义增强"""
        documents = []
        metadata = []
        knowledge_path = Path(self.args.knowledge_dir)

        if not knowledge_path.exists():
            logger.error(f"知识库目录不存在: {knowledge_path}")
            return [], []

        # 使用增强的 DocumentProcessor 加载文档
        from src.core.document_processor import DocumentProcessor
        
        # 使用 config_manager 的配置
        config_dict = self.config_manager.to_dict()
        processor = DocumentProcessor(config_dict)

        logger.info("开始加载文档（使用语义增强）...")
        documents, metadata = processor.load_documents(str(knowledge_path))

        if not documents:
            logger.error("没有找到可处理的文档")
            return [], []

        # 文档预处理
        logger.info("开始文档预处理...")
        documents, metadata = processor.preprocess_documents(documents, metadata)

        logger.info(f"文档加载完成: {len(documents)} 个增强文档片段")
        return documents, metadata

    async def _clear_collection(self, collection_name: str):
        """清空集合"""
        try:
            from pymilvus import connections, utility
            connections.connect(
                alias="default",
                host=self.args.milvus_host,
                port=self.args.milvus_port
            )
            
            if utility.has_collection(collection_name):
                utility.drop_collection(collection_name)
                logger.info(f"集合 '{collection_name}' 已清空")
            else:
                logger.info(f"集合 '{collection_name}' 不存在，将创建新集合")
        except Exception as e:
            logger.error(f"清空集合失败: {e}")
            raise

    async def _save_embedding_stats(self, total_docs: int, processed_docs: int, rag_engine, collection_name: str):
        """保存嵌入统计"""
        output_dir = Path(self.args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 获取RAG引擎统计
        rag_stats = rag_engine.get_stats() if hasattr(rag_engine, 'get_stats') else {}

        stats = {
            "domain": self.args.domain,
            "knowledge_dir": self.args.knowledge_dir,
            "collection_name": collection_name,
            "total_documents": total_docs,
            "processed_documents": processed_docs,
            "embedding_model": self.config_manager.model.embedding_model,
            "chunk_strategy": self.config_manager.chunking.strategy,
            "vector_db": "milvus",
            "milvus_host": self.config_manager.milvus.host,
            "milvus_port": self.config_manager.milvus.port,
            "enhanced_features": {
                "enable_cache": getattr(self.args, 'enable_cache', False),
                "enable_bm25": getattr(self.args, 'enable_bm25', False),
                "enable_window_compression": getattr(self.args, 'enable_window_compression', False),
                "max_workers": getattr(self.args, 'max_workers', 4),
                "batch_size": getattr(self.args, 'batch_size', 32),
                "semantic_enhancement": True
            },
            "rag_stats": rag_stats
        }

        import json
        stats_file = output_dir / "embedding_stats.json"
        try:
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, ensure_ascii=False, indent=2)
            logger.info(f"统计信息已保存: {stats_file}")
        except Exception as e:
            logger.error(f"保存统计信息失败: {e}")

        # 生成报告
        report_file = output_dir / "embedding_report.txt"
        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write("文档嵌入报告（语义增强版）\n")
                f.write("=" * 60 + "\n")
                f.write(f"领域: {self.args.domain}\n")
                f.write(f"知识库目录: {self.args.knowledge_dir}\n")
                f.write(f"集合名称: {collection_name}\n")
                f.write(f"嵌入模型: {self.config_manager.model.embedding_model}\n")
                f.write(f"分块策略: {self.config_manager.chunking.strategy}\n")
                f.write(f"向量数据库: Milvus\n")
                f.write(f"Milvus地址: {self.config_manager.milvus.host}:{self.config_manager.milvus.port}\n")
                f.write(f"\n增强功能:\n")
                f.write(f"  语义增强: 是\n")
                f.write(f"  缓存启用: {'是' if getattr(self.args, 'enable_cache', False) else '否'}\n")
                f.write(f"  BM25检索: {'是' if getattr(self.args, 'enable_bm25', False) else '否'}\n")
                f.write(f"  窗口压缩: {'是' if getattr(self.args, 'enable_window_compression', False) else '否'}\n")
                f.write(f"  工作线程: {getattr(self.args, 'max_workers', 4)}\n")
                f.write(f"  批处理大小: {getattr(self.args, 'batch_size', 32)}\n")
                f.write(f"\n处理结果:\n")
                f.write(f"  总文档数: {total_docs}\n")
                f.write(f"  成功处理: {processed_docs}\n")
                f.write(f"  成功率: {processed_docs / total_docs:.2%}\n")

                if rag_stats:
                    f.write(f"\nRAG统计信息:\n")
                    for key, value in rag_stats.items():
                        f.write(f"  {key}: {value}\n")

            logger.info(f"报告已保存: {report_file}")
        except Exception as e:
            logger.error(f"保存报告失败: {e}")