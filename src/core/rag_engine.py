# ===== src/core/rag_engine.py =====
import logging
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import torch

logger = logging.getLogger(__name__)

@dataclass
class RetrievalResult:
    """检索结果数据类"""
    content: str
    metadata: Dict[str, Any]
    score: float
    source: str

class RAGEngine:
    """主RAG引擎 - 整合所有优化功能"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.embedding_client = None
        self.rerank_client = None
        self.vector_store = None
        self.query_expander = None
        self.document_processor = None
        self.retriever = None
        self.chunker = None

        # 初始化缓存和错误处理
        from src.utils.cache_manager import CacheManager
        from src.utils.error_handler import ErrorHandler

        self.cache_manager = CacheManager("cache/rag")
        self.error_handler = ErrorHandler()

        self._initialize_components()

    def _initialize_components(self):
        """初始化各个组件"""
        from src.core.embedding_client import EmbeddingClient
        from src.core.rerank_client import RerankClient
        from src.core.document_processor import DocumentProcessor
        from src.retrievers.hybrid_retriever import HybridRetriever
        from src.core.vector_store import VectorStore

        # 根据配置选择分块器
        chunk_strategy = self.config.get('chunk_strategy', 'dynamic')
        if chunk_strategy == 'dynamic':
            from src.chunkers.dynamic_chunker import DynamicChunker, DynamicChunkConfig
            chunk_config = DynamicChunkConfig(
                target_chunk_size=self.config.get('target_chunk_size', 400),
                chunk_overlap=self.config.get('chunk_overlap', 50),
                min_chunk_size=self.config.get('min_chunk_size', 50),
                max_chunk_size=self.config.get('max_chunk_size', 2000),
                semantic_threshold=self.config.get('semantic_threshold', 0.7),
                content_complexity_threshold=self.config.get('content_complexity_threshold', 0.6),
                enable_window_compression=self.config.get('enable_window_compression', True),
                compression_ratio=self.config.get('compression_ratio', 0.3),
                adaptive_chunking=self.config.get('adaptive_chunking', True)
            )
            self.chunker = DynamicChunker(chunk_config)
        else:
            from src.chunkers.advanced_chunker import AdvancedChunker, AdvancedChunkConfig
            chunk_config = AdvancedChunkConfig(
                chunk_size=self.config.get('target_chunk_size', 400),
                chunk_overlap=self.config.get('chunk_overlap', 50),
                min_chunk_size=self.config.get('min_chunk_size', 50),
                max_chunk_size=self.config.get('max_chunk_size', 2000),
                semantic_threshold=self.config.get('semantic_threshold', 0.7),
                enable_sliding_window=True
            )
            self.chunker = AdvancedChunker(chunk_config)

        # 初始化嵌入客户端
        embedding_model_path = self.config.get('embedding_model')
        if not embedding_model_path:
            logger.error("嵌入模型路径未配置")
            raise ValueError("嵌入模型路径未配置")

        logger.info(f"初始化嵌入客户端，模型路径: {embedding_model_path}")
        
        # 配置Tesla T4优化参数
        embedding_config = {
            'model_path': embedding_model_path,
            'device': self.config.get('device', 'cuda'),
            'batch_size': self.config.get('batch_size', 8),
            'max_length': 512
        }
        
        self.embedding_client = EmbeddingClient(**embedding_config)

        # 初始化重排序客户端
        rerank_model_path = self.config.get('rerank_model')
        if rerank_model_path:
            logger.info(f"初始化重排序客户端，模型路径: {rerank_model_path}")
            self.rerank_client = RerankClient(
                model_path=rerank_model_path,
                device=self.config.get('device', 'cuda')
            )
            if not self.rerank_client.is_available():
                logger.warning("重排序客户端初始化失败，将禁用重排序功能")
                self.rerank_client = None
            else:
                logger.info("重排序客户端已初始化")
        else:
            self.rerank_client = None
            logger.info("重排序未启用")

        # 初始化Milvus向量数据库
        db_type = self.config.get('vector_db', 'milvus')
        vector_db_config = self.config.get('vector_db_config', {
            'host': self.config.get('milvus_host', 'localhost'),
            'port': self.config.get('milvus_port', 19530),
            'collection_name': f"rag_documents_{self.config.get('domain', 'general')}"
        })

        try:
            self.vector_store = VectorStore(db_type, vector_db_config)
            logger.info(f"Milvus向量数据库初始化成功")
        except Exception as e:
            logger.error(f"Milvus连接失败: {e}")
            raise

        # 初始化查询扩展器
        if self.config.get('enable_query_expansion', False) and self.config.get('expansion_strategy'):
            expansion_strategy = self.config.get('expansion_strategy', 'semantic')
            if expansion_strategy == 'semantic':
                from src.expanders.semantic_expander import SemanticQueryExpander
                self.query_expander = SemanticQueryExpander(
                    domain=self.config.get('domain', 'general'),
                    model_path=self.config.get('embedding_model')
                )
            else:
                from src.expanders.query_expander import QueryExpander
                self.query_expander = QueryExpander(
                    domain=self.config.get('domain', 'general')
                )
            logger.info(f"查询扩展器已初始化: {expansion_strategy} 策略")
        else:
            self.query_expander = None
            logger.info("查询扩展未启用")

        # 初始化文档处理器
        self.document_processor = DocumentProcessor(self.config)

        # 初始化检索器（使用混合检索器）
        self.retriever = HybridRetriever(self.config)
        self.retriever.cache_manager = self.cache_manager

        logger.info(f"RAG引擎初始化完成 - 分块策略: {chunk_strategy}")

    def embed_documents(self, documents: List[str], domain: str, metadata: List[Dict] = None) -> bool:
        """文档嵌入处理流水线"""
        try:
            logger.info(f"开始处理 {len(documents)} 个文档，领域: {domain}")

            # 1. 文档预处理
            processed_docs, processed_metadata = self.document_processor.preprocess_documents(
                documents, metadata or [{}] * len(documents)
            )

            logger.info(f"文档预处理完成: {len(processed_docs)} 个文档")

            # 2. 动态分块 - 添加进度条
            from tqdm import tqdm
            logger.info("开始分块处理...")
            
            chunk_results = []
            for i in tqdm(range(len(processed_docs)), desc="文档分块"):
                doc_chunks = self.chunker.chunk_documents([processed_docs[i]], [processed_metadata[i]])
                chunk_results.extend(doc_chunks)

            chunks = [chunk['content'] for chunk in chunk_results]
            chunk_metadata = [chunk.get('metadata', {}) for chunk in chunk_results]

            # 检查并修复过长的文本块 - 修复这里
            chunks, chunk_metadata = self._validate_and_fix_chunks(chunks, chunk_metadata)

            # 分析分块统计
            chunk_sizes = [len(chunk) for chunk in chunks]
            avg_size = sum(chunk_sizes) / len(chunk_sizes) if chunk_sizes else 0
            strategies = {}
            for chunk in chunk_results:
                strategy = chunk.get('strategy', 'unknown')
                strategies[strategy] = strategies.get(strategy, 0) + 1

            logger.info(f"分块完成: {len(chunks)} 个文本块, 平均大小: {avg_size:.1f}")
            logger.info(f"分块策略分布: {strategies}")

            # 3. 生成嵌入向量 - 添加进度条和内存管理
            logger.info("开始生成嵌入向量...")
            
            # 清理GPU内存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
            embeddings = []
            batch_size = self.config.get('batch_size', 8)
            
            for i in tqdm(range(0, len(chunks), batch_size), desc="生成嵌入"):
                batch_chunks = chunks[i:i + batch_size]
                try:
                    batch_embeddings = self.embedding_client.embed(batch_chunks)
                    embeddings.extend(batch_embeddings)
                    
                    # 定期清理内存
                    if i % (batch_size * 10) == 0 and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                        
                except Exception as e:
                    logger.error(f"嵌入生成失败批次 {i}: {e}")
                    # 为失败的批次添加空嵌入
                    embeddings.extend([[0.0] * 1024] * len(batch_chunks))

            logger.info(f"生成 {len(embeddings)} 个嵌入向量")

            # 4. 存储到向量数据库 - 添加进度条
            logger.info("开始存储到向量数据库...")
            success = True
            store_batch_size = 100
            
            for i in tqdm(range(0, len(chunks), store_batch_size), desc="存储到向量数据库"):
                batch_embeddings = embeddings[i:i + store_batch_size]
                batch_chunks = chunks[i:i + store_batch_size]
                batch_metadata = chunk_metadata[i:i + store_batch_size]
                
                batch_success = self.vector_store.upsert(
                    embeddings=batch_embeddings,
                    documents=batch_chunks,
                    metadata=batch_metadata,
                    domain=domain
                )
                
                if not batch_success:
                    success = False
                    logger.error(f"批次 {i} 存储失败")

            if success:
                logger.info(f"成功嵌入 {len(chunks)} 个文档块到领域 '{domain}'")
                # 构建稀疏检索索引
                if hasattr(self.retriever, 'build_indices'):
                    try:
                        self.retriever.build_indices(chunks)
                        logger.info("BM25索引构建完成")
                    except Exception as e:
                        logger.warning(f"BM25索引构建失败: {e}")
                # 记录详细统计
                stats = {
                    'original_documents': len(documents),
                    'processed_documents': len(processed_docs),
                    'total_chunks': len(chunks),
                    'average_chunk_size': avg_size,
                    'chunk_strategy_distribution': strategies,
                    'embedding_dimension': len(embeddings[0]) if embeddings else 0
                }
                logger.info(f"嵌入统计: {stats}")
            else:
                logger.error("向量数据库存储失败")

            return success

        except Exception as e:
            logger.error(f"文档嵌入失败: {e}")
            return False

    def _validate_and_fix_chunks(self, chunks: List[str], metadata: List[Dict]) -> Tuple[List[str], List[Dict]]:
        """验证和修复文本块，确保不超过Milvus限制 - 修复版本"""
        fixed_chunks = []
        fixed_metadata = []
        max_length = 60000  # 预留一些空间，Milvus限制是65535
        
        for i, chunk in enumerate(chunks):
            if len(chunk) > max_length:
                logger.warning(f"文本块 {i} 长度 {len(chunk)} 超过限制，进行分割")
                # 分割过长的文本块 - 使用递归分割确保完全分割
                sub_chunks = self._recursive_split_large_chunk(chunk, max_length)
                for j, sub_chunk in enumerate(sub_chunks):
                    fixed_chunks.append(sub_chunk)
                    # 复制并更新元数据
                    new_metadata = metadata[i].copy()
                    new_metadata['original_chunk_index'] = i
                    new_metadata['split_index'] = j
                    new_metadata['total_splits'] = len(sub_chunks)
                    fixed_metadata.append(new_metadata)
            else:
                fixed_chunks.append(chunk)
                fixed_metadata.append(metadata[i])
                
        # 二次验证：确保所有块都不超过限制
        final_chunks = []
        final_metadata = []
        for chunk, meta in zip(fixed_chunks, fixed_metadata):
            if len(chunk) > max_length:
                logger.warning(f"分割后文本块仍然过长 {len(chunk)}，强制分割")
                # 强制按长度分割
                forced_chunks = [chunk[i:i + max_length] for i in range(0, len(chunk), max_length)]
                for j, forced_chunk in enumerate(forced_chunks):
                    final_chunks.append(forced_chunk)
                    new_meta = meta.copy()
                    new_meta['forced_split_index'] = j
                    new_meta['total_forced_splits'] = len(forced_chunks)
                    final_metadata.append(new_meta)
            else:
                final_chunks.append(chunk)
                final_metadata.append(meta)
                
        logger.info(f"文本块验证完成: {len(chunks)} -> {len(final_chunks)} 个块")
        return final_chunks, final_metadata

    def _recursive_split_large_chunk(self, chunk: str, max_length: int) -> List[str]:
        """递归分割过大的文本块，确保每个子块都不超过限制"""
        import re
        
        # 首先尝试按句子分割
        sentences = re.split(r'[。！？!?\.]', chunk)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            # 如果没有句子分隔符，按长度分割
            return [chunk[i:i + max_length] for i in range(0, len(chunk), max_length)]
        
        sub_chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            # 如果单个句子就超过限制，需要进一步分割
            if len(sentence) > max_length:
                # 递归分割大句子
                sub_sentences = self._recursive_split_large_chunk(sentence, max_length)
                for sub_sentence in sub_sentences:
                    if len(current_chunk) + len(sub_sentence) <= max_length:
                        current_chunk += sub_sentence + "。"
                    else:
                        if current_chunk:
                            sub_chunks.append(current_chunk.strip())
                        current_chunk = sub_sentence + "。"
            else:
                if len(current_chunk) + len(sentence) <= max_length:
                    current_chunk += sentence + "。"
                else:
                    if current_chunk:
                        sub_chunks.append(current_chunk.strip())
                    current_chunk = sentence + "。"
        
        if current_chunk:
            sub_chunks.append(current_chunk.strip())
            
        return sub_chunks

    # 修复缓存装饰器参数错误
    async def retrieve(self, query: str, domain: str, top_k: int = 5) -> List[RetrievalResult]:
        """增强检索（带缓存和混合检索）"""
        from src.utils.cache_manager import cached

        @cached(cache_key="retrieval", ttl=3600)  # 修复：使用ttl参数而不是expire_hours
        async def _cached_retrieve(query, domain, top_k):
            return await self._retrieve_impl(query, domain, top_k)

        return await _cached_retrieve(query, domain, top_k)

    async def _retrieve_impl(self, query: str, domain: str, top_k: int = 5) -> List[RetrievalResult]:
        """检索实现"""
        try:
            # 1. 智能查询扩展（如果启用）
            expanded_queries = [query]  # 默认包含原始查询
            if self.query_expander:
                expanded_queries = self.query_expander.expand(
                    query,
                    max_expansions=self.config.get('max_expansions', 5)
                )
                logger.info(f"查询扩展: '{query}' -> {len(expanded_queries)} 个查询")

            # 2. 多查询检索
            all_results = []
            for expanded_query in expanded_queries:
                results = await self.retriever.retrieve(expanded_query, domain, top_k * 3)
                all_results.extend(results)

            logger.info(f"初步检索获得 {len(all_results)} 个结果")

            # 3. 结果融合和去重
            fused_results = self._fuse_and_deduplicate_results(all_results, top_k * 2)
            logger.info(f"融合去重后: {len(fused_results)} 个结果")

            # 4. 重排序（如果启用）- 修复：使用await调用异步方法
            if self.rerank_client and self.rerank_client.is_available() and len(fused_results) > 1:
                try:
                    reranked_results = await self._apply_reranking(query, fused_results)
                    logger.info(f"重排序完成: {len(reranked_results)} 个结果")
                except Exception as rerank_error:
                    logger.error(f"重排序失败，跳过重排序: {rerank_error}")
                    reranked_results = fused_results
            else:
                reranked_results = fused_results
                if self.rerank_client and self.rerank_client.is_available():
                    logger.info("跳过重排序（结果不足）")
                else:
                    logger.info("跳过重排序（未启用或不可用）")

            # 5. 相似度阈值过滤
            similarity_threshold = self.config.get('similarity_threshold', 0.7)
            filtered_results = [r for r in reranked_results if r.score >= similarity_threshold]
            logger.info(f"相似度过滤: {len(reranked_results)} -> {len(filtered_results)} (阈值: {similarity_threshold})")

            # 6. 最终截断
            final_results = filtered_results[:top_k]

            # 记录检索统计
            retrieval_stats = {
                'original_query': query,
                'expanded_queries': len(expanded_queries),
                'initial_results': len(all_results),
                'after_fusion': len(fused_results),
                'after_rerank': len(reranked_results),
                'after_filter': len(filtered_results),
                'final_results': len(final_results),
                'rerank_enabled': self.rerank_client is not None and self.rerank_client.is_available(),
                'query_expansion_enabled': self.query_expander is not None
            }
            logger.info(f"检索统计: {retrieval_stats}")

            return final_results

        except Exception as e:
            logger.error(f"检索失败: {e}")
            return []

    def _fuse_and_deduplicate_results(self, results: List[RetrievalResult], top_k: int) -> List[RetrievalResult]:
        """结果融合和去重"""
        # 基于内容的去重
        seen_content = set()
        unique_results = []

        for result in results:
            content_hash = hash(result.content[:200])  # 使用前200字符的哈希
            if content_hash not in seen_content:
                seen_content.add(content_hash)
                unique_results.append(result)

        # 按分数排序
        unique_results.sort(key=lambda x: x.score, reverse=True)

        return unique_results[:top_k]

    async def _apply_reranking(self, query: str, results: List[RetrievalResult]) -> List[RetrievalResult]:
        """应用重排序 - 修复为异步方法"""
        try:
            # 准备重排序数据
            rerank_data = []
            for result in results:
                rerank_data.append({
                    'content': result.content,
                    'metadata': result.metadata,
                    'score': result.score
                })

            # 执行重排序 - 修复：使用await调用异步方法
            reranked_data = await self.rerank_client.rerank(query, rerank_data)

            # 转换回RetrievalResult格式
            reranked_results = []
            for i, item in enumerate(reranked_data):
                reranked_results.append(RetrievalResult(
                    content=item['content'],
                    metadata=item['metadata'],
                    score=item.get('rerank_score', 1.0 - (i * 0.1)),
                    source=f"reranked_{results[i].source}"
                ))

            return reranked_results

        except Exception as e:
            logger.error(f"异步重排序失败: {e}")
            # 如果异步重排序失败，尝试同步重排序
            try:
                logger.info("尝试同步重排序...")
                rerank_data = []
                for result in results:
                    rerank_data.append({
                        'content': result.content,
                        'metadata': result.metadata,
                        'score': result.score
                    })

                reranked_data = self.rerank_client.rerank_sync(query, rerank_data)

                reranked_results = []
                for i, item in enumerate(reranked_data):
                    reranked_results.append(RetrievalResult(
                        content=item['content'],
                        metadata=item['metadata'],
                        score=item.get('rerank_score', 1.0 - (i * 0.1)),
                        source=f"reranked_sync_{results[i].source}"
                    ))

                logger.info("同步重排序成功")
                return reranked_results
            except Exception as sync_e:
                logger.error(f"同步重排序也失败: {sync_e}")
                return results

    async def rag_generate(self, query: str, domain: str, llm_client, **kwargs) -> Tuple[str, List[RetrievalResult]]:
        """完整的RAG生成流程"""
        # 1. 检索相关文档
        retrieved_docs = await self.retrieve(query, domain, top_k=kwargs.get('top_k', 5))

        # 2. 构建上下文
        context = self._build_context(retrieved_docs)

        # 3. 构建提示词
        prompt = self._build_rag_prompt(query, context, domain)

        # 4. 调用LLM生成
        response = llm_client.generate(prompt, **kwargs)

        return response, retrieved_docs

    def _build_context(self, retrieved_docs: List[RetrievalResult]) -> str:
        """构建检索上下文"""
        context_parts = []
        for i, doc in enumerate(retrieved_docs):
            # 添加来源和分数信息
            source_info = f"[来源 {i + 1}, 分数: {doc.score:.3f}]"
            context_parts.append(f"{source_info} {doc.content}")

        return "\n\n".join(context_parts)

    def _build_rag_prompt(self, query: str, context: str, domain: str) -> str:
        """构建RAG提示词"""
        # 获取领域特定提示词模板
        prompt_templates = self.config.get('prompt_templates', {})
        system_prompt = prompt_templates.get('system', '')
        context_template = prompt_templates.get('context', '相关背景信息：\n{context}\n\n问题：{query}\n\n请根据上述信息提供准确、专业的回答：')

        # 构建完整提示词
        if system_prompt:
            prompt = f"{system_prompt}\n\n{context_template.format(context=context, query=query)}"
        else:
            prompt = context_template.format(context=context, query=query)

        return prompt

    def get_stats(self) -> Dict[str, Any]:
        """获取RAG引擎统计信息"""
        return {
            "embedding_model": self.embedding_client.model_path if self.embedding_client else None,
            "rerank_enabled": self.rerank_client is not None and self.rerank_client.is_available(),
            "rerank_model": self.config.get('rerank_model') if self.rerank_client else None,
            "query_expansion_enabled": self.query_expander is not None,
            "expansion_strategy": self.config.get('expansion_strategy') if self.query_expander else None,
            "vector_db_type": "milvus",
            "document_count": self.vector_store.get_document_count() if self.vector_store else 0,
            "chunk_strategy": self.config.get('chunk_strategy', 'unknown'),
            "similarity_threshold": self.config.get('similarity_threshold', 0.7)
        }