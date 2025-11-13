# ===== src/core/async_embedder.py =====
import asyncio
import logging
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor
from src.utils.error_handler import retry_on_error

logger = logging.getLogger(__name__)

class AsyncEmbedder:
    """异步嵌入器"""
    
    def __init__(self, embedding_client, vector_store, max_workers: int = 4, 
                 batch_size: int = 32, max_retries: int = 3):
        self.embedding_client = embedding_client
        self.vector_store = vector_store
        self.max_workers = max_workers
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.semaphore = asyncio.Semaphore(max_workers)
    
    async def embed_and_upsert(self, texts: List[str], metadata: List[Dict]) -> bool:
        """异步嵌入和插入"""
        try:
            # 分批处理
            tasks = []
            for i in range(0, len(texts), self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                batch_metadata = metadata[i:i + self.batch_size]
                
                task = asyncio.create_task(
                    self._process_batch(batch_texts, batch_metadata)
                )
                tasks.append(task)
            
            # 等待所有任务完成
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            # 检查结果
            success_count = sum(1 for r in results if r is True)
            total_batches = len(tasks)
            
            logger.info(f"批量嵌入完成: {success_count}/{total_batches} 批次成功")
            return success_count == total_batches
            
        except Exception as e:
            logger.error(f"异步嵌入失败: {e}")
            return False
    
    @retry_on_error(max_retries=3)
    async def _process_batch(self, texts: List[str], metadata: List[Dict]) -> bool:
        """处理单个批次"""
        async with self.semaphore:
            try:
                loop = asyncio.get_event_loop()
                
                # 异步生成嵌入
                embeddings = await loop.run_in_executor(
                    self.executor, self.embedding_client.embed, texts
                )
                
                # 异步插入向量数据库
                success = await loop.run_in_executor(
                    self.executor, self.vector_store.upsert, embeddings, texts, metadata
                )
                
                return success
                
            except Exception as e:
                logger.error(f"批次处理异常: {e}")
                raise
    
    async def embed_and_upsert_with_progress(self, texts: List[str], 
                                           metadata: List[Dict],
                                           domain: str) -> Dict[str, Any]:
        """带进度显示的批量嵌入"""
        from tqdm import tqdm
        
        total = len(texts)
        success_count = 0
        error_count = 0
        
        with tqdm(total=total, desc=f"嵌入文档 ({domain})") as pbar:
            tasks = []
            for i in range(0, total, self.batch_size):
                batch_texts = texts[i:i + self.batch_size]
                batch_metadata = metadata[i:i + self.batch_size]
                
                task = asyncio.create_task(
                    self._process_batch_with_progress(batch_texts, batch_metadata, pbar)
                )
                tasks.append(task)
            
            # 等待所有任务完成
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            for result in results:
                if isinstance(result, Exception):
                    error_count += min(self.batch_size, total - error_count)
                    logger.error(f"批次处理失败: {result}")
                elif result is True:
                    success_count += min(self.batch_size, total - success_count)
        
        return {
            "total": total,
            "success": success_count,
            "errors": error_count,
            "success_rate": success_count / total if total > 0 else 0
        }
    
    async def _process_batch_with_progress(self, texts: List[str], 
                                         metadata: List[Dict],
                                         pbar: Any) -> bool:
        """带进度更新的批次处理"""
        try:
            success = await self._process_batch(texts, metadata)
            pbar.update(len(texts))
            return success
        except Exception as e:
            pbar.update(len(texts))
            raise e
    
    def __del__(self):
        """清理资源"""
        if hasattr(self, 'executor'):
            self.executor.shutdown(wait=False)