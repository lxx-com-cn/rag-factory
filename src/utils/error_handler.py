# ===== src/utils/error_handler.py =====
import logging
import time
from typing import Callable, Any, Type, Tuple
from functools import wraps

logger = logging.getLogger(__name__)

class RetryableError(Exception):
    """可重试的错误"""
    pass

class FatalError(Exception):
    """致命错误"""
    pass

def retry_on_error(
    max_retries: int = 3,
    delay: float = 1.0,
    backoff: float = 2.0,
    exceptions: Tuple[Type[Exception]] = (Exception,)
):
    """重试装饰器"""
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    
                    if attempt == max_retries:
                        logger.error(f"操作失败，已达最大重试次数 {max_retries}: {e}")
                        raise FatalError(f"操作失败: {e}") from e
                    
                    logger.warning(f"操作失败，第 {attempt + 1} 次重试: {e}")
                    time.sleep(current_delay)
                    current_delay *= backoff
            
            raise FatalError("未知错误") from last_exception
        return wrapper
    return decorator

class ErrorHandler:
    """错误处理器"""
    
    @staticmethod
    def handle_model_loading(error: Exception, model_path: str) -> None:
        """处理模型加载错误"""
        logger.error(f"模型加载失败 {model_path}: {error}")
        raise FatalError(f"无法加载模型: {model_path}") from error
    
    @staticmethod
    def handle_embedding_error(error: Exception, text: str = None) -> None:
        """处理嵌入错误"""
        context = f" (文本: {text[:100]}...)" if text else ""
        logger.error(f"嵌入生成失败{context}: {error}")
        raise RetryableError(f"嵌入生成失败: {error}") from error
    
    @staticmethod
    def handle_vector_db_error(error: Exception, operation: str) -> None:
        """处理向量数据库错误"""
        logger.error(f"向量数据库操作失败 [{operation}]: {error}")
        raise RetryableError(f"数据库操作失败: {operation}") from error
    
    @staticmethod
    def handle_file_processing_error(error: Exception, file_path: str) -> None:
        """处理文件处理错误"""
        logger.error(f"文件处理失败 {file_path}: {error}")
        raise RetryableError(f"文件处理失败: {file_path}") from error
    
    @staticmethod
    def handle_retrieval_error(error: Exception, query: str) -> None:
        """处理检索错误"""
        logger.error(f"检索失败 [查询: {query}]: {error}")
        raise RetryableError(f"检索失败: {query}") from error
    
    @staticmethod
    def handle_generation_error(error: Exception, prompt: str = None) -> None:
        """处理生成错误"""
        context = f" (提示词: {prompt[:100]}...)" if prompt else ""
        logger.error(f"文本生成失败{context}: {error}")
        raise RetryableError(f"文本生成失败: {error}") from error
    
    @staticmethod
    def handle_cache_error(error: Exception, operation: str) -> None:
        """处理缓存错误"""
        logger.error(f"缓存操作失败 [{operation}]: {error}")
        # 缓存错误通常不是致命的，只记录警告
        logger.warning(f"缓存操作失败，但系统将继续运行: {error}")