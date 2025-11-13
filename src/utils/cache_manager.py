# ===== src/utils/cache_manager.py =====
import pickle
import hashlib
import logging
import time
from pathlib import Path
from typing import Any, Optional, Dict
from functools import wraps

logger = logging.getLogger(__name__)

class CacheManager:
    """缓存管理器"""
    
    def __init__(self, cache_dir: str = "cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.memory_cache: Dict[str, Any] = {}
        self.stats = {
            "hits": 0,
            "misses": 0,
            "sets": 0
        }
    
    def _get_cache_key(self, data: Any) -> str:
        """生成缓存键"""
        data_str = pickle.dumps(data)
        return hashlib.md5(data_str).hexdigest()
    
    def _get_cache_path(self, key: str) -> Path:
        """获取缓存文件路径"""
        return self.cache_dir / f"{key}.pkl"
    
    def get(self, key: str, use_memory: bool = True) -> Optional[Any]:
        """获取缓存"""
        # 首先检查内存缓存
        if use_memory and key in self.memory_cache:
            self.stats["hits"] += 1
            logger.debug(f"内存缓存命中: {key}")
            return self.memory_cache[key]
        
        # 然后检查磁盘缓存
        cache_path = self._get_cache_path(key)
        if cache_path.exists():
            try:
                with open(cache_path, 'rb') as f:
                    data = pickle.load(f)
                
                # 检查是否过期
                if self._is_expired(data):
                    cache_path.unlink()
                    self.stats["misses"] += 1
                    return None
                
                # 更新内存缓存
                if use_memory:
                    self.memory_cache[key] = data['value']
                
                self.stats["hits"] += 1
                logger.debug(f"磁盘缓存命中: {key}")
                return data['value']
                
            except Exception as e:
                logger.warning(f"缓存读取失败 {key}: {e}")
                cache_path.unlink()  # 删除损坏的缓存文件
        
        self.stats["misses"] += 1
        return None
    
    def set(self, key: str, data: Any, ttl: int = 3600, use_memory: bool = True) -> bool:
        """设置缓存"""
        try:
            cache_data = {
                'value': data,
                'timestamp': time.time(),
                'ttl': ttl
            }
            
            # 设置内存缓存
            if use_memory:
                self.memory_cache[key] = data
            
            # 设置磁盘缓存
            cache_path = self._get_cache_path(key)
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_data, f)
            
            self.stats["sets"] += 1
            logger.debug(f"缓存设置成功: {key}")
            return True
            
        except Exception as e:
            logger.warning(f"缓存写入失败 {key}: {e}")
            return False
    
    def delete(self, key: str) -> bool:
        """删除缓存"""
        try:
            # 删除内存缓存
            if key in self.memory_cache:
                del self.memory_cache[key]
            
            # 删除磁盘缓存
            cache_path = self._get_cache_path(key)
            if cache_path.exists():
                cache_path.unlink()
            
            logger.debug(f"缓存删除成功: {key}")
            return True
            
        except Exception as e:
            logger.warning(f"缓存删除失败 {key}: {e}")
            return False
    
    def clear(self, pattern: str = None) -> int:
        """清理缓存"""
        count = 0
        
        # 清理内存缓存
        if pattern:
            keys_to_delete = [k for k in self.memory_cache.keys() if pattern in k]
            for key in keys_to_delete:
                del self.memory_cache[key]
                count += 1
        else:
            self.memory_cache.clear()
        
        # 清理磁盘缓存
        for cache_file in self.cache_dir.glob("*.pkl"):
            if pattern is None or pattern in cache_file.name:
                try:
                    cache_file.unlink()
                    count += 1
                except Exception as e:
                    logger.warning(f"缓存文件删除失败 {cache_file}: {e}")
        
        logger.info(f"清理了 {count} 个缓存")
        return count
    
    def _is_expired(self, cache_data: Dict) -> bool:
        """检查缓存是否过期"""
        if 'timestamp' not in cache_data or 'ttl' not in cache_data:
            return True
        
        current_time = time.time()
        return current_time - cache_data['timestamp'] > cache_data['ttl']
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        hit_rate = self.stats["hits"] / (self.stats["hits"] + self.stats["misses"]) if (self.stats["hits"] + self.stats["misses"]) > 0 else 0
        return {
            **self.stats,
            "hit_rate": hit_rate,
            "memory_cache_size": len(self.memory_cache),
            "disk_cache_size": len(list(self.cache_dir.glob("*.pkl")))
        }

def cached(cache_key: str = None, ttl: int = 3600, use_memory: bool = True):
    """缓存装饰器 - 修复参数名"""
    def decorator(func):
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            # 获取缓存管理器
            if not hasattr(self, 'cache_manager'):
                return func(self, *args, **kwargs)
            
            # 生成缓存键
            if cache_key:
                key = cache_key
            else:
                key_data = (func.__name__, args, tuple(sorted(kwargs.items())))
                key = self.cache_manager._get_cache_key(key_data)
            
            # 检查缓存
            cached_result = self.cache_manager.get(key, use_memory)
            if cached_result is not None:
                logger.debug(f"缓存命中: {key}")
                return cached_result
            
            # 执行函数并缓存结果
            result = func(self, *args, **kwargs)
            self.cache_manager.set(key, result, ttl, use_memory)
            
            return result
        return wrapper
    return decorator