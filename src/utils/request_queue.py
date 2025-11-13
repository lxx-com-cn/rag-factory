# ===== src/utils/request_queue.py =====
import asyncio
import time
import json
import logging
from typing import Dict, Any, Callable, Optional
from dataclasses import dataclass
from src.utils.error_handler import retry_on_error, FatalError

logger = logging.getLogger(__name__)

@dataclass
class QueueRequest:
    """队列请求"""
    websocket: Any
    query: str
    session_id: str
    timestamp: float
    priority: int = 1

class SmartRequestQueue:
    """智能请求队列"""
    
    def __init__(self, max_concurrent: int = 1, max_queue_size: int = 50):
        self.queue = asyncio.PriorityQueue(maxsize=max_queue_size)
        self.active_requests = 0
        self.max_concurrent = max_concurrent
        self.request_stats: Dict[str, Any] = {
            "total_processed": 0,
            "total_failed": 0,
            "avg_processing_time": 0.0
        }
        self.processing_times = []
        
    async def add_request(self, websocket, query: str, session_id: str, priority: int = 1):
        """添加请求到队列"""
        if self.queue.qsize() >= self.queue.maxsize:
            await websocket.send_text(json.dumps({
                "type": "error",
                "content": "系统繁忙，请稍后重试"
            }))
            raise FatalError("队列已满")
        
        request = QueueRequest(
            websocket=websocket,
            query=query,
            session_id=session_id,
            timestamp=time.time(),
            priority=priority
        )
        
        # 优先级队列：数字越小优先级越高
        await self.queue.put((priority, request))
        await self._update_queue_status()
        
        logger.info(f"请求已加入队列: {session_id}, 优先级: {priority}, 队列大小: {self.queue.qsize()}")
    
    async def process_requests(self, process_func: Callable):
        """处理队列请求"""
        while True:
            if self.active_requests < self.max_concurrent and not self.queue.empty():
                try:
                    # 获取请求（优先级最高的）
                    priority, request = await self.queue.get()
                    self.active_requests += 1
                    
                    # 在后台处理请求
                    asyncio.create_task(
                        self._process_single_request(request, process_func)
                    )
                    
                except Exception as e:
                    logger.error(f"获取队列请求失败: {e}")
                    continue
            else:
                await asyncio.sleep(0.1)
    
    @retry_on_error(max_retries=2)
    async def _process_single_request(self, request: QueueRequest, process_func: Callable):
        """处理单个请求"""
        start_time = time.time()
        
        try:
            # 发送处理中状态
            await request.websocket.send_text(json.dumps({
                "type": "processing",
                "content": "正在处理您的请求..."
            }))
            
            # 处理请求
            await process_func(request)
            
            # 更新统计
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)
            self.request_stats["total_processed"] += 1
            
            logger.info(f"请求处理完成: {request.session_id}, 耗时: {processing_time:.2f}s")
            
        except Exception as e:
            self.request_stats["total_failed"] += 1
            logger.error(f"请求处理失败: {e}")
            
            await request.websocket.send_text(json.dumps({
                "type": "error",
                "content": f"处理请求时出错: {str(e)}"
            }))
            
        finally:
            self.active_requests -= 1
            self.queue.task_done()
            
            # 更新平均处理时间
            if self.processing_times:
                self.request_stats["avg_processing_time"] = sum(self.processing_times) / len(self.processing_times)
            
            await self._update_queue_status()
    
    async def _update_queue_status(self):
        """更新队列状态"""
        status = {
            "queue_size": self.queue.qsize(),
            "active_requests": self.active_requests,
            "max_concurrent": self.max_concurrent,
            "stats": self.request_stats
        }
        
        # 这里可以广播给所有连接的客户端或记录到日志
        logger.debug(f"队列状态: {status}")
    
    def get_queue_status(self) -> Dict[str, Any]:
        """获取队列状态"""
        return {
            "queue_size": self.queue.qsize(),
            "active_requests": self.active_requests,
            "max_concurrent": self.max_concurrent,
            "stats": self.request_stats
        }
    
    async def wait_until_empty(self, timeout: Optional[float] = None):
        """等待队列为空"""
        try:
            await asyncio.wait_for(self.queue.join(), timeout)
        except asyncio.TimeoutError:
            logger.warning("等待队列超时")