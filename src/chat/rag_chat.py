# ===== src/chat/rag_chat.py =====
import logging
import threading
from typing import Dict, Any, List, Generator
from transformers import TextIteratorStreamer

logger = logging.getLogger(__name__)

class RAGChatSystem:
    """RAG对话系统 - 支持微调模型和4-bit量化"""
    
    def __init__(self, rag_engine, model_path: str, domain: str, stream: bool = False, 
                 adapter_path: str = None, load_in_4bit: bool = True):
        self.rag_engine = rag_engine
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.domain = domain
        self.stream = stream
        self.load_in_4bit = load_in_4bit
        self.llm_client = None
        
        self._load_llm()
    
    def _load_llm(self):
        """加载LLM模型 - 支持微调适配器和4-bit量化"""
        try:
            from src.core.model_loader import ModelLoader
            
            logger.info(f"加载LLM模型: {self.model_path}, 4-bit量化: {self.load_in_4bit}")
            if self.adapter_path:
                logger.info(f"使用微调适配器: {self.adapter_path}")
            
            model_loader = ModelLoader()
            self.model, self.tokenizer = model_loader.load_model(
                model_path=self.model_path,
                adapter_path=self.adapter_path,
                load_in_4bit=self.load_in_4bit
            )
            
            logger.info("LLM模型加载完成")
            
        except Exception as e:
            logger.error(f"LLM模型加载失败: {e}")
            raise
    
    def interactive_chat(self, session_id: str = None) -> bool:
        """交互式对话"""
        try:
            print(f"\n{'='*60}")
            print(f"RAG对话系统启动 - 领域: {self.domain}")
            print(f"模型量化: {'4-bit' if self.load_in_4bit else '无量化'}")
            print(f"输入 'exit' 退出对话")
            print(f"{'='*60}\n")
            
            while True:
                try:
                    user_input = input("用户: ").strip()
                    
                    if user_input.lower() in ['exit', 'quit', '退出']:
                        print("对话结束")
                        break
                    
                    if not user_input:
                        continue
                    
                    # 生成响应
                    response, sources = self.rag_engine.rag_generate(
                        query=user_input,
                        domain=self.domain,
                        llm_client=self
                    )
                    
                    print(f"\n助手: {response}")
                    
                    # 显示来源
                    if sources and len(sources) > 0:
                        print(f"\n参考来源 ({len(sources)} 个):")
                        for i, source in enumerate(sources[:3], 1):
                            preview = source.content[:100] + "..." if len(source.content) > 100 else source.content
                            print(f"  {i}. {preview}")
                    
                    print("-" * 60)
                    
                except KeyboardInterrupt:
                    print("\n用户中断对话")
                    break
                except Exception as e:
                    logger.error(f"对话处理错误: {e}")
                    print(f"系统错误: {e}")
                    continue
            
            return True
            
        except Exception as e:
            logger.error(f"交互式对话失败: {e}")
            return False
    
    def stream_chat(self, session_id: str = None) -> bool:
        """流式对话"""
        try:
            print(f"\n{'='*60}")
            print(f"RAG流式对话系统 - 领域: {self.domain}")
            print(f"模型量化: {'4-bit' if self.load_in_4bit else '无量化'}")
            print(f"输入 'exit' 退出对话")
            print(f"{'='*60}\n")
            
            while True:
                try:
                    user_input = input("用户: ").strip()
                    
                    if user_input.lower() in ['exit', 'quit', '退出']:
                        print("对话结束")
                        break
                    
                    if not user_input:
                        continue
                    
                    print("助手: ", end="", flush=True)
                    
                    # 流式生成
                    for token in self._stream_generate(user_input):
                        print(token, end="", flush=True)
                    
                    print("\n" + "-" * 60)
                    
                except KeyboardInterrupt:
                    print("\n用户中断对话")
                    break
                except Exception as e:
                    logger.error(f"流式对话错误: {e}")
                    print(f"\n系统错误: {e}")
                    continue
            
            return True
            
        except Exception as e:
            logger.error(f"流式对话失败: {e}")
            return False
    
    def _stream_generate(self, query: str) -> Generator[str, None, None]:
        """流式生成响应"""
        try:
            # 检索相关文档
            retrieved_docs = self.rag_engine.retrieve(query, self.domain)
            context = self.rag_engine._build_context(retrieved_docs)
            prompt = self.rag_engine._build_rag_prompt(query, context, self.domain)
            
            # 准备输入
            inputs = self.tokenizer(prompt, return_tensors="pt")
            
            # 将输入移到模型所在设备
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # 创建流式生成器
            streamer = TextIteratorStreamer(
                self.tokenizer, 
                skip_prompt=True, 
                skip_special_tokens=True
            )
            
            # 在单独线程中生成
            generation_kwargs = dict(
                **inputs,
                max_new_tokens=1000,
                temperature=0.7,
                do_sample=True,
                streamer=streamer,
                repetition_penalty=1.1
            )
            
            thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
            thread.start()
            
            # 流式输出
            for new_text in streamer:
                yield new_text
                
        except Exception as e:
            logger.error(f"流式生成失败: {e}")
            yield f"【错误】生成过程中出现异常: {str(e)}"
    
    def generate(self, prompt: str, **kwargs) -> str:
        """生成响应（非流式）"""
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            
            # 将输入移到模型所在设备
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=kwargs.get('max_new_tokens', 1000),
                temperature=kwargs.get('temperature', 0.7),
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
                repetition_penalty=1.1
            )
            
            response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 移除提示部分，只返回新生成的内容
            response = response[len(prompt):].strip()
            
            return response
            
        except Exception as e:
            logger.error(f"生成响应失败: {e}")
            return f"抱歉，生成响应时出现错误: {str(e)}"