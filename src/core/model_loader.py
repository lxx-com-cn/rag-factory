# ===== src/core/model_loader.py =====
import logging
import torch
import os
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

logger = logging.getLogger(__name__)

class ModelLoader:
    """模型加载器 - 支持基础模型和微调适配器，以及4-bit量化"""
    
    def __init__(self):
        self.models = {}
    
    def load_model(self, model_path: str, adapter_path: str = None, 
                   load_in_4bit: bool = True, **kwargs):
        """加载模型，支持微调适配器和4-bit量化"""
        model_key = f"{model_path}_{adapter_path}_{load_in_4bit}" if adapter_path else f"{model_path}_{load_in_4bit}"
        
        if model_key in self.models:
            return self.models[model_key]
        
        try:
            logger.info(f"加载基础模型: {model_path}, 4-bit量化: {load_in_4bit}")
            
            # 设置离线模式
            os.environ['TRANSFORMERS_OFFLINE'] = '1'
            os.environ['HF_HUB_OFFLINE'] = '1'
            
            # 检查模型路径是否存在
            if not os.path.exists(model_path):
                logger.error(f"模型路径不存在: {model_path}")
                raise FileNotFoundError(f"模型路径不存在: {model_path}")
            
            # 加载tokenizer
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True  # 只使用本地文件
            )
            
            # 配置4-bit量化
            if load_in_4bit:
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    llm_int8_enable_fp32_cpu_offload=True
                )
            else:
                bnb_config = None
            
            # 配置模型加载参数
            model_kwargs = {
                "trust_remote_code": True,
                "torch_dtype": torch.float16,
                "device_map": "auto",
                "local_files_only": True,
                "quantization_config": bnb_config,
                "low_cpu_mem_usage": True
            }
            model_kwargs.update(kwargs)
            
            # 加载基础模型
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                **model_kwargs
            )
            
            # 加载微调适配器
            if adapter_path and os.path.exists(adapter_path):
                logger.info(f"加载微调适配器: {adapter_path}")
                model = PeftModel.from_pretrained(
                    model,
                    adapter_path,
                    is_trainable=False,
                    local_files_only=True
                )
                logger.info("微调适配器已加载（4-bit量化）")
            elif adapter_path:
                logger.warning(f"微调适配器路径不存在: {adapter_path}")
            
            model.eval()
            self.models[model_key] = (model, tokenizer)
            
            logger.info(f"模型加载完成，4-bit量化: {load_in_4bit}")
            return model, tokenizer
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            raise