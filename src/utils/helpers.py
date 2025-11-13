# ===== src/utils/helpers.py =====
import os
import json
import yaml
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Union
import numpy as np

def ensure_directory(path: str) -> Path:
    """确保目录存在"""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj

def read_json(file_path: str) -> Any:
    """读取JSON文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)

def write_json(data: Any, file_path: str, indent: int = 2) -> None:
    """写入JSON文件"""
    ensure_directory(Path(file_path).parent)
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)

def read_yaml(file_path: str) -> Any:
    """读取YAML文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def write_yaml(data: Any, file_path: str) -> None:
    """写入YAML文件"""
    ensure_directory(Path(file_path).parent)
    with open(file_path, 'w', encoding='utf-8') as f:
        yaml.dump(data, f, allow_unicode=True, default_flow_style=False)

def calculate_md5(text: str) -> str:
    """计算文本的MD5哈希"""
    return hashlib.md5(text.encode('utf-8')).hexdigest()

def batch_process(items: List[Any], batch_size: int = 32):
    """批量处理项目"""
    for i in range(0, len(items), batch_size):
        yield items[i:i + batch_size]

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """计算余弦相似度"""
    if np.all(vec1 == 0) or np.all(vec2 == 0):
        return 0.0
    
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

def normalize_scores(scores: List[float]) -> List[float]:
    """归一化分数列表"""
    if not scores:
        return []
    
    min_score = min(scores)
    max_score = max(scores)
    
    if max_score == min_score:
        return [1.0] * len(scores)
    
    return [(score - min_score) / (max_score - min_score) for score in scores]

def format_timestamp(timestamp: float) -> str:
    """格式化时间戳"""
    from datetime import datetime
    return datetime.fromtimestamp(timestamp).strftime('%Y-%m-%d %H:%M:%S')

def get_file_size(file_path: str) -> int:
    """获取文件大小（字节）"""
    return Path(file_path).stat().st_size

def human_readable_size(size_bytes: int) -> str:
    """将字节大小转换为人类可读格式"""
    if size_bytes == 0:
        return "0B"
    
    size_names = ["B", "KB", "MB", "GB", "TB"]
    i = 0
    while size_bytes >= 1024 and i < len(size_names) - 1:
        size_bytes /= 1024.0
        i += 1
    
    return f"{size_bytes:.2f} {size_names[i]}"

def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """安全除法，避免除零错误"""
    if denominator == 0:
        return default
    return numerator / denominator

def chunk_text_by_tokens(text: str, tokenizer, max_tokens: int) -> List[str]:
    """按token数量分块文本"""
    tokens = tokenizer.encode(text)
    chunks = []
    
    for i in range(0, len(tokens), max_tokens):
        chunk_tokens = tokens[i:i + max_tokens]
        chunk_text = tokenizer.decode(chunk_tokens)
        chunks.append(chunk_text)
    
    return chunks