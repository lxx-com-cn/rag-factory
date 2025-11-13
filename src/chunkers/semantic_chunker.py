# ===== src/chunkers/semantic_chunker.py =====
import re
import logging
from typing import List
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class ChunkConfig:
    """分块配置"""
    chunk_size: int = 500
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1000

class SemanticChunker:
    """语义分块器 - 基于内容结构的分块"""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.config = ChunkConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_size=chunk_size // 2,
            max_chunk_size=chunk_size * 2
        )
        
        # 定义分割模式
        self.split_patterns = [
            r'\n\s*\n',  # 空行
            r'[。！？!?]',  # 句子结束
            r'[；;]',  # 分号
            r'[,，]',  # 逗号
        ]
    
    def chunk_documents(self, documents: List[str]) -> List[str]:
        """分块文档"""
        all_chunks = []
        
        for doc in documents:
            if not doc.strip():
                continue
                
            doc_chunks = self._chunk_single_document(doc)
            all_chunks.extend(doc_chunks)
        
        logger.info(f"分块完成: {len(documents)} 文档 -> {len(all_chunks)} 块")
        return all_chunks
    
    def _chunk_single_document(self, document: str) -> List[str]:
        """分块单个文档"""
        # 首先按段落分割
        paragraphs = self._split_paragraphs(document)
        
        chunks = []
        current_chunk = ""
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # 如果段落很小，直接添加到当前块
            if len(para) < self.config.min_chunk_size:
                if len(current_chunk) + len(para) <= self.config.chunk_size:
                    current_chunk += " " + para if current_chunk else para
                else:
                    if current_chunk:
                        chunks.append(current_chunk)
                    current_chunk = para
            else:
                # 大段落需要进一步分割
                if current_chunk:
                    chunks.append(current_chunk)
                    current_chunk = ""
                
                para_chunks = self._split_large_paragraph(para)
                chunks.extend(para_chunks)
        
        # 添加最后一个块
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _split_paragraphs(self, text: str) -> List[str]:
        """分割段落"""
        # 按空行分割
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _split_large_paragraph(self, paragraph: str) -> List[str]:
        """分割大段落"""
        # 首先尝试按句子分割
        sentences = self._split_sentences(paragraph)
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            
            # 如果当前块加上新句子不超过最大大小
            if len(current_chunk) + len(sentence) <= self.config.chunk_size:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                # 保存当前块
                if current_chunk:
                    chunks.append(current_chunk)
                
                # 如果单个句子就很大，需要分割句子
                if len(sentence) > self.config.max_chunk_size:
                    sub_chunks = self._split_oversized_sentence(sentence)
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                else:
                    current_chunk = sentence
        
        # 添加最后一个块
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """分割句子"""
        # 使用多种标点符号分割句子
        sentences = []
        current_sentence = ""
        
        for char in text:
            current_sentence += char
            
            if char in '。！？!?;；':
                sentences.append(current_sentence.strip())
                current_sentence = ""
        
        # 添加最后一个句子
        if current_sentence.strip():
            sentences.append(current_sentence.strip())
        
        return sentences
    
    def _split_oversized_sentence(self, sentence: str) -> List[str]:
        """分割过长的句子"""
        # 按逗号分割
        parts = re.split(r'[,，]', sentence)
        
        chunks = []
        current_chunk = ""
        
        for part in parts:
            part = part.strip()
            if not part:
                continue
            
            if len(current_chunk) + len(part) <= self.config.chunk_size:
                current_chunk += ", " + part if current_chunk else part
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = part
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks