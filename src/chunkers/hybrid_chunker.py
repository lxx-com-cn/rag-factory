# ===== src/chunkers/hybrid_chunker.py =====
import logging
import re
from typing import List, Dict, Any
from dataclasses import dataclass
from .semantic_chunker import SemanticChunker

logger = logging.getLogger(__name__)

@dataclass
class HybridChunkConfig:
    """混合分块配置"""
    chunk_size: int = 500
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1000
    semantic_threshold: float = 0.7
    enable_semantic: bool = True
    enable_rule_based: bool = True
    rule_based_priority: bool = True  # 规则分块优先

class HybridChunker:
    """混合分块器 - 结合规则分块和语义分块"""
    
    def __init__(self, config: HybridChunkConfig = None):
        self.config = config or HybridChunkConfig()
        self.semantic_chunker = None
        self.rule_patterns = self._initialize_rule_patterns()
        
        if self.config.enable_semantic:
            self.semantic_chunker = SemanticChunker(
                chunk_size=self.config.chunk_size,
                chunk_overlap=self.config.chunk_overlap
            )
    
    def _initialize_rule_patterns(self) -> Dict[str, Any]:
        """初始化规则模式"""
        return {
            'paragraph': re.compile(r'\n\s*\n'),
            'sentence': re.compile(r'[。！？!?\.\…]'),
            'section': re.compile(r'\n#+\s+.+|\n第[零一二三四五六七八九十百千]+[章节条]'),
            'list_item': re.compile(r'\n\s*[•\-*]\s+|\n\s*\d+\.\s+')
        }
    
    def chunk_documents(self, documents: List[str], metadata: List[Dict] = None) -> List[Dict[str, Any]]:
        """混合分块文档"""
        all_chunks = []
        
        for doc_idx, doc in enumerate(documents):
            if not doc.strip():
                continue
                
            doc_metadata = metadata[doc_idx] if metadata and doc_idx < len(metadata) else {}
            doc_chunks = self._chunk_single_document(doc, doc_metadata)
            all_chunks.extend(doc_chunks)
        
        logger.info(f"混合分块完成: {len(documents)} 文档 -> {len(all_chunks)} 块")
        return all_chunks
    
    def _chunk_single_document(self, document: str, metadata: Dict) -> List[Dict[str, Any]]:
        """分块单个文档"""
        chunks = []
        
        # 1. 规则分块（如果启用且优先）
        if self.config.enable_rule_based and self.config.rule_based_priority:
            rule_chunks = self._rule_based_chunking(document)
            if rule_chunks:
                chunks.extend(rule_chunks)
        
        # 2. 语义分块（如果规则分块结果不理想或未启用规则分块）
        if (self.config.enable_semantic and self.semantic_chunker and 
            (not chunks or len(chunks) == 1)):
            semantic_chunks = self.semantic_chunker.chunk_documents([document])
            if semantic_chunks:
                # 转换格式
                semantic_chunks_dict = [{'content': chunk, 'strategy': 'semantic'} for chunk in semantic_chunks]
                if not chunks or len(semantic_chunks_dict) > len(chunks):
                    chunks = semantic_chunks_dict
        
        # 3. 如果两种方法都失败了，使用简单的滑动窗口
        if not chunks:
            chunks = self._sliding_window_chunking(document)
        
        # 4. 后处理
        processed_chunks = self._postprocess_chunks(chunks, metadata)
        
        return processed_chunks
    
    def _rule_based_chunking(self, document: str) -> List[Dict[str, Any]]:
        """基于规则的分块"""
        chunks = []
        
        # 首先按章节分割
        sections = self.rule_patterns['section'].split(document)
        section_matches = self.rule_patterns['section'].findall(document)
        
        current_pos = 0
        for i, section in enumerate(sections):
            if not section.strip():
                continue
            
            # 如果有章节标题，添加到内容中
            if i < len(section_matches):
                section_content = section_matches[i] + "\n" + section
            else:
                section_content = section
            
            # 对每个章节进行进一步分块
            section_chunks = self._chunk_section_by_rules(section_content)
            chunks.extend(section_chunks)
        
        return chunks
    
    def _chunk_section_by_rules(self, section: str) -> List[Dict[str, Any]]:
        """按规则分块章节"""
        chunks = []
        
        # 按段落分割
        paragraphs = self.rule_patterns['paragraph'].split(section)
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        current_chunk = ""
        for para in paragraphs:
            # 如果段落很小，尝试合并
            if len(para) < self.config.min_chunk_size:
                if len(current_chunk) + len(para) <= self.config.chunk_size:
                    current_chunk += "\n\n" + para if current_chunk else para
                else:
                    if current_chunk:
                        chunks.append({
                            'content': current_chunk,
                            'strategy': 'rule_paragraph'
                        })
                    current_chunk = para
            else:
                # 大段落需要进一步分割
                if current_chunk:
                    chunks.append({
                        'content': current_chunk,
                        'strategy': 'rule_paragraph'
                    })
                    current_chunk = ""
                
                # 按句子分割大段落
                sentences = self.rule_patterns['sentence'].split(para)
                sentences = [s.strip() + '.' for s in sentences if s.strip()]
                
                para_chunks = self._chunk_by_sentences(sentences)
                chunks.extend(para_chunks)
        
        # 添加最后一个块
        if current_chunk:
            chunks.append({
                'content': current_chunk,
                'strategy': 'rule_paragraph'
            })
        
        return chunks
    
    def _chunk_by_sentences(self, sentences: List[str]) -> List[Dict[str, Any]]:
        """按句子分块"""
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= self.config.chunk_size:
                current_chunk += " " + sentence if current_chunk else sentence
            else:
                if current_chunk:
                    chunks.append({
                        'content': current_chunk,
                        'strategy': 'rule_sentence'
                    })
                current_chunk = sentence
        
        if current_chunk:
            chunks.append({
                'content': current_chunk,
                'strategy': 'rule_sentence'
            })
        
        return chunks
    
    def _sliding_window_chunking(self, document: str) -> List[Dict[str, Any]]:
        """滑动窗口分块"""
        words = document.split()
        if len(words) <= self.config.chunk_size:
            return [{
                'content': document,
                'strategy': 'sliding_window'
            }]
        
        chunks = []
        start = 0
        
        while start < len(words):
            end = min(start + self.config.chunk_size, len(words))
            chunk_words = words[start:end]
            chunk_content = ' '.join(chunk_words)
            
            chunks.append({
                'content': chunk_content,
                'strategy': 'sliding_window'
            })
            
            start += self.config.chunk_size - self.config.chunk_overlap
        
        return chunks
    
    def _postprocess_chunks(self, chunks: List[Dict], metadata: Dict) -> List[Dict[str, Any]]:
        """后处理分块"""
        processed_chunks = []
        
        for i, chunk in enumerate(chunks):
            content = chunk['content']
            strategy = chunk.get('strategy', 'unknown')
            
            # 过滤过小的块
            if len(content) < self.config.min_chunk_size:
                continue
            
            # 分割过大的块
            if len(content) > self.config.max_chunk_size:
                sub_chunks = self._split_oversized_chunk(content, strategy)
                for j, sub_chunk in enumerate(sub_chunks):
                    processed_chunks.append({
                        'content': sub_chunk,
                        'strategy': f"{strategy}_split",
                        'metadata': {
                            **metadata,
                            'chunk_id': f"chunk_{i}_{j}",
                            'original_chunk_size': len(content),
                            'split_index': j
                        }
                    })
            else:
                processed_chunks.append({
                    'content': content,
                    'strategy': strategy,
                    'metadata': {
                        **metadata,
                        'chunk_id': f"chunk_{i}",
                        'chunk_size': len(content)
                    }
                })
        
        return processed_chunks
    
    def _split_oversized_chunk(self, content: str, strategy: str) -> List[str]:
        """分割过大的块"""
        # 根据策略选择不同的分割方法
        if 'paragraph' in strategy or 'semantic' in strategy:
            # 按句子分割
            sentences = re.split(r'[。！？!?\.]', content)
            sentences = [s.strip() for s in sentences if s.strip()]
            
            sub_chunks = []
            current_chunk = ""
            
            for sentence in sentences:
                if len(current_chunk) + len(sentence) <= self.config.max_chunk_size:
                    current_chunk += " " + sentence if current_chunk else sentence
                else:
                    if current_chunk:
                        sub_chunks.append(current_chunk)
                    current_chunk = sentence
            
            if current_chunk:
                sub_chunks.append(current_chunk)
            
            return sub_chunks
        else:
            # 简单的按长度分割
            return [content[i:i + self.config.max_chunk_size] 
                   for i in range(0, len(content), self.config.max_chunk_size)]