# ===== src/chunkers/advanced_chunker.py =====
import re
import logging
from typing import List, Dict, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)

@dataclass
class AdvancedChunkConfig:
    """高级分块配置"""
    chunk_size: int = 500
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1000
    semantic_threshold: float = 0.7  # 语义相似度阈值
    enable_sliding_window: bool = True
    window_size: int = 100
    stride: int = 50

class AdvancedChunker:
    """高级分块器 - 支持语义分块和窗口压缩"""
    
    def __init__(self, config: AdvancedChunkConfig = None):
        self.config = config or AdvancedChunkConfig()
        self.semantic_model = None
        
        # 如果启用语义分块，加载模型
        if self.config.semantic_threshold < 1.0:
            self._load_semantic_model()
    
    def _load_semantic_model(self):
        """加载语义相似度模型"""
        try:
            from sentence_transformers import SentenceTransformer
            
            # 使用轻量级模型进行语义相似度计算
            self.semantic_model = SentenceTransformer('all-MiniLM-L6-v2')
            logger.info("语义相似度模型加载完成")
        except Exception as e:
            logger.warning(f"语义相似度模型加载失败: {e}，将使用基于规则的分块")
            self.semantic_model = None
    
    def chunk_documents(self, documents: List[str], metadata: List[Dict] = None) -> List[Dict[str, Any]]:
        """高级文档分块"""
        all_chunks = []
        
        for doc_idx, doc in enumerate(documents):
            if not doc.strip():
                continue
                
            doc_metadata = metadata[doc_idx] if metadata and doc_idx < len(metadata) else {}
            doc_chunks = self._chunk_single_document(doc, doc_metadata)
            all_chunks.extend(doc_chunks)
        
        logger.info(f"高级分块完成: {len(documents)} 文档 -> {len(all_chunks)} 块")
        return all_chunks
    
    def _chunk_single_document(self, document: str, metadata: Dict) -> List[Dict[str, Any]]:
        """分块单个文档"""
        # 1. 预处理文档
        cleaned_doc = self._preprocess_document(document)
        
        # 2. 多级分块策略
        chunks = []
        
        # 首先按章节分割
        sections = self._split_by_sections(cleaned_doc)
        
        for section in sections:
            # 对每个章节应用分块策略
            section_chunks = self._chunk_section(section, metadata)
            chunks.extend(section_chunks)
        
        # 3. 后处理：合并过小的块，分割过大的块
        processed_chunks = self._postprocess_chunks(chunks)
        
        return processed_chunks
    
    def _preprocess_document(self, document: str) -> str:
        """文档预处理"""
        # 移除多余的空格和换行
        document = re.sub(r'\n\s*\n', '\n\n', document)
        document = re.sub(r'[ \t]+', ' ', document)
        return document.strip()
    
    def _split_by_sections(self, document: str) -> List[str]:
        """按章节分割文档"""
        # 检测章节标题（支持多种格式）
        section_patterns = [
            r'\n#+\s+.+',  # Markdown标题
            r'\n第[零一二三四五六七八九十百千]+[章节条]',  # 中文章节
            r'\n\d+\.\s+.+',  # 数字标题
            r'\n[A-Z][A-Z\s]+\n',  # 大写标题
        ]
        
        sections = []
        current_section = []
        lines = document.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 检查是否是章节开始
            is_section_start = any(re.match(pattern, '\n' + line) for pattern in section_patterns)
            
            if is_section_start and current_section:
                # 保存当前章节
                sections.append('\n'.join(current_section))
                current_section = [line]
            else:
                current_section.append(line)
        
        # 添加最后一个章节
        if current_section:
            sections.append('\n'.join(current_section))
        
        # 如果没有检测到章节，返回整个文档作为一个章节
        if not sections:
            sections = [document]
        
        return sections
    
    def _chunk_section(self, section: str, metadata: Dict) -> List[Dict[str, Any]]:
        """分块单个章节"""
        chunks = []
        
        # 策略1: 语义分块
        semantic_chunks = self._semantic_chunking(section)
        if semantic_chunks:
            chunks.extend(semantic_chunks)
        else:
            # 策略2: 滑动窗口分块
            sliding_chunks = self._sliding_window_chunking(section)
            chunks.extend(sliding_chunks)
        
        # 为每个块添加元数据
        for i, chunk in enumerate(chunks):
            chunk['metadata'] = {
                **metadata,
                'chunk_id': f"chunk_{i}",
                'chunk_size': len(chunk['content']),
                'chunk_strategy': chunk.get('strategy', 'unknown')
            }
        
        return chunks
    
    def _semantic_chunking(self, text: str) -> List[Dict[str, Any]]:
        """语义分块 - 基于内容连贯性"""
        if not self.semantic_model:
            return []
        
        try:
            # 首先按句子分割
            sentences = self._split_sentences(text)
            if len(sentences) <= 1:
                return []
            
            # 计算句子间的语义相似度
            embeddings = self.semantic_model.encode(sentences)
            similarities = []
            
            for i in range(len(sentences) - 1):
                from sklearn.metrics.pairwise import cosine_similarity
                sim = cosine_similarity(
                    [embeddings[i]], 
                    [embeddings[i + 1]]
                )[0][0]
                similarities.append(sim)
            
            # 基于相似度阈值进行分块
            chunks = []
            current_chunk = []
            
            for i, sentence in enumerate(sentences):
                current_chunk.append(sentence)
                
                # 检查是否到达分块边界
                if i < len(similarities) and similarities[i] < self.config.semantic_threshold:
                    if current_chunk:
                        chunk_content = ' '.join(current_chunk)
                        if self.config.min_chunk_size <= len(chunk_content) <= self.config.max_chunk_size:
                            chunks.append({
                                'content': chunk_content,
                                'strategy': 'semantic'
                            })
                        current_chunk = []
            
            # 处理最后一个块
            if current_chunk:
                chunk_content = ' '.join(current_chunk)
                if self.config.min_chunk_size <= len(chunk_content) <= self.config.max_chunk_size:
                    chunks.append({
                        'content': chunk_content,
                        'strategy': 'semantic'
                    })
            
            return chunks
            
        except Exception as e:
            logger.warning(f"语义分块失败: {e}")
            return []
    
    def _sliding_window_chunking(self, text: str) -> List[Dict[str, Any]]:
        """滑动窗口分块"""
        chunks = []
        words = text.split()
        
        if len(words) <= self.config.window_size:
            return [{
                'content': text,
                'strategy': 'sliding_window'
            }]
        
        start = 0
        while start < len(words):
            end = min(start + self.config.window_size, len(words))
            chunk_words = words[start:end]
            chunk_content = ' '.join(chunk_words)
            
            chunks.append({
                'content': chunk_content,
                'strategy': 'sliding_window'
            })
            
            start += self.config.stride
        
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """分割句子"""
        # 改进的句子分割，支持中文和英文
        sentence_endings = r'[。！？!?\.\…]'
        sentences = re.split(f'({sentence_endings}+)', text)
        
        # 重组句子
        processed_sentences = []
        current_sentence = ""
        
        for i, part in enumerate(sentences):
            if i % 2 == 0:  # 句子内容
                current_sentence = part.strip()
            else:  # 句子结束符号
                if current_sentence:
                    processed_sentences.append(current_sentence + part)
                    current_sentence = ""
        
        # 处理最后一个句子
        if current_sentence:
            processed_sentences.append(current_sentence)
        
        return [s for s in processed_sentences if s.strip()]
    
    def _postprocess_chunks(self, chunks: List[Dict]) -> List[Dict]:
        """后处理分块"""
        processed_chunks = []
        
        i = 0
        while i < len(chunks):
            current_chunk = chunks[i]
            
            # 如果块太小，尝试与下一个块合并
            if len(current_chunk['content']) < self.config.min_chunk_size and i + 1 < len(chunks):
                next_chunk = chunks[i + 1]
                merged_content = current_chunk['content'] + ' ' + next_chunk['content']
                
                if len(merged_content) <= self.config.max_chunk_size:
                    processed_chunks.append({
                        'content': merged_content,
                        'strategy': 'merged',
                        'metadata': current_chunk.get('metadata', {})
                    })
                    i += 2  # 跳过下一个块
                else:
                    processed_chunks.append(current_chunk)
                    i += 1
            else:
                # 如果块太大，进行分割
                if len(current_chunk['content']) > self.config.max_chunk_size:
                    sub_chunks = self._split_oversized_chunk(current_chunk)
                    processed_chunks.extend(sub_chunks)
                else:
                    processed_chunks.append(current_chunk)
                i += 1
        
        return processed_chunks
    
    def _split_oversized_chunk(self, chunk: Dict) -> List[Dict]:
        """分割过大的块"""
        content = chunk['content']
        metadata = chunk.get('metadata', {})
        
        # 按段落分割
        paragraphs = re.split(r'\n\s*\n', content)
        sub_chunks = []
        
        for para in paragraphs:
            if not para.strip():
                continue
                
            if len(para) <= self.config.max_chunk_size:
                sub_chunks.append({
                    'content': para,
                    'strategy': 'paragraph_split',
                    'metadata': metadata
                })
            else:
                # 如果段落还是太大，按句子分割
                sentences = self._split_sentences(para)
                current_sub_chunk = ""
                
                for sentence in sentences:
                    if len(current_sub_chunk) + len(sentence) <= self.config.max_chunk_size:
                        current_sub_chunk += " " + sentence if current_sub_chunk else sentence
                    else:
                        if current_sub_chunk:
                            sub_chunks.append({
                                'content': current_sub_chunk,
                                'strategy': 'sentence_split',
                                'metadata': metadata
                            })
                        current_sub_chunk = sentence
                
                if current_sub_chunk:
                    sub_chunks.append({
                        'content': current_sub_chunk,
                        'strategy': 'sentence_split',
                        'metadata': metadata
                    })
        
        return sub_chunks