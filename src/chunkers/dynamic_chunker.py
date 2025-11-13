# ===== src/chunkers/dynamic_chunker.py =====
import logging
import re
import numpy as np
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
import os

logger = logging.getLogger(__name__)

@dataclass
class DynamicChunkConfig:
    """动态分块配置"""
    target_chunk_size: int = 500
    chunk_overlap: int = 50
    min_chunk_size: int = 100
    max_chunk_size: int = 1000
    semantic_threshold: float = 0.7
    content_complexity_threshold: float = 0.6
    enable_window_compression: bool = True
    compression_ratio: float = 0.3
    adaptive_chunking: bool = True


class DynamicChunker:
    """动态分块器 - 基于内容复杂度和语义的智能分块"""

    def __init__(self, config: DynamicChunkConfig = None):
        self.config = config or DynamicChunkConfig()
        self.semantic_model = None
        # 移除语义模型加载，只使用基于规则的分块
        logger.info("使用基于规则的动态分块（语义分块已禁用）")
    
    def chunk_documents(self, documents: List[str], metadata: List[Dict] = None) -> List[Dict[str, Any]]:
        """动态分块文档"""
        all_chunks = []

        for doc_idx, doc in enumerate(documents):
            if not doc.strip():
                continue

            doc_metadata = metadata[doc_idx] if metadata and doc_idx < len(metadata) else {}
            doc_chunks = self._chunk_single_document(doc, doc_metadata)
            all_chunks.extend(doc_chunks)

        # 分析分块统计
        chunk_sizes = [len(chunk['content']) for chunk in all_chunks]
        if chunk_sizes:
            avg_size = np.mean(chunk_sizes)
            logger.info(f"动态分块完成: {len(documents)} 文档 -> {len(all_chunks)} 块, 平均大小: {avg_size:.1f}")

        return all_chunks

    def _chunk_single_document(self, document: str, metadata: Dict) -> List[Dict[str, Any]]:
        """分块单个文档"""
        # 1. 分析文档复杂度
        complexity_score = self._analyze_complexity(document)

        # 2. 根据复杂度调整分块策略
        adaptive_config = self._adapt_config_by_complexity(complexity_score)

        # 3. 多级分块（只使用规则分块）
        chunks = self._multi_level_chunking(document, adaptive_config)

        # 4. 窗口压缩（如果启用）
        if self.config.enable_window_compression:
            chunks = self._apply_window_compression(chunks, adaptive_config)

        # 5. 添加元数据
        for i, chunk in enumerate(chunks):
            chunk['metadata'] = {
                **metadata,
                'chunk_id': f"chunk_{i}",
                'chunk_size': len(chunk['content']),
                'complexity_score': complexity_score,
                'chunk_strategy': chunk.get('strategy', 'dynamic'),
                'adaptive_config': adaptive_config
            }

        return chunks

    def _analyze_complexity(self, text: str) -> float:
        """分析文本复杂度"""
        try:
            # 1. 词汇多样性
            words = re.findall(r'\b\w+\b', text.lower())
            unique_words = set(words)
            lexical_diversity = len(unique_words) / len(words) if words else 0

            # 2. 句子长度变化
            sentences = self._split_sentences(text)
            sentence_lengths = [len(sentence.split()) for sentence in sentences]
            length_variance = np.var(sentence_lengths) if sentence_lengths else 0

            # 3. 段落结构
            paragraphs = re.split(r'\n\s*\n', text)
            paragraph_count = len([p for p in paragraphs if p.strip()])

            # 4. 专业术语密度（简单版）
            professional_terms = self._detect_professional_terms(text)
            term_density = len(professional_terms) / len(words) if words else 0

            # 综合复杂度评分
            complexity = (
                    lexical_diversity * 0.3 +
                    min(length_variance / 100, 1) * 0.3 +
                    min(paragraph_count / 10, 1) * 0.2 +
                    min(term_density * 10, 1) * 0.2
            )

            return min(complexity, 1.0)

        except Exception as e:
            logger.warning(f"复杂度分析失败: {e}")
            return 0.5

    def _detect_professional_terms(self, text: str) -> List[str]:
        """检测专业术语"""
        # 简单的专业术语检测（可扩展为领域特定词典）
        professional_patterns = [
            r'\b[A-Z][a-z]+(?: [A-Z][a-z]+)*\b',  # 大写开头的短语
            r'\b\d+\.\d+\b',  # 数字版本
            r'\b(?:API|CPU|GPU|RAM|HTTP|HTTPS|SQL|NoSQL)\b',  # 技术术语
        ]

        terms = []
        for pattern in professional_patterns:
            terms.extend(re.findall(pattern, text))

        return terms

    def _adapt_config_by_complexity(self, complexity: float) -> Dict[str, Any]:
        """根据复杂度调整配置"""
        base_size = self.config.target_chunk_size

        if complexity > 0.7:  # 高复杂度
            return {
                'chunk_size': int(base_size * 0.7),
                'overlap': int(self.config.chunk_overlap * 1.2),
                'strategy': 'rule_based_heavy'
            }
        elif complexity > 0.4:  # 中等复杂度
            return {
                'chunk_size': base_size,
                'overlap': self.config.chunk_overlap,
                'strategy': 'rule_based'
            }
        else:  # 低复杂度
            return {
                'chunk_size': int(base_size * 1.3),
                'overlap': int(self.config.chunk_overlap * 0.8),
                'strategy': 'rule_based_light'
            }

    def _multi_level_chunking(self, text: str, config: Dict) -> List[Dict[str, Any]]:
        """多级分块"""
        chunks = []

        # 第一级：按章节分割
        sections = self._split_by_sections(text)

        for section in sections:
            # 第二级：使用规则分块
            section_chunks = self._rule_based_chunking(section, config)
            chunks.extend(section_chunks)

        return chunks

    def _split_by_sections(self, text: str) -> List[str]:
        """按章节分割"""
        section_patterns = [
            r'\n#+\s+.+',  # Markdown标题
            r'\n第[零一二三四五六七八九十百千]+[章节条]',  # 中文章节
            r'\n\d+\.\s+.+',  # 数字标题
            r'\n[A-Z][A-Z\s]+\n',  # 大写标题
        ]

        sections = []
        current_section = []
        lines = text.split('\n')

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
            sections = [text]

        return sections

    def _rule_based_chunking(self, text: str, config: Dict) -> List[Dict[str, Any]]:
        """基于规则的分块"""
        chunks = []
        paragraphs = re.split(r'\n\s*\n', text)

        current_chunk = ""
        current_size = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_size = len(para.split())

            if current_size + para_size <= config['chunk_size']:
                current_chunk += "\n\n" + para if current_chunk else para
                current_size += para_size
            else:
                if current_chunk and len(current_chunk) >= self.config.min_chunk_size:
                    chunks.append({
                        'content': current_chunk,
                        'strategy': 'rule_based'
                    })
                current_chunk = para
                current_size = para_size

        if current_chunk and len(current_chunk) >= self.config.min_chunk_size:
            chunks.append({
                'content': current_chunk,
                'strategy': 'rule_based'
            })

        return chunks

    def _apply_window_compression(self, chunks: List[Dict], config: Dict) -> List[Dict]:
        """应用窗口压缩"""
        if len(chunks) <= 1:
            return chunks

        compressed_chunks = []
        window_size = max(2, min(5, len(chunks) // 3))  # 动态窗口大小

        for i in range(0, len(chunks), window_size):
            window_chunks = chunks[i:i + window_size]

            # 压缩窗口内的内容
            should_compress = self._should_compress_window(window_chunks)
            if should_compress:
                compressed_content = self._compress_chunks(window_chunks)
                compressed_chunks.append({
                    'content': compressed_content,
                    'strategy': 'compressed',
                    'original_chunks': len(window_chunks)
                })
                continue

            # 如果不压缩，保持原样
            compressed_chunks.extend(window_chunks)

        return compressed_chunks

    def _should_compress_window(self, chunks: List[Dict]) -> bool:
        """判断是否应该压缩窗口"""
        # 基于简单规则判断：如果块都很小，就压缩
        total_size = sum(len(chunk['content']) for chunk in chunks)
        avg_size = total_size / len(chunks)
        return avg_size < self.config.target_chunk_size * 0.5

    def _compress_chunks(self, chunks: List[Dict]) -> str:
        """压缩多个块"""
        # 简单的压缩策略：连接内容
        contents = [chunk['content'] for chunk in chunks]
        return ' '.join(contents)

    def _split_sentences(self, text: str) -> List[str]:
        """分割句子"""
        sentence_endings = r'[。！？!?\.]'
        sentences = re.split(f'({sentence_endings}+)', text)

        processed_sentences = []
        current_sentence = ""

        for i, part in enumerate(sentences):
            if i % 2 == 0:  # 句子内容
                current_sentence = part.strip()
            else:  # 句子结束符号
                if current_sentence:
                    processed_sentences.append(current_sentence + part)
                    current_sentence = ""

        if current_sentence:
            processed_sentences.append(current_sentence)

        return [s for s in processed_sentences if s.strip()]