# ===== src/expanders/semantic_expander.py =====
import logging
import numpy as np
from typing import List, Dict, Any
from sklearn.metrics.pairwise import cosine_similarity
import re
import os

logger = logging.getLogger(__name__)

class SemanticQueryExpander:
    """语义查询扩展器 - 基于语义相似度的智能扩展"""
    
    def __init__(self, domain: str = "general", model_path: str = None):
        self.domain = domain
        self.model_path = model_path or "/home/yaoxp/models/sentence-transformers/all-MiniLM-L6-v2"
        self.semantic_model = None
        self.domain_knowledge = self._load_domain_knowledge()
        self._load_semantic_model()
    
    def _load_semantic_model(self):
        """加载语义模型 - 支持本地路径"""
        try:
            from sentence_transformers import SentenceTransformer
            
            # 检查本地模型路径
            if os.path.exists(self.model_path):
                logger.info(f"加载本地语义扩展模型: {self.model_path}")
                self.semantic_model = SentenceTransformer(self.model_path)
            else:
                logger.warning(f"本地模型路径不存在: {self.model_path}")
                self.semantic_model = None
                
        except ImportError as e:
            logger.warning(f"sentence-transformers 未安装: {e}")
            self.semantic_model = None
        except Exception as e:
            logger.warning(f"语义模型加载失败: {e}")
            self.semantic_model = None
    
    def _load_domain_knowledge(self) -> Dict[str, List[str]]:
        """加载领域知识"""
        domain_knowledge = {
            "medical": {
                "symptoms": ["症状", "临床表现", "体征", "病征"],
                "treatments": ["治疗", "疗法", "治疗方案", "用药", "手术"],
                "diagnosis": ["诊断", "检查", "检验", "检测", "筛查"],
                "prevention": ["预防", "防护", "保健", "养生"]
            },
            "legal": {
                "rights": ["权利", "权益", "权限", "法律权利"],
                "obligations": ["义务", "责任", "职责", "法律义务"],
                "procedures": ["程序", "流程", "手续", "法律程序"],
                "penalties": ["处罚", "惩罚", "法律责任", "法律后果"]
            },
            "finance": {
                "investment": ["投资", "理财", "资产配置", "投资组合"],
                "risk": ["风险", "风险评估", "风险控制", "风险管理"],
                "products": ["产品", "金融产品", "理财产品", "投资产品"],
                "markets": ["市场", "股市", "债市", "金融市场"]
            }
        }
        return domain_knowledge.get(self.domain, {})
    
    def expand(self, query: str, max_expansions: int = 5) -> List[str]:
        """智能查询扩展"""
        expansions = [query]  # 始终包含原始查询
        
        # 如果语义模型可用，使用语义扩展
        if self.semantic_model is not None:
            try:
                semantic_expansions = self._semantic_expansion(query, max_expansions)
                expansions.extend(semantic_expansions)
            except Exception as e:
                logger.warning(f"语义扩展失败: {e}")
        
        # 总是包含基于规则的扩展（作为后备）
        rule_expansions = self._rule_based_expansion(query)
        expansions.extend(rule_expansions)
        
        # 去重
        unique_expansions = list(set(expansions))
        
        logger.info(f"查询扩展完成: '{query}' -> {len(unique_expansions)} 个查询")
        return unique_expansions[:max_expansions]
    
    def _semantic_expansion(self, query: str, max_expansions: int) -> List[str]:
        """语义相似扩展"""
        if not self.semantic_model:
            return []
            
        try:
            # 生成查询嵌入
            query_embedding = self.semantic_model.encode([query])
            
            # 生成候选扩展
            candidates = self._generate_candidates(query)
            if not candidates:
                return []
            
            # 计算相似度
            candidate_embeddings = self.semantic_model.encode(candidates)
            similarities = cosine_similarity(query_embedding, candidate_embeddings)[0]
            
            # 选择最相似的扩展
            expansion_indices = np.argsort(similarities)[::-1][:max_expansions]
            expansions = [candidates[i] for i in expansion_indices if similarities[i] > 0.6]
            
            return expansions
            
        except Exception as e:
            logger.error(f"语义扩展失败: {e}")
            return []
    
    def _generate_candidates(self, query: str) -> List[str]:
        """生成候选扩展"""
        candidates = []
        
        # 1. 同义词替换
        synonyms = self._extract_synonyms(query)
        candidates.extend(synonyms)
        
        # 2. 查询重构
        reformulations = self._reformulate_query(query)
        candidates.extend(reformulations)
        
        # 3. 领域特定扩展
        domain_specific = self._domain_specific_candidates(query)
        candidates.extend(domain_specific)
        
        return [c for c in candidates if c and c != query]
    
    def _extract_synonyms(self, query: str) -> List[str]:
        """提取同义词"""
        synonyms = []
        words = query.split()
        
        # 简单的同义词映射
        synonym_map = {
            "怎么": ["如何", "怎样"],
            "什么": ["哪些", "什么是"],
            "为什么": ["为何", "原因"],
            "治疗": ["医治", "诊疗"],
            "症状": ["临床表现", "病征"],
        }
        
        for i, word in enumerate(words):
            if word in synonym_map:
                for synonym in synonym_map[word]:
                    new_query = words.copy()
                    new_query[i] = synonym
                    synonyms.append(' '.join(new_query))
        
        return synonyms
    
    def _reformulate_query(self, query: str) -> List[str]:
        """查询重构"""
        reformulations = []
        
        # 添加疑问词变体
        question_words = ["什么是", "怎么", "如何", "为什么", "哪些"]
        has_question_word = any(query.startswith(word) for word in question_words)
        
        if not has_question_word:
            for word in question_words:
                reformulations.append(f"{word}{query}")
        
        return reformulations
    
    def _domain_specific_candidates(self, query: str) -> List[str]:
        """领域特定候选"""
        candidates = []
        
        # 基于领域知识的扩展
        for category, terms in self.domain_knowledge.items():
            for term in terms:
                if term in query:
                    # 添加相关术语
                    candidates.extend([f"{query} {related}" for related in self.domain_knowledge[category]])
                    break
        
        # 领域特定模式
        domain_patterns = {
            "medical": [
                f"{query}的诊断标准",
                f"{query}的治疗方法", 
                f"{query}的预防措施",
                f"{query}的病因"
            ],
            "legal": [
                f"{query}的法律规定",
                f"{query}的法律后果",
                f"{query}的法律程序"
            ],
            "finance": [
                f"{query}的投资策略",
                f"{query}的风险评估",
                f"{query}的市场分析"
            ]
        }
        
        candidates.extend(domain_patterns.get(self.domain, []))
        return candidates
    
    def _rule_based_expansion(self, query: str) -> List[str]:
        """基于规则的扩展"""
        expansions = []
        
        # 简单的规则扩展
        expansions.extend([
            f"{query}的相关知识",
            f"{query}的详细介绍", 
            f"{query}的背景信息"
        ])
        
        return expansions