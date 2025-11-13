# ===== src/expanders/query_expander.py =====
import logging
import json
from pathlib import Path
from typing import List, Dict

logger = logging.getLogger(__name__)

class QueryExpander:
    """查询扩展器 - 基于同义词和规则扩展"""
    
    def __init__(self, domain: str = "general"):
        self.domain = domain
        self.synonym_dict = self._load_synonyms()
        self.expansion_rules = self._load_expansion_rules()
    
    def expand(self, query: str) -> List[str]:
        """扩展查询"""
        expansions = [query]  # 始终包含原始查询
        
        # 1. 同义词扩展
        synonym_expansions = self._synonym_expansion(query)
        expansions.extend(synonym_expansions)
        
        # 2. 规则扩展
        rule_expansions = self._rule_based_expansion(query)
        expansions.extend(rule_expansions)
        
        # 3. 领域特定扩展
        domain_expansions = self._domain_specific_expansion(query)
        expansions.extend(domain_expansions)
        
        # 去重并过滤空查询
        unique_expansions = list(set([q.strip() for q in expansions if q.strip()]))
        
        logger.info(f"查询扩展: '{query}' -> {len(unique_expansions)} 个查询")
        return unique_expansions
    
    def _load_synonyms(self) -> Dict[str, List[str]]:
        """加载同义词词典"""
        synonym_file = Path(__file__).parent.parent / "data" / "synonyms" / f"{self.domain}_synonyms.json"
        
        default_synonyms = {
            "medical": {
                "糖尿病": ["高血糖", "血糖异常", "糖尿病 mellitus", "DM"],
                "治疗": ["疗法", "治疗方案", "医治", "处理方法"],
                "症状": ["临床表现", "病征", "症候", "症状表现"],
                "药物": ["药品", "药剂", "用药", "药物治疗"],
                "检查": ["检验", "检测", "诊断检查", "医学检查"]
            },
            "legal": {
                "合同": ["契约", "协议", "合约", "协议书"],
                "诉讼": ["官司", "法律诉讼", "司法程序"],
                "权利": ["权益", "权限", "法律权利"],
                "义务": ["责任", "职责", "法律义务"]
            },
            "finance": {
                "投资": ["投入", "资本运作", "资金投放"],
                "股票": ["股份", "股权", "证券"],
                "基金": ["投资基金", "共同基金", "证券投资基金"],
                "利率": ["利息率", "资金价格"]
            }
        }
        
        try:
            if synonym_file.exists():
                with open(synonym_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            else:
                return default_synonyms.get(self.domain, {})
        except Exception as e:
            logger.warning(f"加载同义词文件失败: {e}，使用默认同义词")
            return default_synonyms.get(self.domain, {})
    
    def _load_expansion_rules(self) -> Dict[str, List[str]]:
        """加载扩展规则"""
        rules = {
            "medical": [
                "什么是{}",
                "{}的治疗方法",
                "{}的症状",
                "{}的预防",
                "{}的诊断",
                "{}的病因"
            ],
            "legal": [
                "什么是{}",
                "{}的法律规定", 
                "{}的法律后果",
                "{}的法律程序"
            ],
            "general": [
                "什么是{}",
                "{}的详细介绍",
                "{}的相关知识"
            ]
        }
        
        return rules.get(self.domain, rules["general"])
    
    def _synonym_expansion(self, query: str) -> List[str]:
        """同义词扩展"""
        expansions = []
        words = query.split()
        
        for i, word in enumerate(words):
            if word in self.synonym_dict:
                for synonym in self.synonym_dict[word]:
                    # 替换同义词
                    new_query = words.copy()
                    new_query[i] = synonym
                    expansions.append(" ".join(new_query))
                    
                    # 添加同义词解释查询
                    expansions.append(f"{word} {synonym}")
        
        return expansions
    
    def _rule_based_expansion(self, query: str) -> List[str]:
        """基于规则的扩展"""
        expansions = []
        
        for rule in self.expansion_rules:
            try:
                expanded_query = rule.format(query)
                expansions.append(expanded_query)
            except:
                # 如果格式化失败，跳过该规则
                continue
        
        return expansions
    
    def _domain_specific_expansion(self, query: str) -> List[str]:
        """领域特定扩展"""
        domain_expansions = {
            "medical": [
                f"{query} 医学",
                f"{query} 健康",
                f"{query} 疾病",
                f"{query} 医疗"
            ],
            "legal": [
                f"{query} 法律",
                f"{query} 法规", 
                f"{query} 法律咨询",
                f"{query} 法律责任"
            ],
            "finance": [
                f"{query} 金融",
                f"{query} 投资",
                f"{query} 经济",
                f"{query} 理财"
            ]
        }
        
        return domain_expansions.get(self.domain, [])