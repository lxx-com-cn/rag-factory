# ===== src/evaluators/chinese_metrics.py =====
import logging
import numpy as np
from typing import List, Dict, Any, Optional
import jieba
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_chinese import Rouge
import os
import sys

logger = logging.getLogger(__name__)

class ChineseMetricsCalculator:
    """中文文本评估指标计算器 - 支持离线模式"""
    
    def __init__(self, bert_base_chinese_path: str = None):
        self.rouge = Rouge()
        self.bert_base_chinese_path = bert_base_chinese_path
        self._download_nltk_resources()
        self._setup_offline_mode()
    
    def _setup_offline_mode(self):
        """设置强制离线模式"""
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['HF_DATASETS_OFFLINE'] = '1'
        
        # 如果有本地BERT路径，设置相关环境变量
        if self.bert_base_chinese_path and os.path.exists(self.bert_base_chinese_path):
            logger.info(f"使用本地BERT模型: {self.bert_base_chinese_path}")
    
    def _download_nltk_resources(self):
        """下载NLTK必要资源"""
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            try:
                nltk.download('punkt', quiet=True)
            except Exception as e:
                logger.warning(f"NLTK资源下载失败: {e}")
    
    def calculate_rouge(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算ROUGE指标（中文优化）"""
        try:
            # 预处理文本：对中文进行分词
            pred_seg = [' '.join(list(jieba.cut(pred))) for pred in predictions]  # 修复：将生成器转换为列表
            ref_seg = [' '.join(list(jieba.cut(ref))) for ref in references]      # 修复：将生成器转换为列表
            
            scores = self.rouge.get_scores(pred_seg, ref_seg, avg=True)
            
            # 确保所有值都是Python原生float类型
            return {
                'rouge-1': float(scores['rouge-1']['f']),
                'rouge-2': float(scores['rouge-2']['f']), 
                'rouge-l': float(scores['rouge-l']['f']),
                'rouge-1-p': float(scores['rouge-1']['p']),
                'rouge-1-r': float(scores['rouge-1']['r']),
                'rouge-2-p': float(scores['rouge-2']['p']),
                'rouge-2-r': float(scores['rouge-2']['r']),
                'rouge-l-p': float(scores['rouge-l']['p']),
                'rouge-l-r': float(scores['rouge-l']['r'])
            }
        except Exception as e:
            logger.error(f"ROUGE计算失败: {e}")
            return {
                'rouge-1': 0.0, 'rouge-2': 0.0, 'rouge-l': 0.0,
                'rouge-1-p': 0.0, 'rouge-1-r': 0.0,
                'rouge-2-p': 0.0, 'rouge-2-r': 0.0, 
                'rouge-l-p': 0.0, 'rouge-l-r': 0.0
            }
    
    def calculate_bleu(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算BLEU指标（中文优化）"""
        try:
            # 对中文进行分词
            pred_tokens = [list(jieba.cut(pred)) for pred in predictions]
            ref_tokens = [[list(jieba.cut(ref))] for ref in references]
            
            smoothie = SmoothingFunction().method4
            bleu_scores = []
            
            for pred, refs in zip(pred_tokens, ref_tokens):
                try:
                    score = sentence_bleu(
                        refs, pred, 
                        weights=(0.25, 0.25, 0.25, 0.25),  # BLEU-4
                        smoothing_function=smoothie
                    )
                    bleu_scores.append(score)
                except:
                    bleu_scores.append(0.0)
            
            avg_bleu = np.mean(bleu_scores) if bleu_scores else 0.0
            
            # 计算不同n-gram的BLEU
            bleu_1_scores = []
            bleu_2_scores = []
            bleu_3_scores = []
            
            for pred, refs in zip(pred_tokens, ref_tokens):
                try:
                    bleu_1 = sentence_bleu(refs, pred, weights=(1, 0, 0, 0), smoothing_function=smoothie)
                    bleu_2 = sentence_bleu(refs, pred, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
                    bleu_3 = sentence_bleu(refs, pred, weights=(0.33, 0.33, 0.33, 0), smoothing_function=smoothie)
                    
                    bleu_1_scores.append(bleu_1)
                    bleu_2_scores.append(bleu_2)
                    bleu_3_scores.append(bleu_3)
                except:
                    bleu_1_scores.append(0.0)
                    bleu_2_scores.append(0.0)
                    bleu_3_scores.append(0.0)
            
            # 确保所有值都是Python原生float类型
            return {
                'bleu': float(avg_bleu),
                'bleu-1': float(np.mean(bleu_1_scores) if bleu_1_scores else 0.0),
                'bleu-2': float(np.mean(bleu_2_scores) if bleu_2_scores else 0.0),
                'bleu-3': float(np.mean(bleu_3_scores) if bleu_3_scores else 0.0),
                'bleu-4': float(avg_bleu)
            }
            
        except Exception as e:
            logger.error(f"BLEU计算失败: {e}")
            return {
                'bleu': 0.0, 'bleu-1': 0.0, 'bleu-2': 0.0, 
                'bleu-3': 0.0, 'bleu-4': 0.0
            }
    
    def calculate_bertscore(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算BERTScore指标 - 完全离线版本"""
        try:
            if len(predictions) == 0 or len(references) == 0:
                return {
                    'bertscore_precision': 0.0,
                    'bertscore_recall': 0.0, 
                    'bertscore_f1': 0.0
                }
            
            # 如果提供了本地BERT路径，尝试使用
            if self.bert_base_chinese_path and os.path.exists(self.bert_base_chinese_path):
                try:
                    return self._calculate_bertscore_offline(predictions, references)
                except Exception as e:
                    logger.warning(f"离线BERTScore计算失败: {e}")
            
            # 回退到基于相似度的简单实现
            return self._calculate_semantic_similarity_fallback(predictions, references)
            
        except Exception as e:
            logger.error(f"BERTScore计算失败: {e}")
            return {
                'bertscore_precision': 0.0,
                'bertscore_recall': 0.0,
                'bertscore_f1': 0.0
            }
    
    def _calculate_bertscore_offline(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """使用本地BERT模型计算BERTScore"""
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            from sklearn.metrics.pairwise import cosine_similarity
            
            # 加载本地BERT模型和分词器
            tokenizer = AutoTokenizer.from_pretrained(self.bert_base_chinese_path)
            model = AutoModel.from_pretrained(self.bert_base_chinese_path)
            model.eval()
            
            # 将模型移到GPU（如果可用）
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model.to(device)
            
            all_precisions = []
            all_recalls = []
            all_f1s = []
            
            with torch.no_grad():
                for pred, ref in zip(predictions, references):
                    # 编码预测和参考文本
                    pred_inputs = tokenizer(pred, return_tensors='pt', padding=True, truncation=True, max_length=512)
                    ref_inputs = tokenizer(ref, return_tensors='pt', padding=True, truncation=True, max_length=512)
                    
                    pred_inputs = {k: v.to(device) for k, v in pred_inputs.items()}
                    ref_inputs = {k: v.to(device) for k, v in ref_inputs.items()}
                    
                    # 获取嵌入
                    pred_outputs = model(**pred_inputs)
                    ref_outputs = model(**ref_inputs)
                    
                    # 使用平均池化获取句子嵌入
                    pred_embedding = pred_outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                    ref_embedding = ref_outputs.last_hidden_state.mean(dim=1).cpu().numpy()
                    
                    # 计算余弦相似度
                    similarity = cosine_similarity(pred_embedding, ref_embedding)[0][0]
                    
                    # 将相似度转换为BERTScore格式（简化版）
                    all_precisions.append(similarity)
                    all_recalls.append(similarity)
                    all_f1s.append(similarity)
            
            # 确保所有值都是Python原生float类型
            return {
                'bertscore_precision': float(np.mean(all_precisions) if all_precisions else 0.0),
                'bertscore_recall': float(np.mean(all_recalls) if all_recalls else 0.0),
                'bertscore_f1': float(np.mean(all_f1s) if all_f1s else 0.0)
            }
            
        except Exception as e:
            logger.error(f"离线BERTScore计算异常: {e}")
            raise
    
    def _calculate_semantic_similarity_fallback(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """语义相似度回退方案 - 修复生成器问题"""
        try:
            similarities = []
            
            for pred, ref in zip(predictions, references):
                # 简单的文本相似度计算（基于词重叠）
                # 修复：将 jieba.cut 生成器转换为列表
                pred_words = list(jieba.cut(pred))
                ref_words = list(jieba.cut(ref))
                
                if not pred_words or not ref_words:
                    similarity = 0.0
                else:
                    # 转换为集合进行重叠计算
                    pred_set = set(pred_words)
                    ref_set = set(ref_words)
                    
                    overlap = len(pred_set & ref_set)
                    similarity = 2 * overlap / (len(pred_set) + len(ref_set)) if (len(pred_set) + len(ref_set)) > 0 else 0.0
                
                similarities.append(similarity)
            
            avg_similarity = np.mean(similarities) if similarities else 0.0
            
            # 确保所有值都是Python原生float类型
            return {
                'bertscore_precision': float(avg_similarity),
                'bertscore_recall': float(avg_similarity),
                'bertscore_f1': float(avg_similarity)
            }
            
        except Exception as e:
            logger.error(f"回退相似度计算失败: {e}")
            return {
                'bertscore_precision': 0.0,
                'bertscore_recall': 0.0,
                'bertscore_f1': 0.0
            }
    
    def calculate_all_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算所有指标"""
        metrics = {}
        
        # ROUGE指标
        rouge_metrics = self.calculate_rouge(predictions, references)
        metrics.update(rouge_metrics)
        
        # BLEU指标
        bleu_metrics = self.calculate_bleu(predictions, references)
        metrics.update(bleu_metrics)
        
        # BERTScore指标
        bertscore_metrics = self.calculate_bertscore(predictions, references)
        metrics.update(bertscore_metrics)
        
        # 文本长度统计
        length_metrics = self._calculate_length_metrics(predictions, references)
        metrics.update(length_metrics)
        
        logger.info(f"中文指标计算完成: ROUGE-1={rouge_metrics['rouge-1']:.4f}, BLEU={bleu_metrics['bleu']:.4f}")
        
        return metrics
    
    def _calculate_length_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """计算文本长度相关指标"""
        pred_lengths = [len(str(pred)) for pred in predictions]
        ref_lengths = [len(str(ref)) for ref in references]
        
        # 修复：将 jieba.cut 生成器转换为列表以计算长度
        pred_word_counts = [len(list(jieba.cut(str(pred)))) for pred in predictions]
        ref_word_counts = [len(list(jieba.cut(str(ref)))) for ref in references]
        
        # 确保所有值都是Python原生float类型
        return {
            'avg_pred_length': float(np.mean(pred_lengths) if pred_lengths else 0),
            'avg_ref_length': float(np.mean(ref_lengths) if ref_lengths else 0),
            'avg_pred_words': float(np.mean(pred_word_counts) if pred_word_counts else 0),
            'avg_ref_words': float(np.mean(ref_word_counts) if ref_word_counts else 0),
            'length_ratio': float(np.mean(pred_lengths) / np.mean(ref_lengths) if ref_lengths and np.mean(ref_lengths) > 0 else 0)
        }