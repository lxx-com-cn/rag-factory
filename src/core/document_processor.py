# ===== src/core/document_processor.py =====
import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Any, Tuple
import hashlib
from tqdm import tqdm
import re

logger = logging.getLogger(__name__)


class DocumentProcessor:
    """通用文档处理器 - 支持多种数据格式和语义增强"""

    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.supported_extensions = {
            '.txt', '.md', '.json', '.jsonl', '.pdf', '.docx', '.pptx', '.html'
        }
        self.domain_templates = self._initialize_domain_templates()

    def _initialize_domain_templates(self) -> Dict[str, Any]:
        """初始化领域特定模板"""
        return {
            "medical": {
                "enhancement_template": "患者{gender}，{age}岁，{symptoms}。经辨证论治，给予{formula}等中药组成方剂。",
                "field_mappings": {
                    "gender": ["性别", "gender"],
                    "age": ["年龄", "age"],
                    "symptoms": ["病例信息", "症状", "symptoms", "input"],
                    "formula": ["output", "方剂", "prescription"]
                }
            },
            "legal": {
                "enhancement_template": "案件类型：{case_type}，当事人：{parties}，争议焦点：{issues}。处理结果：{outcome}。",
                "field_mappings": {
                    "case_type": ["案件类型", "case_type"],
                    "parties": ["当事人", "parties"],
                    "issues": ["争议焦点", "issues"],
                    "outcome": ["处理结果", "outcome", "output"]
                }
            },
            "finance": {
                "enhancement_template": "产品类型：{product_type}，风险等级：{risk_level}，投资目标：{investment_target}。产品特点：{features}。",
                "field_mappings": {
                    "product_type": ["产品类型", "product_type"],
                    "risk_level": ["风险等级", "risk_level"],
                    "investment_target": ["投资目标", "investment_target"],
                    "features": ["产品特点", "features", "output"]
                }
            },
            "general": {
                "enhancement_template": "问题：{question}。解决方案：{solution}。",
                "field_mappings": {
                    "question": ["input", "问题", "question"],
                    "solution": ["output", "解决方案", "solution"]
                }
            }
        }

    def load_documents(self, input_path: str) -> Tuple[List[str], List[Dict]]:
        """加载文档 - 带语义增强"""
        input_path = Path(input_path)

        if input_path.is_file():
            return self._load_single_file(input_path)
        elif input_path.is_dir():
            return self._load_directory_with_progress(input_path)
        else:
            logger.error(f"输入路径不存在: {input_path}")
            return [], []

    def _load_directory_with_progress(self, dir_path: Path) -> Tuple[List[str], List[Dict]]:
        """加载目录中的所有文档 - 带进度条"""
        documents = []
        metadata_list = []

        # 获取所有支持的文件
        all_files = []
        for file_path in dir_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_extensions:
                all_files.append(file_path)

        logger.info(f"找到 {len(all_files)} 个文档文件")

        if not all_files:
            return [], []

        # 使用进度条处理文件
        with tqdm(total=len(all_files), desc="加载文档") as pbar:
            for file_path in all_files:
                try:
                    file_docs, file_metadata = self._load_single_file(file_path)
                    if file_docs:
                        documents.extend(file_docs)
                        metadata_list.extend(file_metadata)
                        pbar.set_postfix({"当前文件": file_path.name, "文档数": len(file_docs)})
                    else:
                        logger.warning(f"文件内容为空: {file_path}")

                    pbar.update(1)

                except Exception as e:
                    logger.error(f"文件处理失败 {file_path}: {e}")
                    pbar.update(1)
                    continue

        logger.info(f"成功加载 {len(documents)} 个文档片段")
        return documents, metadata_list

    def _load_single_file(self, file_path: Path) -> Tuple[List[str], List[Dict]]:
        """加载单个文件 - 支持语义增强"""
        try:
            content = self._read_file(file_path)
            if content:
                # 对于JSON文件，应用语义增强
                if file_path.suffix.lower() in ['.json', '.jsonl']:
                    enhanced_docs, enhanced_metadata = self._enhance_json_content(content, file_path)
                    return enhanced_docs, enhanced_metadata
                else:
                    # 其他文件类型作为单个文档
                    metadata = self._create_metadata(file_path, content)
                    return [content], [metadata]
            return [], []
        except Exception as e:
            logger.error(f"加载文件失败 {file_path}: {e}")
            return [], []

    def _enhance_json_content(self, content: str, file_path: Path) -> Tuple[List[str], List[Dict]]:
        """通用增强：把 instruction/input/output 拼成一句自然语言描述"""
        try:
            data = json.loads(content)
            documents, metadata_list = [], []

            items = data if isinstance(data, list) else [data]
            for idx, item in enumerate(items):
                inst = item.get("instruction", "").strip()
                inp = item.get("input", "").strip()
                out = item.get("output", "").strip()

                # 1. 拼成自然语言
                parts = []
                if inp:   parts.append(f"患者{inp}" if "性别" in inp and "年龄" in inp else inp)
                if out:   parts.append(f"给予方剂：{out}")
                enhanced = "；".join(parts) + "。"

                # 2. 记录元数据
                meta = self._create_metadata(file_path, enhanced)
                meta.update({"original_input": inp, "original_output": out, "item_index": idx})
                documents.append(enhanced)
                metadata_list.append(meta)

            logger.info(f"JSON增强完成: {file_path} -> {len(documents)} 条文本")
            return documents, metadata_list

        except json.JSONDecodeError:
            logger.warning(f"非JSON文件，按纯文本处理: {file_path}")
            metadata = self._create_metadata(file_path, content)
            return [content], [metadata]
        except Exception as e:
            logger.error(f"增强失败 {file_path}: {e}")
            metadata = self._create_metadata(file_path, content)
            return [content], [metadata]

    def _detect_domain(self, data: Any, file_path: Path) -> str:
        """自动检测数据领域"""
        # 基于文件路径的启发式检测
        file_path_str = str(file_path).lower()
        if 'medical' in file_path_str or '医疗' in file_path_str or '医生' in file_path_str:
            return "medical"
        elif 'legal' in file_path_str or '法律' in file_path_str or '律师' in file_path_str:
            return "legal"
        elif 'finance' in file_path_str or '金融' in file_path_str or '财经' in file_path_str:
            return "finance"

        # 基于数据内容的检测
        if isinstance(data, list) and len(data) > 0:
            first_item = data[0]
            if isinstance(first_item, dict):
                # 检查是否有医疗相关字段
                medical_keywords = ['患者', '病例', '症状', '方剂', '中药', '治疗']
                if any(any(kw in str(v).lower() for kw in medical_keywords) for k, v in first_item.items()):
                    return "medical"
                # 检查法律相关字段
                legal_keywords = ['案件', '法律', '合同', '诉讼', '律师']
                if any(any(kw in str(v).lower() for kw in legal_keywords) for k, v in first_item.items()):
                    return "legal"

        return "general"

    def _enhance_single_item(self, item: Dict, template_config: Dict, file_path: Path, index: int, domain: str) -> \
    Tuple[str, Dict]:
        """增强单个数据项 - 生成语义对齐的文本"""
        try:
            # 提取字段数据
            field_data = {}
            for template_field, source_fields in template_config["field_mappings"].items():
                field_value = self._extract_field_value(item, source_fields)
                field_data[template_field] = field_value

            # 应用模板生成自然语言描述
            enhanced_text = template_config["enhancement_template"].format(**field_data)

            # 清理和优化文本
            enhanced_text = self._clean_enhanced_text(enhanced_text)

            # 创建元数据
            metadata = self._create_metadata(file_path, enhanced_text)
            metadata.update({
                'domain': domain,
                'data_type': 'enhanced_json',
                'original_data': item,
                'item_index': index,
                'enhancement_template': template_config["enhancement_template"]
            })

            return enhanced_text, metadata

        except Exception as e:
            logger.warning(f"数据项增强失败: {e}")
            # 回退到原始数据
            fallback_text = json.dumps(item, ensure_ascii=False)
            metadata = self._create_metadata(file_path, fallback_text)
            return fallback_text, metadata

    def _extract_field_value(self, item: Dict, source_fields: List[str]) -> str:
        """从数据项中提取字段值"""
        for field in source_fields:
            if field in item:
                value = item[field]
                if isinstance(value, (str, int, float)):
                    return str(value)
                elif isinstance(value, list):
                    return "、".join([str(x) for x in value])
                elif isinstance(value, dict):
                    return json.dumps(value, ensure_ascii=False)

        # 如果没有找到字段，尝试从其他字段推断
        return self._infer_field_value(item, source_fields)

    def _infer_field_value(self, item: Dict, source_fields: List[str]) -> str:
        """推断字段值"""
        # 对于医疗数据，从input字段解析性别、年龄等信息
        if 'input' in item and isinstance(item['input'], str):
            input_text = item['input']

            # 解析性别
            if any(field in ['gender', '性别'] for field in source_fields):
                gender_match = re.search(r'性别[:：](\S+)', input_text)
                if gender_match:
                    return gender_match.group(1)

            # 解析年龄
            if any(field in ['age', '年龄'] for field in source_fields):
                age_match = re.search(r'年龄[:：](\d+)', input_text)
                if age_match:
                    return age_match.group(1)

            # 解析症状
            if any(field in ['symptoms', '症状'] for field in source_fields):
                # 提取病例信息部分
                case_match = re.search(r'病例信息[:：](.+)', input_text)
                if case_match:
                    return case_match.group(1)
                else:
                    # 如果没有明确的病例信息标记，返回整个input
                    return input_text

        # 对于输出字段
        if any(field in ['output', 'formula', '方剂'] for field in source_fields) and 'output' in item:
            return item['output']

        return "未知"

    def _clean_enhanced_text(self, text: str) -> str:
        """清理增强文本"""
        # 移除多余的标点和空格
        text = re.sub(r'[。，；;]+', '，', text)
        text = re.sub(r'\s+', ' ', text)
        text = re.sub(r'，+', '，', text)
        text = text.strip('，。 ')

        # 确保以句号结束
        if text and not text.endswith(('。', '!', '?', '.')):
            text += '。'

        return text

    def _read_file(self, file_path: Path) -> str:
        """读取文件内容"""
        extension = file_path.suffix.lower()

        if extension == '.pdf':
            return self._read_pdf(file_path)
        elif extension in ['.docx', '.doc']:
            return self._read_docx(file_path)
        elif extension in ['.pptx', '.ppt']:
            return self._read_pptx(file_path)
        elif extension == '.html':
            return self._read_html(file_path)
        else:
            # 文本和JSON文件
            try:
                return file_path.read_text(encoding='utf-8')
            except:
                return ""

    def _read_pdf(self, file_path: Path) -> str:
        """读取PDF文件"""
        try:
            import PyPDF2
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text() + "\n"
                return text
        except ImportError:
            logger.error("请安装PyPDF2: pip install PyPDF2")
            return ""
        except Exception as e:
            logger.error(f"PDF读取失败 {file_path}: {e}")
            return ""

    def _read_docx(self, file_path: Path) -> str:
        """读取Word文档"""
        try:
            import docx
            doc = docx.Document(file_path)
            text = ""
            for paragraph in doc.paragraphs:
                text += paragraph.text + "\n"
            return text
        except ImportError:
            logger.error("请安装python-docx: pip install python-docx")
            return ""
        except Exception as e:
            logger.error(f"Word文档读取失败 {file_path}: {e}")
            return ""

    def _read_pptx(self, file_path: Path) -> str:
        """读取PowerPoint文档"""
        try:
            from pptx import Presentation
            prs = Presentation(file_path)
            text = ""
            for slide in prs.slides:
                for shape in slide.shapes:
                    if hasattr(shape, "text"):
                        text += shape.text + "\n"
            return text
        except ImportError:
            logger.error("请安装python-pptx: pip install python-pptx")
            return ""
        except Exception as e:
            logger.error(f"PPT读取失败 {file_path}: {e}")
            return ""

    def _read_html(self, file_path: Path) -> str:
        """读取HTML文件"""
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(file_path.read_text(encoding='utf-8'), 'html.parser')
            # 移除脚本和样式
            for script in soup(["script", "style"]):
                script.decompose()
            return soup.get_text()
        except ImportError:
            logger.error("请安装beautifulsoup4: pip install beautifulsoup4")
            return file_path.read_text(encoding='utf-8')
        except Exception as e:
            logger.error(f"HTML读取失败 {file_path}: {e}")
            return file_path.read_text(encoding='utf-8')

    def _create_metadata(self, file_path: Path, content: str) -> Dict[str, Any]:
        """创建文档元数据"""
        file_stats = file_path.stat()

        return {
            'source_file': str(file_path),
            'file_name': file_path.name,
            'file_size': len(content),
            'file_extension': file_path.suffix,
            'file_hash': hashlib.md5(content.encode()).hexdigest(),
            'created_time': file_stats.st_ctime,
            'modified_time': file_stats.st_mtime,
            'word_count': len(content.split()),
            'char_count': len(content)
        }

    def preprocess_documents(self, documents: List[str], metadata: List[Dict]) -> Tuple[List[str], List[Dict]]:
        """文档预处理"""
        processed_docs = []
        processed_metadata = []

        for doc, meta in zip(documents, metadata):
            processed_doc = self._preprocess_single_document(doc)
            if processed_doc.strip():  # 只保留非空文档
                processed_docs.append(processed_doc)

                # 更新元数据
                meta.update({
                    'processed_word_count': len(processed_doc.split()),
                    'processed_char_count': len(processed_doc)
                })
                processed_metadata.append(meta)

        logger.info(f"文档预处理完成: {len(documents)} -> {len(processed_docs)} 个文档")
        return processed_docs, processed_metadata

    def _preprocess_single_document(self, document: str) -> str:
        """预处理单个文档"""
        import re

        # 1. 移除多余的空格和换行
        document = re.sub(r'\n\s*\n', '\n\n', document)
        document = re.sub(r'[ \t]+', ' ', document)

        # 2. 移除特殊字符（可选）
        if self.config.get('remove_special_chars', False):
            document = re.sub(r'[^\w\s\u4e00-\u9fff.,!?;:()\-]', '', document)

        # 3. 统一换行符
        document = document.replace('\r\n', '\n').replace('\r', '\n')

        # 4. 移除前后空白
        document = document.strip()

        return document