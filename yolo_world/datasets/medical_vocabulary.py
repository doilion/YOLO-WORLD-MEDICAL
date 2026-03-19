# Copyright (c) Medical Enhancement
import json
import re
import warnings
from typing import Dict, List, Set, Tuple, Optional
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np


class MedicalVocabularyExpander:
    """医学词汇表扩展器
    
    功能：
    1. 医学术语同义词匹配
    2. 医学缩写扩展
    3. 多语言医学术语支持
    4. 上下文相关的术语增强
    """
    
    def __init__(self, 
                 base_vocab_path: Optional[str] = None,
                 use_medical_bert: bool = True,
                 medical_bert_model: str = 'dmis-lab/biobert-base-cased-v1.1'):
        """初始化医学词汇表扩展器
        
        Args:
            base_vocab_path: 基础词汇表路径
            use_medical_bert: 是否使用医学BERT模型
            medical_bert_model: 医学BERT模型名称
        """
        self.base_vocab_path = base_vocab_path
        self.use_medical_bert = use_medical_bert
        
        # 医学术语同义词字典
        self.medical_synonyms = self._build_medical_synonyms()
        
        # 医学缩写字典
        self.medical_abbreviations = self._build_medical_abbreviations()
        
        # 多语言医学术语
        self.multilingual_terms = self._build_multilingual_terms()
        
        # 医学上下文模式
        self.medical_context_patterns = self._build_context_patterns()
        
        # 加载医学BERT模型（如果启用）
        if use_medical_bert:
            try:
                self.medical_tokenizer = AutoTokenizer.from_pretrained(medical_bert_model)
                self.medical_model = AutoModel.from_pretrained(medical_bert_model)
            except Exception as e:
                warnings.warn(
                    f'Could not load medical BERT '
                    f'model: {e}')
                self.use_medical_bert = False
        
        # 加载基础词汇表
        self.base_vocabulary = self._load_base_vocabulary()
    
    def _build_medical_synonyms(self) -> Dict[str, List[str]]:
        """构建医学术语同义词字典"""
        return {
            # 宫颈细胞学术语
            'ascus': [
                'atypical squamous cells of undetermined significance',
                'ASCUS',
                'ASC-US',
                'atypical squamous cells',
                'undetermined significance squamous cells',
                'squamous atypia',
                'borderline squamous cells'
            ],
            'asch': [
                'atypical squamous cells cannot exclude HSIL',
                'ASCH',
                'ASC-H',
                'atypical squamous cells high grade',
                'squamous cells suspicious for HSIL',
                'atypical squamous cells suspicious'
            ],
            'lsil': [
                'low grade squamous intraepithelial lesion',
                'LSIL',
                'low grade SIL',
                'mild dysplasia',
                'CIN1',
                'cervical intraepithelial neoplasia grade 1',
                'koilocytotic atypia',
                'HPV effect'
            ],
            'hsil_scc_omn': [
                'high grade squamous intraepithelial lesion',
                'HSIL',
                'high grade SIL',
                'severe dysplasia',
                'CIN2',
                'CIN3',
                'cervical intraepithelial neoplasia grade 2',
                'cervical intraepithelial neoplasia grade 3',
                'carcinoma in situ',
                'squamous cell carcinoma',
                'SCC',
                'invasive squamous cell carcinoma'
            ],
            'agc_adenocarcinoma_em': [
                'atypical glandular cells',
                'AGC',
                'adenocarcinoma',
                'endometrial adenocarcinoma',
                'cervical adenocarcinoma',
                'glandular carcinoma',
                'adenocarcinoma in situ',
                'AIS',
                'endocervical adenocarcinoma'
            ],
            
            # 甲状腺术语
            'Thyroid gland-Malignant tumour': [
                'thyroid malignancy',
                'thyroid cancer',
                'thyroid carcinoma',
                'malignant thyroid neoplasm',
                'thyroid malignant tumor',
                'thyroid malignant tumour'
            ],
            'Thyroid gland-Papillary cancer': [
                'papillary thyroid carcinoma',
                'PTC',
                'papillary carcinoma of thyroid',
                'thyroid papillary cancer',
                'papillary thyroid cancer'
            ],
            'Thyroid gland-Suspicious for Malignancy': [
                'suspicious thyroid lesion',
                'thyroid suspicious cells',
                'atypical thyroid cells',
                'suspicious for malignancy',
                'thyroid cells suspicious for cancer'
            ],
            'Thyroid gland-Negative samples': [
                'normal thyroid cells',
                'benign thyroid cells',
                'thyroid normal',
                'non-neoplastic thyroid',
                'thyroid benign'
            ],
            
            # 呼吸道术语
            'respiratory tract-Small cell carcinoma': [
                'small cell lung cancer',
                'SCLC',
                'small cell carcinoma of lung',
                'oat cell carcinoma',
                'small cell lung carcinoma'
            ],
            'respiratory tract-Squamous cell cinoma': [
                'squamous cell carcinoma of lung',
                'lung squamous cell carcinoma',
                'pulmonary squamous cell carcinoma',
                'squamous cell lung cancer'
            ],
            'respiratory tract-adenocarcinoma': [
                'lung adenocarcinoma',
                'pulmonary adenocarcinoma',
                'adenocarcinoma of lung',
                'lung adenocarcinoma'
            ],
            'respiratory tract-Diseased cells': [
                'abnormal respiratory cells',
                'atypical respiratory cells',
                'respiratory tract abnormal cells',
                'diseased lung cells'
            ],
            'respiratory tract-Negative samples': [
                'normal respiratory cells',
                'benign respiratory cells',
                'normal lung cells',
                'non-neoplastic respiratory cells'
            ],
            
            # 泌尿系统术语
            'Urine-HGUC': [
                'high grade urothelial carcinoma',
                'HGUC',
                'high grade transitional cell carcinoma',
                'high grade bladder cancer',
                'urothelial carcinoma high grade'
            ],
            'Urine-AUC': [
                'atypical urothelial cells',
                'AUC',
                'atypical transitional cells',
                'suspicious urothelial cells',
                'urothelial atypia'
            ],
            'Urine-SHGUC': [
                'suspicious for high grade urothelial carcinoma',
                'SHGUC',
                'suspicious for HGUC',
                'suspicious high grade urothelial cells'
            ],
            'Urine-NILM': [
                'negative for intraepithelial lesion or malignancy',
                'NILM',
                'normal urine cells',
                'benign urine cells',
                'no malignancy'
            ],
            
            # 浆膜腔术语
            'Serous effusion-Breast cancer': [
                'breast cancer cells in effusion',
                'metastatic breast cancer',
                'breast adenocarcinoma cells',
                'breast carcinoma in effusion'
            ],
            'Serous effusion-Ovarian cancer': [
                'ovarian cancer cells in effusion',
                'metastatic ovarian cancer',
                'ovarian adenocarcinoma cells',
                'ovarian carcinoma in effusion'
            ],
            'Serous effusion-adenocarcinoma': [
                'adenocarcinoma cells in effusion',
                'metastatic adenocarcinoma',
                'adenocarcinoma in serous fluid'
            ],
            'Serous effusion-Diseased cells': [
                'atypical cells in effusion',
                'suspicious cells in serous fluid',
                'abnormal effusion cells'
            ],
            'Serous effusion-Negative samples': [
                'benign effusion cells',
                'normal serous fluid',
                'reactive mesothelial cells',
                'non-neoplastic effusion'
            ],
            
            # 感染和炎症术语
            'dysbacteriosis_herpes_act': [
                'dysbacteriosis',
                'herpes infection',
                'actinomyces infection',
                'bacterial vaginosis',
                'vaginal dysbacteriosis',
                'herpes simplex virus',
                'HSV',
                'actinomyces'
            ],
            'vaginalis': [
                'trichomonas vaginalis',
                'trichomoniasis',
                'trichomonas infection',
                'vaginal trichomoniasis'
            ],
            'monilia': [
                'candida',
                'candidiasis',
                'yeast infection',
                'fungal infection',
                'candida albicans',
                'monilia infection'
            ],
            
            # 正常细胞术语
            'normal': [
                'normal cells',
                'benign cells',
                'non-neoplastic cells',
                'negative for malignancy',
                'within normal limits',
                'WNL',
                'no abnormality detected'
            ],
            'ec': [
                'endocervical cells',
                'endocervical columnar cells',
                'glandular cells',
                'columnar epithelial cells'
            ]
        }
    
    def _build_medical_abbreviations(self) -> Dict[str, str]:
        """构建医学缩写字典"""
        return {
            # 宫颈细胞学缩写
            'ASCUS': 'atypical squamous cells of undetermined significance',
            'ASC-US': 'atypical squamous cells of undetermined significance',
            'ASCH': 'atypical squamous cells cannot exclude HSIL',
            'ASC-H': 'atypical squamous cells cannot exclude HSIL',
            'LSIL': 'low grade squamous intraepithelial lesion',
            'HSIL': 'high grade squamous intraepithelial lesion',
            'AGC': 'atypical glandular cells',
            'AIS': 'adenocarcinoma in situ',
            'CIN1': 'cervical intraepithelial neoplasia grade 1',
            'CIN2': 'cervical intraepithelial neoplasia grade 2',
            'CIN3': 'cervical intraepithelial neoplasia grade 3',
            'SCC': 'squamous cell carcinoma',
            'NILM': 'negative for intraepithelial lesion or malignancy',
            
            # 甲状腺缩写
            'PTC': 'papillary thyroid carcinoma',
            'FTC': 'follicular thyroid carcinoma',
            'MTC': 'medullary thyroid carcinoma',
            'ATC': 'anaplastic thyroid carcinoma',
            
            # 肺癌缩写
            'SCLC': 'small cell lung cancer',
            'NSCLC': 'non-small cell lung cancer',
            'LUAD': 'lung adenocarcinoma',
            'LUSC': 'lung squamous cell carcinoma',
            
            # 泌尿系统缩写
            'HGUC': 'high grade urothelial carcinoma',
            'LGUC': 'low grade urothelial carcinoma',
            'AUC': 'atypical urothelial cells',
            'SHGUC': 'suspicious for high grade urothelial carcinoma',
            'TCC': 'transitional cell carcinoma',
            
            # 通用医学缩写
            'HPV': 'human papillomavirus',
            'HSV': 'herpes simplex virus',
            'CMV': 'cytomegalovirus',
            'EBV': 'epstein-barr virus',
            'WNL': 'within normal limits',
            'NAD': 'no abnormality detected'
        }
    
    def _build_multilingual_terms(self) -> Dict[str, Dict[str, str]]:
        """构建多语言医学术语字典"""
        return {
            # 中文术语
            'chinese': {
                'normal': '正常',
                'abnormal': '异常',
                'malignant': '恶性',
                'benign': '良性',
                'carcinoma': '癌',
                'adenocarcinoma': '腺癌',
                'squamous cell carcinoma': '鳞癌',
                'thyroid': '甲状腺',
                'lung': '肺',
                'breast': '乳腺',
                'ovarian': '卵巢',
                'cervical': '宫颈',
                'urine': '尿液',
                'serous': '浆膜腔'
            },
            
            # 拉丁术语
            'latin': {
                'carcinoma': 'carcinoma',
                'adenocarcinoma': 'adenocarcinoma',
                'in situ': 'in situ',
                'malignant': 'malignus',
                'benign': 'benignus',
                'neoplasm': 'neoplasma'
            }
        }
    
    def _build_context_patterns(self) -> Dict[str, List[str]]:
        """构建医学上下文模式"""
        return {
            'diagnostic_patterns': [
                r'(\w+)\s+cells?\s+(?:consistent with|suggestive of|compatible with)',
                r'(?:features of|morphology of|appearance of)\s+(\w+)',
                r'(\w+)\s+(?:carcinoma|adenocarcinoma|tumor|neoplasm)',
                r'(?:suspicious for|suggestive of|consistent with)\s+(\w+)',
                r'(\w+)\s+(?:dysplasia|atypia|changes)',
                r'(\w+)\s+(?:metastases|metastatic|secondary)'
            ],
            
            'negation_patterns': [
                r'no\s+(?:evidence of|signs of|features of)\s+(\w+)',
                r'negative\s+for\s+(\w+)',
                r'absent\s+(\w+)',
                r'rule\s+out\s+(\w+)',
                r'exclude\s+(\w+)'
            ],
            
            'severity_patterns': [
                r'(mild|moderate|severe)\s+(\w+)',
                r'(low|high)\s+grade\s+(\w+)',
                r'(early|advanced)\s+(\w+)',
                r'(stage\s+\w+)\s+(\w+)'
            ]
        }
    
    def _load_base_vocabulary(self) -> Dict[str, List[str]]:
        """加载基础词汇表"""
        if self.base_vocab_path and Path(self.base_vocab_path).exists():
            try:
                with open(self.base_vocab_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                warnings.warn(
                    f'Could not load base vocabulary: '
                    f'{e}')
        
        # 返回默认词汇表
        return self._create_default_vocabulary()
    
    def _create_default_vocabulary(self) -> Dict[str, List[str]]:
        """创建默认词汇表"""
        default_vocab = {}
        
        # 从同义词字典创建默认词汇表
        for term, synonyms in self.medical_synonyms.items():
            default_vocab[term] = [term] + synonyms
        
        return default_vocab
    
    def expand_term(self, term: str, max_expansions: int = 10) -> List[str]:
        """扩展单个医学术语
        
        Args:
            term: 输入术语
            max_expansions: 最大扩展数量
        
        Returns:
            扩展后的术语列表
        """
        expansions = set([term])
        
        # 1. 直接同义词匹配
        if term in self.medical_synonyms:
            expansions.update(self.medical_synonyms[term])
        
        # 2. 缩写扩展
        if term.upper() in self.medical_abbreviations:
            expansions.add(self.medical_abbreviations[term.upper()])
        
        # 3. 反向缩写查找
        for abbr, full_term in self.medical_abbreviations.items():
            if term.lower() == full_term.lower():
                expansions.add(abbr)
        
        # 4. 模糊匹配
        fuzzy_matches = self._fuzzy_match(term)
        expansions.update(fuzzy_matches)
        
        # 5. 语义相似性匹配（使用医学BERT）
        if self.use_medical_bert:
            semantic_matches = self._semantic_match(term)
            expansions.update(semantic_matches)
        
        # 6. 上下文模式匹配
        context_matches = self._context_match(term)
        expansions.update(context_matches)
        
        # 限制扩展数量
        expansions = list(expansions)[:max_expansions]
        
        return expansions
    
    def _fuzzy_match(self, term: str, threshold: float = 0.8) -> List[str]:
        """模糊匹配医学术语"""
        matches = []
        term_lower = term.lower()
        
        # 检查所有同义词
        for key, synonyms in self.medical_synonyms.items():
            all_terms = [key] + synonyms
            for synonym in all_terms:
                if self._similarity_score(term_lower, synonym.lower()) >= threshold:
                    matches.append(synonym)
        
        return matches
    
    def _similarity_score(self, term1: str, term2: str) -> float:
        """计算两个术语的相似度分数"""
        # 使用简单的Jaccard相似度
        set1 = set(term1.split())
        set2 = set(term2.split())
        
        if not set1 or not set2:
            return 0.0
        
        intersection = set1 & set2
        union = set1 | set2
        
        return len(intersection) / len(union)
    
    def _semantic_match(self, term: str, threshold: float = 0.85) -> List[str]:
        """使用医学BERT进行语义匹配"""
        if not self.use_medical_bert:
            return []
        
        try:
            # 编码输入术语
            inputs = self.medical_tokenizer(term, return_tensors='pt', padding=True, truncation=True)
            with torch.no_grad():
                term_embedding = self.medical_model(**inputs).last_hidden_state.mean(dim=1)
            
            matches = []
            
            # 与所有已知术语比较
            for key, synonyms in self.medical_synonyms.items():
                all_terms = [key] + synonyms
                for synonym in all_terms:
                    # 编码同义词
                    syn_inputs = self.medical_tokenizer(synonym, return_tensors='pt', padding=True, truncation=True)
                    with torch.no_grad():
                        syn_embedding = self.medical_model(**syn_inputs).last_hidden_state.mean(dim=1)
                    
                    # 计算余弦相似度
                    similarity = torch.cosine_similarity(term_embedding, syn_embedding).item()
                    
                    if similarity >= threshold:
                        matches.append(synonym)
            
            return matches
            
        except Exception as e:
            warnings.warn(
                    f'Semantic matching failed: {e}')
            return []
    
    def _context_match(self, term: str) -> List[str]:
        """基于上下文模式匹配"""
        matches = []
        
        # 检查诊断模式
        for pattern in self.medical_context_patterns['diagnostic_patterns']:
            if re.search(pattern, term, re.IGNORECASE):
                # 从模式中提取核心术语
                match = re.search(pattern, term, re.IGNORECASE)
                if match:
                    core_term = match.group(1)
                    if core_term in self.medical_synonyms:
                        matches.extend(self.medical_synonyms[core_term])
        
        return matches
    
    def expand_vocabulary(self, class_names: List[str]) -> Dict[str, List[str]]:
        """扩展整个词汇表
        
        Args:
            class_names: 类别名称列表
        
        Returns:
            扩展后的词汇表字典
        """
        expanded_vocab = {}
        
        for class_name in class_names:
            expanded_vocab[class_name] = self.expand_term(class_name)
        
        return expanded_vocab
    
    def create_enhanced_text_file(self, 
                                 class_names: List[str], 
                                 output_path: str,
                                 max_expansions_per_class: int = 15) -> None:
        """创建增强的文本文件
        
        Args:
            class_names: 类别名称列表
            output_path: 输出文件路径
            max_expansions_per_class: 每个类别的最大扩展数量
        """
        enhanced_vocab = []
        
        for class_name in class_names:
            # 扩展术语
            expanded_terms = self.expand_term(class_name, max_expansions_per_class)
            
            # 确保原始术语在列表中
            if class_name not in expanded_terms:
                expanded_terms.insert(0, class_name)
            
            enhanced_vocab.append(expanded_terms)
        
        # 保存到文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(enhanced_vocab, f, ensure_ascii=False, indent=2)
        
        warnings.warn(
            f"Enhanced vocabulary saved to: {output_path}")
        warnings.warn(
            f"Total classes: {len(enhanced_vocab)}")
        for i, (class_name, terms) in enumerate(zip(class_names, enhanced_vocab)):
            warnings.warn(
                f"  {i+1}. {class_name}: {len(terms)} terms")
    
    def get_medical_context_embedding(self, text: str) -> Optional[torch.Tensor]:
        """获取医学上下文嵌入"""
        if not self.use_medical_bert:
            return None
        
        try:
            inputs = self.medical_tokenizer(text, return_tensors='pt', padding=True, truncation=True)
            with torch.no_grad():
                outputs = self.medical_model(**inputs)
                # 使用[CLS]标记的嵌入作为上下文表示
                context_embedding = outputs.last_hidden_state[:, 0, :]
            
            return context_embedding
            
        except Exception as e:
            warnings.warn(
                f'Medical context embedding failed: '
                f'{e}')
            return None


def create_enhanced_medical_vocabulary(class_names: List[str], 
                                     output_dir: str = "/root/code/YOLO-World/data/enhanced_texts/") -> None:
    """创建增强的医学词汇表文件
    
    Args:
        class_names: 类别名称列表
        output_dir: 输出目录
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 初始化词汇表扩展器
    expander = MedicalVocabularyExpander(use_medical_bert=True)
    
    # 创建增强的词汇表文件
    output_path = Path(output_dir) / "enhanced_medical_vocabulary.json"
    expander.create_enhanced_text_file(class_names, str(output_path))
    
    # 创建同义词映射文件
    synonym_path = Path(output_dir) / "medical_synonyms.json"
    with open(synonym_path, 'w', encoding='utf-8') as f:
        json.dump(expander.medical_synonyms, f, ensure_ascii=False, indent=2)
    
    # 创建缩写字典文件
    abbr_path = Path(output_dir) / "medical_abbreviations.json"
    with open(abbr_path, 'w', encoding='utf-8') as f:
        json.dump(expander.medical_abbreviations, f, ensure_ascii=False, indent=2)
    
    warnings.warn(
        f"Enhanced medical vocabulary files created in: "
        f"{output_dir}")


# 使用示例
if __name__ == "__main__":
    # 25类医学细胞类别
    medical_classes = [
        "normal", "ascus", "asch", "lsil", "hsil_scc_omn",
        "dysbacteriosis_herpes_act", "ec", "Serous effusion-Diseased cells",
        "Serous effusion-Ovarian cancer", "Thyroid gland-Suspicious for Malignancy",
        "Thyroid gland-Malignant tumour", "Urine-SHGUC", "respiratory tract-Diseased cells",
        "agc_adenocarcinoma_em", "vaginalis", "monilia", "Serous effusion-Breast cancer",
        "Serous effusion-adenocarcinoma", "Thyroid gland-Papillary cancer", "Urine-AUC",
        "Urine-HGUC", "respiratory tract-Small cell carcinoma", "respiratory tract-Squamous cell cinoma",
        "respiratory tract-adenocarcinoma", "respiratory tract-Suspicious for Malignancy"
    ]
    
    # 创建增强的医学词汇表
    create_enhanced_medical_vocabulary(medical_classes)