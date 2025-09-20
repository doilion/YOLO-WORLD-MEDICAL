#!/usr/bin/env python
import argparse
import json
import os
import sys
import torch
from typing import List

project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

"""
    这一块的代码逻辑不能再进行改变了 对于提取文件特征的一个逻辑
        - 修改之后存在特征空间对应不上的问题
        - 导致存在很大的歧义 进行test的时候特征对应不上
    
    目前对于特征的一个提取的是 
        - data/text/24_classes_name.json  ----> embeddings/new/24_classes_base.pth
        - ata/tbs/all_24.json  ----> embeddings/new/24_classes_tbs.pth
    暂时这样 没什么别的东西 后续会增加对于每一个类别的
        -
        -

    
"""
class TextFeatureExtractor:
    """统一的文本特征提取器"""

    def __init__(self, encoder_type='clip', model_name=None, device='cuda:0'):
        self.encoder_type = encoder_type
        self.device = device
        self.encoder = self._build_encoder(encoder_type, model_name)

    def _build_encoder(self, encoder_type, model_name):
        """构建指定类型的编码器"""
        if encoder_type == 'clip':
            return self._build_clip_encoder(model_name)
        elif encoder_type == 'llama':
            return self._build_llama_encoder(model_name)
        elif encoder_type == 'qwen':
            return self._build_qwen_encoder(model_name)
        elif encoder_type == 'bert':
            return self._build_bert_encoder(model_name)
        elif encoder_type == 'sentence-transformer':
            return self._build_sentence_transformer(model_name)
        else:
            raise ValueError(f"不支持的编码器类型: {encoder_type}")
    
    def _build_clip_encoder(self, model_name=None):
        """构建CLIP编码器"""
        if model_name is None:
            model_name = 'openai/clip-vit-base-patch32'
        from yolo_world.models.backbones.mm_backbone import HuggingCLIPLanguageBackbone

        # 使用原始CLIP编码器，不需要LoRA
        encoder = HuggingCLIPLanguageBackbone(
            model_name=model_name,
            frozen_modules=["all"],  # 冻结所有模块
            dropout=0.0,
            add_mask=False,
            training_use_cache=False
        )
        encoder.eval()
        encoder = encoder.to(self.device)

        def encode_texts(texts):
            model_input = [[t] for t in texts]
            features = encoder(model_input)
            return features.squeeze(1)
        return encode_texts

    def _build_llama_encoder(self, model_name=None):
        """构建LLaMA编码器  暂时未测试 先不使用"""
        if model_name is None:
            model_name = 'meta-llama/Llama-2-7b-hf'
        from transformers import AutoTokenizer, AutoModel
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map='auto'
        )
        model.eval()

        def encode_texts(texts: List[str]) -> torch.Tensor:
            inputs = tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to(self.device)
            with torch.no_grad():
                outputs = model(**inputs)
                embeddings = outputs.last_hidden_state.mean(dim=1)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings
        return encode_texts

    def _build_qwen_encoder(self, model_name=None):
        """构建Qwen编码器"""
        if model_name is None:
            model_name = 'Qwen/Qwen2-0.5B'  # 默认使用轻量版本
        
        try:
            from transformers import Qwen2Tokenizer, Qwen2Model
            tokenizer = Qwen2Tokenizer.from_pretrained(model_name)
            model = Qwen2Model.from_pretrained(
                model_name,
                torch_dtype=torch.float16
            ).to(self.device).eval()
        except ImportError:
            print("Warning: Qwen2 not available, falling back to AutoModel")
            from transformers import AutoTokenizer, AutoModel
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float16
            ).to(self.device).eval()

        # 确保有pad_token
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        def encode_texts(texts: List[str]) -> torch.Tensor:
            # 确保tokenizer的输出在正确的设备上
            inputs = tokenizer(
                texts, 
                padding=True, 
                truncation=True, 
                max_length=512,
                return_tensors='pt'
            )
            
            # 将所有输入张量移到模型所在的设备
            model_device = next(model.parameters()).device
            inputs = {k: v.to(model_device) if isinstance(v, torch.Tensor) else v 
                     for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = model(**inputs)
                # 使用attention mask计算加权平均
                hidden_states = outputs.last_hidden_state
                attention_mask = inputs.get('attention_mask', None)
                
                if attention_mask is not None:
                    # 计算masked mean，确保数据类型匹配
                    mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size())
                    # 转换到与hidden_states相同的dtype
                    mask_expanded = mask_expanded.to(hidden_states.dtype)
                    embeddings = torch.sum(hidden_states * mask_expanded, dim=1) / torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                else:
                    embeddings = hidden_states.mean(dim=1)
                
                # L2归一化
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings
        return encode_texts

    def _build_bert_encoder(self, model_name=None):
        """构建BERT编码器 暂时未测试 先不使用"""
        if model_name is None:
            model_name = 'bert-base-uncased'
        from transformers import AutoTokenizer, AutoModel
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(self.device).eval()

        def encode_texts(texts: List[str]) -> torch.Tensor:
            inputs = tokenizer(texts, padding=True, truncation=True, return_tensors='pt').to(self.device)
            with torch.no_grad():
                outputs = model(**inputs)
                embeddings = outputs.last_hidden_state[:, 0, :]
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings
        return encode_texts

    def _build_sentence_transformer(self, model_name=None):
        """构建Sentence Transformer编码器"""
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError("sentence-transformers not installed. Run: pip install sentence-transformers")
        
        if model_name is None:
            model_name = 'sentence-transformers/all-MiniLM-L6-v2'
        model = SentenceTransformer(model_name).to(self.device).eval()

        def encode_texts(texts: List[str]) -> torch.Tensor:
            with torch.no_grad():
                embeddings = model.encode(texts, convert_to_tensor=True, normalize_embeddings=True)
            return embeddings
        return encode_texts

    def extract_features(self, texts: List[str], batch_size=32) -> torch.Tensor:
        """批量提取文本特征"""
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            with torch.no_grad():
                embeddings = self.encoder(batch_texts)
                all_embeddings.append(embeddings.cpu())
        return torch.cat(all_embeddings, dim=0)

    def adjust_dimension(self, embeddings: torch.Tensor, target_dim: int) -> torch.Tensor:
        """调整特征维度"""
        current_dim = embeddings.shape[1]
        if current_dim == target_dim:
            return embeddings
        print(f"\n调整特征维度: {current_dim} -> {target_dim}")
        if current_dim > target_dim:
            # 检查样本数是否足够用PCA
            n_samples = embeddings.shape[0]
            if n_samples >= target_dim:
                # 使用PCA降维
                from sklearn.decomposition import PCA
                pca = PCA(n_components=target_dim)
                embeddings_np = embeddings.numpy()
                embeddings_np = pca.fit_transform(embeddings_np)
                embeddings = torch.from_numpy(embeddings_np).float()
                print(f"PCA解释方差比: {sum(pca.explained_variance_ratio_):.3f}")
            else:
                # 样本数不够，使用简单的线性映射
                print(f"⚠️ 样本数({n_samples})不足，使用线性映射降维")
                projection = torch.nn.Linear(current_dim, target_dim)
                torch.nn.init.xavier_uniform_(projection.weight)
                # 确保数据类型一致
                with torch.no_grad():
                    embeddings = projection(embeddings.float())
        else:
            print("⚠️ 当前正在使用未训练的线性 projection 升维特征，这可能影响语义精度。")
            projection = torch.nn.Linear(current_dim, target_dim)
            torch.nn.init.xavier_uniform_(projection.weight)
            embeddings = projection(embeddings)
        # 重新归一化
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        return embeddings


def extract_on_gpu_worker(gpu_id, texts_chunk, encoder_type, model_name, batch_size, temp_dir):
    """在独立进程中提取特征 - 使用文件系统避免序列化问题"""
    import os
    try:
        device = f'cuda:{gpu_id}'
        # 设置CUDA设备
        torch.cuda.set_device(gpu_id)
        
        extractor = TextFeatureExtractor(
            encoder_type=encoder_type,
            model_name=model_name,
            device=device
        )
        embeddings = extractor.extract_features(texts_chunk, batch_size)
        # 将张量移到CPU
        embeddings_cpu = embeddings.cpu()
        
        # 保存到临时文件
        temp_file = os.path.join(temp_dir, f'gpu_{gpu_id}_embeddings.pth')
        torch.save(embeddings_cpu, temp_file)
        
    except Exception as e:
        import traceback
        error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
        # 保存错误信息
        error_file = os.path.join(temp_dir, f'gpu_{gpu_id}_error.txt')
        with open(error_file, 'w') as f:
            f.write(error_msg)


def main():
    parser = argparse.ArgumentParser(description='统一的文本特征提取工具')
    parser.add_argument('--text-path', type=str, default='data/texts/24_classes_name.json', 
                        help='类别文本JSON文件路径')
    parser.add_argument('--output', type=str, default='embeddings/text/24_classes_name.pth', 
                        help='输出特征文件路径')
    parser.add_argument('--encoder', type=str, default='clip',
                        choices=['clip', 'llama', 'qwen', 'bert', 'sentence-transformer'],
                        help='编码器类型')
    parser.add_argument('--model-name', type=str, default="openai/clip-vit-base-patch32", help='具体的模型名称或路径')
    parser.add_argument('--prompt-format', type=str, default='{}', help='文本提示格式')
    parser.add_argument('--device', type=str, default='cuda:0', help='单GPU时的计算设备')
    parser.add_argument('--target-dim', type=int, default=512, help='目标特征维度（YOLO-World默认512）')
    parser.add_argument('--batch-size', type=int, default=32, help='批处理大小')
    parser.add_argument('--multi-gpu', default=False, action='store_true', help='使用多GPU并行（会忽略--device参数）')
    parser.add_argument('--gpu-ids', type=str, default='0,1,2,3,4,5,6,7', help='多GPU时的GPU ID列表，逗号分隔')
    args = parser.parse_args()

    print(f"\n=== 使用 {args.encoder.upper()} 编码器提取文本特征 ===")

    # 1. 参数验证和设备配置
    if args.multi_gpu:
        if torch.cuda.device_count() < 2:
            print("⚠️  警告: 系统只有1个GPU，自动切换到单GPU模式")
            args.multi_gpu = False
        else:
            gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',') if x.strip()]
            available_gpus = min(len(gpu_ids), torch.cuda.device_count())
            gpu_ids = gpu_ids[:available_gpus]
            print(f"🚀 多GPU模式: 使用GPU {gpu_ids}")
    else:
        print(f"🔧 单GPU模式: 使用设备 {args.device}")

    # 2. 加载类别文本
    with open(args.text_path, 'r') as f:
        class_texts = json.load(f)
    print(f"\n加载了 {len(class_texts)} 个类别")

    # 3. 准备文本列表
    all_texts = []
    text_to_info = {}
    for idx, texts_per_class in enumerate(class_texts):
        for text in texts_per_class:
            formatted_text = args.prompt_format.format(text)
            all_texts.append(formatted_text)
            text_to_info[formatted_text] = (idx, text)
    print(f"总计 {len(all_texts)} 个文本")

    # 4. 提取特征 - 支持多GPU
    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"\n使用多GPU提取特征...")
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',') if x.strip()]
        available_gpus = min(len(gpu_ids), torch.cuda.device_count())
        gpu_ids = gpu_ids[:available_gpus]
        print(f"使用GPU: {gpu_ids}")
        
        # 分割文本到多个GPU
        texts_per_gpu = len(all_texts) // len(gpu_ids)
        text_chunks = []
        for i in range(len(gpu_ids)):
            start_idx = i * texts_per_gpu
            if i == len(gpu_ids) - 1:  # 最后一个GPU处理剩余的
                end_idx = len(all_texts)
            else:
                end_idx = (i + 1) * texts_per_gpu
            text_chunks.append(all_texts[start_idx:end_idx])
        
        # 多GPU并行处理 - 使用进程而非线程避免GIL和CUDA上下文问题
        import torch.multiprocessing as mp
        try:
            mp.set_start_method('spawn')
        except RuntimeError:
            # 已经设置过了，忽略
            pass
        
        
        # 创建临时目录
        import tempfile
        temp_dir = tempfile.mkdtemp()
        
        # 创建进程
        processes = []
        
        for i, (gpu_id, texts_chunk) in enumerate(zip(gpu_ids, text_chunks)):
            print(f"  GPU{gpu_id}: 处理 {len(texts_chunk)} 个文本")
            p = mp.Process(
                target=extract_on_gpu_worker,
                args=(gpu_id, texts_chunk, args.encoder, args.model_name, args.batch_size, temp_dir)
            )
            p.start()
            processes.append(p)
        
        # 等待所有进程完成
        for p in processes:
            p.join()
        
        # 收集结果
        embeddings_list = []
        for gpu_id in gpu_ids:
            # 检查错误文件
            error_file = os.path.join(temp_dir, f'gpu_{gpu_id}_error.txt')
            if os.path.exists(error_file):
                with open(error_file, 'r') as f:
                    error_msg = f.read()
                raise RuntimeError(f"GPU {gpu_id}: {error_msg}")
            
            # 加载结果
            temp_file = os.path.join(temp_dir, f'gpu_{gpu_id}_embeddings.pth')
            if os.path.exists(temp_file):
                embeddings = torch.load(temp_file)
                embeddings_list.append(embeddings)
            else:
                raise RuntimeError(f"GPU {gpu_id}: No result file found")
        
        # 清理临时文件
        import shutil
        shutil.rmtree(temp_dir)
        
        # 合并结果
        embeddings = torch.cat(embeddings_list, dim=0)
        print(f"多GPU提取完成，合并了 {len(embeddings_list)} 个GPU的结果")
        
    else:
        # 单GPU处理
        print(f"\n开始提取特征（批大小: {args.batch_size}）...")
        extractor = TextFeatureExtractor(
            encoder_type=args.encoder,
            model_name=args.model_name,
            device=args.device
        )
        print(f"模型: {args.model_name or '默认'}")
        embeddings = extractor.extract_features(all_texts, args.batch_size)

    # 5. 调整维度
    if embeddings.shape[1] != args.target_dim:
        # 创建临时extractor用于维度调整
        temp_extractor = TextFeatureExtractor(
            encoder_type=args.encoder,
            model_name=args.model_name,
            device='cpu'  # 维度调整在CPU上进行
        )
        embeddings = temp_extractor.adjust_dimension(embeddings, args.target_dim)

    # 6. 构建特征字典
    text_embed_dict = {}
    for i, (formatted_text, embedding) in enumerate(zip(all_texts, embeddings)):
        idx, original_text = text_to_info[formatted_text]
        text_embed_dict[original_text] = embedding
        if formatted_text != original_text:
            text_embed_dict[formatted_text] = embedding
        if i < 3:
            print(f"  类别{idx}: '{original_text}' -> 形状 {embedding.shape}")

    # 7. 保存特征
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(text_embed_dict, args.output)
    print(f"\n✓ 保存了 {len(text_embed_dict)} 个特征到: {args.output}")
    print(f"✓ 特征维度: {args.target_dim}")

    # 8. 验证
    print("\n验证特征...")
    sample_keys = list(text_embed_dict.keys())[:3]
    for key in sample_keys:
        feat = text_embed_dict[key]
        print(f"  '{key}': 形状={feat.shape}, 范数={feat.norm():.3f}")

if __name__ == '__main__':
    main()