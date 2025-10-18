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
    暂时还是有很强的问题，需要修改。
        还得一步一步 改 直接debug
    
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
def _pad_groups_to_equal_K(groups: List[List[str]]) -> List[List[str]]:
    K = max(len(g) for g in groups)
    padded = []
    for g in groups:
        if len(g) == 0:
            g = [""]
        if len(g) < K:
            g = g + [g[-1]] * (K - len(g))   # 用最后一个prompt右侧补齐
        padded.append(g)
    return padded


def _iter_batches(groups: List[List[str]], batch_size: int):
    for i in range(0, len(groups), batch_size):
        yield groups[i:i+batch_size]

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
        elif encoder_type == 'conch':
            return self._build_conch_encoder(model_name)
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
        if model_name is None:
            model_name = 'openai/clip-vit-base-patch32'
        from yolo_world.models.backbones.mm_backbone import HuggingCLIPLanguageBackbone
        import torch.nn.functional as F

        enc = HuggingCLIPLanguageBackbone(
            model_name=model_name,
            frozen_modules=["all"],
            dropout=0.0,
            add_mask=False,
            training_use_cache=False
        )
        # ↓↓↓ 关键：就地调用，避免链式返回 None
        enc.to(self.device)
        enc.eval()

        # 这里的应该是存在问题的
        def encode_groups(text_groups: List[List[str]]) -> torch.Tensor:
            with torch.no_grad():
                # 直接使用原始实现的forward方法
                # 它会返回已经正确处理的特征（内部会先平均再归一化）
                feats_b_k_d = enc(text_groups).float()   # (B, K, D)
                print(f"feats_b_k_d shape: {feats_b_k_d.shape}")

                # 如果K=1，squeeze掉中间维度
                if feats_b_k_d.shape[1] == 1:
                    feats_b_d = feats_b_k_d.squeeze(1)
                else:
                    # 对于多个prompts，需要平均
                    feats_b_d = feats_b_k_d.mean(dim=1)
                    # 重要：不要再次归一化！HuggingCLIPLanguageBackbone已经归一化过了
            return feats_b_d

        return encode_groups

    def _build_conch_encoder(self, model_name=None):
        """构建Conch编码器（病理学专用）

        Conch是专门为病理学图像设计的视觉-语言模型，在医学细胞识别任务上
        比通用CLIP有更好的性能。

        注意：
        - 需要HuggingFace token
        - 需要安装: pip install conch-fork
        - 输出维度: 512（与CLIP相同）
        """
        if model_name is None:
            model_name = 'conch_ViT-B-16'

        # 检查环境变量中的HF_TOKEN
        import os
        hf_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
        if hf_token is None:
            raise ValueError(
                "Conch编码器需要HuggingFace token。请设置环境变量:\n"
                "  export HF_TOKEN='your_token_here'\n"
                "或在命令行传入 --hf-token 参数"
            )

        from yolo_world.models.backbones.mm_backbone import ConchLanguageBackbone

        print(f"正在加载Conch模型（首次使用会下载模型，请耐心等待）...")
        enc = ConchLanguageBackbone(
            model_name=model_name,
            hf_auth_token=hf_token,
            frozen_modules=["all"],
            embed_dims=512,
            max_length=77
        )
        enc.to(self.device)
        enc.eval()

        print("✓ Conch模型加载成功！")
        print("  - 模型: 病理学专用文本编码器")
        print("  - 输出维度: 512")
        print("  - 优势: 理解医学术语，适合细胞分类")

        def encode_groups(text_groups: List[List[str]]) -> torch.Tensor:
            with torch.no_grad():
                # 使用Conch的forward方法，返回归一化的特征
                feats_b_k_d = enc(text_groups).float()  # (B, K, D)
                print(f"feats_b_k_d shape: {feats_b_k_d.shape}")

                # 如果K=1，squeeze掉中间维度
                if feats_b_k_d.shape[1] == 1:
                    feats_b_d = feats_b_k_d.squeeze(1)
                else:
                    # 对于多个prompts，需要平均
                    feats_b_d = feats_b_k_d.mean(dim=1)
                    # Conch已经在内部进行了归一化
            return feats_b_d

        return encode_groups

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


    def extract_features(self, texts, batch_size=32) -> torch.Tensor:
        """
        clip/conch 分支：texts 传 List[List[str]]（每类一组prompts）
        其他分支：保持原来的 List[str] 平铺方式
        """
        all_embeddings = []

        if self.encoder_type in ['clip', 'conch']:
            groups = texts  # 这里应是 List[List[str]]
            for batch in _iter_batches(groups, batch_size):
                batch = _pad_groups_to_equal_K(batch)  # 同一batch内K对齐
                emb = self.encoder(batch)              # (B, D)
                all_embeddings.append(emb.cpu())
            return torch.cat(all_embeddings, dim=0)

        else:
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
    parser = argparse.ArgumentParser(description='统一的文本特征提取工具（按类分组、多模板均值）')
    parser.add_argument('--text-path', type=str, default='data/texts/24_classes_name.json',
                        help='类别文本JSON文件路径；格式：List[List[str]]，外层每类、内层该类的同义词/别名')
    parser.add_argument('--output', type=str, default='test/24_classes_name.pth',
                        help='输出特征文件路径（.pth，字典：{主名称: 向量}）')
    parser.add_argument('--encoder', type=str, default='clip',
                        choices=['clip', 'conch', 'llama', 'qwen', 'bert', 'sentence-transformer'],
                        help='编码器类型（clip/conch 支持多模板分组；其他编码器按平铺处理）')
    parser.add_argument('--model-name', type=str, default=None,
                        help='具体的模型名称或路径（如不指定则使用编码器默认值）')
    parser.add_argument('--hf-token', type=str, default=None,
                        help='HuggingFace token（Conch编码器必需）')
    parser.add_argument('--prompt-format', type=str,
                        default='{}',
                        help='多模板用 | 分隔，例如："{}|a photo of {}|a microscopic image of {}"')
    parser.add_argument('--device', type=str, default='cuda:0', help='单GPU时的计算设备')
    parser.add_argument('--target-dim', type=int, default=512, help='目标特征维度（建议与模型一致，如 CLIP ViT-B/32 为 512）')
    parser.add_argument('--batch-size', type=int, default=64, help='批处理大小（按类分组后的 batch size）')
    parser.add_argument('--multi-gpu', default=False, action='store_true',
                        help='使用多GPU并行（会忽略 --device 参数；按类分组切片到各GPU）')
    parser.add_argument('--gpu-ids', type=str, default='0,1,2,3,4,5,6,7',
                        help='多GPU时的GPU ID列表，逗号分隔')
    parser.add_argument('--map-synonyms', default=True, action='store_true',
                        help='是否将每类的同义词/别名也映射到同一向量（与主名称共享向量）')
    parser.add_argument('--allow-dim-adjust', default=False, action='store_true',
                        help='仅在万不得已时允许维度投影（不推荐，默认禁用）')
    parser.add_argument('--unified-negative', default=False, action='store_true',
                        help='统一所有negative类别的特征（使用"normal"编码）')
    args = parser.parse_args()

    # 根据encoder类型设置model_name的默认值
    if args.model_name is None:
        encoder_defaults = {
            'clip': 'openai/clip-vit-base-patch32',
            'conch': 'conch_ViT-B-16',
            'llama': 'meta-llama/Llama-2-7b-hf',
            'qwen': 'Qwen/Qwen2-0.5B',
            'bert': 'bert-base-uncased',
            'sentence-transformer': 'sentence-transformers/all-MiniLM-L6-v2'
        }
        args.model_name = encoder_defaults.get(args.encoder, 'openai/clip-vit-base-patch32')
        print(f"使用编码器默认模型: {args.model_name}")

    print(f"\n=== 使用 {args.encoder.upper()} 编码器提取文本特征 ===")

    # 设置Conch所需的环境变量
    if args.encoder == 'conch':
        import os
        if args.hf_token:
            os.environ['HF_TOKEN'] = args.hf_token
            print(f"✓ 使用提供的HuggingFace token")
        elif not os.environ.get('HF_TOKEN') and not os.environ.get('HUGGING_FACE_HUB_TOKEN'):
            print("❌ Conch编码器需要HuggingFace token!")
            print("请通过以下方式之一提供token:")
            print("  1. 命令行参数: --hf-token 'your_token'")
            print("  2. 环境变量: export HF_TOKEN='your_token'")
            print("\n获取token:")
            print("  - 访问 https://huggingface.co/MahmoodLab/CONCH")
            print("  - 同意使用条款")
            print("  - 在 https://huggingface.co/settings/tokens 创建token")
            return

    # 1) 设备/多卡检查
    if args.multi_gpu:
        if torch.cuda.device_count() < 2:
            print("⚠️  系统只有1个GPU，自动切到单GPU模式")
            args.multi_gpu = False
        else:
            gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',') if x.strip()]
            available_gpus = min(len(gpu_ids), torch.cuda.device_count())
            gpu_ids = gpu_ids[:available_gpus]
            print(f"🚀 多GPU模式: 使用GPU {gpu_ids}")
    else:
        print(f"🔧 单GPU模式: 使用设备 {args.device}")

    # 2) 加载类别文本（每类一个列表）
    with open(args.text_path, 'r', encoding='utf-8') as f:
        class_texts = json.load(f)   # List[List[str]]
    assert isinstance(class_texts, list) and all(isinstance(x, list) for x in class_texts), \
        "text-path 文件格式应为 List[List[str]]：外层为类，内层为同义词/别名"
    num_classes = len(class_texts)
    print(f"\n加载了 {num_classes} 个类别")

    # 定义negative类别映射（如果启用--unified-negative）
    NEGATIVE_CLASS_MAPPING = {
        "normal": "normal",
        "Thyroid gland-Negative samples": "normal",
        "Urine-NILM": "normal",
        "Serous effusion-Negative samples": "normal",
        "respiratory tract-Negative samples": "normal"
    }

    if args.unified_negative:
        print("\n🔄 启用统一negative特征模式")
        print("   所有negative类别将使用'normal'编码，保证与训练时语义一致")
        negative_in_data = [cls[0] for cls in class_texts if cls[0] in NEGATIVE_CLASS_MAPPING]
        if negative_in_data:
            print(f"   发现negative类别: {negative_in_data}")
            print(f"   → 统一使用文本: 'normal'")

    # 3) 组装 prompt 分组（同义词 × 多模板）
    templates = [t.strip() for t in args.prompt_format.split('|') if t.strip()]
    if len(templates) == 0:
        templates = ['{}']
    groups = []
    for texts_per_class in class_texts:
        prompts = []
        class_name = texts_per_class[0]  # 主类别名

        # 检查是否是negative类别，如果是且启用统一模式，则使用"normal"
        if args.unified_negative and class_name in NEGATIVE_CLASS_MAPPING:
            unified_text = NEGATIVE_CLASS_MAPPING[class_name]
            for tpl in templates:
                try:
                    prompts.append(tpl.format(unified_text))
                except Exception:
                    prompts.append(tpl.replace("{}", str(unified_text)))
        else:
            # 非negative类别，正常处理
            for raw in texts_per_class:
                for tpl in templates:
                    try:
                        prompts.append(tpl.format(raw))
                    except Exception:
                        # 非法花括号等情况兜底
                        prompts.append(tpl.replace("{}", str(raw)))

        if len(prompts) == 0:
            prompts = ['']  # 极端兜底
        groups.append(prompts)
    avg_k = sum(len(g) for g in groups) / max(1, len(groups))
    print(f"为每类构造 prompts：平均每类 {avg_k:.2f} 条")

    # 4) 提取特征（clip 按组；其他编码器按平铺）
    if args.multi_gpu and torch.cuda.device_count() > 1:
        print(f"\n使用多GPU提取特征（按类分组切片到各GPU）...")
        gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(',') if x.strip()]
        available_gpus = min(len(gpu_ids), torch.cuda.device_count())
        gpu_ids = gpu_ids[:available_gpus]
        print(f"使用GPU: {gpu_ids}")

        # 切片：按类分组均匀切到各 GPU
        per = (len(groups) + len(gpu_ids) - 1) // len(gpu_ids)
        chunks = [groups[i*per:(i+1)*per] for i in range(len(gpu_ids))]

        import torch.multiprocessing as mp
        try:
            mp.set_start_method('spawn')
        except RuntimeError:
            pass

        import tempfile
        temp_dir = tempfile.mkdtemp()
        processes = []
        used = []  # 记录真正启动了进程的 GPU

        # 只为非空切片创建进程
        for (gpu_id, grp_chunk) in zip(gpu_ids, chunks):
            if len(grp_chunk) == 0:
                print(f"  GPU{gpu_id}: 无任务，跳过")
                continue
            print(f"  GPU{gpu_id}: 处理 {len(grp_chunk)} 个类别")
            p = mp.Process(
                target=extract_on_gpu_worker,
                args=(gpu_id, grp_chunk, args.encoder, args.model_name, args.batch_size, temp_dir)
            )
            p.start()
            processes.append(p)
            used.append(gpu_id)

        # 等待所有子进程结束
        for p in processes:
            p.join()

        # 收集结果（只看真正使用的 GPU）
        embeddings_list = []
        for gpu_id in used:
            error_file = os.path.join(temp_dir, f'gpu_{gpu_id}_error.txt')
            if os.path.exists(error_file):
                with open(error_file, 'r') as f:
                    error_msg = f.read()
                raise RuntimeError(f"GPU {gpu_id}: {error_msg}")

            temp_file = os.path.join(temp_dir, f'gpu_{gpu_id}_embeddings.pth')
            if os.path.exists(temp_file):
                emb = torch.load(temp_file, map_location='cpu')
                embeddings_list.append(emb)
            else:
                print(f"  GPU{gpu_id}: 未找到结果文件，跳过")

        import shutil
        shutil.rmtree(temp_dir)

        if len(embeddings_list) == 0:
            raise RuntimeError("多GPU流程未得到任何子结果，请检查切片逻辑。")

        embeddings = torch.cat(embeddings_list, dim=0)
        print(f"多GPU提取完成，合并了 {len(embeddings_list)} 份结果")


    else:
        print(f"\n开始提取特征（批大小: {args.batch_size}）...")
        extractor = TextFeatureExtractor(
            encoder_type=args.encoder,
            model_name=args.model_name,
            device=args.device
        )
        print(f"模型: {args.model_name or '默认'}")

        # clip/conch：传分组；其他编码器：平铺
        inputs_for_extractor = groups if args.encoder in ['clip', 'conch'] else [t for g in groups for t in g]
        embeddings = extractor.extract_features(inputs_for_extractor, args.batch_size)

        # 如果是非 clip/conch，并且做了平铺，需要在这里做"每类聚合均值"
        if args.encoder not in ['clip', 'conch']:
            # 计算每类有多少条文本（同义词 × 模板）
            counts = [len(g) for g in groups]
            cum = [0]
            for c in counts:
                cum.append(cum[-1] + c)
            per_class = []
            for i in range(num_classes):
                s, e = cum[i], cum[i+1]
                vec = embeddings[s:e].mean(dim=0, keepdim=True)  # (1, D)
                per_class.append(vec)
            embeddings = torch.cat(per_class, dim=0)  # (num_classes, D)

    # 5) 维度检查（默认不做投影；必要时可 --allow-dim-adjust）  这里按道理是不准进行投影的 会影响性能
    if embeddings.shape[1] != args.target_dim:
        if not args.allow_dim_adjust:
            raise ValueError(
                f"❌ 特征维度不匹配：当前 {embeddings.shape[1]}，目标 {args.target_dim}。\n"
                f"请改用输出维度与目标一致的文本模型（如 openai/clip-vit-base-patch32 -> 512），"
                f"或显式添加 --allow-dim-adjust 才允许投影（不推荐）。"
            )
        print(f"⚠️ 允许维度投影：{embeddings.shape[1]} → {args.target_dim}")
        temp_extractor = TextFeatureExtractor(
            encoder_type=args.encoder,
            model_name=args.model_name,
            device='cpu'
        )
        embeddings = temp_extractor.adjust_dimension(embeddings, args.target_dim)


    # 6) 构建特征字典（主名称作为键；可选地把同义词也映射到同向量）
    text_embed_dict = {}
    for idx, texts_per_class in enumerate(class_texts):
        main_name = texts_per_class[0]
        vec = embeddings[idx]
        text_embed_dict[main_name] = vec
        if args.map_synonyms and len(texts_per_class) > 1:
            for alias in texts_per_class[1:]:
                text_embed_dict[alias] = vec

    # 7) 保存
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    torch.save(text_embed_dict, args.output)
    print(f"\n✓ 保存了 {len(text_embed_dict)} 个特征到: {args.output}")
    print(f"✓ 类别数（去重主名称）: {num_classes}")
    print(f"✓ 特征维度: {embeddings.shape[1]}")

    # 8) 验证若干条（范数应≈1.0）
    print("\n验证特征（示例3条）...")
    sample_keys = list(dict.fromkeys([class_texts[i][0] for i in range(num_classes)]))[:3]
    for key in sample_keys:
        feat = text_embed_dict[key]
        print(f"  '{key}': 形状={tuple(feat.shape)}, 范数={float(feat.norm()):.3f}")

if __name__ == '__main__':
    main()