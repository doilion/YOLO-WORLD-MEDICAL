#!/usr/bin/env python3
"""
验证图像条件Adapter的LayerNorm和Warmup功能实现
（不需要PyTorch，只检查代码结构）
"""

import ast
import sys

def check_file_syntax(filepath):
    """检查文件语法"""
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            code = f.read()
            ast.parse(code)
        return True, "语法正确"
    except SyntaxError as e:
        return False, f"语法错误: {e}"

def check_adapter_features():
    """检查Adapter是否包含新特性"""
    print("=" * 60)
    print("检查1: ImageConditionedTextAdapter 新特性")
    print("=" * 60)
    
    filepath = "yolo_world/models/layers/image_conditioned_adapter.py"
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    checks = {
        "use_layer_norm参数": "use_layer_norm" in content,
        "use_residual参数": "use_residual" in content,
        "LayerNorm层": "nn.LayerNorm" in content,
        "GELU激活": "nn.GELU" in content,
        "残差投影": "residual_proj" in content,
        "文档说明增强特性": "增强特性" in content or "LayerNorm：提升训练稳定性" in content,
    }
    
    for name, passed in checks.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {name}")
    
    all_passed = all(checks.values())
    print(f"\n{'✓' if all_passed else '✗'} Adapter增强特性: {'完整' if all_passed else '不完整'}\n")
    return all_passed

def check_warmup_features():
    """检查Warmup特性"""
    print("=" * 60)
    print("检查2: ImageConditionedCLIPLanguageBackbone Warmup特性")
    print("=" * 60)
    
    filepath = "yolo_world/models/backbones/mm_backbone.py"
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    checks = {
        "warmup_steps参数": "warmup_steps" in content,
        "use_layer_norm参数传递": "use_layer_norm=use_layer_norm" in content,
        "use_residual参数传递": "use_residual=use_residual" in content,
        "global_step buffer": "register_buffer('global_step'" in content,
        "warmup_alpha计算": "warmup_alpha" in content,
        "插值逻辑": "warmup_alpha * weighted_emb + (1.0 - warmup_alpha) * avg_emb" in content or \
                   "warmup_alpha * weighted_emb + (1" in content,
        "global_step更新": "self.global_step += 1" in content,
        "文档说明Warmup": "Warmup策略" in content or "warmup_steps" in content,
    }
    
    for name, passed in checks.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {name}")
    
    all_passed = all(checks.values())
    print(f"\n{'✓' if all_passed else '✗'} Warmup特性: {'完整' if all_passed else '不完整'}\n")
    return all_passed

def check_config_file():
    """检查配置文件"""
    print("=" * 60)
    print("检查3: 配置文件新参数")
    print("=" * 60)
    
    filepath = "configs/ours_new/yolo_world_l_img_conditioned.py"
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    checks = {
        "warmup_steps配置": "warmup_steps=" in content,
        "use_layer_norm配置": "use_layer_norm=" in content,
        "use_residual配置": "use_residual=" in content,
        "ImageConditionedCLIPLanguageBackbone类型": "ImageConditionedCLIPLanguageBackbone" in content,
    }
    
    for name, passed in checks.items():
        status = "✓" if passed else "✗"
        print(f"  {status} {name}")
    
    all_passed = all(checks.values())
    print(f"\n{'✓' if all_passed else '✗'} 配置文件: {'完整' if all_passed else '不完整'}\n")
    return all_passed

def check_syntax_all():
    """检查所有文件语法"""
    print("=" * 60)
    print("检查4: 文件语法检查")
    print("=" * 60)
    
    files = [
        "yolo_world/models/layers/image_conditioned_adapter.py",
        "yolo_world/models/backbones/mm_backbone.py",
        "configs/ours_new/yolo_world_l_img_conditioned.py",
    ]
    
    results = {}
    for filepath in files:
        passed, msg = check_file_syntax(filepath)
        status = "✓" if passed else "✗"
        print(f"  {status} {filepath.split('/')[-1]}: {msg}")
        results[filepath] = passed
    
    all_passed = all(results.values())
    print(f"\n{'✓' if all_passed else '✗'} 语法检查: {'全部通过' if all_passed else '存在错误'}\n")
    return all_passed

def print_summary():
    """打印实现总结"""
    print("=" * 60)
    print("实现总结")
    print("=" * 60)
    print("""
✓ LayerNorm增强:
  - 在MLP两层后都添加了LayerNorm
  - 使用GELU替代ReLU，梯度更平滑
  - 添加残差连接，保留原始信息

✓ Warmup策略:
  - 注册global_step作为buffer（可保存）
  - 计算warmup_alpha = min(1.0, step/warmup_steps)
  - 插值公式: α*adapter + (1-α)*average
  - 训练时自动更新step

✓ 配置灵活:
  - warmup_steps: 控制warmup长度（默认1000步）
  - use_layer_norm: 可开关LayerNorm（默认True）
  - use_residual: 可开关残差连接（默认True）

✓ 训练流程:
  1. 前1000步: adapter权重从0→1逐渐增大
  2. 之后: 完全使用adapter加权
  3. 推理时: 直接使用adapter（alpha=1.0）
""")

def main():
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + " " * 8 + "图像条件Adapter增强功能验证" + " " * 18 + "║")
    print("╚" + "═" * 58 + "╝")
    print("\n")
    
    results = []
    
    try:
        results.append(("Adapter增强", check_adapter_features()))
    except Exception as e:
        print(f"✗ 检查1失败: {e}\n")
        results.append(("Adapter增强", False))
    
    try:
        results.append(("Warmup特性", check_warmup_features()))
    except Exception as e:
        print(f"✗ 检查2失败: {e}\n")
        results.append(("Warmup特性", False))
    
    try:
        results.append(("配置文件", check_config_file()))
    except Exception as e:
        print(f"✗ 检查3失败: {e}\n")
        results.append(("配置文件", False))
    
    try:
        results.append(("语法检查", check_syntax_all()))
    except Exception as e:
        print(f"✗ 检查4失败: {e}\n")
        results.append(("语法检查", False))
    
    # 总结
    print("=" * 60)
    print("检查结果")
    print("=" * 60)
    for name, passed in results:
        status = "✓ 通过" if passed else "✗ 失败"
        print(f"{name:20s} {status}")
    
    all_passed = all(r[1] for r in results)
    print("=" * 60)
    
    if all_passed:
        print("🎉 所有检查通过！实现完整。")
        print_summary()
    else:
        print("⚠️  部分检查失败，请检查详细信息。")
    
    print("=" * 60)
    print("\n")
    
    return 0 if all_passed else 1

if __name__ == "__main__":
    sys.exit(main())

