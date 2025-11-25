#!/usr/bin/env python3
"""
重新精确计算Mamba深度编码器与原始CNN深度编码器的计算量对比
使用更准确的Mamba计算量估算方法
"""

import torch
import torch.nn as nn
import sys
import os

# 添加路径
sys.path.append('/data/skc/projects/dehaze_hxy_WDmamba/dehaze_hxy_merge_depth_generator')
sys.path.append('/data/skc/projects/dehaze_hxy_WDmamba/dehaze_hxy_v0')

def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def count_flops_conv2d(input_shape, conv_layer):
    """计算Conv2d的FLOPs"""
    batch_size, in_channels, height, width = input_shape
    out_channels = conv_layer.out_channels
    kernel_size = conv_layer.kernel_size[0] if isinstance(conv_layer.kernel_size, tuple) else conv_layer.kernel_size
    stride = conv_layer.stride[0] if isinstance(conv_layer.stride, tuple) else conv_layer.stride
    padding = conv_layer.padding[0] if isinstance(conv_layer.padding, tuple) else conv_layer.padding
    
    # 输出特征图尺寸
    out_height = (height + 2 * padding - kernel_size) // stride + 1
    out_width = (width + 2 * padding - kernel_size) // stride + 1
    
    # FLOPs = batch_size * out_height * out_width * out_channels * in_channels * kernel_size * kernel_size
    flops = batch_size * out_height * out_width * out_channels * in_channels * kernel_size * kernel_size
    
    return flops, (batch_size, out_channels, out_height, out_width)

def count_flops_basic(input_shape, basic_layer):
    """计算Basic层的FLOPs"""
    total_flops = 0
    current_shape = input_shape
    
    # Basic层包含3个3x3卷积
    for conv in basic_layer.conv1:
        if isinstance(conv, nn.Conv2d):
            flops, current_shape = count_flops_conv2d(current_shape, conv)
            total_flops += flops
    
    return total_flops, current_shape

def count_flops_mamba_block_precise(input_shape, mamba_block):
    """更精确的MambaBlock FLOPs计算"""
    batch_size, channels, height, width = input_shape
    
    # MambaBlock的主要计算组件：
    # 1. 输入投影 (in_proj): channels -> 2*channels
    # 2. 输出投影 (out_proj): channels -> channels  
    # 3. SSM计算: 序列长度 * channels * channels
    # 4. 激活函数和归一化
    
    # 1. 输入投影FLOPs
    in_proj_flops = batch_size * height * width * channels * (2 * channels)
    
    # 2. SSM计算FLOPs (这是主要部分)
    # SSM需要处理序列，序列长度为 height * width
    seq_len = height * width
    # SSM的复杂度约为 O(seq_len * channels^2)
    ssm_flops = batch_size * seq_len * channels * channels
    
    # 3. 输出投影FLOPs
    out_proj_flops = batch_size * height * width * channels * channels
    
    # 4. 其他操作 (激活函数、归一化等)
    other_flops = batch_size * height * width * channels * 10  # 估算
    
    total_flops = in_proj_flops + ssm_flops + out_proj_flops + other_flops
    
    return total_flops, input_shape

def count_flops_mamba_depth_block_precise(input_shape, mamba_depth_block):
    """更精确的MambaDepthBlock FLOPs计算"""
    total_flops = 0
    current_shape = input_shape
    
    # 1. 投影层FLOPs
    if hasattr(mamba_depth_block.proj, 'weight'):  # 如果是Conv2d
        flops, current_shape = count_flops_conv2d(current_shape, mamba_depth_block.proj)
        total_flops += flops
    
    # 2. MambaBlock FLOPs (使用更精确的计算)
    flops, _ = count_flops_mamba_block_precise(current_shape, mamba_depth_block.mamba_block)
    total_flops += flops
    
    return total_flops, current_shape

def analyze_cnn_depth_encoder():
    """分析原始CNN深度编码器"""
    print("=" * 60)
    print("原始CNN深度编码器分析")
    print("=" * 60)
    
    # 模拟Basic层
    class Basic(nn.Module):
        def __init__(self, in_ch, out_ch, channel_att=False, spatial_att=False):
            super(Basic, self).__init__()
            self.conv1 = nn.Sequential(
                nn.Conv2d(in_channels=in_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1),
                nn.ReLU(),
                nn.Conv2d(in_channels=out_ch, out_channels=out_ch, kernel_size=3, stride=1, padding=1),
                nn.ReLU()
            )
    
    # 创建CNN深度编码器
    cnn_encoder = nn.ModuleDict({
        'dconv1': Basic(1, 64),
        'dconv2': Basic(64, 128),
        'dconv3': Basic(128, 256),
        'dconv4': Basic(256, 512),
        'dconv5': Basic(512, 512),
    })
    
    # 计算参数量
    cnn_params = count_parameters(cnn_encoder)
    print(f"CNN深度编码器参数量: {cnn_params:,}")
    
    # 计算FLOPs (假设输入为 [1, 1, 256, 256])
    input_shape = (1, 1, 256, 256)
    total_flops = 0
    current_shape = input_shape
    
    print(f"\n输入形状: {input_shape}")
    
    layers = ['dconv1', 'dconv2', 'dconv3', 'dconv4', 'dconv5']
    for i, layer_name in enumerate(layers):
        layer = cnn_encoder[layer_name]
        flops, current_shape = count_flops_basic(current_shape, layer)
        total_flops += flops
        
        # 下采样 (除了最后一层)
        if i < len(layers) - 1:
            # 模拟avg_pool2d(2, 2)
            current_shape = (current_shape[0], current_shape[1], current_shape[2]//2, current_shape[3]//2)
        
        print(f"{layer_name}: {flops:,} FLOPs, 输出形状: {current_shape}")
    
    print(f"\nCNN深度编码器总FLOPs: {total_flops:,}")
    print(f"CNN深度编码器总FLOPs: {total_flops/1e9:.2f} GFLOPs")
    
    return cnn_params, total_flops

def analyze_mamba_depth_encoder():
    """分析Mamba深度编码器"""
    print("\n" + "=" * 60)
    print("Mamba深度编码器分析 (精确计算)")
    print("=" * 60)
    
    # 导入Mamba组件
    try:
        from mamba_depth_encoder import MambaDepthEncoder, MambaDepthBlock
        print("成功导入Mamba深度编码器")
    except ImportError as e:
        print(f"导入失败: {e}")
        return None, None
    
    # 创建Mamba深度编码器
    mamba_encoder = MambaDepthEncoder(in_channel=1, dims=[64, 128, 256, 512, 512])
    
    # 计算参数量
    mamba_params = count_parameters(mamba_encoder)
    print(f"Mamba深度编码器参数量: {mamba_params:,}")
    
    # 计算FLOPs (假设输入为 [1, 1, 256, 256])
    input_shape = (1, 1, 256, 256)
    total_flops = 0
    current_shape = input_shape
    
    print(f"\n输入形状: {input_shape}")
    
    # 1. 初始卷积层FLOPs
    initial_flops = 0
    for conv in mamba_encoder.initial_conv:
        if isinstance(conv, nn.Conv2d):
            flops, current_shape = count_flops_conv2d(current_shape, conv)
            initial_flops += flops
    total_flops += initial_flops
    print(f"初始卷积层: {initial_flops:,} FLOPs, 输出形状: {current_shape}")
    
    # 2. Mamba编码层FLOPs (使用精确计算)
    for i, (mamba_layer, downsample) in enumerate(zip(mamba_encoder.mamba_layers, mamba_encoder.downsample_layers)):
        # Mamba层FLOPs (精确计算)
        flops, _ = count_flops_mamba_depth_block_precise(current_shape, mamba_layer)
        total_flops += flops
        print(f"Mamba层{i+1}: {flops:,} FLOPs, 输出形状: {current_shape}")
        
        # 下采样FLOPs (除了最后一层)
        if i < len(mamba_encoder.downsample_layers) - 1:
            downsample_flops, current_shape = count_flops_conv2d(current_shape, downsample)
            total_flops += downsample_flops
            print(f"下采样层{i+1}: {downsample_flops:,} FLOPs, 输出形状: {current_shape}")
    
    print(f"\nMamba深度编码器总FLOPs: {total_flops:,}")
    print(f"Mamba深度编码器总FLOPs: {total_flops/1e9:.2f} GFLOPs")
    
    return mamba_params, total_flops

def main():
    """主函数"""
    print("深度编码器计算量对比分析 (精确计算)")
    print("=" * 60)
    
    # 分析CNN深度编码器
    cnn_params, cnn_flops = analyze_cnn_depth_encoder()
    
    # 分析Mamba深度编码器
    mamba_params, mamba_flops = analyze_mamba_depth_encoder()
    
    if mamba_params is not None and mamba_flops is not None:
        print("\n" + "=" * 60)
        print("对比分析结果 (精确计算)")
        print("=" * 60)
        
        # 参数量对比
        param_ratio = mamba_params / cnn_params
        param_change = (mamba_params - cnn_params) / cnn_params * 100
        
        print(f"参数量对比:")
        print(f"  CNN深度编码器: {cnn_params:,} 参数")
        print(f"  Mamba深度编码器: {mamba_params:,} 参数")
        print(f"  参数量变化: {param_change:+.1f}%")
        print(f"  参数量比例: {param_ratio:.2f}x")
        
        # FLOPs对比
        flops_ratio = mamba_flops / cnn_flops
        flops_change = (mamba_flops - cnn_flops) / cnn_flops * 100
        
        print(f"\n计算量对比:")
        print(f"  CNN深度编码器: {cnn_flops/1e9:.2f} GFLOPs")
        print(f"  Mamba深度编码器: {mamba_flops/1e9:.2f} GFLOPs")
        print(f"  计算量变化: {flops_change:+.1f}%")
        print(f"  计算量比例: {flops_ratio:.2f}x")
        
        # 效率分析
        print(f"\n效率分析:")
        print(f"  每参数FLOPs (CNN): {cnn_flops/cnn_params:.1f}")
        print(f"  每参数FLOPs (Mamba): {mamba_flops/mamba_params:.1f}")
        print(f"  效率比例: {(mamba_flops/mamba_params)/(cnn_flops/cnn_params):.2f}x")
        
        # 表格形式输出
        print(f"\n" + "=" * 60)
        print("表格形式对比")
        print("=" * 60)
        print(f"| 模型类型 | FLOPS(10^9) | PARAMS(10^6) |")
        print(f"|----------|-------------|--------------|")
        print(f"| CNN深度编码器 | {cnn_flops/1e9:.2f} | {cnn_params/1e6:.2f} |")
        print(f"| Mamba深度编码器 | {mamba_flops/1e9:.2f} | {mamba_params/1e6:.2f} |")
        print(f"| 变化 | {flops_change:+.1f}% | {param_change:+.1f}% |")
        print(f"| 比例 | {flops_ratio:.2f}x | {param_ratio:.2f}x |")

if __name__ == "__main__":
    main()

