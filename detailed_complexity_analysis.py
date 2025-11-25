#!/usr/bin/env python3
"""
详细分析dehaze_hxy_merge_depth_generator和dehaze_hxy_v0中深度图编码的计算复杂度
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

def analyze_dehaze_hxy_v0_depth_encoder():
    """分析dehaze_hxy_v0中的CNN深度编码器"""
    print("=" * 80)
    print("dehaze_hxy_v0 CNN深度编码器分析")
    print("=" * 80)
    
    # 模拟Basic层（与dehaze_hxy_v0中的实现一致）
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
    
    # 创建dehaze_hxy_v0的深度编码器
    v0_depth_encoder = nn.ModuleDict({
        'dconv1': Basic(3, 64),  # 注意：v0中使用3通道输入
        'dconv2': Basic(64, 128),
        'dconv3': Basic(128, 256),
        'dconv4': Basic(256, 512),
        'dconv5': Basic(512, 512),
    })
    
    # 计算参数量
    v0_params = count_parameters(v0_depth_encoder)
    print(f"dehaze_hxy_v0深度编码器参数量: {v0_params:,}")
    
    # 计算FLOPs (假设输入为 [1, 3, 256, 256])
    input_shape = (1, 3, 256, 256)
    total_flops = 0
    current_shape = input_shape
    
    print(f"\n输入形状: {input_shape}")
    
    layers = ['dconv1', 'dconv2', 'dconv3', 'dconv4', 'dconv5']
    for i, layer_name in enumerate(layers):
        layer = v0_depth_encoder[layer_name]
        flops, current_shape = count_flops_basic(current_shape, layer)
        total_flops += flops
        
        # 下采样 (除了最后一层)
        if i < len(layers) - 1:
            # 模拟avg_pool2d(2, 2)
            current_shape = (current_shape[0], current_shape[1], current_shape[2]//2, current_shape[3]//2)
        
        print(f"{layer_name}: {flops:,} FLOPs, 输出形状: {current_shape}")
    
    print(f"\ndehaze_hxy_v0深度编码器总FLOPs: {total_flops:,}")
    print(f"dehaze_hxy_v0深度编码器总FLOPs: {total_flops/1e9:.2f} GFLOPs")
    
    return v0_params, total_flops

def analyze_dehaze_hxy_merge_depth_encoder():
    """分析dehaze_hxy_merge_depth_generator中的Mamba深度编码器"""
    print("\n" + "=" * 80)
    print("dehaze_hxy_merge_depth_generator Mamba深度编码器分析")
    print("=" * 80)
    
    # 导入Mamba组件
    try:
        from mamba_depth_encoder import MambaDepthEncoder, MambaDepthBlock
        print("成功导入Mamba深度编码器")
    except ImportError as e:
        print(f"导入失败: {e}")
        return None, None
    
    # 创建Mamba深度编码器
    merge_depth_encoder = MambaDepthEncoder(in_channel=3, dims=[64, 128, 256, 512, 512])
    
    # 计算参数量
    merge_params = count_parameters(merge_depth_encoder)
    print(f"dehaze_hxy_merge_depth_generator深度编码器参数量: {merge_params:,}")
    
    # 计算FLOPs (假设输入为 [1, 3, 256, 256])
    input_shape = (1, 3, 256, 256)
    total_flops = 0
    current_shape = input_shape
    
    print(f"\n输入形状: {input_shape}")
    
    # 1. 初始卷积层FLOPs
    initial_flops = 0
    for conv in merge_depth_encoder.initial_conv:
        if isinstance(conv, nn.Conv2d):
            flops, current_shape = count_flops_conv2d(current_shape, conv)
            initial_flops += flops
    total_flops += initial_flops
    print(f"初始卷积层: {initial_flops:,} FLOPs, 输出形状: {current_shape}")
    
    # 2. Mamba编码层FLOPs
    for i, (mamba_layer, downsample) in enumerate(zip(merge_depth_encoder.mamba_layers, merge_depth_encoder.downsample_layers)):
        # Mamba层FLOPs（简化估算）
        batch_size, channels, height, width = current_shape
        conv_flops = batch_size * height * width * channels * channels * 3 * 3
        mamba_flops = conv_flops * 2.5  # 估算系数
        total_flops += mamba_flops
        print(f"Mamba层{i+1}: {mamba_flops:,} FLOPs, 输出形状: {current_shape}")
        
        # 下采样FLOPs (除了最后一层)
        if i < len(merge_depth_encoder.downsample_layers) - 1:
            downsample_flops, current_shape = count_flops_conv2d(current_shape, downsample)
            total_flops += downsample_flops
            print(f"下采样层{i+1}: {downsample_flops:,} FLOPs, 输出形状: {current_shape}")
    
    print(f"\ndehaze_hxy_merge_depth_generator深度编码器总FLOPs: {total_flops:,}")
    print(f"dehaze_hxy_merge_depth_generator深度编码器总FLOPs: {total_flops/1e9:.2f} GFLOPs")
    
    return merge_params, total_flops

def main():
    """主函数"""
    print("深度图编码器计算复杂度详细对比分析")
    print("=" * 80)
    
    # 分析dehaze_hxy_v0的CNN深度编码器
    v0_params, v0_flops = analyze_dehaze_hxy_v0_depth_encoder()
    
    # 分析dehaze_hxy_merge_depth_generator的Mamba深度编码器
    merge_params, merge_flops = analyze_dehaze_hxy_merge_depth_encoder()
    
    if merge_params is not None and merge_flops is not None:
        print("\n" + "=" * 80)
        print("详细对比分析结果")
        print("=" * 80)
        
        # 参数量对比
        param_ratio = merge_params / v0_params
        param_change = (merge_params - v0_params) / v0_params * 100
        
        print(f"参数量对比:")
        print(f"  dehaze_hxy_v0 (CNN): {v0_params:,} 参数")
        print(f"  dehaze_hxy_merge_depth_generator (Mamba): {merge_params:,} 参数")
        print(f"  参数量变化: {param_change:+.1f}%")
        print(f"  参数量比例: {param_ratio:.2f}x")
        
        # FLOPs对比
        flops_ratio = merge_flops / v0_flops
        flops_change = (merge_flops - v0_flops) / v0_flops * 100
        
        print(f"\n计算量对比:")
        print(f"  dehaze_hxy_v0 (CNN): {v0_flops/1e9:.2f} GFLOPs")
        print(f"  dehaze_hxy_merge_depth_generator (Mamba): {merge_flops/1e9:.2f} GFLOPs")
        print(f"  计算量变化: {flops_change:+.1f}%")
        print(f"  计算量比例: {flops_ratio:.2f}x")
        
        # 效率分析
        print(f"\n效率分析:")
        print(f"  每参数FLOPs (CNN): {v0_flops/v0_params:.1f}")
        print(f"  每参数FLOPs (Mamba): {merge_flops/merge_params:.1f}")
        print(f"  效率比例: {(merge_flops/merge_params)/(v0_flops/v0_params):.2f}x")
        
        # 内存使用估算
        print(f"\n内存使用估算 (假设FP32):")
        v0_memory = v0_params * 4 / 1024 / 1024  # MB
        merge_memory = merge_params * 4 / 1024 / 1024  # MB
        print(f"  dehaze_hxy_v0 (CNN): {v0_memory:.1f} MB")
        print(f"  dehaze_hxy_merge_depth_generator (Mamba): {merge_memory:.1f} MB")
        print(f"  内存变化: {(merge_memory-v0_memory)/v0_memory*100:+.1f}%")

if __name__ == "__main__":
    main()

