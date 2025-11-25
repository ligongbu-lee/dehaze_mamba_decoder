#!/usr/bin/env python3
"""
分析为什么Mamba深度编码器训练时间增加的原因
"""

import torch
import torch.nn as nn
import time
import sys
import os
import psutil

# 添加路径
sys.path.append('/data/skc/projects/dehaze_hxy_WDmamba/dehaze_hxy_merge_depth_generator')
sys.path.append('/data/skc/projects/dehaze_hxy_WDmamba/dehaze_hxy_v0')

def analyze_training_time_factors():
    """分析训练时间增加的可能原因"""
    print("=" * 60)
    print("训练时间增加原因分析")
    print("=" * 60)
    
    print("1. 🔍 可能的原因分析:")
    print("   - 内存访问模式变化")
    print("   - GPU利用率变化") 
    print("   - 数据加载瓶颈")
    print("   - 模型初始化开销")
    print("   - 梯度计算复杂度")
    print("   - 其他网络组件的影响")
    
    print("\n2. 📊 让我们逐一分析:")

def analyze_memory_access():
    """分析内存访问模式"""
    print("\n" + "=" * 40)
    print("内存访问模式分析")
    print("=" * 40)
    
    print("CNN vs Mamba的内存访问差异:")
    print("CNN:")
    print("  - 局部卷积: 连续内存访问")
    print("  - 缓存友好: 3x3卷积核小")
    print("  - 并行度高: 每个位置独立计算")
    
    print("\nMamba:")
    print("  - 序列处理: 需要reshape操作")
    print("  - 全局依赖: 需要处理整个序列")
    print("  - 内存跳跃: 序列化/反序列化开销")
    print("  - 状态传递: SSM需要状态缓存")

def analyze_gpu_utilization():
    """分析GPU利用率"""
    print("\n" + "=" * 40)
    print("GPU利用率分析")
    print("=" * 40)
    
    if torch.cuda.is_available():
        print(f"GPU设备: {torch.cuda.get_device_name()}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # 检查GPU使用情况
        try:
            if torch.cuda.is_available():
                memory_allocated = torch.cuda.memory_allocated() / 1e6
                memory_reserved = torch.cuda.memory_reserved() / 1e6
                print(f"当前GPU内存分配: {memory_allocated:.1f} MB")
                print(f"当前GPU内存保留: {memory_reserved:.1f} MB")
        except:
            print("无法获取GPU使用情况")
    else:
        print("CUDA不可用")

def analyze_data_loading():
    """分析数据加载瓶颈"""
    print("\n" + "=" * 40)
    print("数据加载分析")
    print("=" * 40)
    
    print("可能的数据加载瓶颈:")
    print("1. 深度图预处理:")
    print("   - repeat(3,1,1)操作")
    print("   - cv2.resize操作")
    print("   - 数据类型转换")
    
    print("\n2. 批次大小影响:")
    print("   - train_batch_size=8")
    print("   - 内存占用增加")
    print("   - 数据传输时间增加")

def analyze_model_initialization():
    """分析模型初始化开销"""
    print("\n" + "=" * 40)
    print("模型初始化分析")
    print("=" * 40)
    
    print("Mamba模型初始化开销:")
    print("1. WDmamba组件导入:")
    print("   - 复杂的依赖关系")
    print("   - 状态空间模型初始化")
    print("   - 权重矩阵初始化")
    
    print("\n2. 运行时开销:")
    print("   - einops.rearrange操作")
    print("   - 序列长度计算")
    print("   - 状态缓存分配")

def analyze_gradient_computation():
    """分析梯度计算复杂度"""
    print("\n" + "=" * 40)
    print("梯度计算分析")
    print("=" * 40)
    
    print("Mamba梯度计算特点:")
    print("1. 序列梯度:")
    print("   - 需要反向传播整个序列")
    print("   - 状态空间模型的梯度计算复杂")
    print("   - 内存占用增加")
    
    print("\n2. 全局依赖:")
    print("   - 梯度需要传播到整个序列")
    print("   - 计算图更复杂")
    print("   - 反向传播时间增加")

def analyze_other_network_components():
    """分析其他网络组件的影响"""
    print("\n" + "=" * 40)
    print("其他网络组件分析")
    print("=" * 40)
    
    print("整个网络的影响:")
    print("1. 特征融合:")
    print("   - CNN特征 + Mamba特征")
    print("   - 维度匹配开销")
    print("   - 特征对齐操作")
    
    print("\n2. 网络结构变化:")
    print("   - 从5个dconv变为1个mamba_encoder")
    print("   - 数据流变化")
    print("   - 内存布局变化")

def benchmark_actual_models():
    """实际测试模型性能"""
    print("\n" + "=" * 40)
    print("实际模型性能测试")
    print("=" * 40)
    
    try:
        # 导入模型
        from mamba_depth_encoder import MambaDepthEncoder
        print("成功导入Mamba深度编码器")
        
        # 创建模型
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        mamba_encoder = MambaDepthEncoder(in_channel=1, dims=[64, 128, 256, 512, 512]).to(device)
        
        # 测试输入
        batch_size = 8
        input_tensor = torch.randn(batch_size, 1, 256, 256).to(device)
        
        print(f"测试配置:")
        print(f"  设备: {device}")
        print(f"  批次大小: {batch_size}")
        print(f"  输入形状: {input_tensor.shape}")
        
        # 预热
        for _ in range(5):
            with torch.no_grad():
                _ = mamba_encoder(input_tensor)
        
        # 前向传播测试
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()
        
        for _ in range(20):
            with torch.no_grad():
                output = mamba_encoder(input_tensor)
        
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        forward_time = (time.time() - start_time) / 20
        
        print(f"\n性能测试结果:")
        print(f"  前向传播时间: {forward_time*1000:.2f} ms")
        print(f"  输出形状: {output.shape}")
        
        # 内存使用
        if torch.cuda.is_available():
            memory_used = torch.cuda.max_memory_allocated() / 1e6
            print(f"  峰值GPU内存: {memory_used:.1f} MB")
        
    except Exception as e:
        print(f"测试失败: {e}")

def main():
    """主函数"""
    print("Mamba深度编码器训练时间增加原因分析")
    print("=" * 60)
    
    # 分析各种可能的原因
    analyze_training_time_factors()
    analyze_memory_access()
    analyze_gpu_utilization()
    analyze_data_loading()
    analyze_model_initialization()
    analyze_gradient_computation()
    analyze_other_network_components()
    benchmark_actual_models()
    
    print("\n" + "=" * 60)
    print("总结和建议")
    print("=" * 60)
    
    print("训练时间增加的可能原因:")
    print("1. 🔄 内存访问模式变化:")
    print("   - Mamba需要序列化/反序列化")
    print("   - 全局依赖导致内存跳跃")
    print("   - 缓存命中率降低")
    
    print("\n2. ⚡ GPU利用率变化:")
    print("   - Mamba的并行度可能不如CNN")
    print("   - 状态空间计算不适合GPU并行")
    print("   - 内存带宽成为瓶颈")
    
    print("\n3. 🧠 模型复杂度:")
    print("   - 虽然FLOPs减少，但实际计算更复杂")
    print("   - 梯度计算复杂度增加")
    print("   - 反向传播时间增加")
    
    print("\n4. 🔧 建议优化:")
    print("   - 减少批次大小")
    print("   - 优化内存访问模式")
    print("   - 使用混合精度训练")
    print("   - 考虑使用更高效的Mamba实现")

if __name__ == "__main__":
    main()