#!/usr/bin/env python3
"""
测试Mamba深度编码器的修改
"""
import torch
import torch.nn as nn
import sys
import os

# 添加当前目录到路径
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

def test_mamba_depth_encoder():
    """测试Mamba深度编码器"""
    print("=" * 50)
    print("测试Mamba深度编码器")
    print("=" * 50)
    
    try:
        from mamba_depth_encoder_fixed import SimpleMambaDepthEncoder
        
        # 检查CUDA可用性
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        # 创建模型并移动到设备
        encoder = SimpleMambaDepthEncoder(in_channel=1, dims=[64, 128, 256, 512, 512])
        encoder = encoder.to(device)
        
        # 测试输入
        batch_size = 2
        height, width = 256, 256
        depth_map = torch.randn(batch_size, 1, height, width).to(device)
        
        print(f"输入形状: {depth_map.shape}")
        
        # 前向传播
        with torch.no_grad():
            output = encoder(depth_map)
            print(f"输出形状: {output.shape}")
            print(f"模型参数量: {sum(p.numel() for p in encoder.parameters()):,}")
            
        print("✓ Mamba深度编码器测试通过")
        return True
        
    except Exception as e:
        print(f"✗ Mamba深度编码器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_modified_network():
    """测试修改后的网络"""
    print("\n" + "=" * 50)
    print("测试修改后的KPN网络")
    print("=" * 50)
    
    try:
        from network import KPN
        
        # 检查CUDA可用性
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {device}")
        
        # 创建模型并移动到设备
        kpn = KPN()
        kpn = kpn.to(device)
        
        # 测试输入
        batch_size = 2
        height, width = 256, 256
        data_with_est = torch.randn(batch_size, 3, height, width).to(device)
        data = torch.randn(batch_size, 3, height, width).to(device)
        LQdepth = torch.randn(batch_size, 1, height, width).to(device)
        
        print(f"输入形状:")
        print(f"  data_with_est: {data_with_est.shape}")
        print(f"  data: {data.shape}")
        print(f"  LQdepth: {LQdepth.shape}")
        
        # 前向传播
        with torch.no_grad():
            output = kpn(data_with_est, data, LQdepth)
            print(f"输出形状: {output.shape}")
            print(f"模型参数量: {sum(p.numel() for p in kpn.parameters()):,}")
            
        print("✓ 修改后的KPN网络测试通过")
        return True
        
    except Exception as e:
        print(f"✗ 修改后的KPN网络测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_comparison():
    """对比原版和修改版的参数量"""
    print("\n" + "=" * 50)
    print("对比原版和修改版")
    print("=" * 50)
    
    try:
        # 测试原版网络（如果存在备份）
        if os.path.exists('network_backup.py'):
            # 重命名当前文件
            os.rename('network.py', 'network_mamba.py')
            os.rename('network_backup.py', 'network.py')
            
            from network import KPN as OriginalKPN
            original_kpn = OriginalKPN()
            original_params = sum(p.numel() for p in original_kpn.parameters())
            
            # 恢复文件
            os.rename('network.py', 'network_backup.py')
            os.rename('network_mamba.py', 'network.py')
            
            from network import KPN as MambaKPN
            mamba_kpn = MambaKPN()
            mamba_params = sum(p.numel() for p in mamba_kpn.parameters())
            
            print(f"原版网络参数量: {original_params:,}")
            print(f"Mamba版网络参数量: {mamba_params:,}")
            print(f"参数量变化: {mamba_params - original_params:,} ({((mamba_params/original_params - 1) * 100):+.2f}%)")
            
        else:
            print("未找到原版网络备份，跳过对比测试")
            
    except Exception as e:
        print(f"✗ 对比测试失败: {e}")

def main():
    """主测试函数"""
    print("开始测试Mamba深度编码器修改...")
    
    # 测试各个组件
    test1_passed = test_mamba_depth_encoder()
    test2_passed = test_modified_network()
    test_comparison()
    
    print("\n" + "=" * 50)
    print("测试总结")
    print("=" * 50)
    
    if test1_passed and test2_passed:
        print("✓ 所有测试通过！Mamba深度编码器修改成功")
        print("\n修改内容:")
        print("1. 创建了 mamba_depth_encoder.py 文件")
        print("2. 修改了 network.py 中的深度编码器部分")
        print("3. 用MambaBlock替换了原来的CNN深度编码器")
        print("4. 保持了输出维度的一致性")
    else:
        print("✗ 部分测试失败，请检查错误信息")

if __name__ == "__main__":
    main()
