#!/usr/bin/env python3
"""
深度图预处理修复脚本，解决NaN/Inf问题
"""

import torch
import numpy as np
from depth_model.infer_depth import RA_Depth_Infer

def safe_depth_normalize(depth_map, min_val=None, max_val=None, eps=1e-6):
    """
    安全的深度图归一化，避免NaN/Inf
    """
    if isinstance(depth_map, torch.Tensor):
        depth_np = depth_map.cpu().numpy()
    else:
        depth_np = depth_map.copy()
    
    # 检查输入
    if np.isnan(depth_np).any() or np.isinf(depth_np).any():
        print("Warning: Input depth map contains NaN or Inf values")
        depth_np = np.nan_to_num(depth_np, nan=0.0, posinf=1.0, neginf=0.0)
    
    # 计算范围
    if min_val is None:
        min_val = np.min(depth_np)
    if max_val is None:
        max_val = np.max(depth_np)
    
    # 避免除零
    depth_range = max_val - min_val
    if depth_range < eps:
        print("Warning: Depth range too small, using uniform values")
        depth_np = np.full_like(depth_np, 0.5)
    else:
        # 归一化到[0,1]
        depth_np = (depth_np - min_val) / depth_range
    
    # 最终检查
    depth_np = np.clip(depth_np, 0.0, 1.0)
    
    if isinstance(depth_map, torch.Tensor):
        return torch.from_numpy(depth_np).to(depth_map.device)
    else:
        return depth_np

def enhanced_depth_infer(depth_infer, img):
    """
    增强的深度图推理，包含数值稳定性检查
    """
    try:
        # 原始推理
        depth_map = depth_infer.infer(img)
        
        # 安全归一化
        depth_map = safe_depth_normalize(depth_map)
        
        return depth_map
        
    except Exception as e:
        print(f"Error in depth inference: {e}")
        # 返回默认深度图
        if isinstance(img, np.ndarray):
            h, w = img.shape[:2]
        else:
            h, w = img.size[1], img.size[0]
        
        default_depth = np.full((h, w), 0.5, dtype=np.float32)
        return default_depth

if __name__ == "__main__":
    # 测试代码
    print("测试深度图预处理修复...")
    
    # 创建测试数据
    test_img = np.random.rand(256, 256, 3).astype(np.float32)
    
    # 测试安全归一化
    test_depth = np.random.rand(256, 256).astype(np.float32)
    test_depth[0, 0] = np.nan  # 添加NaN值
    test_depth[0, 1] = np.inf  # 添加Inf值
    
    print(f"原始深度图范围: {test_depth.min():.6f} - {test_depth.max():.6f}")
    print(f"包含NaN: {np.isnan(test_depth).any()}")
    print(f"包含Inf: {np.isinf(test_depth).any()}")
    
    # 安全归一化
    safe_depth = safe_depth_normalize(test_depth)
    print(f"修复后深度图范围: {safe_depth.min():.6f} - {safe_depth.max():.6f}")
    print(f"包含NaN: {np.isnan(safe_depth).any()}")
    print(f"包含Inf: {np.isinf(safe_depth).any()}")
    
    print("深度图预处理修复测试完成！")