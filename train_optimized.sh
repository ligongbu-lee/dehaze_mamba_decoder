#!/bin/bash

# 优化后的训练启动脚本
echo "开始优化训练..."
echo "使用GPU: 0"
echo "批次大小: 2"

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0

# 启动训练 - 优化参数
python ./train_stable.py \
    --save_path "./models/2025-10-18-optimized" \
    --sample_path "./samples" \
    --weight_decay 1e-5 \
    --train_batch_size 2 \
    --epochs 100 \
    --lr_decrease_epoch 30 \
    --save_by_epoch 10 \
    --multi_gpu False \
    --gpu_ids "0" \
    --lr_g 0.0001 \
    --num_workers 0 \
    --b1 0.9

echo "训练完成！"
