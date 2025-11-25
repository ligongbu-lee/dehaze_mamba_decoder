#!/bin/bash

# 优化的多卡训练脚本
# 使用4张GPU进行训练，每张GPU分配更大的batch size

echo "开始多卡训练..."
echo "GPU状态："
nvidia-smi

# 设置环境变量（使用所有GPU）
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5

# 优化的训练参数
python ./train.py \
    --save_path "./models/2025-10-6-multi" \
    --sample_path "./samples" \
    --weight_decay 0.0 \
    --train_batch_size 48 \
    --epochs 200 \
    --lr_decrease_epoch 50 \
    --save_by_epoch 25 \
    --multi_gpu True \
    --gpu_ids "0,1,2,3,4,5" \
    --lr_g 0.0004 \
    --num_workers 8

echo "训练完成！"
