#!/bin/bash

# 高准确性去雾模型训练脚本
# 针对模型准确性优化的训练参数

echo "开始高准确性去雾模型训练..."
echo "GPU状态："
nvidia-smi

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5

# 高准确性训练参数
python ./train.py \
    --save_path "./models/2025-10-6-high-accuracy" \
    --sample_path "./samples" \
    --weight_decay 1e-4 \
    --train_batch_size 32 \
    --epochs 300 \
    --lr_decrease_epoch 80 \
    --save_by_epoch 20 \
    --multi_gpu True \
    --gpu_ids "0,1,2,3,4,5" \
    --lr_g 0.0002 \
    --num_workers 8 \
    --b1 0.9 \
    --b2 0.999

echo "高准确性训练完成！"






