#!/bin/bash
# Baseline 학습 (gap loss 비활성, gap_lambda=0)
# gap 실험과 동일 세팅으로 비교 기준선 확보

OMP_NUM_THREADS=4 \
CUDA_VISIBLE_DEVICES=0 \
python3 train.py \
    --datasets_folder=/home/jwkim/workspace/benchmark_THR2RGB/Datasets \
    --dataset_name=ms2dataset \
    --backbone=dinov2 \
    --backbone_size=b \
    --freeze_te=8 \
    --num_learnable_aggregation_tokens=8 \
    --finetune=/home/jwkim/workspace/benchmark_THR2RGB/ImAge_arrow/ImAge_GSV.pth \
    --lr=0.00001 \
    --train_batch_size=4 \
    --epochs_num=20 \
    --patience=10 \
    --train_seq Campus \
    --test_seq Campus Residential Urban \
    --initialization_dataset=None \
    --training_dataset=ms2_train \
    --cache_refresh_rate=1000 \
    --queries_per_epoch=2000 \
    --margin=0.1 \
    --gap_lambda=0.0 \
    --save_dir=baseline_no_gap
