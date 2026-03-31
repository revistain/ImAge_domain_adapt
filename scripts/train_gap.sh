#!/bin/bash
# Gap Loss (Method 1: Procrustes subspace alignment) 활성화 학습
# finetune from ImAge_GSV.pth
#
# gap_lambda : gap loss 가중치
# gap_k      : Procrustes SVD top-k 방향 수 (분석 결과 k=50 권장)
# gap_max_pairs : 에폭당 GapAligner 업데이트에 쓸 최대 쌍 수

OMP_NUM_THREADS=4 \
CUDA_VISIBLE_DEVICES=2 \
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
    --train_seq Urban \
    --test_seq Campus Residential \
    --initialization_dataset=None \
    --training_dataset=ms2_train \
    --cache_refresh_rate=1000 \
    --queries_per_epoch=2000 \
    --margin=0.1 \
    --gap_lambda=0.1 \
    --gap_k=20 \
    --gap_max_pairs=2000 \
    --save_dir=gap_lambda0.1_k20

# gap_lambda 실험값 참고:
#   0.01 : triplet loss 영향 최소화
#   0.1  : 권장 시작점
#   0.5  : 강한 정렬 압력 (gradient conflict 위험)
