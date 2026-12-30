#!/bin/bash
# Evaluate USD checkpoints on AIME 2024, AIME 2025, and HMMT 2025 (Avg@12, thinking mode).
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen3-4B}"
EXP_DIR="${EXP_DIR:-../outputs/usd_qwen3_4b}"
STEP="${STEP:-100}"
TP_SIZE="${TP_SIZE:-4}"

for ds in aime24 aime25 hmmt25; do
    python evaluate_math.py \
        --base_model "$BASE_MODEL" \
        --dataset "$ds" \
        --val_n 12 \
        --temperature 1.0 \
        --top_p 0.95 \
        --max_new_tokens 38912 \
        --tensor_parallel_size "$TP_SIZE" \
        --checkpoint_dir "$EXP_DIR/checkpoint-$STEP"
done
