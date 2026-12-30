#!/bin/bash
# USD (Unified on-policy Self-Distillation) — Qwen3-1.7B
# Default hyperparameters: rho=0.20, eps=0.40, 28-step 1D bisection, batch=32, 100 steps.
MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-1.7B}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs}"
NUM_GPUS="${NUM_GPUS:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-1}"

accelerate launch \
    --config_file accelerate.yaml \
    --num_processes "$NUM_GPUS" \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --main_process_port 29500 \
    usd_train.py \
    --model_name_or_path "$MODEL_PATH" \
    --learning_rate 5e-6 \
    --lr_scheduler_type linear \
    --max_grad_norm 1.0 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --gradient_checkpointing \
    --max_steps 100 \
    --max_completion_length 1024 \
    --save_steps 25 \
    --logging_steps 2 \
    --attn_implementation flash_attention_2 \
    --torch_dtype bfloat16 \
    --max_length 20000 \
    --use_vllm \
    --vllm_mode colocate \
    --vllm_gpu_memory_utilization 0.6 \
    --vllm_tensor_parallel_size 1 \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --temperature 1.0 \
    --top_p 0.95 \
    --lmbda 1.0 \
    --fixed_teacher True \
    --student_thinking True \
    --teacher_thinking True \
    --usd_rho 0.20 \
    --usd_eps 0.40 \
    --usd_bisect_steps 28 \
    --seed 42 \
    --wandb_project USD \
    --output_dir "$OUTPUT_DIR" \
    --run_config usd_qwen3_1p7b
