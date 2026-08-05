#!/bin/bash
# USD (Unified on-policy Self-Distillation) — Qwen3-4B
# Reproduces the main 4B result in the paper.
# ε=0.3, τ=0.1, η_λ=0.1, β_init=0.8, η_β=0.03, β_min=0.1 (fixed across scales).
CUDA_VISIBLE_DEVICES=0,1,2,3 accelerate launch \
    --config_file accelerate.yaml \
    --num_processes 4 \
    --gradient_accumulation_steps 2 \
    --main_process_port 29500 \
    usd_train.py \
    --model_name_or_path Qwen/Qwen3-4B \
    --learning_rate 5e-6 \
    --max_grad_norm 0.1 \
    --per_device_train_batch_size 4 \
    --gradient_checkpointing \
    --gradient_accumulation_steps 2 \
    --max_steps 300 \
    --max_completion_length 1024 \
    --save_steps 50 \
    --logging_steps 2 \
    --attn_implementation flash_attention_2 \
    --torch_dtype bfloat16 \
    --max_length 20000 \
    --beta 0 \
    --use_vllm \
    --vllm_mode colocate \
--vllm_gpu_memory_utilization 0.6 \
 --vllm_tensor_parallel_size 1 \
    --use_peft \
    --lora_r 64 \
    --lora_alpha 128 \
    --lora_target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
    --temperature 1.1 \
    --top_p 0.95 \
    --top_k 20 \
    --lmbda 1 \
    --jsd_token_clip 0.05 \
    --fixed_teacher \
    --wandb_project USD \
    --output_dir ./outputs \
    --run_config usd_4b \
    --use_token_selection True \
  --selection_topk 64 \
    --capacity_budget 0.3 \
    --tau 0.1 \
 --eta_lambda 0.1 \
    --lambda_init 0.0 \
    --beta_init 0.8 \
    --eta_beta 0.03 \
    --disable_beta_update False
