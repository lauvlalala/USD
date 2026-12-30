"""Entry point for training with Unified on-policy Self-Distillation (USD)."""

import os
from dataclasses import dataclass, field
from pathlib import Path

import torch
import wandb
from datasets import load_dataset
from transformers import AutoTokenizer, GenerationConfig
from trl import (
    LogCompletionsCallback,
    ModelConfig,
    ScriptArguments,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.experimental.gold import GOLDConfig

from usd_trainer import USDTrainer


@dataclass
class USDScriptArguments(ScriptArguments):
    """CLI arguments for USD training."""

    run_config: str = field(
        default=None,
        metadata={"help": "Run name appended to output_dir and used as the WandB run name."},
    )
    fixed_teacher: bool = field(
        default=True,
        metadata={
            "help": "Use the frozen initial policy (base weights with LoRA adapters disabled) for both q_0 and q_full."
        },
    )
    student_thinking: bool = field(
        default=True,
        metadata={"help": "Enable thinking mode in the unprivileged student / q_0 chat template."},
    )
    teacher_thinking: bool = field(
        default=True,
        metadata={"help": "Enable thinking mode in the privileged teacher q_full chat template."},
    )
    presence_penalty: float = field(
        default=0.0,
        metadata={"help": "Presence penalty during rollout generation."},
    )
    usd_rho: float = field(
        default=0.20,
        metadata={"help": "Active supervised token fraction rho in (0, 1]."},
    )
    usd_eps: float = field(
        default=0.40,
        metadata={"help": "Per-supervised-token learning-difficulty budget epsilon (> 0)."},
    )
    usd_bisect_steps: int = field(
        default=28,
        metadata={"help": "Number of 1D bisection iterations for the dual variable lambda."},
    )


if __name__ == "__main__":
    parser = TrlParser((USDScriptArguments, GOLDConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    if script_args.fixed_teacher and not model_args.use_peft:
        raise ValueError(
            "fixed_teacher=True requires use_peft=True (frozen references disable LoRA adapters)."
        )

    lr_str = f"{training_args.learning_rate:.0e}".replace("e-0", "e-")
    num_processes = int(os.environ.get("WORLD_SIZE", 1))
    effective_batch_size = (
        training_args.per_device_train_batch_size
        * training_args.gradient_accumulation_steps
        * num_processes
    )

    if script_args.run_config:
        run_name = f"{script_args.run_config}_lr{lr_str}_bs{effective_batch_size}"
        if not training_args.output_dir.endswith(script_args.run_config):
            training_args.output_dir = str(Path(training_args.output_dir) / script_args.run_config)
    else:
        model_name = model_args.model_name_or_path.split("/")[-1]
        run_name = f"usd_{model_name}_rho{script_args.usd_rho}_eps{script_args.usd_eps}"

    if os.environ.get("LOCAL_RANK", "0") == "0" and os.environ.get("WANDB_MODE", "") != "disabled":
        wandb.init(
            entity=training_args.wandb_entity,
            project=training_args.wandb_project,
            name=run_name,
            config={
                "model_name": model_args.model_name_or_path,
                "learning_rate": training_args.learning_rate,
                "effective_batch_size": effective_batch_size,
                "max_steps": training_args.max_steps,
                "max_completion_length": training_args.max_completion_length,
                "temperature": training_args.temperature,
                "lora_r": model_args.lora_r if model_args.use_peft else None,
                "lora_alpha": model_args.lora_alpha if model_args.use_peft else None,
                "usd_rho": script_args.usd_rho,
                "usd_eps": script_args.usd_eps,
                "usd_bisect_steps": script_args.usd_bisect_steps,
            },
        )

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    raw_dtype = getattr(model_args, "torch_dtype", None) or getattr(model_args, "dtype", None)
    model_dtype = (
        dtype_map.get(raw_dtype.lower(), torch.bfloat16)
        if isinstance(raw_dtype, str)
        else (raw_dtype or torch.bfloat16)
    )

    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation or "flash_attention_2",
        torch_dtype=model_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config
    training_args.model_init_kwargs = model_kwargs
    training_args.presence_penalty = script_args.presence_penalty

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path,
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        padding_side="left",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = load_dataset("siyanzhao/Openthoughts_math_30k_opsd")
    train_dataset = dataset["train"]

    trainer = USDTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=None,
        processing_class=tokenizer,
        peft_config=get_peft_config(model_args),
        fixed_teacher=script_args.fixed_teacher,
        student_thinking=script_args.student_thinking,
        teacher_thinking=script_args.teacher_thinking,
        usd_rho=script_args.usd_rho,
        usd_eps=script_args.usd_eps,
        usd_bisect_steps=script_args.usd_bisect_steps,
    )

    if training_args.eval_strategy != "no":
        generation_config = GenerationConfig(
            max_new_tokens=training_args.max_completion_length,
            do_sample=True,
            temperature=training_args.temperature,
        )
        trainer.add_callback(LogCompletionsCallback(trainer, generation_config, num_prompts=8))

    trainer.train()
    trainer.save_model(training_args.output_dir)
