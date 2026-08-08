# USD: Unified On-Policy Self-Distillation

Reference implementation of **USD**, from *"Matching Supervision to the Student's
Learning Capacity: A Unified Framework for On-Policy Self-Distillation."*

## Overview

Two lines of work improve on-policy self-distillation (OPSD) along different axes:
choosing *which tokens to learn from*, and controlling *how much privileged
information* the teacher receives. Each fixes one axis while tuning the other.

**USD** adapts both together. The two axes turn out to be coupled: they compete for
the same resource, namely how much learning difficulty the student can absorb at its
current stage. USD therefore optimizes them jointly under a single capacity budget,
so that supervision stays matched to the student's evolving capacity.

Across three Qwen3 scales on AIME24, AIME25 and HMMT25, USD consistently outperforms
vanilla OPSD as well as token-side and PI-side baselines.

<p align="center">
  <img src="assets/results.png" width="100%">
</p>

## Installation

```bash
conda env create -f environment.yml
conda activate opsd
pip install flash-attn==2.8.3 --no-build-isolation
```

The code uses `trl`'s experimental GOLD trainer as a base.

## Training

```bash
bash scripts/run_usd_4b.sh    # Qwen3-4B
bash scripts/run_usd_8b.sh    # Qwen3-8B
```

Baselines: `scripts/run_sft.sh` (SFT) and `scripts/run_grpo.sh` (GRPO).

## Evaluation

```bash
cd eval
bash run_eval.sh            # thinking mode
bash run_eval_nonthink.sh   # non-thinking mode
```

> **Evaluation settings:** 12 samples per problem, temperature 1.0, on checkpoints
> saved every 50 steps. The same protocol is used for all methods and baselines.

## Citation

```bibtex
@article{yang2026usd,
  title={Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation},
  author={Yang, Yongkang and Hao, Zhezheng and Zhang, Hong and Liu, Yi and Lin, Xiankun and Ji, Wence and Yu, Jiarui and Lin, Qiang and Liang, Xiaoyun and Dong, Hande},
  year={2026}
}
```

## Acknowledgements

Our implementation builds on the
[TRL GOLD Trainer](https://huggingface.co/docs/trl/gold_trainer) and the vanilla
OPSD implementation of [siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD).
