# USD: Unified On-Policy Self-Distillation

Official implementation of **USD**, from *"Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation"* ([arXiv:2608.08176](https://arxiv.org/abs/2608.08176)).

<p align="center">
  <img src="assets/results.png" width="95%" alt="USD performance across Qwen3-1.7B, 4B, and 8B"/>
</p>

## Overview

On-policy self-distillation (OPSD) trains a student on its own reasoning rollouts using a privileged teacher—the same base model conditioned on privileged information (PI) such as reference solutions. On thinking-mode reasoning models, however, privileged supervision is both highly sparse and bidirectional: it broadens narrow student distributions on some active tokens ($s_t = K^+_t - K^-_t > 0$) while sharply narrowing exploratory reasoning on others ($s_t < 0$).

**USD** formulates capacity-matched OPSD as a single constrained optimization that jointly chooses sparse token weights $w_t \in [0, 1]$ and bidirectional guidance strengths $\beta_t \in [-1, 1]$ under one learning-difficulty budget $\varepsilon$:

```math
\beta_t^*(\lambda^*) = \mathrm{clip}\!\left(\frac{s_t}{\lambda^* J_t},\,-1,\,1\right), \qquad w_t^*(\lambda^*) = \mathbb{I}\!\left[\psi_t(\lambda^*) \ge \mu(\lambda^*)\right],
```

where $J_t = K^+_t + K^-_t$ is the Jeffreys divergence, $\lambda^* \ge 0$ is solved in closed form via 28-step one-dimensional bisection, and the student is trained with the exact variational reverse-KL objective (`usd_core.py`).

## Main Results (Avg@12, %)

Step-100 thinking-mode evaluation across AIME 2024, AIME 2025, and HMMT 2025 (shared defaults $\rho=0.20, \varepsilon=0.40$ across all scales):

| Method | Qwen3-1.7B (Avg) | Qwen3-4B (Avg) | Qwen3-8B (Avg) |
|---|---:|---:|---:|
| Base | 37.4 | 61.4 | 63.2 |
| Vanilla OPSD | 32.2 | 55.3 | 59.9 |
| TIP | 31.1 | 54.6 | 59.5 |
| PAINT | 33.0 | 57.9 | 61.9 |
| $\beta$-OPSD | 34.3 | 58.6 | 62.4 |
| TRA | 38.2 | 62.6 | 64.2 |
| **USD (Ours)** | **41.7** | **63.4** | **64.9** |

## Repository Structure

```text
.
├── usd_core.py          # Core USD primal-dual 1D bisection solver & variational reverse-KL loss
├── usd_trainer.py       # TRL-based USDTrainer with frozen q_0 / q_full reference scoring
├── usd_train.py         # Training entry point
├── data_collator.py     # Aligned thinking-mode prompt collator
├── scripts/
│   ├── run_usd_1p7b.sh  # Qwen3-1.7B training script
│   ├── run_usd_4b.sh    # Qwen3-4B training script
│   └── run_usd_8b.sh    # Qwen3-8B training script
└── eval/
    ├── evaluate_math.py # vLLM math evaluation (Avg@12, max length 38,912)
    └── run_eval.sh      # Evaluation launcher for AIME24, AIME25, HMMT25
```

## Installation

```bash
conda env create -f environment.yml
conda activate opsd
pip install flash-attn==2.8.3 --no-build-isolation
```

## Training

All Qwen3 scales share the exact same USD defaults ($\rho = 0.20, \varepsilon = 0.40$, 100 steps, batch size 32, LoRA $r=64, \alpha=128$, $\text{lr}=5\times 10^{-6}$, max rollout length 1,024):

```bash
bash scripts/run_usd_1p7b.sh   # Qwen3-1.7B
bash scripts/run_usd_4b.sh     # Qwen3-4B
bash scripts/run_usd_8b.sh     # Qwen3-8B
```

You can override model paths, output paths, or GPU counts via environment variables (e.g., `MODEL_PATH=/path/to/Qwen3-4B NUM_GPUS=4 GRAD_ACCUM=2 bash scripts/run_usd_4b.sh`).

## Evaluation

```bash
cd eval
BASE_MODEL=Qwen/Qwen3-4B EXP_DIR=../outputs/usd_qwen3_4b STEP=100 bash run_eval.sh
```

> Evaluation uses 12 samples per problem at temperature 1.0, top-$p$ 0.95, and maximum generation length 38,912 in thinking mode.

## Citation

```bibtex
@article{yang2026usd,
  title   = {Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation},
  author  = {Yang, Yongkang and Hao, Zhezheng and Liu, Yi and Lin, Xiankun and Ji, Wence and Wei, Fanjunduo and Yu, Jiarui and Lin, Qiang and Liang, Xiaoyun and Dong, Hande},
  journal = {arXiv preprint arXiv:2608.08176},
  year    = {2026}
}
```

## Acknowledgements

Our implementation builds on the [TRL GOLD Trainer](https://huggingface.co/docs/trl/gold_trainer) and the vanilla OPSD codebase of [siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD).
