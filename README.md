# USD: Unified On-Policy Self-Distillation

Reference implementation for **USD** (Unified on-policy Self-Distillation), from
*"Matching Supervision to the Student's Learning Capacity: A Unified Framework
for On-Policy Self-Distillation."*

## Overview

On-policy self-distillation (OPSD) trains a single model to act as both student
and teacher: the **student** generates rollouts from the plain problem prompt,
while the **privileged teacher** — the same base model conditioned on a reference
solution — scores each generated token to provide dense, token-level supervision.

Two prior lines improve vanilla OPSD along orthogonal axes:
- **Token selection** — *which* tokens to learn from (fixed teacher).
- **PI control** — *how much* privileged information the teacher receives (uniform token weights).

USD shows these two axes are **coupled through the student's learning capacity**
and optimizes them jointly under a single capacity budget. Solving the Lagrangian
reveals that one dual variable `λ` — the marginal price of learning difficulty —
simultaneously sets the soft token-selection threshold and the direction of the
PI-strength update. USD adds just **two scalar updates per batch** on top of
standard OPSD, with no auxiliary networks or reward design.

Per token, USD computes:
- **divergence** `g_t = D_KL(p_T || p_S)` — the potential update magnitude;
- **difficulty** `d_t = (log π_T(a*) − log π_S(a*))₊` — the student's surprise at the teacher's top token.

and applies:
- soft weights `w_t = σ((g_t − λ·d_t) / τ)`;
- dual ascent `λ ← max(0, λ + η_λ·(load − ε))`, where `load = mean_t w_t·d_t`;
- PI update `β ← clip(β + η_β·(ε − load), β_min, 1)`.

Here `β ∈ [0,1]` is the PI strength: the teacher sees the first `⌊βL⌋` characters
of the reference *reasoning* (`L` = its length), while the final `\boxed{}` answer
is always retained. A truncation marker is inserted at the cut point.

This code builds on TRL's experimental GOLD trainer and the vanilla OPSD
implementation of [siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD).

## Installation

```bash
conda env create -f environment.yml
conda activate opsd
pip install flash-attn==2.8.3 --no-build-isolation
```

## Training

```bash
bash scripts/run_usd_4b.sh    # Qwen3-4B
bash scripts/run_usd_8b.sh    # Qwen3-8B
```

Evaluation:

```bash
cd eval
bash run_eval.sh            # thinking mode
bash run_eval_nonthink.sh  # non-thinking mode
```

Evaluation protocol: 12 samples per problem at temperature 1.0, on checkpoints
saved every 50 steps. The same protocol is applied to all methods and baselines.

Baselines: `scripts/run_sft.sh` (SFT), `scripts/run_grpo.sh` (GRPO).

## Key USD arguments

| Argument | Paper symbol | Default | Description |
|---|---|---|---|
| `--capacity_budget` | ε | `0.3` | Learning-capacity budget: mean weighted difficulty the student absorbs per batch. |
| `--tau` | τ | `0.1` | Temperature for the soft token weights `σ((g_t − λ·d_t)/τ)`. |
| `--eta_lambda` | η_λ | `0.1` | Step size for the dual ascent on `λ`. |
| `--lambda_init` | λ₀ | `0.0` | Initial dual variable (0 = no filtering). |
| `--beta_init` | β_init | `0.8` | Initial PI strength (fraction of the reference *reasoning* revealed). |
| `--eta_beta` | η_β | `0.03` | Step size for the PI residual update on `β`. |
| `--use_token_selection` | — | `True` | Enable soft token weighting `w_t`. `False` → uniform weights (only `β` adapts). |
| `--disable_beta_update` | — | `False` | Freeze `β` at `β_init` (disable PI adaptation only). |

`β_min` is fixed at `0.1`. These defaults are shared across all model scales.

The two switches are **orthogonal**: `--use_token_selection` controls only the
token weights (and hence the `λ` update), while `--disable_beta_update` controls
only the PI strength `β`. The per-token quantities `g_t`, `d_t` and the aggregate
`load` are computed identically in all four configurations, so diagnostics remain
comparable across ablations.

**Ablation variants** (Table: Component ablation):

| Variant | `--use_token_selection` | `--disable_beta_update` | Notes |
|---|---|---|---|
| Vanilla OPSD | `False` | `True` | uniform weights, `β` frozen; set `--beta_init 1.0` |
| + Token selection | `True` | `True` | soft weights, `β` frozen at `--beta_init 1.0` |
| + PI adaptation | `False` | `False` | uniform weights, `β` adapts |
| + Both (full USD) | `True` | `False` | defaults in `run_usd_*.sh` |

Inherited OPSD/GKD arguments (`--fixed_teacher`, `--jsd_token_clip`,
`--max_completion_length`, `--beta`, `--use_tinker_loss`, `--reason_first`,
thinking-mode flags, etc.) behave as in vanilla OPSD.

## Citation

```bibtex
@article{yang2026usd,
  title={Matching Supervision to the Student's Learning Capacity: A Unified Framework for On-Policy Self-Distillation},
  author={Yang, Yongkang and Hao, Zhezheng and Zhang, Hong and Liu, Yi and Lin, Xiankun and Ji, Wence and Yu, Jiarui and Lin, Qiang and Liang, Xiaoyun and Dong, Hande},
  year={2026}
}
```

## Acknowledgements

Built on the [TRL GOLD Trainer](https://huggingface.co/docs/trl/gold_trainer)
and [siyan-zhao/OPSD](https://github.com/siyan-zhao/OPSD).
