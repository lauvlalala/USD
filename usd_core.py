"""Core solver and loss for Unified on-policy Self-Distillation (USD).

Implements Equations (1)-(7) and Algorithm 1 of:
  "Matching Supervision to the Student's Learning Capacity:
   A Unified Framework for On-Policy Self-Distillation"

Given frozen unprivileged reference logits z_0 (q_0) and privileged teacher
logits z_full (q_full) along an on-policy student rollout:
  1. Compute per-token directional KL divergences:
       K^+_t = KL(q_full || q_0),   K^-_t = KL(q_0 || q_full),
       J_t = K^+_t + K^-_t,         s_t = K^+_t - K^-_t.
  2. Solve the capacity-matched joint optimization via 1D bisection on the
     single dual variable lambda >= 0:
       beta^*_t(lambda) = clip(s_t / (lambda * J_t), -1, 1),
       w^*_t(lambda)    = 1[psi_t(lambda) >= mu(lambda)],
     where psi_t(lambda) = s_t * beta^*_t - 0.5 * lambda * (beta^*_t)^2 * J_t
     and mu(lambda) is the (1 - rho)-quantile across the batch.
  3. Update the student with the exact variational reverse-KL objective
     (with w^*_t, beta^*_t detached):
       L(theta) = (1 / sum w^*_t) * sum w^*_t *
                  [(1 - beta^*_t) * KL(p_theta || q_0)
                   + beta^*_t * KL(p_theta || q_full)].
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F


@torch.no_grad()
def _gather_valid_scalars(
    s_local: torch.Tensor, j_local: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather valid scalar (s_t, J_t) pairs across DDP ranks."""
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return s_local, j_local

    device = s_local.device
    world_size = dist.get_world_size()
    m_local = int(s_local.numel())
    m_max_t = torch.tensor([m_local], dtype=torch.long, device=device)
    dist.all_reduce(m_max_t, op=dist.ReduceOp.MAX)
    m_max = int(m_max_t.item())
    if m_max == 0:
        return s_local, j_local

    pack = torch.zeros((m_max, 3), dtype=torch.float32, device=device)
    if m_local > 0:
        pack[:m_local, 0] = s_local
        pack[:m_local, 1] = j_local
        pack[:m_local, 2] = 1.0
    gathered = [torch.empty_like(pack) for _ in range(world_size)]
    dist.all_gather(gathered, pack)
    all_pack = torch.cat(gathered, dim=0)
    mask = all_pack[:, 2] > 0.5
    return all_pack[mask, 0], all_pack[mask, 1]


def _closed_form_beta(s_val: torch.Tensor, j_val: torch.Tensor, lam: float) -> torch.Tensor:
    """Closed-form bidirectional guidance strength beta^*_t(lambda) in [-1, 1]."""
    zeros = torch.zeros_like(s_val)
    if lam <= 1e-8:
        return torch.where(
            s_val > 1e-8,
            torch.ones_like(s_val),
            torch.where(s_val < -1e-8, -torch.ones_like(s_val), zeros),
        )
    denom = (lam * j_val).clamp_min(1e-8)
    beta = (s_val / denom).clamp(-1.0, 1.0)
    return torch.where(s_val.abs() > 1e-8, beta, zeros)


def _bisect_dual_lambda(
    s_val: torch.Tensor,
    j_val: torch.Tensor,
    rho: float,
    eps: float,
    num_bisect: int = 28,
) -> tuple[float, float]:
    """Find the smallest lambda >= 0 satisfying batch average difficulty <= eps."""
    n_tot = int(s_val.numel())
    k_top = max(1, min(n_tot, int(round(rho * n_tot))))

    def eval_lam(lam: float) -> tuple[float, float]:
        beta = _closed_form_beta(s_val, j_val, lam)
        gain = s_val * beta
        diff = 0.5 * (beta * beta) * j_val
        psi = gain - lam * diff
        top_vals, top_idx = torch.topk(psi, k_top)
        mu = float(top_vals[-1].item())
        d_bar = float(diff[top_idx].mean().item())
        return d_bar, mu

    d0, mu0 = eval_lam(0.0)
    if d0 <= eps:
        return 0.0, mu0

    lo, hi = 1e-4, 200.0
    d_hi, mu_hi = eval_lam(hi)
    if d_hi > eps:
        return hi, mu_hi

    for _ in range(num_bisect):
        mid = 0.5 * (lo + hi)
        d_mid, _ = eval_lam(mid)
        if d_mid > eps:
            lo = mid
        else:
            hi = mid

    lam_star = 0.5 * (lo + hi)
    _, mu_star = eval_lam(lam_star)
    return lam_star, mu_star


def _top_rho_mask(
    psi_local: torch.Tensor, psi_global: torch.Tensor, mu: float, rho: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Construct synchronized binary top-rho token mask across DDP ranks."""
    w_global = (psi_global >= mu).float()
    if float(w_global.mean().item()) > rho + 0.05:
        w_strict = (psi_global > mu).float()
        if float(w_strict.sum().item()) > 0:
            return (psi_local > mu).float(), w_strict
    return (psi_local >= mu).float(), w_global


@torch.no_grad()
def solve_usd(
    q0_logits: torch.Tensor,
    qfull_logits: torch.Tensor,
    valid_mask: torch.Tensor,
    rho: float = 0.20,
    eps: float = 0.40,
    num_bisect: int = 28,
    chunk_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Compute detached USD guidance strengths beta^*_t and token weights w^*_t.

    Args:
        q0_logits: Unprivileged frozen reference logits [B, T, V].
        qfull_logits: Privileged frozen teacher logits [B, T, V].
        valid_mask: Boolean mask of valid rollout tokens [B, T].
        rho: Active supervised token fraction in (0, 1].
        eps: Per-supervised-token learning-difficulty budget (> 0).
        num_bisect: Number of 1D bisection iterations (default 28).
        chunk_size: Token chunk size for memory-efficient KL computation.

    Returns:
        (beta_map [B, T], weight_map [B, T], metrics dict)
    """
    device = q0_logits.device
    valid_idx = valid_mask.nonzero(as_tuple=True)
    b_idx, t_idx = valid_idx
    m_local = int(b_idx.numel())

    s_local = torch.empty(m_local, dtype=torch.float32, device=device)
    j_local = torch.empty(m_local, dtype=torch.float32, device=device)

    for st in range(0, m_local, chunk_size):
        ed = min(st + chunk_size, m_local)
        bi, ti = b_idx[st:ed], t_idx[st:ed]
        log_q0 = F.log_softmax(q0_logits[bi, ti].float(), dim=-1)
        log_qf = F.log_softmax(qfull_logits[bi, ti].float(), dim=-1)
        q0 = log_q0.exp()
        qf = log_qf.exp()
        eta = (log_qf - log_q0).clamp(-50.0, 50.0)
        k_pos = (qf * eta).sum(dim=-1).clamp_min(0.0)
        k_neg = (q0 * (-eta)).sum(dim=-1).clamp_min(0.0)
        s_local[st:ed] = k_pos - k_neg
        j_local[st:ed] = (k_pos + k_neg).clamp_min(1e-8)

    s_global, j_global = _gather_valid_scalars(s_local, j_local)
    beta_map = torch.zeros_like(valid_mask, dtype=torch.float32)
    weight_map = torch.zeros_like(valid_mask, dtype=torch.float32)
    if s_global.numel() == 0:
        return beta_map, valid_mask.float(), {}

    lam_star, mu_star = _bisect_dual_lambda(s_global, j_global, rho, eps, num_bisect=num_bisect)

    beta_local = _closed_form_beta(s_local, j_local, lam_star)
    psi_local = s_local * beta_local - 0.5 * lam_star * (beta_local * beta_local) * j_local

    beta_global = _closed_form_beta(s_global, j_global, lam_star)
    diff_global = 0.5 * (beta_global * beta_global) * j_global
    psi_global = s_global * beta_global - lam_star * diff_global

    w_local, w_global = _top_rho_mask(psi_local, psi_global, mu_star, rho)
    beta_map[b_idx, t_idx] = beta_local
    weight_map[b_idx, t_idx] = w_local

    sel = w_global > 0.5
    if sel.any():
        b_sel = beta_global[sel]
        d_bar = float(diff_global[sel].mean().item())
        beta_mean = float(b_sel.mean().item())
        abs_beta_mean = float(b_sel.abs().mean().item())
        pos_frac = float((b_sel > 0).float().mean().item())
    else:
        d_bar = beta_mean = abs_beta_mean = pos_frac = 0.0

    metrics = {
        "usd/lambda": lam_star,
        "usd/d_bar": d_bar,
        "usd/beta_mean": beta_mean,
        "usd/abs_beta_mean": abs_beta_mean,
        "usd/pos_frac": pos_frac,
        "usd/active_frac": float(w_global.mean().item()),
    }
    return beta_map, weight_map, metrics


def variational_rkl_loss(
    student_logits: torch.Tensor,
    q0_logits: torch.Tensor,
    qfull_logits: torch.Tensor,
    labels: torch.Tensor,
    beta_map: torch.Tensor,
    weight_map: torch.Tensor,
    temperature: float = 1.0,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Exact chunked variational reverse-KL objective (Equations 2-3):

        L_t(theta) = (1 - beta^*_t) * KL(p_theta || q_0)
                     + beta^*_t * KL(p_theta || q_full),

    equivalent to KL(p_theta || p_T^{beta^*_t}) up to a theta-independent
    partition constant, without materializing p_T^{beta^*_t}.
    """
    valid = labels.ne(-100)
    if not valid.any():
        return student_logits.sum() * 0.0

    s_v = student_logits[valid]
    q0_v = q0_logits.detach()[valid]
    qf_v = qfull_logits.detach()[valid]
    b_v = beta_map.detach()[valid].float().unsqueeze(-1)
    w_v = weight_map.detach()[valid].float()
    w_denom = w_v.sum().clamp_min(1e-8)

    total = student_logits.new_zeros((), dtype=torch.float32)
    n_tok = int(s_v.shape[0])
    for st in range(0, n_tok, chunk_size):
        ed = min(st + chunk_size, n_tok)
        sc = s_v[st:ed].float() / temperature
        q0c = q0_v[st:ed].float() / temperature
        qfc = qf_v[st:ed].float() / temperature
        log_ps = F.log_softmax(sc, dim=-1)
        ps = log_ps.exp()
        log_q0 = F.log_softmax(q0c, dim=-1)
        log_qf = F.log_softmax(qfc, dim=-1)
        eff_log_q = (1.0 - b_v[st:ed]) * log_q0 + b_v[st:ed] * log_qf
        tok_loss = (ps * (log_ps - eff_log_q)).sum(dim=-1) * w_v[st:ed]
        total = total + tok_loss.sum()

    return total / w_denom
