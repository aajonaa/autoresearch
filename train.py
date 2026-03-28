"""
Baseline BSA (Backtracking Search Optimisation Algorithm) for autoresearch.

This is the file the agent edits each experiment.
The evaluate(bsa) call at the bottom and the metric print are fixed.

Usage: uv run train.py
"""

import numpy as np
from prepare import evaluate, N, MAX_FES, LB, UB, DIM


# ---------------------------------------------------------------------------
# Scale factor — AGENT CAN CHANGE
# ---------------------------------------------------------------------------

def get_scale_factor(fes=0, max_fes=1):
    # Mixture: 70% lognormal + 30% heavy Cauchy (escape) — increase Cauchy share
    decay = 1.0 - fes / max(max_fes, 1)
    if np.random.rand() < 0.3:
        F = abs(np.random.standard_cauchy()) * 0.3
        return np.clip(F, 0.05, 2.0)
    return np.exp(np.random.normal(loc=-0.5, scale=1.0)) * (0.8 * decay + 0.2)


# ---------------------------------------------------------------------------
# Mutation — AGENT CAN CHANGE
# ---------------------------------------------------------------------------

def mutation(X, historyX, F, map_, best_pos=None):
    """Return trial population Xnew."""
    # DE/current-to-best: BSA base move + best-individual attraction
    base = X + (map_ * F) * (historyX - X)
    if best_pos is not None:
        return base + 0.5 * F * (best_pos - X)
    return base


# ---------------------------------------------------------------------------
# Crossover map — AGENT CAN CHANGE
# ---------------------------------------------------------------------------

def build_crossover_map(n, dim, mix_rate=None, fes=0, max_fes=1):
    """Binary mask of shape (n, dim) selecting dimensions to mutate."""
    if mix_rate is None:
        # Adaptive: start ~0.9 (exploration), decay to ~0.1 (exploitation)
        progress = fes / max(max_fes, 1)
        mix_rate = 0.9 - 0.8 * progress
    map_ = np.zeros((n, dim), dtype=float)
    # Each individual mutates at least one dimension
    map_[np.arange(n), np.random.randint(0, dim, n)] = 1.0
    # Randomly flip additional dimensions
    map_[np.random.rand(n, dim) < mix_rate] = 1.0
    return map_


# ---------------------------------------------------------------------------
# Boundary control — AGENT CAN CHANGE
# ---------------------------------------------------------------------------

def boundary_control(X, lb, ub):
    """Reflection boundary control with safety clip."""
    X = X.copy()
    lo = X < lb
    hi = X > ub
    X[lo] = 2 * lb - X[lo]
    X[hi] = 2 * ub - X[hi]
    return np.clip(X, lb, ub)


# ---------------------------------------------------------------------------
# Main BSA loop — AGENT CAN RESTRUCTURE
# ---------------------------------------------------------------------------

def bsa(N, max_fes, lb, ub, dim, fobj):
    """Backtracking Search Optimisation Algorithm.

    Args:
        N:       population size
        lb, ub:  search bounds (scalar)
        dim:     problem dimension
        fobj:    objective function f(x) -> float (lower is better)

    Returns:
        best fitness found (float, lower is better)
    """
    X        = np.random.uniform(lb, ub, (N, dim))
    historyX = np.random.uniform(lb, ub, (N, dim))
    fitness  = np.array([fobj(X[i]) for i in range(N)])
    fes      = N
    best_pos = X[fitness.argmin()].copy()
    best_fit = fitness.min()
    last_improvement_fes = fes
    STAGNATION_LIMIT = 150

    while fes < max_fes:
        # --- Partial restart on stagnation: scatter worst 50% toward top-3 ---
        if fes - last_improvement_fes > STAGNATION_LIMIT:
            worst_idx = np.argsort(fitness)[N // 2:]
            top3_idx = np.argsort(fitness)[:3]
            sigma = 0.1 * (ub - lb) * (1.0 - fes / max_fes) + 0.01 * (ub - lb)
            attractors = X[top3_idx[np.random.randint(0, 3, len(worst_idx))]]
            X[worst_idx] = attractors + np.random.randn(len(worst_idx), dim) * sigma
            X[worst_idx] = boundary_control(X[worst_idx], lb, ub)
            # Also refresh history for restarted slots so directions are fresh
            historyX[worst_idx] = np.random.uniform(lb, ub, (len(worst_idx), dim))
            fitness[worst_idx] = np.array([fobj(X[i]) for i in worst_idx])
            fes += len(worst_idx)
            last_improvement_fes = fes  # reset counter
            cur_best = fitness.argmin()
            if fitness[cur_best] < best_fit:
                best_pos = X[cur_best].copy()
                best_fit = fitness[cur_best]

        # --- Selection-I: probabilistically update history population ---
        if np.random.rand() < 0.5:
            historyX = X.copy()
            np.random.shuffle(historyX)

        # --- Shuffle history ordering ---
        perm = np.random.permutation(N)
        historyX_perm = historyX[perm]

        # --- Scale factor ---
        F = get_scale_factor(fes, max_fes)

        # --- Crossover map ---
        map_ = build_crossover_map(N, dim, fes=fes, max_fes=max_fes)

        # --- Mutation ---
        newX = mutation(X, historyX_perm, F, map_, best_pos)

        # --- Boundary control ---
        newX = boundary_control(newX, lb, ub)

        # --- Selection-II: greedy replacement ---
        new_fit = np.array([fobj(newX[i]) for i in range(N)])
        fes += N

        better = new_fit < fitness
        X[better]       = newX[better]
        fitness[better] = new_fit[better]

        # Track global best (no extra fobj call)
        cur_best = fitness.argmin()
        if fitness[cur_best] < best_fit:
            best_pos = X[cur_best].copy()
            best_fit = fitness[cur_best]
            last_improvement_fes = fes

    return best_fit


# ---------------------------------------------------------------------------
# Entry point — DO NOT MODIFY BELOW THIS LINE
# ---------------------------------------------------------------------------

metric = evaluate(bsa)
print(f"metric: {metric:.6f}")
