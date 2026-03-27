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
    # Baseline: fully random normal (original BSA paper)
    return 3 * np.random.randn()
    # Ideas to try:
    #   adaptive decay:  (1 - fes/max_fes) * 3 * abs(np.random.randn())
    #   log-normal:      np.random.lognormal(0, 1)
    #   Cauchy:          np.random.standard_cauchy()


# ---------------------------------------------------------------------------
# Mutation — AGENT CAN CHANGE
# ---------------------------------------------------------------------------

def mutation(X, historyX, F, map_, best_pos=None):
    """Return trial population Xnew."""
    # Baseline BSA update: X + F * map_ * (historyX - X)
    return X + (map_ * F) * (historyX - X)
    # DE/current-to-best variant:
    #   return X + F*(historyX-X) + 0.5*F*(best_pos-X)


# ---------------------------------------------------------------------------
# Crossover map — AGENT CAN CHANGE
# ---------------------------------------------------------------------------

def build_crossover_map(n, dim, mix_rate=None):
    """Binary mask of shape (n, dim) selecting dimensions to mutate."""
    if mix_rate is None:
        mix_rate = np.random.uniform(0.1, 0.9)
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
    """Clip out-of-bounds individuals back into [lb, ub]."""
    return np.clip(X, lb, ub)
    # Reflection variant:
    #   lo = X < lb; X[lo] = 2*lb - X[lo]
    #   hi = X > ub; X[hi] = 2*ub - X[hi]
    #   return np.clip(X, lb, ub)   # safety clip after reflection


# ---------------------------------------------------------------------------
# Main BSA loop — AGENT CAN RESTRUCTURE
# ---------------------------------------------------------------------------

def bsa(N, max_fes, lb, ub, dim, fobj):
    """Backtracking Search Optimisation Algorithm.

    Args:
        N:       population size
        max_fes: maximum function evaluations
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
    best_idx = fitness.argmin()
    best_pos = X[best_idx].copy()

    while fes < max_fes:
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
        map_ = build_crossover_map(N, dim)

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

        # Track global best
        cur_best = fitness.argmin()
        if fitness[cur_best] < fobj(best_pos):
            best_pos = X[cur_best].copy()

    return fitness.min()


# ---------------------------------------------------------------------------
# Entry point — DO NOT MODIFY BELOW THIS LINE
# ---------------------------------------------------------------------------

metric = evaluate(bsa)
print(f"metric: {metric:.6f}")
