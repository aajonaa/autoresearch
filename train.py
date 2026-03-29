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
    # Pure Cauchy F with slightly larger scale
    F = abs(np.random.standard_cauchy()) * 0.4
    return np.clip(F, 0.05, 2.0)


# ---------------------------------------------------------------------------
# Mutation — AGENT CAN CHANGE
# ---------------------------------------------------------------------------

def mutation(X, historyX, F, map_, best_pos=None, archive=None):
    """Return trial population Xnew. Uses DE/current-to-pbest from archive."""
    jitter = 1.0 + 0.05 * np.random.randn(N, X.shape[1])  # small noise to F per individual
    base = X + (map_ * F * jitter) * (historyX - X)
    if best_pos is not None:
        if archive is not None and len(archive) > 1:
            target = archive[np.random.randint(0, len(archive))]
            return base + 0.5 * F * (target - X)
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
    # Guarantee at least 2 dimensions mutated per individual (avoid re-picking already-mutated)
    for i in range(n):
        if map_[i].sum() < 2:
            zero_dims = np.where(map_[i] == 0)[0]
            if len(zero_dims) > 0:
                map_[i, np.random.choice(zero_dims)] = 1.0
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
    # Top-3 archive for DE/pbest attraction
    archive = [best_pos.copy()]
    archive_fits = [best_fit]

    while fes < max_fes:
        # --- Partial restart on stagnation: scatter worst 50% toward global best ---
        if fes - last_improvement_fes > STAGNATION_LIMIT:
            worst_idx = np.argsort(fitness)[N // 2:]
            sigma = 0.2 * (ub - lb) * (1.0 - fes / max_fes) + 0.02 * (ub - lb)
            X[worst_idx] = best_pos + np.random.randn(len(worst_idx), dim) * sigma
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
        newX = mutation(X, historyX_perm, F, map_, best_pos, archive)

        # --- Boundary control ---
        newX = boundary_control(newX, lb, ub)

        # --- Selection-II: Boltzmann acceptance ---
        new_fit = np.array([fobj(newX[i]) for i in range(N)])
        fes += N

        better = new_fit < fitness
        X[better]       = newX[better]
        fitness[better] = new_fit[better]

        # Boltzmann acceptance: accept worse with decreasing probability
        progress = fes / max_fes
        temp = 0.05 * (1.0 - progress) ** 2  # temperature decays quadratically
        worse = ~better
        if temp > 1e-10:
            delta = fitness[worse] - new_fit[worse]  # positive when new is worse
            accept_prob = np.exp(delta / max(temp, 1e-12))
            accept = (np.random.rand(np.sum(worse)) < np.clip(accept_prob, 0, 0.3))
            worse_idx = np.where(worse)[0][accept]
            X[worse_idx] = newX[worse_idx]
            fitness[worse_idx] = new_fit[worse_idx]

        # Update archive with improved individuals
        for i in np.where(better)[0]:
            archive.append(X[i].copy())
            archive_fits.append(fitness[i])
        if len(archive) > 3:
            order = np.argsort(archive_fits)[:3]
            archive = [archive[j] for j in order]
            archive_fits = [archive_fits[j] for j in order]

        # Track global best (no extra fobj call)
        cur_best = fitness.argmin()
        if fitness[cur_best] < best_fit:
            best_pos = X[cur_best].copy()
            best_fit = fitness[cur_best]
            last_improvement_fes = fes

        # --- DE/current-to-rand/1 local search around top-2 elites every 500 FES ---
        if fes % 500 < N and fes > 2 * N:
            top_idx = np.argsort(fitness)[:2]
            others = np.random.choice(N, 3, replace=False)
            for idx in top_idx:
                r = [i for i in others if i != idx][:2]
                trial = X[idx] + 0.3 * F * (X[r[0]] - X[idx]) + 0.3 * F * (X[r[1]] - X[idx])
                trial = boundary_control(trial, lb, ub)
                trial_fit = fobj(trial)
                fes += 1
                if trial_fit < fitness[idx]:
                    X[idx] = trial
                    fitness[idx] = trial_fit
                    if trial_fit < best_fit:
                        best_pos = trial.copy()
                        best_fit = trial_fit
                        last_improvement_fes = fes

    return best_fit


# ---------------------------------------------------------------------------
# Entry point — DO NOT MODIFY BELOW THIS LINE
# ---------------------------------------------------------------------------

metric = evaluate(bsa)
print(f"metric: {metric:.6f}")
