"""
Fixed evaluation harness for BSA / CEC2017 autoresearch experiments.

DO NOT MODIFY — this file is read-only.
It owns all fixed constants, seeding, and the evaluate() function.

Usage (smoke-test):
    uv run prepare.py
"""

import numpy as np

# ---------------------------------------------------------------------------
# Fixed constants — never change
# ---------------------------------------------------------------------------

N       = 30            # population size
DIM     = 30            # problem dimension
MAX_FES = 10_000 * DIM  # 300 000 function evaluations
LB, UB  = -100.0, 100.0
N_RUNS  = 5             # independent runs per function (kept small for speed)
SEEDS   = list(range(N_RUNS))  # fixed seeds → fully reproducible

# ---------------------------------------------------------------------------
# CEC2017-style benchmark functions (F1–F12)
# Each has a fixed random shift vector seeded deterministically.
# ---------------------------------------------------------------------------

_shift_rng = np.random.RandomState(2017)


def _make_shift():
    return _shift_rng.uniform(LB * 0.9, UB * 0.9, DIM)


# Pre-generate all shift vectors once at import time
_SHIFTS = [_make_shift() for _ in range(12)]


def _f1(x):
    """Shifted Sphere."""
    z = x - _SHIFTS[0]
    return float(np.sum(z ** 2))


def _f2(x):
    """Shifted Schwefel 2.22."""
    z = np.abs(x - _SHIFTS[1])
    return float(np.sum(z) + np.prod(z))


def _f3(x):
    """Shifted Rosenbrock."""
    z = x - _SHIFTS[2]
    return float(np.sum(100.0 * (z[1:] - z[:-1] ** 2) ** 2 + (z[:-1] - 1) ** 2))


def _f4(x):
    """Shifted Non-Continuous Rastrigin."""
    z = x - _SHIFTS[3]
    y = np.where(np.abs(z) >= 0.5, np.round(2.0 * z) / 2.0, z)
    A = 10.0
    return float(A * DIM + np.sum(y ** 2 - A * np.cos(2 * np.pi * y)) + 400.0)


def _f5(x):
    """Shifted Rastrigin."""
    z = x - _SHIFTS[4]
    A = 10.0
    return float(A * DIM + np.sum(z ** 2 - A * np.cos(2 * np.pi * z)))


def _f6(x):
    """Shifted Ackley."""
    z = x - _SHIFTS[5]
    a, b, c = 20.0, 0.2, 2 * np.pi
    t1 = -a * np.exp(-b * np.sqrt(np.mean(z ** 2)))
    t2 = -np.exp(np.mean(np.cos(c * z)))
    return float(t1 + t2 + a + np.e)


def _f7(x):
    """Shifted Griewank."""
    z = x - _SHIFTS[6]
    idx = np.arange(1, DIM + 1)
    return float(np.sum(z ** 2) / 4000.0 - np.prod(np.cos(z / np.sqrt(idx))) + 1.0)


def _f8(x):
    """Shifted Schwefel 2.22 (variant)."""
    z = x - _SHIFTS[7]
    return float(np.sum(np.abs(z)) + np.prod(np.abs(z)))


def _f9(x):
    """Shifted Step."""
    z = x - _SHIFTS[8]
    return float(np.sum((np.floor(z + 0.5)) ** 2))


def _f10(x):
    """Shifted Quartic (with noise)."""
    z = x - _SHIFTS[9]
    idx = np.arange(1, DIM + 1)
    return float(np.sum(idx * z ** 4) + np.random.rand())


def _f11(x):
    """Shifted Levy."""
    z = x - _SHIFTS[10]
    w = 1.0 + (z - 1.0) / 4.0
    t1 = np.sin(np.pi * w[0]) ** 2
    t2 = np.sum((w[:-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1) ** 2))
    t3 = (w[-1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[-1]) ** 2)
    return float(t1 + t2 + t3)


def _f12(x):
    """Shifted Zakharov."""
    z = x - _SHIFTS[11]
    idx = np.arange(1, DIM + 1)
    s = 0.5 * np.sum(idx * z)
    return float(np.sum(z ** 2) + s ** 2 + s ** 4)


_FUNCS = [_f1, _f2, _f3, _f4, _f5, _f6, _f7, _f8, _f9, _f10, _f11, _f12]
_FUNC_NAMES = [f"F{i+1}" for i in range(len(_FUNCS))]

# ---------------------------------------------------------------------------
# Random-search baseline (pre-computed at import time, fixed seed)
# ---------------------------------------------------------------------------

_baseline_rng = np.random.RandomState(9999)


def _random_search_baseline(fobj, n_samples=5000):
    """Best-of-n_samples uniform random search — simple, repeatable baseline."""
    xs = _baseline_rng.uniform(LB, UB, (n_samples, DIM))
    return float(min(fobj(x) for x in xs))


# Compute baselines once; reused every evaluate() call
_BASELINES = [_random_search_baseline(f) for f in _FUNCS]

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(bsa_fn) -> float:
    """Run bsa_fn on each of the 12 benchmark functions, rank vs baseline,
    return −mean_rank (higher is better — autoresearch maximises this scalar).

    Ranking per function:
      rank 1 (best)  if BSA mean fitness ≤ random-search baseline
      rank 2 (worse) if BSA mean fitness >  random-search baseline

    Mean rank = average rank across all 12 functions.
    Returned value = −mean_rank  (so lower mean rank → higher returned value).

    bsa_fn signature: (N, max_fes, lb, ub, dim, fobj) -> float (best fitness)
    """
    ranks = []
    for fobj, baseline in zip(_FUNCS, _BASELINES):
        run_results = []
        for seed in SEEDS:
            np.random.seed(seed)
            best = bsa_fn(N, MAX_FES, LB, UB, DIM, fobj)
            run_results.append(float(best))
        bsa_mean = float(np.mean(run_results))
        rank = 1 if bsa_mean <= baseline else 2
        ranks.append(rank)
    mean_rank = float(np.mean(ranks))
    return -mean_rank  # negate: higher returned value = lower rank = better


# ---------------------------------------------------------------------------
# Main — smoke-test only
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"N={N}, DIM={DIM}, MAX_FES={MAX_FES}, N_RUNS={N_RUNS}")
    print(f"Benchmarks: {_FUNC_NAMES}")
    print("Random-search baselines:")
    for name, bl in zip(_FUNC_NAMES, _BASELINES):
        print(f"  {name}: {bl:.4f}")
    print("\nprepare.py looks good.")
