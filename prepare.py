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
N_RUNS  = 30            # independent runs for statistical reliability
FUNC_ID = 4             # CEC2017 F4 (non-continuous shifted Rastrigin)
SEEDS   = list(range(N_RUNS))  # fixed seeds → fully reproducible

# ---------------------------------------------------------------------------
# CEC2017 F4 — Non-Continuous Shifted Rastrigin's Function
# Shift vector is fixed by a seeded RNG so it is stable across calls.
# ---------------------------------------------------------------------------

_shift_rng = np.random.RandomState(2017)
_SHIFT = _shift_rng.uniform(LB * 0.9, UB * 0.9, DIM)  # fixed shift vector


def _cec2017_f4(x: np.ndarray) -> float:
    """CEC2017 F4: Non-Continuous Shifted Rastrigin's Function."""
    z = x - _SHIFT
    # Non-continuous transformation (rounds components outside [-0.5, 0.5])
    y = np.where(np.abs(z) >= 0.5, np.round(2.0 * z) / 2.0, z)
    # Rastrigin
    A = 10.0
    return A * DIM + float(np.sum(y ** 2 - A * np.cos(2 * np.pi * y))) + 400.0


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(bsa_fn) -> float:
    """Run bsa_fn N_RUNS times with fixed seeds, return -mean_fitness.

    Higher is better — autoresearch maximises the returned scalar.
    bsa_fn signature: (N, max_fes, lb, ub, dim, fobj) -> float (best fitness)
    """
    results = []
    for seed in SEEDS:
        np.random.seed(seed)
        best = bsa_fn(N, MAX_FES, LB, UB, DIM, _cec2017_f4)
        results.append(float(best))
    mean_fitness = float(np.mean(results))
    return -mean_fitness  # negate: higher returned value = lower fitness = better


# ---------------------------------------------------------------------------
# Main — smoke-test only
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"N={N}, DIM={DIM}, MAX_FES={MAX_FES}, N_RUNS={N_RUNS}")
    print(f"CEC2017 F{FUNC_ID} bounds: [{LB}, {UB}]")
    # Quick sanity check on the objective
    x0 = np.zeros(DIM)
    print(f"f4(zeros) = {_cec2017_f4(x0):.4f}  (expected ~400.0 at shift, lower near optimum)")
    print("prepare.py looks good.")
