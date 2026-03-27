"""
Fixed evaluation harness for BSA / CEC2017 autoresearch experiments.

DO NOT MODIFY — this file is read-only.
It owns all fixed constants, seeding, and the evaluate() function.

Usage (one-time check):
    uv run prepare.py
"""

import numpy as np
from cec2017.functions import all_functions

# ---------------------------------------------------------------------------
# Fixed constants — never change
# ---------------------------------------------------------------------------

N       = 30            # population size
DIM     = 30            # problem dimension
MAX_FES = 10_000 * DIM  # 300 000 function evaluations
LB, UB  = -100.0, 100.0
N_RUNS  = 30            # independent runs for statistical reliability
FUNC_ID = 4             # CEC2017 function F4
SEEDS   = list(range(N_RUNS))  # fixed seeds → fully reproducible

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(bsa_fn) -> float:
    """Run bsa_fn N_RUNS times with fixed seeds, return -mean_fitness.

    Higher is better — autoresearch maximises the returned scalar.
    bsa_fn signature: (N, max_fes, lb, ub, dim, fobj) -> float (best fitness)
    """
    fobj = all_functions[FUNC_ID - 1]
    results = []
    for seed in SEEDS:
        np.random.seed(seed)
        best = bsa_fn(N, MAX_FES, LB, UB, DIM, fobj)
        results.append(float(best))
    mean_fitness = float(np.mean(results))
    return -mean_fitness  # negate: higher returned value = lower fitness = better

# ---------------------------------------------------------------------------
# Main — smoke-test only
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print(f"N={N}, DIM={DIM}, MAX_FES={MAX_FES}, N_RUNS={N_RUNS}")
    print(f"CEC2017 F{FUNC_ID} bounds: [{LB}, {UB}]")
    print("prepare.py looks good — nothing to download for BSA experiments.")
