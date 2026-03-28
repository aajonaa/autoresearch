# autoresearch — BSA / CEC2017 Edition

This is an autonomous experiment loop for improving a BSA (Backtracking Search
Optimisation Algorithm) on CEC2017 benchmark functions.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar28`).
   The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current master.
3. **Read the in-scope files**: Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, seeds, and `evaluate()`. Do not modify.
   - `train.py` — the only file you modify each experiment.
4. **Initialize results.tsv**: Create `results.tsv` with just the header row.
   The baseline will be recorded after the first run.
5. **Confirm and go**: Confirm setup looks good, then start experimenting.

## Goal

Maximize the metric returned by `evaluate(bsa)` in `prepare.py`.

- `evaluate()` runs BSA for **N_RUNS=30** independent trials on **CEC2017 F4** (dim=30).
- It returns **−mean_fitness** — so higher returned value = lower fitness = better.
- Budget: **MAX_FES = 300,000** function evaluations per run.
- Baseline (random F=3*randn): metric ≈ −15234.8

## Experimentation

Run an experiment simply as:
```
uv run train.py
```

**What you CAN change in train.py:**
- `get_scale_factor()`: distribution, adaptive schedules, per-dim F
- `mutation()`: update equation — add best-individual term, archives, etc.
- `build_crossover_map()`: strategy or probability per branch
- `boundary_control()`: reflection, modulo, random reinit
- The main `bsa()` loop: history update condition, selection pressure, restarts

**What you MUST NOT change:**
- `prepare.py` — CEC function, seeds, N_RUNS, DIM are all fixed
- The `evaluate(bsa)` call and `print(f"metric: ...")` at the bottom of `train.py`
- `N=30`, `MAX_FES=300,000`, `LB=-100`, `UB=100`
- The `bsa()` function signature: **must remain** `def bsa(N, max_fes, lb, ub, dim, fobj)` — `prepare.py` calls it positionally as `bsa_fn(N, MAX_FES, LB, UB, DIM, fobj)`
- `pyproject.toml` — dependency changes require human approval

## Experiment process

1. Read the current `train.py` carefully.
2. Propose **ONE** focused change with a clear hypothesis.
3. Run: `uv run train.py`
4. Compare the printed metric to the current best.
5. If improved: commit with a message like `adaptive F: -12345.6 → -11980.3`
6. If worse: `git checkout train.py` and try a different direction.
7. Log every run (pass or fail) to `results.tsv`.

## Domain knowledge

- BSA literature shows **adaptive F** (decaying over FEs) improves convergence.
- Adding a **best-individual attraction** term (DE/current-to-best) often helps.
- The random shuffle of `historyX` is key to BSA's diversity — don't remove it.
- Reflection boundary control tends to outperform hard clipping.
- Cauchy-distributed F can escape local optima better than Gaussian.

## NEVER STOP

Once the experiment loop has begun, do NOT pause to ask the human if you should
continue. Run experiments indefinitely until manually interrupted. If you run out
of ideas, read BSA/DE papers, re-examine near-misses, try bolder changes.

## results.tsv format

```
step\thypothesis\tmetric\tstatus\tnotes
```
- `status`: `improved`, `worse`, `crash`
- `metric`: the printed float, or `crash` if the run failed
