# Game Theory in a Metaheuristic

M2 IV project (supervised by Dr Djamila Dahmani).

We replace the fixed reproduction settings of a genetic algorithm (GA) with an
**evolutionary game**. Each child is produced with a reproduction policy
(crossover + mutation) drawn from a mixed strategy `x = (x_1, ..., x_K)`, and `x`
is updated every generation by the **replicator dynamics**, using the
fitness improvement each policy brings as its payoff.

The goal is to test honestly whether this adaptive scheme brings anything over a
classic GA with a fixed policy.

---

## The model in short

**Players / strategies.** Three reproduction policies (`game_theory/strategies.py`):

| Index | Name         | Crossover | Mutation rate (per gene) | Mutation scale (real genes) |
|-------|--------------|-----------|--------------------------|-----------------------------|
| 0     | exploration  | uniform   | 0.10                     | 0.30                        |
| 1     | equilibree   | two-point | 0.02                     | 0.10                        |
| 2     | exploitation | one-point | 0.005                    | 0.02                        |

The classic GA always uses strategy 1 (`equilibree`). Permutation problems (TSP)
use order crossover (OX) and swap mutation whatever the strategy; only the
mutation rate differs.

**Payoff** (`game_theory/payoff.py`), computed once per generation:

1. `delta_i = f(child_i) - mean(f(parent_1), f(parent_2))`  (Eq. 2)
2. `g_k` = mean of `delta_i` over the children of strategy k  (Eq. 3)
3. `u_k = (g_k - g_min) / (g_max - g_min + eta)`, min-max normalisation to [0, 1]  (Eq. 4)

**Update** (`game_theory/game_model.py`):

4. `u_bar = sum_k x_k * u_k`  (Eq. 5)
5. `x_k <- x_k + alpha * x_k * (u_k - u_bar)`  (Eq. 6, discrete replicator dynamics)
6. `x_k <- max(x_k, epsilon)`, then renormalise  (Eq. 7, minimum proportion)

Initial proportions are `1/K`. Parameters: `alpha = 0.5`, `epsilon = 0.05`,
`update_period = 1` (update the game every N generations).

**What the game changes in the GA, and nothing else.** `HybridGA` inherits from
`GeneticAlgorithm`. Population size (50), tournament selection (size 3),
generational replacement with 1 elite, and the evaluation budget are identical.
Only (1) which strategy each child receives and (2) the update after evaluation
differ. With the same seed, both algorithms start from the same initial
population (paired comparison).

---

## Project structure

```
algorithms/
    genetic_algorithm.py   Baseline GA, operators (crossover, OX, mutation), GAResult
    hybrid_ga.py           HybridGA: GA + replicator game
game_theory/
    strategies.py          Strategy definitions and proportions (StrategyPool)
    payoff.py              Payoffs (Eq. 2-4)
    game_model.py          Replicator update (Eq. 5-7) and logging
problems/
    base.py                Common problem interface
    rastrigin.py           Rastrigin (continuous, multimodal)
    rosenbrock.py          Rosenbrock (continuous, narrow valley)
    tsp.py                 TSP, TSPLIB EUC_2D instances (permutation encoding)
experiments/
    run_experiments.py     Main experiment: 5 methods x problems x 30 seeds
    run_sensitivity.py     Sensitivity study (alpha, epsilon, update_period)
    run_ablation.py        Control: static 5/5/90 mix vs hybrid
    metrics.py             Summary statistics, convergence, Wilcoxon test
    first_test_membre3.py  Early prototype (knapsack + Rastrigin). NOT part of the final pipeline.
analysis/
    analyze.py             Summary table + Wilcoxon comparisons
    plot_convergence.py    Convergence curves (mean and median)
    plot_proportions.py    Evolution of strategy proportions
    analyze_sensitivity.py Sensitivity tables and figure
tests/
    test_game_model.py     Game mechanics with simulated fitness
    test_hybrid_ga.py      GA + game integration (budget, validity, reproducibility)
    test_permutation.py    Permutation encoding (OX, swap mutation)
data/                      TSPLIB instances (berlin52, eil76, kroA100)
results/                   All outputs (CSV, JSON, NPZ, PNG)
report/                    Final report
```

---

## Installation

Python 3.8+ is required.

```bash
pip install -r requirements.txt
```

Dependencies: `numpy`, `scipy` (Wilcoxon test), `matplotlib` (figures), `pandas`.

---

## Experimental protocol

- **Problems (2 families):**
  - Continuous: Rastrigin 10D (`[-5.12, 5.12]^10`), Rosenbrock 10D (`[-5, 10]^10`)
  - Permutation: TSP `berlin52` (known optimum 7542)
- **Methods compared:** random search, classic GA (balanced policy), GA with
  exploration only, GA with exploitation only, hybrid GA (evolutionary game).
- **Budget:** 20,000 fitness evaluations per run for every method.
  Population 50, 1 elite, so about 407 generations.
- **Runs:** 30 independent runs per method and problem. The seeds `0..29` are the
  same for every method (paired design).
- **Measures:** best value, mean, standard deviation, median, success rate,
  evaluations to reach the target, mean time.
- **Success thresholds:** Rastrigin `f <= 1`, Rosenbrock `f <= 100`,
  TSP tour length `<= 1.25 x` known optimum.
- **Statistics:** paired two-sided Wilcoxon signed-rank test on the best value of
  each run, with a Bonferroni correction (threshold = 0.05 / number of
  comparisons in the table).
- **Sensitivity:** one parameter varied at a time, the others at their defaults:
  `alpha in {0.1, 0.5, 1.0}`, `epsilon in {0.01, 0.05, 0.10, 0.15}`,
  `update_period in {1, 5, 10}`. 30 runs each, same seeds.
- **Ablation:** a GA whose proportions are frozen at `(0.05, 0.05, 0.90)` from
  generation 0 (no game update), compared with the hybrid. It tests whether the
  replicator dynamics add anything beyond the mix they converge to.

---

## How to reproduce

Run everything from the project root, **in this order** (the ablation reads the
hybrid results written by the main experiment):

```bash
# 1. Main experiment (30 runs x 5 methods x 3 problems)
python -m experiments.run_experiments
python -m analysis.analyze
python -m analysis.plot_convergence
python -m analysis.plot_proportions

# 2. Sensitivity study
python -m experiments.run_sensitivity
python -m analysis.analyze_sensitivity

# 3. Ablation (needs step 1 to be done first)
python -m experiments.run_ablation
```

For a quick smoke test, `run_sensitivity` and `run_ablation` accept a number of
seeds, e.g. `python -m experiments.run_sensitivity 2`. Note that this
**overwrites** the files in `results/sensitivity/` and `results/ablation/`, so
re-run the full 30-seed versions afterwards.

The full pipeline takes a while (the sensitivity study alone runs 8 configurations
on 3 problems, 30 seeds each).

### Tests

```bash
python -m unittest tests.test_game_model tests.test_hybrid_ga tests.test_permutation -v
```

The tests check the mechanics (valid proportions, equal budget, reproducibility,
valid permutations), not performance.

---

## Outputs

| File | Content |
|------|---------|
| `results/raw_results.csv` | Best value and time for every run |
| `results/histories.json` | Best-so-far vs evaluations for every run |
| `results/proportions.npz` | Strategy proportions per generation for every run |
| `results/summary.csv` | Per problem and method: best, mean, std, median, success rate, evaluations to target, time |
| `results/comparisons.csv` | Wilcoxon tests, hybrid vs each other method |
| `results/convergence.png` | Convergence curves (mean and median over 30 runs) |
| `results/proportions_hybrid.png` | Evolution of strategy proportions |
| `results/sensitivity/summary_sensitivity.csv` | Sensitivity results and tests vs the default |
| `results/sensitivity/sensitivity.png` | Sensitivity boxplots |
| `results/ablation/comparison.csv` | Static mix vs hybrid |

---

## Main findings

See the report for the full discussion. In short:

- **The game converges fast and to the same place everywhere.** In 30/30 runs on
  all three problems, exploitation becomes dominant within about 5 to 8
  generations, and the mix ends near `(0.05, 0.05, 0.90)` (the epsilon floor on
  the two other strategies).
- **TSP (berlin52):** the hybrid is significantly better than the classic GA and
  the exploration-only GA, but worse than the exploitation-only GA.
- **Rastrigin:** the hybrid is significantly worse than the classic GA, because
  exploitation is a poor choice on this multimodal function.
- **Rosenbrock:** no significant difference between the GA variants.
- **Ablation:** a static `(0.05, 0.05, 0.90)` mix is statistically equivalent to
  the hybrid on Rastrigin and Rosenbrock, and better on berlin52. The adaptation
  over time adds little beyond the mix itself.
- **Sensitivity:** `epsilon` and `update_period` matter on Rastrigin (larger values
  force more exploration and help); `alpha` has no significant effect.
- **Interpretation:** the payoff measures the improvement of a child over its
  parents within a single generation, which favours low-mutation (safe) children.
  The limit comes from this myopic payoff rather than from the replicator
  dynamics.

---

## Notes

- Convention: the GA **maximises** fitness. Minimisation problems provide
  `fitness(x) = -f(x)`, and the experiment scripts convert back with `to_value`.
- The sensitivity study uses the same seeds as the main comparison. Any
  "tuned" configuration chosen from it is therefore selected on its own test
  data, which should be kept in mind when comparing it to the classic GA.
- `data/` also contains `eil76` and `kroA100`, and `tsp.py` knows their optima, but
  the final experiments only use `berlin52`.
