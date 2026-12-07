"""analyze_sensitivity.py  (Membre 4)

Analyse de l'étude de sensibilité (lit results/sensitivity/raw_results.csv,
écrit par experiments.run_sensitivity).

Sorties :
    results/sensitivity/summary_sensitivity.csv  (moyenne, médiane, écart-type, succès, test vs défaut)
    results/sensitivity/sensitivity.png          (boîtes à moustaches, 1 colonne par paramètre)

Lancer depuis la racine du projet :
    python -m analysis.analyze_sensitivity
"""
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.metrics import summarize, compare
from experiments.run_experiments import make_problems
from experiments.run_sensitivity import GRID, DEFAULTS, OUT_DIR, config_name


def load_bests(out_dir=OUT_DIR):
    bests = {}
    with open(os.path.join(out_dir, "raw_results.csv")) as f:
        for row in csv.DictReader(f):
            bests.setdefault((row["problem"], row["method"]), {})[int(row["seed"])] = float(row["best"])
    return bests


def values_of(param):
    return sorted(set(GRID[param]) | {DEFAULTS[param]})


def build_table(problems, bests):
    rows = []
    for p in problems:
        ref = bests[(p.name, "default")]
        for param in GRID:
            for value in values_of(param):
                name = config_name(param, value)
                other = bests[(p.name, name)]
                seeds = sorted(set(ref) & set(other))
                a = [other[s] for s in seeds]
                row = {"problem": p.name, "param": param, "value": value, "config": name}
                row.update(summarize(a, p))
                if name != "default":
                    # wins = la configuration est meilleure que la configuration par défaut
                    row.update(compare(a, [ref[s] for s in seeds]))
                rows.append(row)
    tests = [r for r in rows if "p_value" in r]
    corrected = 0.05 / len(tests) if tests else 0.05
    for r in tests:
        r["significant"] = r["p_value"] < corrected
    return rows, corrected


def print_table(rows, corrected):
    print(f"Sensibilité du GA hybride (test vs 'default', Bonferroni {corrected:.4f})")
    h = (f"{'problem':<16}{'config':<18}{'mean':>11}{'median':>11}{'std':>11}"
         f"{'success':>9}{'W/T/L':>10}{'p-value':>11}{'signif.':>9}")
    print(h)
    print("-" * len(h))
    for r in rows:
        wtl = f"{r['wins']}/{r['ties']}/{r['losses']}" if "wins" in r else "-"
        pv = f"{r['p_value']:.3g}" if "p_value" in r else "-"
        sg = str(r["significant"]) if "significant" in r else "-"
        print(f"{r['problem']:<16}{r['config']:<18}{r['mean']:>11.4g}{r['median']:>11.4g}"
              f"{r['std']:>11.4g}{r['success_rate']:>9.2f}{wtl:>10}{pv:>11}{sg:>9}")


def save_table(rows, out_dir=OUT_DIR):
    fields = ["problem", "param", "value", "config", "best", "mean", "median", "std",
              "success_rate", "wins", "ties", "losses", "median_diff", "p_value", "significant"]
    with open(os.path.join(out_dir, "summary_sensitivity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def plot(problems, bests, out_dir=OUT_DIR):
    params = list(GRID)
    fig, axes = plt.subplots(len(problems), len(params),
                             figsize=(4.2 * len(params), 3.4 * len(problems)), squeeze=False)
    for i, p in enumerate(problems):
        for j, param in enumerate(params):
            ax = axes[i][j]
            vals = values_of(param)
            data = [[bests[(p.name, config_name(param, v))][s]
                     for s in sorted(bests[(p.name, config_name(param, v))])] for v in vals]
            ax.boxplot(data, showfliers=True)
            ax.set_xticks(range(1, len(vals) + 1))
            ax.set_xticklabels([f"{v}*" if v == DEFAULTS[param] else str(v) for v in vals])
            if p.optimum == 0:
                ax.set_yscale("log")
            ax.set_title(f"{p.name} : {param}")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Meilleure valeur")
    fig.suptitle("Sensibilité du GA hybride (* = valeur par défaut, 30 runs)")
    fig.tight_layout()
    out = os.path.join(out_dir, "sensitivity.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Figure enregistrée :", out)


if __name__ == "__main__":
    problems = make_problems()
    bests = load_bests()
    rows, corrected = build_table(problems, bests)
    print_table(rows, corrected)
    save_table(rows)
    plot(problems, bests)