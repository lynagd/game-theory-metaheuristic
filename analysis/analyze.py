import csv
import json
import os

import numpy as np

from experiments.metrics import summarize, convergence_summary, compare
from experiments.run_experiments import make_problems, BUDGET


def load_results(out_dir="results"):
    bests, times = {}, {}
    with open(os.path.join(out_dir, "raw_results.csv")) as f:
        for row in csv.DictReader(f):
            key = (row["problem"], row["method"])
            bests.setdefault(key, {})[int(row["seed"])] = float(row["best"])
            times.setdefault(key, {})[int(row["seed"])] = float(row["time"])

    with open(os.path.join(out_dir, "histories.json")) as f:
        histories = json.load(f)

    return bests, times, histories

def build_table(problems, bests, times, histories, budget):
    table = []
    for problem in problems:
        for (pname, method), by_seed in sorted(bests.items()):
            if pname != problem.name:
                continue

            seeds = sorted(by_seed)
            values = [by_seed[s] for s in seeds]
            hists = [histories[f"{pname}|{method}|{s}"] for s in seeds]

            row = {"problem": pname, "method": method, "runs": len(seeds)}
            row.update(summarize(values, problem))

            conv = convergence_summary(hists, problem, budget)
            row["n_reached"] = conv["n_reached"]
            row["mean_evals_to_target"] = conv["mean_evals_to_target"]
            row["mean_time"] = float(np.mean([times[(pname, method)][s] for s in seeds]))
            table.append(row)
    return table

def print_table(table):
    header = f"{'problem':<16}{'method':<16}{'best':>12}{'mean':>12}{'median':>12}{'std':>12}{'success':>9}{'reached':>9}{'evals':>10}{'time(s)':>9}"
    print(header)
    print("-" * len(header))
    for r in table:
        print(f"{r['problem']:<16}{r['method']:<16}{r['best']:>12.4g}{r['mean']:>12.4g}"
              f"{r['median']:>12.4g}{r['std']:>12.4g}{r['success_rate']:>9.2f}"
              f"{str(r['n_reached']) + '/' + str(r['runs']):>9}"
              f"{r['mean_evals_to_target']:>10.0f}{r['mean_time']:>9.2f}")


def save_table(table, out_dir="results"):
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        writer.writeheader()
        writer.writerows(table)

def build_comparisons(problems, bests, reference, alpha=0.05):
    rows = []
    for problem in problems:
        ref = bests.get((problem.name, reference))
        if ref is None:
            continue
        for (pname, method), other in sorted(bests.items()):
            if pname != problem.name or method == reference:
                continue
            seeds = sorted(set(ref) & set(other))
            a = [ref[s] for s in seeds]
            b = [other[s] for s in seeds]
            row = {"problem": pname, "reference": reference,
                   "other": method, "pairs": len(seeds)}
            row.update(compare(a, b))
            rows.append(row)

    corrected = alpha / len(rows) if rows else alpha
    for row in rows:
        row["significant"] = row["p_value"] < corrected
    return rows, corrected


def print_comparisons(rows, corrected):
    print(f"\nWilcoxon tests (Bonferroni threshold: {corrected:.4f})")
    header = f"{'problem':<16}{'reference':<14}{'vs':<16}{'W/T/L':>10}{'median diff':>14}{'p-value':>12}{'signif.':>9}"
    print(header)
    print("-" * len(header))
    for r in rows:
        wtl = f"{r['wins']}/{r['ties']}/{r['losses']}"
        print(f"{r['problem']:<16}{r['reference']:<14}{r['other']:<16}{wtl:>10}"
              f"{r['median_diff']:>14.4g}{r['p_value']:>12.3g}{str(r['significant']):>9}")


def save_comparisons(rows, out_dir="results"):
    if not rows:
        return
    with open(os.path.join(out_dir, "comparisons.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


REFERENCE = "ga_hybrid"

if __name__ == "__main__":
    bests, times, histories = load_results()
    problems = make_problems()

    table = build_table(problems, bests, times, histories, BUDGET)
    print_table(table)
    save_table(table)

    rows, corrected = build_comparisons(problems, bests, REFERENCE)
    print_comparisons(rows, corrected)
    save_comparisons(rows)