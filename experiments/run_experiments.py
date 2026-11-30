import csv
import json
import os
import time

import numpy as np

from problems.rastrigin import Rastrigin
from problems.rosenbrock import Rosenbrock
from problems.tsp import TSP
from algorithms.simple_ga import make_ga

def random_search(problem, budget, seed):
    rng = np.random.default_rng(seed)
    best = np.inf
    history = []
    for evaluations in range(1, budget + 1):
        value = problem.evaluate(problem.random_solution(rng))
        if value < best:
            best = value
            history.append((evaluations, best))
    return {"best": best, "history": history}

def run_all(problems, methods, budget, seeds, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    histories = {}

    for problem in problems:
        for method_name, method in methods.items():
            for seed in seeds:
                start = time.perf_counter()
                result = method(problem, budget, seed)
                elapsed = time.perf_counter() - start

                rows.append({
                    "problem": problem.name,
                    "method": method_name,
                    "seed": seed,
                    "best": result["best"],
                    "time": elapsed,
                })
                key = f"{problem.name}|{method_name}|{seed}"
                histories[key] = result["history"]
            print("done:", problem.name, method_name)

    with open(os.path.join(out_dir, "raw_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["problem", "method", "seed", "best", "time"])
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(out_dir, "histories.json"), "w") as f:
        json.dump(histories, f, default=float)


BUDGET = 20000
SEEDS = range(30)


def make_problems():
    return [Rastrigin(dim=10), Rosenbrock(dim=10), TSP("data/berlin52.tsp")]


def make_methods():
    return {
        "random_search": random_search,
        "ga_fixed": make_ga("fixed"),
        "ga_uniform": make_ga("uniform"),
    }


if __name__ == "__main__":
    run_all(make_problems(), make_methods(), BUDGET, SEEDS)