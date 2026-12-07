import csv
import json
import os
import time

import numpy as np

from problems.rastrigin import Rastrigin
from problems.rosenbrock import Rosenbrock
from problems.tsp import TSP
from algorithms.genetic_algorithm import GeneticAlgorithm
from algorithms.hybrid_ga import HybridGA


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


def make_ga(cls, pop_size=50, n_elite=1, **params):
    """Fabrique une méthode compatible avec run_all : method(problem, budget, seed).

    cls    : GeneticAlgorithm (politique fixe, params : fixed_strategy)
             ou HybridGA (jeu évolutionnaire, params : alpha, epsilon, update_period)
    Le budget (en évaluations) est converti en nombre de générations :
        budget = pop + G * (pop - elite)
    """
    def method(problem, budget, seed):
        n_generations = (budget - pop_size) // (pop_size - n_elite)
        if n_generations < 1:
            raise ValueError("budget trop petit pour cette taille de population")
        ga = cls(problem, pop_size=pop_size, n_generations=n_generations,
                 n_elite=n_elite, seed=seed, **params)
        r = ga.run()

        # Après la génération g, le GA a utilisé pop + g * (pop - elite) évaluations.
        history = [(pop_size + g * (pop_size - n_elite), float(problem.to_value(b)))
                   for g, b in enumerate(r.best_history)]
        return {
            "best": float(problem.to_value(r.best_fitness)),
            "history": history,
            "proportions": r.proportion_history,
            "strategy_counts": r.strategy_counts,
        }
    return method


def run_all(problems, methods, budget, seeds, out_dir="results"):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    histories = {}
    proportions = {}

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
                if "proportions" in result:
                    proportions[key] = np.asarray(result["proportions"])
            print("done:", problem.name, method_name)

    with open(os.path.join(out_dir, "raw_results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["problem", "method", "seed", "best", "time"])
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(out_dir, "histories.json"), "w") as f:
        json.dump(histories, f, default=float)

    # Proportions des stratégies à chaque génération (pour les courbes de la Partie F).
    # Relecture : np.load("results/proportions.npz")["Rastrigin_10D|ga_hybrid|0"]  -> (G+1, K)
    np.savez_compressed(os.path.join(out_dir, "proportions.npz"), **proportions)


BUDGET = 20000
SEEDS = range(30)


def make_problems():
    return [Rastrigin(dim=10), Rosenbrock(dim=10), TSP("data/berlin52.tsp")]


def make_methods():
    return {
        "random_search": random_search,
        "ga_classic": make_ga(GeneticAlgorithm),                      # politique équilibrée (indice 1)
        "ga_explore": make_ga(GeneticAlgorithm, fixed_strategy=0),    # exploration seule
        "ga_exploit": make_ga(GeneticAlgorithm, fixed_strategy=2),    # exploitation seule
        "ga_hybrid": make_ga(HybridGA),                               # jeu évolutionnaire
    }


if __name__ == "__main__":
    run_all(make_problems(), make_methods(), BUDGET, SEEDS)