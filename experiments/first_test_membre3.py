"""first_test_membre3.py  (Membre 3)

PREMIER TEST : GA classique vs GA hybride, 30 exécutions indépendantes par
algorithme et par problème, graines appariées (même graine -> même population
initiale pour les deux algorithmes).

Ce n'est PAS l'expérimentation complète de la Partie E (c'est le travail du
membre 4 : 2 familles de problèmes officielles, étude de sensibilité, etc.).
Les deux problèmes ci-dessous sont de petits problèmes de test, définis ici pour
que le script soit autonome.

Sorties (dossier results/) :
    first_test_summary.json, first_test_runs.csv,
    first_test_convergence.png, first_test_proportions.png

Lancer depuis la racine du projet :
    python -m experiments.first_test_membre3
Autres bibliothèques : SciPy (test de Wilcoxon) et Matplotlib (figures).
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algorithms.genetic_algorithm import GeneticAlgorithm  # noqa: E402
from algorithms.hybrid_ga import HybridGA                   # noqa: E402

N_RUNS = 30
POP = 50
RESULTS = os.path.join(ROOT, "results")


# ---------------------------------------------------------------------- #
# Deux problèmes de test (le membre 4 fournira les versions officielles)
# ---------------------------------------------------------------------- #
class KnapsackTest:
    """Sac à dos 0/1, 100 objets, capacité = 50 % du poids total.
    Fitness = valeur - pénalité de dépassement (la pénalité rend tout dépassement non rentable)."""
    encoding = "binary"
    name = "Sac à dos (100 objets)"
    minimize = False

    def __init__(self, n=100, instance_seed=2026):
        rng = np.random.default_rng(instance_seed)
        self.n_genes = n
        self.w = rng.integers(5, 51, size=n)
        self.v = rng.integers(10, 101, size=n)
        self.capacity = int(0.5 * self.w.sum())
        self.penalty = float((self.v / self.w).max())
        self.optimum = self._dp_optimum()

    def _dp_optimum(self):
        best = np.zeros(self.capacity + 1, dtype=np.int64)
        for wi, vi in zip(self.w, self.v):
            best[wi:] = np.maximum(best[wi:], best[:-wi] + vi) if wi <= self.capacity else best[wi:]
        return float(best[self.capacity])

    def fitness(self, x):
        weight = float(np.dot(x, self.w))
        value = float(np.dot(x, self.v))
        return value - self.penalty * max(0.0, weight - self.capacity)


class RastriginTest:
    """Rastrigin, dimension 10, [-5.12, 5.12]^10. Minimum 0. Fitness = -f."""
    encoding = "real"
    name = "Rastrigin (dim 10)"
    minimize = True
    optimum = 0.0

    def __init__(self, dim=10):
        self.n_genes, self.lower, self.upper = dim, -5.12, 5.12

    def fitness(self, x):
        return -float(10 * x.size + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


CONFIGS = [(KnapsackTest(), 100), (RastriginTest(), 200)]   # (problème, générations)


def run_all(problem, n_gen, n_runs=N_RUNS):
    out = {"classique": [], "hybride": []}
    for seed in range(n_runs):
        out["classique"].append(GeneticAlgorithm(problem, pop_size=POP, n_generations=n_gen,
                                                 seed=seed).run())
        out["hybride"].append(HybridGA(problem, pop_size=POP, n_generations=n_gen,
                                       seed=seed).run())
    return out


def natural(problem, fitness):
    """Valeur dans l'unité du problème (Rastrigin : f = -fitness)."""
    return -fitness if problem.minimize else fitness


def stats(problem, runs):
    vals = np.array([natural(problem, r.best_fitness) for r in runs])
    t = np.array([r.time_sec for r in runs])
    return {"best": float(vals.min() if problem.minimize else vals.max()),
            "mean": float(vals.mean()), "std": float(vals.std(ddof=1)),
            "median": float(np.median(vals)), "worst": float(vals.max() if problem.minimize else vals.min()),
            "time_mean_s": float(t.mean()), "values": vals.tolist()}


def main():
    from scipy.stats import wilcoxon
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(RESULTS, exist_ok=True)
    summary, rows, all_runs = {}, [], {}
    for problem, n_gen in CONFIGS:
        runs = run_all(problem, n_gen)
        all_runs[problem.name] = (problem, n_gen, runs)
        s_c, s_h = stats(problem, runs["classique"]), stats(problem, runs["hybride"])
        diff = np.array(s_h["values"]) - np.array(s_c["values"])
        if np.allclose(diff, 0):
            p_val = p_two = 1.0
        else:
            alt = "less" if problem.minimize else "greater"     # H1 : l'hybride est meilleur
            p_val = float(wilcoxon(s_h["values"], s_c["values"], alternative=alt).pvalue)
            p_two = float(wilcoxon(s_h["values"], s_c["values"]).pvalue)
        wins = int(np.sum(diff < 0) if problem.minimize else np.sum(diff > 0))
        losses = int(np.sum(diff > 0) if problem.minimize else np.sum(diff < 0))
        summary[problem.name] = {
            "generations": n_gen, "pop_size": POP, "n_runs": N_RUNS,
            "evaluations": runs["classique"][0].n_evaluations,
            "optimum": problem.optimum,
            "classique": {k: v for k, v in s_c.items() if k != "values"},
            "hybride": {k: v for k, v in s_h.items() if k != "values"},
            "wilcoxon_p_hybride_meilleur": p_val, "wilcoxon_p_bilateral": p_two,
            "victoires_hybride": wins, "defaites_hybride": losses,
            "egalites": N_RUNS - wins - losses,
            "surcout_temps": s_h["time_mean_s"] / s_c["time_mean_s"],
            "proportions_finales_moyennes": np.mean(
                [r.proportion_history[-1] for r in runs["hybride"]], axis=0).tolist(),
            "noms_strategies": runs["hybride"][0].strategy_names,
        }
        for algo in ("classique", "hybride"):
            for seed, r in enumerate(runs[algo]):
                rows.append([problem.name, algo, seed, natural(problem, r.best_fitness),
                             r.n_evaluations, round(r.time_sec, 4)])

    with open(os.path.join(RESULTS, "first_test_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(os.path.join(RESULTS, "first_test_runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["probleme", "algorithme", "graine", "meilleure_valeur", "evaluations", "temps_s"])
        w.writerows(rows)

    # ------------------------- figures ---------------------------------- #
    C_CLASSIC, C_HYBRID = "#0072B2", "#D55E00"
    STRAT_COL = ["#CC79A7", "#0072B2", "#009E73"]
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, (pname, (problem, n_gen, runs)) in zip(axes, all_runs.items()):
        for algo, col, ls in (("classique", C_CLASSIC, "-"), ("hybride", C_HYBRID, "--")):
            curves = np.array([[natural(problem, v) for v in r.best_history] for r in runs[algo]])
            m, sd = curves.mean(axis=0), curves.std(axis=0, ddof=1)
            ax.plot(m, color=col, ls=ls, lw=2, label="GA " + algo)
            ax.fill_between(range(len(m)), m - sd, m + sd, color=col, alpha=0.12, lw=0)
        ax.set_title(pname)
        ax.set_xlabel("Génération")
        ax.set_ylabel("Meilleure valeur (f, à minimiser)" if problem.minimize
                      else "Meilleure valeur (à maximiser)")
        if problem.minimize:
            ax.set_yscale("log")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False)
    fig.suptitle("Convergence moyenne sur 30 exécutions (bande = ± 1 écart-type)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "first_test_convergence.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (pname, (problem, n_gen, runs)) in zip(axes, all_runs.items()):
        H = np.array([r.proportion_history for r in runs["hybride"]]).mean(axis=0)
        for k, nm in enumerate(runs["hybride"][0].strategy_names):
            ax.plot(H[:, k], color=STRAT_COL[k], lw=2, ls=("-", "--", ":")[k], label=nm)
        ax.set_title(pname)
        ax.set_xlabel("Génération")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Proportion moyenne x_k")
    axes[0].legend(frameon=False, title="Stratégie")
    fig.suptitle("Évolution des proportions du jeu (moyenne sur 30 exécutions)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "first_test_proportions.png"), dpi=200)
    plt.close(fig)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
