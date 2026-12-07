"""run_ablation.py  (Membre 4)

Expérience de CONTRÔLE : le jeu apporte-t-il quelque chose au-delà du plancher ?

Dans nos résultats, le jeu converge vers environ (0.05, 0.05, 0.90) sur tous les
problèmes. On lance donc un GA qui utilise ce mélange FIXE dès la génération 0
(aucune mise à jour du jeu), avec le même budget et les mêmes graines, et on le
compare au GA hybride (results/raw_results.csv, méthode ga_hybrid).
  - si les deux sont équivalents : la dynamique du réplicateur n'apporte rien
    de plus que ce mélange ;
  - si l'hybride est meilleur : l'adaptation au cours du temps a un effet.

Lancer depuis la racine du projet (après run_experiments) :
    python -m experiments.run_ablation
    python -m experiments.run_ablation 2     # test rapide
Sorties : results/ablation/ (résultats bruts) + results/ablation/comparison.csv
"""
import csv
import os
import sys

import numpy as np

from algorithms.hybrid_ga import HybridGA
from experiments.metrics import compare
from experiments.run_experiments import make_ga, make_problems, run_all, BUDGET

MIX = [0.05, 0.05, 0.90]            # exploration, équilibrée, exploitation
OUT_DIR = os.path.join("results", "ablation")


class StaticMixGA(HybridGA):
    """GA hybride dont les proportions sont figées (le jeu n'est jamais mis à jour)."""

    name = "GA mélange statique"

    def _begin_run(self, game_rng):
        super()._begin_run(game_rng)
        self.game.set_proportions(MIX)

    def _after_evaluation(self, strategy_idx, parent_mean_fit, child_fit):
        pass


def read_bests(path, method):
    out = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["method"] == method:
                out.setdefault(row["problem"], {})[int(row["seed"])] = float(row["best"])
    return out


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    problems = make_problems()
    run_all(problems, {"static_mix": make_ga(StaticMixGA)}, BUDGET,
            range(n_seeds), out_dir=OUT_DIR)

    static = read_bests(os.path.join(OUT_DIR, "raw_results.csv"), "static_mix")
    hybrid = read_bests(os.path.join("results", "raw_results.csv"), "ga_hybrid")

    rows = []
    for p in problems:
        seeds = sorted(set(static[p.name]) & set(hybrid[p.name]))
        a = [static[p.name][s] for s in seeds]     # mélange statique
        b = [hybrid[p.name][s] for s in seeds]     # hybride (jeu actif)
        row = {"problem": p.name, "pairs": len(seeds),
               "median_static": float(np.median(a)), "median_hybrid": float(np.median(b)),
               "mean_static": float(np.mean(a)), "mean_hybrid": float(np.mean(b))}
        row.update(compare(a, b))                  # wins = le mélange statique est meilleur
        rows.append(row)

    corrected = 0.05 / len(rows)
    print(f"\nMélange statique {MIX} vs GA hybride (Wilcoxon, seuil Bonferroni {corrected:.4f})")
    print(f"{'problem':<16}{'med static':>12}{'med hybrid':>12}{'W/T/L':>10}{'p-value':>12}{'signif.':>9}")
    for r in rows:
        r["significant"] = r["p_value"] < corrected
        print(f"{r['problem']:<16}{r['median_static']:>12.4g}{r['median_hybrid']:>12.4g}"
              f"{str(r['wins']) + '/' + str(r['ties']) + '/' + str(r['losses']):>10}"
              f"{r['p_value']:>12.3g}{str(r['significant']):>9}")
    print("(W = le mélange statique est meilleur que l'hybride)")

    with open(os.path.join(OUT_DIR, "comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)