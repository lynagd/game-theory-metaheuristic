"""run_payoffs.py

Relance UNIQUEMENT le GA hybride (même budget, mêmes graines que run_experiments)
en conservant les gains du jeu à chaque génération, pour vérifier l'hypothèse du
« gain myope » (Partie F). Ne modifie aucun résultat existant.

Lancer depuis la racine du projet :
    python -m experiments.run_payoffs
Sortie : results/payoffs.npz
    clés "<problème>|<graine>|u" : gains normalisés u_k, tableau (T, K)
         "<problème>|<graine>|g" : gains bruts g_k,      tableau (T, K)
         "<problème>|<graine>|n" : enfants par stratégie, tableau (T, K)
"""
import os

import numpy as np

from algorithms.hybrid_ga import HybridGA
from experiments.run_experiments import make_problems, BUDGET

POP, ELITE = 50, 1


def main(n_seeds=30, out_dir="results"):
    n_generations = (BUDGET - POP) // (POP - ELITE)      # même conversion que make_ga
    data = {}
    for problem in make_problems():
        for seed in range(n_seeds):
            r = HybridGA(problem, pop_size=POP, n_generations=n_generations,
                         n_elite=ELITE, seed=seed).run()
            data[f"{problem.name}|{seed}|u"] = r.payoff_history
            data[f"{problem.name}|{seed}|g"] = r.raw_gain_history
            data[f"{problem.name}|{seed}|n"] = r.strategy_counts
        print("done:", problem.name)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "payoffs.npz"), **data)
    print("Écrit :", os.path.join(out_dir, "payoffs.npz"))


if __name__ == "__main__":
    main()