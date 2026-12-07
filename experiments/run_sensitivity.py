"""run_sensitivity.py  (Membre 4)

Étude de sensibilité du GA hybride (Partie E) : on fait varier UN paramètre à la
fois (les autres restent à leur valeur par défaut), 30 exécutions par
configuration et par problème, mêmes graines pour toutes les configurations
(comparaison appariée).

Paramètres étudiés :
    alpha         : taux d'apprentissage de la dynamique du réplicateur
    epsilon       : proportion minimale de chaque stratégie (plancher)
    update_period : une mise à jour du jeu toutes les `update_period` générations

Lancer depuis la racine du projet :
    python -m experiments.run_sensitivity          # 30 graines (complet)
    python -m experiments.run_sensitivity 2        # test rapide (2 graines)
Sortie : results/sensitivity/ (même format que results/).
"""
import os
import sys

from algorithms.hybrid_ga import HybridGA
from experiments.run_experiments import make_ga, make_problems, run_all, BUDGET

OUT_DIR = os.path.join("results", "sensitivity")

# Valeurs par défaut de HybridGA
DEFAULTS = {"alpha": 0.5, "epsilon": 0.05, "update_period": 1}

# Valeurs testées EN PLUS de la valeur par défaut
GRID = {
    "alpha": [0.1, 1.0],
    "epsilon": [0.01, 0.10, 0.15],
    "update_period": [5, 10],
}


def config_name(param, value):
    """Nom d'une configuration ('default' pour la configuration par défaut)."""
    return "default" if value == DEFAULTS[param] else f"{param}={value}"


def make_configs():
    methods = {"default": make_ga(HybridGA)}
    for param, values in GRID.items():
        for value in values:
            methods[config_name(param, value)] = make_ga(HybridGA, **{param: value})
    return methods


if __name__ == "__main__":
    n_seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    run_all(make_problems(), make_configs(), BUDGET, range(n_seeds), out_dir=OUT_DIR)