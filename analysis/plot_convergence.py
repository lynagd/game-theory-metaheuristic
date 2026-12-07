"""plot_convergence.py  (Membre 4)

Courbes de convergence (Partie F) : meilleure valeur trouvée en fonction du
nombre d'évaluations, pour les 5 méthodes. Ligne du haut : MOYENNE sur les 30
runs (demandée par le sujet). Ligne du bas : MÉDIANE (robuste aux quelques
mauvais runs, utile pour Rosenbrock).

Lit results/histories.json. Lancer depuis la racine du projet :
    python -m analysis.plot_convergence
Sortie : results/convergence.png
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.metrics import resample_history
from experiments.run_experiments import make_problems, BUDGET

METHODS = [  # (clé, légende, couleur, style)
    ("random_search", "Recherche aléatoire", "#7f7f7f", ":"),
    ("ga_classic", "GA classique", "#0072B2", "-"),
    ("ga_explore", "GA exploration", "#CC79A7", "-."),
    ("ga_exploit", "GA exploitation", "#009E73", "--"),
    ("ga_hybrid", "GA hybride", "#D55E00", "-"),
]


def main(out_dir="results"):
    with open(os.path.join(out_dir, "histories.json")) as f:
        histories = json.load(f)
    problems = make_problems()
    grid = np.linspace(0, BUDGET, 201)[1:]

    fig, axes = plt.subplots(2, len(problems), figsize=(5 * len(problems), 7.5),
                             squeeze=False)
    for col, problem in enumerate(problems):
        for method, label, color, ls in METHODS:
            keys = [k for k in histories if k.startswith(f"{problem.name}|{method}|")]
            curves = np.array([resample_history(histories[k], grid) for k in keys])
            for row, agg in enumerate((np.nanmean, np.nanmedian)):
                axes[row][col].plot(grid, agg(curves, axis=0), color=color, ls=ls,
                                    lw=2, label=label)
        for row, kind in enumerate(("moyenne", "médiane")):
            ax = axes[row][col]
            if problem.success_target is not None:
                ax.axhline(problem.success_target, color="k", lw=0.8, ls=(0, (1, 3)),
                           label="seuil de succès")
            if problem.optimum == 0:
                ax.set_yscale("log")
            ax.set_title(f"{problem.name} ({kind})")
            ax.set_xlabel("Évaluations")
            ax.set_ylabel("Meilleure valeur (à minimiser)")
            ax.grid(alpha=0.25)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.suptitle("Convergence : meilleure valeur trouvée vs évaluations (30 runs)")
    fig.tight_layout()
    out = os.path.join(out_dir, "convergence.png")
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print("Figure enregistrée :", out)


if __name__ == "__main__":
    main()