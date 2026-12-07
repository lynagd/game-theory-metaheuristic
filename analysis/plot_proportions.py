"""plot_proportions.py

Courbes d'évolution des proportions de stratégies du GA hybride (Partie F).
Lit results/proportions.npz (écrit par experiments.run_experiments).

Lancer depuis la racine du projet :
    python -m analysis.plot_proportions
Sortie : results/proportions_hybrid.png + un résumé chiffré dans le terminal.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from game_theory.strategies import default_strategies

METHOD = "ga_hybrid"


def load_proportions(out_dir="results", method=METHOD):
    """Retourne {problème: tableau (n_runs, G+1, K)} pour la méthode donnée."""
    data = np.load(os.path.join(out_dir, "proportions.npz"))
    by_problem = {}
    for key in data.files:
        problem, m, seed = key.split("|")
        if m == method:
            by_problem.setdefault(problem, []).append((int(seed), data[key]))
    return {p: np.stack([a for _, a in sorted(runs, key=lambda t: t[0])])
            for p, runs in by_problem.items()}


def summarize(name, P, names):
    """Résumé chiffré : proportions finales moyennes et première génération où une stratégie dépasse 50 %."""
    mean = P.mean(axis=0)                        # (G+1, K)
    print(f"\n{name}  ({P.shape[0]} runs, {P.shape[1] - 1} générations)")
    print("  proportions finales moyennes : " +
          ", ".join(f"{n}={v:.2f}" for n, v in zip(names, mean[-1])))
    for k, n in enumerate(names):
        above = np.flatnonzero(mean[:, k] > 0.5)
        when = f"génération {above[0]}" if above.size else "jamais"
        print(f"  {n:<13} dépasse 50 % (moyenne) : {when}")
    dominant = P[:, -1, :].argmax(axis=1)        # stratégie dominante à la fin, par run
    counts = np.bincount(dominant, minlength=len(names))
    print("  stratégie dominante en fin de run : " +
          ", ".join(f"{n}={c}/{P.shape[0]}" for n, c in zip(names, counts)))


def plot(props, names, out_path):
    colors = ["#CC79A7", "#0072B2", "#009E73"]
    styles = ["-", "--", ":"]
    problems = sorted(props)
    fig, axes = plt.subplots(1, len(problems), figsize=(4.5 * len(problems), 3.8),
                             sharey=True, squeeze=False)
    for ax, name in zip(axes[0], problems):
        P = props[name]
        mean, std = P.mean(axis=0), P.std(axis=0, ddof=1)
        gens = np.arange(mean.shape[0])
        for k, label in enumerate(names):
            ax.plot(gens, mean[:, k], color=colors[k], ls=styles[k], lw=2, label=label)
            ax.fill_between(gens, np.clip(mean[:, k] - std[:, k], 0, 1),
                            np.clip(mean[:, k] + std[:, k], 0, 1),
                            color=colors[k], alpha=0.12, lw=0)
        ax.set_title(name)
        ax.set_xlabel("Génération")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Proportion x_k")
    axes[0][0].legend(frameon=False, title="Stratégie")
    fig.suptitle("GA hybride : évolution des proportions (moyenne ± 1 écart-type sur les runs)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    names = [s.name for s in default_strategies()]
    props = load_proportions()
    for problem in sorted(props):
        summarize(problem, props[problem], names)
    out = os.path.join("results", "proportions_hybrid.png")
    plot(props, names, out)
    print("\nFigure enregistrée :", out)