"""plot_payoffs.py

Analyse des gains du jeu (lit results/payoffs.npz, écrit par experiments.run_payoffs).

Pour chaque problème et chaque phase du run (génération 1-20, 21-100, 101-fin) :
  - gain normalisé moyen u_k de chaque stratégie
  - gain brut moyen g_k (en unités de fitness = -f, donc > 0 = amélioration)
  - nombre moyen d'enfants par stratégie (un gain calculé sur 2-3 enfants est bruité)
  - part des générations où la stratégie a le meilleur gain (u_k maximal)

Lancer depuis la racine du projet :
    python -m analysis.plot_payoffs
Sortie : results/payoffs.png + tableau dans le terminal.
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from game_theory.strategies import default_strategies

COLORS = ["#CC79A7", "#0072B2", "#009E73"]
STYLES = ["-", "--", ":"]
PHASES = [("gén. 1-20", 0, 20), ("gén. 21-100", 20, 100), ("gén. 101-fin", 100, None)]


def load(out_dir="results"):
    d = np.load(os.path.join(out_dir, "payoffs.npz"))
    tmp = {}
    for key in d.files:
        problem, seed, kind = key.split("|")
        tmp.setdefault(problem, {}).setdefault(kind, []).append((int(seed), d[key]))
    return {p: {k: np.stack([a for _, a in sorted(v, key=lambda t: t[0])])
                for k, v in kinds.items()} for p, kinds in tmp.items()}   # (runs, T, K)


def summarize(name, D, names):
    u, g, n = D["u"], D["g"], D["n"]
    print(f"\n{name}  ({u.shape[0]} runs, {u.shape[1]} générations)")
    for label, a, b in PHASES:
        us, gs, ns = u[:, a:b, :], g[:, a:b, :], n[:, a:b, :]
        best = np.bincount(us.argmax(axis=2).ravel(), minlength=len(names)) / us.shape[0] / us.shape[1]
        print(f"  {label}")
        for k, s in enumerate(names):
            print(f"    {s:<13} u={us[:, :, k].mean():.3f}  g={gs[:, :, k].mean():+.4g}  "
                  f"enfants/gén={ns[:, :, k].mean():5.1f}  meilleur gain dans {best[k]:.0%} des gén.")


def smooth(y, w=10):
    return np.convolve(y, np.ones(w) / w, mode="valid")


def plot(data, names, out_path, w=10):
    problems = sorted(data)
    fig, axes = plt.subplots(2, len(problems), figsize=(4.5 * len(problems), 6.5),
                             squeeze=False)
    for j, p in enumerate(problems):
        u, g = data[p]["u"].mean(axis=0), data[p]["g"].mean(axis=0)   # (T, K)
        x = np.arange(w, u.shape[0] + 1)
        for k, s in enumerate(names):
            axes[0][j].plot(x, smooth(u[:, k], w), color=COLORS[k], ls=STYLES[k], lw=2, label=s)
            axes[1][j].plot(x, smooth(g[:, k], w), color=COLORS[k], ls=STYLES[k], lw=2)
        axes[0][j].set_title(p)
        axes[0][j].set_ylabel("Gain normalisé moyen u_k" if j == 0 else "")
        axes[1][j].set_ylabel("Gain brut moyen g_k (amélioration de fitness)" if j == 0 else "")
        axes[1][j].axhline(0, color="k", lw=0.6)
        axes[1][j].set_yscale("symlog", linthresh=1e-2 * max(1e-9, float(np.abs(g).max())))
        for i in (0, 1):
            axes[i][j].set_xscale("log")
            axes[i][j].set_xlabel("Génération (échelle log)")
            axes[i][j].grid(alpha=0.25)
            axes[i][j].spines[["top", "right"]].set_visible(False)
    axes[0][0].legend(frameon=False, title="Stratégie")
    fig.suptitle(f"Gains du jeu (moyenne sur les runs, lissée sur {w} générations)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    names = [s.name for s in default_strategies()]
    data = load()
    for p in sorted(data):
        summarize(p, data[p], names)
    out = os.path.join("results", "payoffs.png")
    plot(data, names, out)
    print("\nFigure enregistrée :", out)