"""payoff.py

Rôle : calculer les gains des stratégies à partir de ce qui s'est passé
pendant une génération du GA.

    Éq. 2 : delta_i = f(enfant i) - moyenne(f(parent 1), f(parent 2))
    Éq. 3 : g_k     = moyenne des delta_i des enfants de la stratégie k
    Éq. 4 : u_k     = (g_k - g_min) / (g_max - g_min + eta)    (min-max)

Convention : la fitness est à MAXIMISER (plus grand = meilleur).
Pour un problème de minimisation, passer -f(x) au modèle.

Ce fichier ne modifie aucune proportion (voir game_model.py).
Compatible Python 3.8+ (bibliothèque standard + NumPy).
"""
from typing import Tuple

import numpy as np

ETA = 1e-12  # évite la division par zéro quand tous les gains sont égaux


def _check_inputs(strategy_idx, parent_mean_fit, child_fit, n_strategies):
    """Convertit en tableaux NumPy et vérifie leur cohérence."""
    idx = np.asarray(strategy_idx)
    pmf = np.asarray(parent_mean_fit, dtype=float)
    cf = np.asarray(child_fit, dtype=float)

    if idx.ndim != 1 or pmf.ndim != 1 or cf.ndim != 1:
        raise ValueError("Les entrées doivent être des tableaux à une dimension")
    if not (idx.shape == pmf.shape == cf.shape):
        raise ValueError("Les trois tableaux doivent avoir la même taille")
    if idx.size == 0:
        idx = idx.astype(int)   # une liste vide donne un tableau float : on le convertit
    else:
        if not np.issubdtype(idx.dtype, np.integer):
            raise ValueError("strategy_idx doit contenir des entiers")
        if idx.min() < 0 or idx.max() >= n_strategies:
            raise ValueError("Indice de stratégie hors limites")
    if not (np.all(np.isfinite(pmf)) and np.all(np.isfinite(cf))):
        raise ValueError("Fitness invalide (NaN ou inf)")
    return idx, pmf, cf


def improvements(parent_mean_fit, child_fit) -> np.ndarray:
    """Équation 2 : amélioration de chaque enfant par rapport à ses parents."""
    pmf = np.asarray(parent_mean_fit, dtype=float)
    cf = np.asarray(child_fit, dtype=float)
    if pmf.shape != cf.shape:
        raise ValueError("parent_mean_fit et child_fit doivent avoir la même taille")
    return cf - pmf


def raw_gains(strategy_idx, deltas, n_strategies) -> Tuple[np.ndarray, np.ndarray]:
    """Équation 3 : gain brut g_k de chaque stratégie.

    Retourne (g, counts). Si une stratégie n'a produit aucun enfant, son gain
    est la moyenne des delta de tous les enfants (gain neutre).
    """
    idx = np.asarray(strategy_idx)
    deltas = np.asarray(deltas, dtype=float)
    counts = np.bincount(idx, minlength=n_strategies)
    if deltas.size == 0:
        return np.zeros(n_strategies), counts

    sums = np.bincount(idx, weights=deltas, minlength=n_strategies)
    neutral = float(deltas.mean())
    g = np.full(n_strategies, neutral)
    used = counts > 0
    g[used] = sums[used] / counts[used]
    return g, counts


def normalize_gains(g, eta: float = ETA) -> np.ndarray:
    """Équation 4 : normalisation min-max des gains dans [0, 1].

    Si tous les gains sont égaux, retourne des zéros (aucune stratégie
    n'est favorisée).
    """
    g = np.asarray(g, dtype=float)
    if g.size == 0 or not np.all(np.isfinite(g)):
        raise ValueError("Gains bruts invalides")
    g_min, g_max = g.min(), g.max()
    return (g - g_min) / (g_max - g_min + eta)


def compute_payoffs(strategy_idx, parent_mean_fit, child_fit, n_strategies):
    """Enchaîne les Équations 2, 3 et 4.

    Retourne (u, g, counts) :
      u      : gains normalisés (utilisés par la mise à jour)
      g      : gains bruts (utile pour la journalisation et le rapport)
      counts : nombre d'enfants par stratégie
    """
    idx, pmf, cf = _check_inputs(strategy_idx, parent_mean_fit, child_fit, n_strategies)
    deltas = improvements(pmf, cf)
    g, counts = raw_gains(idx, deltas, n_strategies)
    u = normalize_gains(g)
    return u, g, counts


if __name__ == "__main__":
    # Exemple du cours : g = (-1, 0.5, 2) doit donner u = (0, 0.5, 1)
    idx = [0, 1, 2]
    parents = [5.0, 5.0, 5.0]
    children = [4.0, 5.5, 7.0]
    u, g, n = compute_payoffs(idx, parents, children, 3)
    print("g =", g, " u =", u, " n =", n)

    # Une stratégie sans enfant (la 3e) : gain neutre, pas de division par zéro
    u, g, n = compute_payoffs([0, 0, 1], [5, 5, 5], [6, 4, 7], 3)
    print("sans enfant :", "g =", g, " u =", u, " n =", n)

    # Tous les gains égaux : u = 0 partout
    u, g, n = compute_payoffs([0, 1, 2], [5, 5, 5], [6, 6, 6], 3)
    print("gains égaux :", "u =", u)

    # Aucun enfant
    u, g, n = compute_payoffs([], [], [], 3)
    print("aucun enfant :", "u =", u)

    # Entrée invalide (NaN) : doit échouer
    try:
        compute_payoffs([0, 1], [5, 5], [float("nan"), 6], 3)
    except ValueError as e:
        print("Rejeté :", e)