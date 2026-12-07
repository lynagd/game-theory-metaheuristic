"""game_model.py

Rôle : regrouper le modèle de théorie des jeux évolutionnaires utilisé par le GA.

Utilisation côté GA (une fois par génération) :

    game = GameModel(seed=42)                       # 3 stratégies, proportions égales
    idx = game.sample_strategies(n_children)        # Éq. 1 : une stratégie par enfant
    params = game.get_params(int(idx[i]))           # {"crossover", "mutation_rate", "mutation_scale"}
    ... le GA produit et évalue les enfants ...
    game.update(idx, parent_mean_fit, child_fit)    # Éq. 2 à 7 : mise à jour des proportions

    game.proportions    # proportions actuelles
    game.history        # proportions à chaque génération (tableau NumPy)

Convention : la fitness est à MAXIMISER. Pour un problème de minimisation,
passer -f(x) à update().

Compatible Python 3.8+ (bibliothèque standard + NumPy).
"""
from typing import Dict, List, Optional, Sequence

import numpy as np

try:  # utilisation comme package (game_theory/game_model.py)
    from .strategies import Strategy, StrategyPool
    from .payoff import compute_payoffs
except ImportError:  # utilisation dans un dossier plat
    from strategies import Strategy, StrategyPool
    from payoff import compute_payoffs


class GameModel:
    """Jeu évolutionnaire : dynamique du réplicateur sur K politiques de reproduction."""

    def __init__(self,
                 strategies: Optional[Sequence[Strategy]] = None,
                 alpha: float = 0.5,
                 epsilon: float = 0.05,
                 seed: Optional[int] = None,
                 rng: Optional[np.random.Generator] = None):
        """
        alpha   : taux d'apprentissage de la dynamique du réplicateur, dans ]0, 1]
        epsilon : proportion minimale de chaque stratégie, avec K * epsilon < 1
        seed    : graine du tirage (ignorée si rng est fourni)
        """
        if rng is None:
            rng = np.random.default_rng(seed)
        self.pool = StrategyPool(strategies, rng=rng)
        self.K = self.pool.K

        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha doit être dans ]0, 1]")
        if not 0.0 <= epsilon < 1.0 / self.K:
            raise ValueError("epsilon doit vérifier 0 <= epsilon < 1/K")
        self.alpha = float(alpha)
        self.epsilon = float(epsilon)

        self._history: List[np.ndarray] = [self.pool.proportions]  # x(0)
        self._payoff_history: List[np.ndarray] = []                # u(t) normalisés
        self._raw_gain_history: List[np.ndarray] = []              # g(t) bruts
        self._count_history: List[np.ndarray] = []                 # n_k(t)

    # ------------------------------------------------------------------ #
    # Interface pour le GA
    # ------------------------------------------------------------------ #
    @property
    def proportions(self) -> np.ndarray:
        """Proportions actuelles x_k (copie)."""
        return self.pool.proportions

    def set_proportions(self, x) -> None:
        """Impose des proportions (utile pour les tests). Validées par StrategyPool."""
        self.pool.set_proportions(x)

    def sample_strategies(self, n_children: int) -> np.ndarray:
        """Équation 1 : tire une stratégie pour chacun des n_children enfants."""
        return self.pool.sample(n_children)

    def get_params(self, k: int) -> Dict[str, object]:
        """Paramètres de croisement/mutation de la stratégie k."""
        return self.pool.get(k).as_dict()

    def strategy_names(self) -> List[str]:
        return [s.name for s in self.pool.strategies]

    # ------------------------------------------------------------------ #
    # Mise à jour (Équations 5, 6, 7)
    # ------------------------------------------------------------------ #
    def update(self, strategy_idx, parent_mean_fit, child_fit) -> np.ndarray:
        """Met à jour les proportions après une génération. Retourne les nouvelles x."""
        x = self.pool.proportions

        # Éq. 2, 3, 4 : gains normalisés u_k (voir payoff.py)
        u, g, counts = compute_payoffs(strategy_idx, parent_mean_fit, child_fit, self.K)

        # Éq. 5 : gain moyen de la population
        u_bar = float(np.dot(x, u))

        # Éq. 6 : dynamique du réplicateur (discrète)
        x_new = x + self.alpha * x * (u - u_bar)

        # Éq. 7 : proportion minimale, puis renormalisation
        x_new = np.maximum(x_new, self.epsilon)
        x_new = x_new / x_new.sum()

        # Filet de sécurité : lève une erreur si NaN, valeur négative ou somme != 1
        self.pool.set_proportions(x_new)

        self._history.append(self.pool.proportions)
        self._payoff_history.append(u)
        self._raw_gain_history.append(g)
        self._count_history.append(counts)
        return self.pool.proportions

    # ------------------------------------------------------------------ #
    # Journalisation (Partie F du sujet)
    # ------------------------------------------------------------------ #
    @property
    def history(self) -> np.ndarray:
        """Tableau (T+1, K) : proportions initiales puis après chaque update."""
        return np.array(self._history)

    @property
    def payoff_history(self) -> np.ndarray:
        """Tableau (T, K) des gains normalisés u_k à chaque génération."""
        return np.array(self._payoff_history)

    @property
    def raw_gain_history(self) -> np.ndarray:
        """Tableau (T, K) des gains bruts g_k à chaque génération."""
        return np.array(self._raw_gain_history)

    @property
    def count_history(self) -> np.ndarray:
        """Tableau (T, K) du nombre d'enfants par stratégie à chaque génération."""
        return np.array(self._count_history)

    def reset(self) -> None:
        """Remet les proportions à l'état initial (même graine non rejouée)."""
        self.pool.set_proportions(np.full(self.K, 1.0 / self.K))
        self._history = [self.pool.proportions]
        self._payoff_history = []
        self._raw_gain_history = []
        self._count_history = []


# ---------------------------------------------------------------------- #
# Tests indépendants avec des données SIMULÉES (pas des résultats de GA)
# ---------------------------------------------------------------------- #
def _check_valid(x: np.ndarray) -> None:
    assert np.all(np.isfinite(x)), "NaN ou inf dans les proportions"
    assert np.all(x >= 0.0), "proportion négative"
    assert abs(x.sum() - 1.0) < 1e-9, "somme != 1"


if __name__ == "__main__":
    # Test 1 : exemple vérifié à la main (x = (0.5, 0.3, 0.2), alpha = 0.5)
    g = GameModel(alpha=0.5, epsilon=0.05, seed=0)
    g.set_proportions([0.5, 0.3, 0.2])
    # delta = (2, 1, 0) -> g brut = (2, 1, 0) -> u = (1, 0.5, 0), u_bar = 0.65
    x = g.update([0, 1, 2], [5, 5, 5], [7, 6, 5])
    print("Test 1 :", np.round(x, 4), "(attendu 0.5875 0.2775 0.135)")
    assert np.allclose(x, [0.5875, 0.2775, 0.135], atol=1e-4)

    # Test 2 : 200 générations, l'exploitation (k=2) est la meilleure
    rng = np.random.default_rng(1)
    g = GameModel(seed=1)
    mean_gain = np.array([-1.0, 0.0, 1.0])
    for t in range(200):
        idx = g.sample_strategies(40)
        parents = rng.normal(50.0, 5.0, size=40)
        children = parents + mean_gain[idx] + rng.normal(0.0, 1.0, size=40)
        _check_valid(g.update(idx, parents, children))
    print("Test 2 : x final =", np.round(g.proportions, 3),
          "| min =", round(float(g.history.min()), 4))

    # Test 3 : le meilleur choix change à mi-parcours (environnement non stationnaire)
    rng = np.random.default_rng(2)
    g = GameModel(seed=2)
    for t in range(300):
        mean_gain = np.array([1.0, 0.0, -1.0]) if t < 150 else np.array([-1.0, 0.0, 1.0])
        idx = g.sample_strategies(40)
        parents = rng.normal(50.0, 5.0, size=40)
        children = parents + mean_gain[idx] + rng.normal(0.0, 1.0, size=40)
        _check_valid(g.update(idx, parents, children))
    h = g.history
    print("Test 3 : x à t=150 =", np.round(h[150], 3), "| x final =", np.round(h[-1], 3))

    # Test 4 : cas limites (tous les enfants dans une seule stratégie, aucun enfant, gains égaux)
    g = GameModel(seed=3)
    _check_valid(g.update([1, 1, 1, 1], [5, 5, 5, 5], [6, 7, 4, 5]))
    _check_valid(g.update([], [], []))
    _check_valid(g.update([0, 1, 2], [5, 5, 5], [6, 6, 6]))
    print("Test 4 : cas limites OK")

    # Test 5 : paramètres invalides refusés
    for bad in ({"alpha": 0.0}, {"alpha": 1.5}, {"epsilon": 0.5}, {"epsilon": -0.1}):
        try:
            GameModel(**bad)
            raise AssertionError("paramètre invalide accepté : {}".format(bad))
        except ValueError:
            pass
    print("Test 5 : paramètres invalides refusés")
    print("Tous les tests passent.")