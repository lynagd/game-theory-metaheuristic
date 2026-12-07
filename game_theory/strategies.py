"""strategies.py

Rôle : définir les stratégies (politiques de reproduction) du jeu et gérer
leurs proportions x_k. Ce fichier ne calcule aucun gain et ne met rien à jour
(voir payoff.py et game_model.py).

Compatible Python 3.8+ (bibliothèque standard + NumPy).
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

CROSSOVER_TYPES = ("one_point", "two_point", "uniform")


@dataclass(frozen=True)
class Strategy:
    """Une politique de reproduction : un paquet (croisement + mutation)."""
    name: str
    crossover: str         # "one_point", "two_point" ou "uniform"
    mutation_rate: float   # probabilité de muter, par gène (entre 0 et 1)
    mutation_scale: float  # amplitude relative, utilisée seulement pour les gènes réels

    def __post_init__(self):
        if self.crossover not in CROSSOVER_TYPES:
            raise ValueError("crossover inconnu : {}".format(self.crossover))
        if not 0.0 <= self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate doit être dans [0, 1]")
        if self.mutation_scale < 0.0:
            raise ValueError("mutation_scale doit être >= 0")

    def as_dict(self) -> Dict[str, object]:
        """Format simple à transmettre au GA."""
        return {
            "crossover": self.crossover,
            "mutation_rate": self.mutation_rate,
            "mutation_scale": self.mutation_scale,
        }


def default_strategies() -> List[Strategy]:
    """Trois politiques : exploration, équilibrée, exploitation.

    Valeurs de DÉPART, à ajuster dans l'étude de sensibilité.
    Elles ne sont pas justifiées par un résultat expérimental.
    L'indice 1 ("equilibree") est la politique du GA classique de référence.
    """
    return [
        Strategy("exploration",  "uniform",   mutation_rate=0.10,  mutation_scale=0.30),
        Strategy("equilibree",   "two_point", mutation_rate=0.02,  mutation_scale=0.10),
        Strategy("exploitation", "one_point", mutation_rate=0.005, mutation_scale=0.02),
    ]


class StrategyPool:
    """Gère la liste des stratégies et leurs proportions x_k."""

    def __init__(self,
                 strategies: Optional[Sequence[Strategy]] = None,
                 rng: Optional[np.random.Generator] = None):
        self.strategies = list(strategies) if strategies is not None else default_strategies()
        self.K = len(self.strategies)
        if self.K < 2:
            raise ValueError("Il faut au moins 2 stratégies")
        self.rng = rng if rng is not None else np.random.default_rng()
        self._x = np.full(self.K, 1.0 / self.K)   # proportions initiales égales

    @property
    def proportions(self) -> np.ndarray:
        """Copie des proportions actuelles (l'extérieur ne modifie pas l'état)."""
        return self._x.copy()

    def set_proportions(self, x) -> None:
        """Remplace les proportions, après vérification de leur validité."""
        x = np.asarray(x, dtype=float)
        if x.shape != (self.K,):
            raise ValueError("Mauvaise taille de proportions")
        if not np.all(np.isfinite(x)) or np.any(x < 0.0):
            raise ValueError("Proportions invalides (NaN, inf ou négatives)")
        if not np.isclose(x.sum(), 1.0, atol=1e-6):
            raise ValueError("La somme des proportions doit valoir 1")
        self._x = x / x.sum()      # élimine les petites erreurs d'arrondi

    def sample(self, n: int) -> np.ndarray:
        """Équation 1 : tire une stratégie pour chacun des n enfants."""
        return self.rng.choice(self.K, size=n, p=self._x)

    def get(self, k: int) -> Strategy:
        """Retourne la stratégie d'indice k."""
        return self.strategies[k]


if __name__ == "__main__":
    pool = StrategyPool(rng=np.random.default_rng(0))
    print(pool.proportions)                        # [0.333 0.333 0.333]
    idx = pool.sample(20)
    print(np.bincount(idx, minlength=pool.K))      # nombre d'enfants par stratégie
    print(pool.get(1).as_dict())
    pool.set_proportions([0.225, 0.4, 0.375])      # l'exemple de l'Éq. 6
    try:
        pool.set_proportions([0.375, 0.3, -0.5])   # calcul faux : doit échouer
    except ValueError as e:
        print("Rejeté :", e)