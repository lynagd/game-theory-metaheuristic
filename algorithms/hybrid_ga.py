"""hybrid_ga.py  (Membre 3)

GA hybride : algorithme génétique + jeu évolutionnaire (dynamique du réplicateur).

Ce que le jeu change dans le GA, et RIEN d'autre :

    classique : tous les enfants sont produits avec la politique S2 (fixe)
    hybride   : chaque enfant reçoit une politique tirée selon les proportions
                x = (x_1, ..., x_K) du jeu, et x est mise à jour par la
                dynamique du réplicateur à partir des gains observés.

Moment où le jeu intervient, UNE FOIS par génération :

      ┌─ AVANT la reproduction ──────────────────────────────────────────┐
      │  (1) game.sample_strategies(n_children)   -> une politique/enfant │
      └───────────────────────────────────────────────────────────────────┘
        reproduction (tournoi, croisement, mutation) avec la politique de
        chaque enfant, puis évaluation des enfants
      ┌─ APRÈS l'évaluation ─────────────────────────────────────────────┐
      │  (2) game.update(idx, f(parents moyens), f(enfants))              │
      │      -> gains, réplicateur, plancher epsilon : nouvelles x        │
      └───────────────────────────────────────────────────────────────────┘
        remplacement avec élitisme (inchangé)

Sélection, remplacement, élitisme, taille de population et budget
d'évaluations sont hérités tels quels de GeneticAlgorithm : la seule différence
entre les deux algorithmes est l'adaptation des proportions.

Paramètre en plus (étude de sensibilité) :
    update_period : le jeu n'est mis à jour qu'une génération sur `update_period`,
                    avec les données cumulées de ces générations (1 = chaque génération).

Compatible Python 3.8+ (bibliothèque standard + NumPy).
"""
from typing import List, Optional, Sequence

import numpy as np

from algorithms.genetic_algorithm import GAResult, GeneticAlgorithm
from game_theory.game_model import GameModel
from game_theory.strategies import Strategy


class HybridGA(GeneticAlgorithm):
    """GA dont la politique de reproduction de chaque enfant est choisie par un jeu."""

    name = "GA hybride"

    def __init__(self,
                 problem,
                 pop_size: int = 50,
                 n_generations: int = 100,
                 tournament_size: int = 3,
                 n_elite: int = 1,
                 strategies: Optional[Sequence[Strategy]] = None,
                 alpha: float = 0.5,
                 epsilon: float = 0.05,
                 update_period: int = 1,
                 seed: Optional[int] = None):
        super().__init__(problem, pop_size=pop_size, n_generations=n_generations,
                         tournament_size=tournament_size, n_elite=n_elite,
                         strategies=strategies, seed=seed)
        if update_period < 1:
            raise ValueError("update_period doit être >= 1")
        self.alpha = alpha
        self.epsilon = epsilon
        self.update_period = int(update_period)
        self.game: Optional[GameModel] = None
        self._generation = 0
        self._buf_idx: List[np.ndarray] = []
        self._buf_parent: List[np.ndarray] = []
        self._buf_child: List[np.ndarray] = []
        # Validation précoce des paramètres du jeu (alpha, epsilon, K)
        GameModel(strategies=self.strategies, alpha=alpha, epsilon=epsilon, seed=0)

    # ------------------------------------------------------------------ #
    # Les trois points d'accrochage du jeu dans le GA
    # ------------------------------------------------------------------ #
    def _begin_run(self, game_rng: np.random.Generator) -> None:
        """Nouveau jeu à chaque run : proportions égales x_k(0) = 1/K, historique vide."""
        self.game = GameModel(strategies=self.strategies, alpha=self.alpha,
                              epsilon=self.epsilon, rng=game_rng)
        self._generation = 0
        self._buf_idx, self._buf_parent, self._buf_child = [], [], []

    def _proportions(self) -> np.ndarray:
        return self.game.proportions

    def _assign_strategies(self, n_children: int) -> np.ndarray:
        """Point (1) : tirage d'une politique par enfant selon les proportions x."""
        return self.game.sample_strategies(n_children)

    def _after_evaluation(self, strategy_idx: np.ndarray,
                          parent_mean_fit: np.ndarray, child_fit: np.ndarray) -> None:
        """Point (2) : mise à jour des proportions (toutes les `update_period` générations)."""
        self._generation += 1
        self._buf_idx.append(strategy_idx)
        self._buf_parent.append(parent_mean_fit)
        self._buf_child.append(child_fit)
        if self._generation % self.update_period == 0:
            self.game.update(np.concatenate(self._buf_idx),
                             np.concatenate(self._buf_parent),
                             np.concatenate(self._buf_child))
            self._buf_idx, self._buf_parent, self._buf_child = [], [], []

    def _end_run(self, result: GAResult) -> None:
        """Ajoute au résultat les gains du jeu (pour la Partie F)."""
        if len(self.game.payoff_history):
            result.payoff_history = self.game.payoff_history
            result.raw_gain_history = self.game.raw_gain_history
