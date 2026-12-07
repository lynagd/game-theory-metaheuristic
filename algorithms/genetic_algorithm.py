"""genetic_algorithm.py

Algorithme génétique (GA) de base, utilisé comme RÉFÉRENCE ("GA classique").

Le GA hybride (hybrid_ga.py) hérite de cette classe et ne change que deux
choses : (1) QUELLE stratégie est attribuée à chaque enfant, (2) ce qui se passe
après l'évaluation des enfants. Tout le reste (population initiale, sélection,
remplacement, évaluations) est strictement identique, donc la comparaison
classique / hybride est équitable.

Choix de conception (identiques pour le classique et l'hybride) :
  - un enfant = un événement de reproduction : deux parents choisis par
    tournoi, UN seul enfant produit par croisement puis mutation ;
  - sélection : tournoi de taille 3 ;
  - remplacement : générationnel avec élitisme (les n_elite meilleurs passent
    tels quels, les autres places sont prises par les enfants) ;
  - budget : n_pop + n_generations * (n_pop - n_elite) évaluations.

Convention : la fitness est à MAXIMISER. Un problème de minimisation fournit
fitness(x) = -f(x).

Interface attendue d'un problème (typage "canard", rien à hériter) :
    problem.encoding   : "binary", "real" ou "permutation"
    problem.n_genes    : nombre de gènes
    problem.lower / problem.upper : bornes (réels uniquement, float ou tableau)
    problem.fitness(x) : float, à maximiser

Compatible Python 3.8+ (bibliothèque standard + NumPy).
"""
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from game_theory.strategies import Strategy, default_strategies

INDEX_REFERENCE = 1  # "equilibree" : la politique du GA classique (cf. Partie B.4)


# ---------------------------------------------------------------------- #
# Opérateurs génétiques
# ---------------------------------------------------------------------- #
def crossover(p1: np.ndarray, p2: np.ndarray, kind: str,
              rng: np.random.Generator) -> np.ndarray:
    """Produit UN enfant à partir de deux parents (tableaux 1D de même taille)."""
    n = p1.size
    if n < 2:                                   # pas de point de coupure possible
        return (p1 if rng.random() < 0.5 else p2).copy()
    if kind == "one_point":
        c = int(rng.integers(1, n))             # coupure dans [1, n-1]
        return np.concatenate((p1[:c], p2[c:]))
    if kind == "two_point":
        c1, c2 = sorted(rng.choice(np.arange(1, n), size=2, replace=False)) \
            if n > 2 else (1, 1)
        return np.concatenate((p1[:c1], p2[c1:c2], p1[c2:]))
    if kind == "uniform":
        mask = rng.random(n) < 0.5
        return np.where(mask, p1, p2)
    raise ValueError("type de croisement inconnu : {}".format(kind))


def order_crossover(p1: np.ndarray, p2: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """OX : un bloc de p1 est conservé, le reste suit l'ordre de p2.

    Produit toujours une permutation valide (aucune ville en double).
    """
    n = p1.size
    if n < 2:
        return p1.copy()
    a, b = sorted(rng.choice(n, size=2, replace=False))
    child = np.full(n, -1, dtype=p1.dtype)
    child[a:b + 1] = p1[a:b + 1]
    used = set(p1[a:b + 1].tolist())
    fill = [c for c in np.roll(p2, -(b + 1)).tolist() if c not in used]
    positions = list(range(b + 1, n)) + list(range(0, a))
    child[positions] = fill
    return child


def mutate(x: np.ndarray, strategy: Strategy, problem,
           rng: np.random.Generator) -> np.ndarray:
    """Mutation par gène avec probabilité strategy.mutation_rate.

    Binaire     : inversion du bit.
    Permutation : échange du gène avec une position aléatoire (reste une permutation).
    Réel        : bruit gaussien d'écart-type mutation_scale * (upper - lower),
              puis ramené dans les bornes.
    """
    hit = rng.random(x.size) < strategy.mutation_rate
    if not hit.any():
        return x
    if problem.encoding == "binary":
        return np.where(hit, 1 - x, x)
    if problem.encoding == "permutation":
        y = x.copy()
        for i in np.flatnonzero(hit):          # echange avec une position aléatoire
            j = int(rng.integers(x.size))
            y[i], y[j] = y[j], y[i]
        return y
    span = np.asarray(problem.upper, dtype=float) - np.asarray(problem.lower, dtype=float)
    noise = rng.normal(0.0, 1.0, size=x.size) * strategy.mutation_scale * span
    y = np.where(hit, x + noise, x)
    return np.clip(y, problem.lower, problem.upper)


# ---------------------------------------------------------------------- #
# Résultat d'une exécution
# ---------------------------------------------------------------------- #
@dataclass
class GAResult:
    """Tout ce dont le membre 4 a besoin pour les courbes et les statistiques."""
    best_fitness: float                  # meilleure fitness trouvée (à maximiser)
    best_solution: np.ndarray
    best_history: np.ndarray             # (G+1,) meilleure fitness depuis le début, génération 0..G
    mean_history: np.ndarray             # (G+1,) fitness moyenne de la population
    proportion_history: np.ndarray       # (G+1, K) proportions x_k(g) (constantes pour le classique)
    strategy_counts: np.ndarray          # (G, K) nombre d'enfants par stratégie à chaque génération
    n_evaluations: int
    time_sec: float
    strategy_names: List[str]
    payoff_history: Optional[np.ndarray] = None    # (T, K) gains normalisés u_k (hybride)
    raw_gain_history: Optional[np.ndarray] = None  # (T, K) gains bruts g_k (hybride)


# ---------------------------------------------------------------------- #
# GA classique
# ---------------------------------------------------------------------- #
class GeneticAlgorithm:
    """GA classique : une seule politique de reproduction, fixe pendant tout le run."""

    name = "GA classique"

    def __init__(self,
                 problem,
                 pop_size: int = 50,
                 n_generations: int = 100,
                 tournament_size: int = 3,
                 n_elite: int = 1,
                 strategies: Optional[Sequence[Strategy]] = None,
                 fixed_strategy: int = INDEX_REFERENCE,
                 seed: Optional[int] = None):
        if pop_size < 4:
            raise ValueError("pop_size doit être >= 4")
        if not 0 <= n_elite < pop_size:
            raise ValueError("n_elite doit vérifier 0 <= n_elite < pop_size")
        if tournament_size < 1:
            raise ValueError("tournament_size doit être >= 1")
        if n_generations < 1:
            raise ValueError("n_generations doit être >= 1")
        if problem.encoding not in ("binary", "real", "permutation"):
            raise ValueError("encoding doit valoir 'binary', 'real' ou 'permutation'")

        self.problem = problem
        self.pop_size = int(pop_size)
        self.n_generations = int(n_generations)
        self.tournament_size = int(tournament_size)
        self.n_elite = int(n_elite)
        self.strategies = list(strategies) if strategies is not None else default_strategies()
        self.K = len(self.strategies)
        if not 0 <= fixed_strategy < self.K:
            raise ValueError("fixed_strategy hors limites")
        self.fixed_strategy = int(fixed_strategy)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._n_evals = 0

    # ------------------------- crochets (surchargés par l'hybride) ------ #
    def _begin_run(self, game_rng: np.random.Generator) -> None:
        """Appelé au début de run(). Le classique n'a rien à préparer."""

    def _proportions(self) -> np.ndarray:
        """Proportions des stratégies à l'instant courant (one-hot pour le classique)."""
        x = np.zeros(self.K)
        x[self.fixed_strategy] = 1.0
        return x

    def _assign_strategies(self, n_children: int) -> np.ndarray:
        """Indice de stratégie de chaque enfant. Classique : toujours la même."""
        return np.full(n_children, self.fixed_strategy, dtype=int)

    def _after_evaluation(self, strategy_idx: np.ndarray,
                          parent_mean_fit: np.ndarray, child_fit: np.ndarray) -> None:
        """Appelé une fois par génération, après l'évaluation des enfants. Classique : rien."""

    def _end_run(self, result: GAResult) -> None:
        """Appelé à la fin de run() pour compléter le résultat. Classique : rien."""

    # ------------------------- briques communes -------------------------- #
    def _init_population(self) -> np.ndarray:
        n = self.problem.n_genes
        if self.problem.encoding == "binary":
            return self.rng.integers(0, 2, size=(self.pop_size, n))
        if self.problem.encoding == "permutation":
            return np.array([self.rng.permutation(n) for _ in range(self.pop_size)])
        return self.rng.uniform(self.problem.lower, self.problem.upper,
                                size=(self.pop_size, n))

    def _evaluate(self, pop: np.ndarray) -> np.ndarray:
        self._n_evals += len(pop)
        return np.array([self.problem.fitness(ind) for ind in pop], dtype=float)

    def _tournament(self, fit: np.ndarray, size: int) -> np.ndarray:
        """Indices des gagnants de `size` tournois (taille tournament_size)."""
        cand = self.rng.integers(0, self.pop_size, size=(size, self.tournament_size))
        return cand[np.arange(size), np.argmax(fit[cand], axis=1)]

    def _select_parents(self, fit: np.ndarray, n_children: int):
        """Deux parents distincts par enfant."""
        p1 = self._tournament(fit, n_children)
        p2 = self._tournament(fit, n_children)
        same = p1 == p2
        for _ in range(20):                      # on retire p2 là où p1 == p2
            if not same.any():
                break
            p2[same] = self._tournament(fit, int(same.sum()))
            same = p1 == p2
        return p1, p2

    # ------------------------- boucle principale ------------------------- #
    def run(self) -> GAResult:
        t0 = time.perf_counter()
        ga_seq, game_seq = np.random.SeedSequence(self.seed).spawn(2)
        # Deux générateurs indépendants : le GA classique et l'hybride, lancés avec
        # la même graine, partent de la MÊME population initiale (comparaison appariée).
        self.rng = np.random.default_rng(ga_seq)
        self._n_evals = 0
        self._begin_run(np.random.default_rng(game_seq))

        n_children = self.pop_size - self.n_elite
        pop = self._init_population()
        fit = self._evaluate(pop)

        best_i = int(np.argmax(fit))
        best_fit, best_sol = float(fit[best_i]), pop[best_i].copy()
        best_hist = [best_fit]
        mean_hist = [float(fit.mean())]
        prop_hist = [self._proportions()]
        counts_hist = []

        for _ in range(self.n_generations):
            # (1) AVANT la reproduction : le jeu attribue une stratégie à chaque enfant
            idx = self._assign_strategies(n_children)
            counts_hist.append(np.bincount(idx, minlength=self.K))

            # (2) reproduction : tournoi, croisement, mutation
            p1, p2 = self._select_parents(fit, n_children)
            children = np.empty((n_children, self.problem.n_genes), dtype=pop.dtype)
            for i in range(n_children):
                s = self.strategies[int(idx[i])]
                if self.problem.encoding == "permutation":
                    child = order_crossover(pop[p1[i]], pop[p2[i]], self.rng)
                else:
                    child = crossover(pop[p1[i]], pop[p2[i]], s.crossover, self.rng)
                children[i] = mutate(child, s, self.problem, self.rng)

            # (3) évaluation
            child_fit = self._evaluate(children)
            parent_mean_fit = (fit[p1] + fit[p2]) / 2.0

            # (4) APRÈS l'évaluation : le jeu met à jour les proportions
            self._after_evaluation(idx, parent_mean_fit, child_fit)

            # (5) remplacement avec élitisme (inchangé par rapport au GA classique)
            if self.n_elite > 0:
                elite = np.argsort(fit)[-self.n_elite:]
                pop = np.vstack((pop[elite], children))
                fit = np.concatenate((fit[elite], child_fit))
            else:
                pop, fit = children, child_fit

            i = int(np.argmax(fit))
            if fit[i] > best_fit:
                best_fit, best_sol = float(fit[i]), pop[i].copy()
            best_hist.append(best_fit)
            mean_hist.append(float(fit.mean()))
            prop_hist.append(self._proportions())

        result = GAResult(
            best_fitness=best_fit,
            best_solution=best_sol,
            best_history=np.array(best_hist),
            mean_history=np.array(mean_hist),
            proportion_history=np.array(prop_hist),
            strategy_counts=np.array(counts_hist),
            n_evaluations=self._n_evals,
            time_sec=0.0,
            strategy_names=[s.name for s in self.strategies],
        )
        self._end_run(result)
        result.time_sec = time.perf_counter() - t0
        return result