"""test_permutation.py

Tests du support de l'encodage "permutation" (TSP) dans le GA et le GA hybride.

Lancer depuis la racine du projet :
    python -m unittest tests.test_permutation -v
"""
import unittest

import numpy as np

from algorithms.genetic_algorithm import GeneticAlgorithm, mutate, order_crossover
from algorithms.hybrid_ga import HybridGA
from game_theory.strategies import Strategy

N = 12


class Tour:
    """Petit problème de permutation : placer chaque ville à sa position (à maximiser)."""
    encoding, n_genes = "permutation", N

    def fitness(self, x):
        return -float(np.sum(x != np.arange(N)))


def is_valid(x):
    return sorted(np.asarray(x).tolist()) == list(range(N))


class TestPermutation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_ox_always_valid(self):
        for _ in range(500):
            p1, p2 = self.rng.permutation(N), self.rng.permutation(N)
            self.assertTrue(is_valid(order_crossover(p1, p2, self.rng)))

    def test_ox_hand_example(self):
        # Exemple du cours (villes 1..9), segment aux positions 3 à 6
        p1 = np.arange(1, 10)
        p2 = np.array([9, 3, 7, 8, 2, 6, 5, 1, 4])

        class FixedRng:
            def choice(self, n, size, replace):
                return np.array([3, 6])

        child = order_crossover(p1, p2, FixedRng())
        np.testing.assert_array_equal(child, [3, 8, 2, 4, 5, 6, 7, 1, 9])

    def test_mutation_valid_and_does_not_modify_input(self):
        x = self.rng.permutation(N)
        before = x.copy()
        for rate in (0.0, 0.1, 1.0):
            y = mutate(x, Strategy("a", "uniform", rate, 0.1), Tour(), self.rng)
            self.assertTrue(is_valid(y))
        np.testing.assert_array_equal(x, before)

    def test_same_budget_and_valid_result(self):
        a = GeneticAlgorithm(Tour(), pop_size=20, n_generations=15, seed=1).run()
        b = HybridGA(Tour(), pop_size=20, n_generations=15, seed=1).run()
        self.assertEqual(a.n_evaluations, b.n_evaluations)
        self.assertEqual(a.n_evaluations, 20 + 15 * 19)
        self.assertTrue(is_valid(a.best_solution) and is_valid(b.best_solution))

    def test_same_initial_population_for_same_seed(self):
        a = GeneticAlgorithm(Tour(), pop_size=20, n_generations=5, seed=3).run()
        b = HybridGA(Tour(), pop_size=20, n_generations=5, seed=3).run()
        self.assertEqual(a.best_history[0], b.best_history[0])

    def test_reproducible(self):
        a = HybridGA(Tour(), pop_size=20, n_generations=15, seed=4).run()
        b = HybridGA(Tour(), pop_size=20, n_generations=15, seed=4).run()
        np.testing.assert_array_equal(a.best_history, b.best_history)
        np.testing.assert_array_equal(a.proportion_history, b.proportion_history)

    def test_proportions_valid(self):
        r = HybridGA(Tour(), pop_size=20, n_generations=40, seed=2).run()
        x = r.proportion_history
        self.assertTrue(np.all(np.isfinite(x)) and np.all(x >= 0.0))
        np.testing.assert_allclose(x.sum(axis=1), 1.0, atol=1e-9)


if __name__ == "__main__":
    unittest.main(verbosity=2)