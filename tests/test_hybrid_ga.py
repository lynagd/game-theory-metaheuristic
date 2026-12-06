"""test_hybrid_ga.py  (Membre 3)

Tests de l'intégration GA + théorie des jeux. Ils vérifient la MÉCANIQUE de
l'hybridation (budget équitable, proportions valides, reproductibilité,
opérateurs corrects), pas la performance.

Lancer depuis la racine du projet :
    python -m unittest tests.test_hybrid_ga -v
"""
import unittest

import numpy as np

from algorithms.genetic_algorithm import GeneticAlgorithm, crossover, mutate
from algorithms.hybrid_ga import HybridGA
from game_theory.strategies import Strategy


class OneMax:
    encoding, n_genes = "binary", 40

    def fitness(self, x):
        return float(np.sum(x))


class Sphere:
    """Minimisation de sum(x^2) : fitness = -f."""
    encoding, n_genes, lower, upper = "real", 6, -5.0, 5.0

    def fitness(self, x):
        return -float(np.sum(x ** 2))


class Flat:
    """Fitness constante : tous les gains sont égaux."""
    encoding, n_genes = "binary", 20

    def fitness(self, x):
        return 1.0


PROBLEMS = (OneMax(), Sphere())


class TestOperators(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_crossover_genes_come_from_parents(self):
        p1, p2 = np.zeros(30, dtype=int), np.ones(30, dtype=int)
        for kind in ("one_point", "two_point", "uniform"):
            for _ in range(50):
                c = crossover(p1, p2, kind, self.rng)
                self.assertEqual(c.shape, (30,))
                self.assertTrue(set(np.unique(c)) <= {0, 1})

    def test_one_point_has_at_most_one_switch(self):
        p1, p2 = np.zeros(30, dtype=int), np.ones(30, dtype=int)
        for _ in range(100):
            c = crossover(p1, p2, "one_point", self.rng)
            self.assertLessEqual(int(np.sum(np.diff(c) != 0)), 1)

    def test_two_point_has_at_most_two_switches(self):
        p1, p2 = np.zeros(30, dtype=int), np.ones(30, dtype=int)
        for _ in range(100):
            c = crossover(p1, p2, "two_point", self.rng)
            self.assertLessEqual(int(np.sum(np.diff(c) != 0)), 2)

    def test_crossover_tiny_chromosomes(self):
        for n in (1, 2, 3):
            for kind in ("one_point", "two_point", "uniform"):
                c = crossover(np.zeros(n), np.ones(n), kind, self.rng)
                self.assertEqual(c.shape, (n,))

    def test_unknown_crossover_rejected(self):
        with self.assertRaises(ValueError):
            crossover(np.zeros(5), np.ones(5), "inconnu", self.rng)

    def test_binary_mutation_rate_zero_and_one(self):
        x = np.array([0, 1, 0, 1, 1])
        s0 = Strategy("a", "uniform", 0.0, 0.1)
        s1 = Strategy("b", "uniform", 1.0, 0.1)
        np.testing.assert_array_equal(mutate(x, s0, OneMax(), self.rng), x)
        np.testing.assert_array_equal(mutate(x, s1, OneMax(), self.rng), 1 - x)

    def test_real_mutation_stays_in_bounds(self):
        s = Strategy("fort", "uniform", 1.0, 5.0)     # mutation énorme
        x = np.zeros(6)
        for _ in range(200):
            y = mutate(x, s, Sphere(), self.rng)
            self.assertTrue(np.all(y >= -5.0) and np.all(y <= 5.0))

    def test_mutation_does_not_modify_input(self):
        x = np.array([0, 1, 0, 1])
        before = x.copy()
        mutate(x, Strategy("a", "uniform", 1.0, 0.1), OneMax(), self.rng)
        np.testing.assert_array_equal(x, before)


class TestBudgetAndFairness(unittest.TestCase):
    def test_same_evaluation_budget(self):
        for p in PROBLEMS:
            a = GeneticAlgorithm(p, pop_size=20, n_generations=15, seed=1).run()
            b = HybridGA(p, pop_size=20, n_generations=15, seed=1).run()
            self.assertEqual(a.n_evaluations, b.n_evaluations)
            self.assertEqual(a.n_evaluations, 20 + 15 * 19)   # N + G * (N - elite)

    def test_same_initial_population_for_same_seed(self):
        """Comparaison appariée : à graine égale, la génération 0 est identique."""
        for p in PROBLEMS:
            a = GeneticAlgorithm(p, pop_size=20, n_generations=5, seed=3).run()
            b = HybridGA(p, pop_size=20, n_generations=5, seed=3).run()
            self.assertEqual(a.best_history[0], b.best_history[0])
            self.assertEqual(a.mean_history[0], b.mean_history[0])

    def test_classic_uses_only_reference_strategy(self):
        r = GeneticAlgorithm(OneMax(), pop_size=20, n_generations=10, seed=0).run()
        self.assertTrue(np.all(r.strategy_counts[:, [0, 2]] == 0))
        self.assertTrue(np.all(r.strategy_counts[:, 1] == 19))
        np.testing.assert_array_equal(r.proportion_history[:, 1], 1.0)


class TestHybridMechanics(unittest.TestCase):
    def test_result_shapes(self):
        G, N = 12, 20
        for p in PROBLEMS:
            r = HybridGA(p, pop_size=N, n_generations=G, seed=0).run()
            self.assertEqual(r.best_history.shape, (G + 1,))
            self.assertEqual(r.mean_history.shape, (G + 1,))
            self.assertEqual(r.proportion_history.shape, (G + 1, 3))
            self.assertEqual(r.strategy_counts.shape, (G, 3))
            self.assertEqual(r.payoff_history.shape, (G, 3))
            self.assertTrue(np.all(r.strategy_counts.sum(axis=1) == N - 1))

    def test_proportions_valid_every_generation(self):
        for p in PROBLEMS:
            for alpha in (0.1, 0.5, 1.0):
                r = HybridGA(p, pop_size=20, n_generations=60, alpha=alpha, seed=2).run()
                x = r.proportion_history
                self.assertTrue(np.all(np.isfinite(x)) and np.all(x >= 0.0))
                np.testing.assert_allclose(x.sum(axis=1), 1.0, atol=1e-9)

    def test_initial_proportions_are_equal(self):
        r = HybridGA(OneMax(), n_generations=3, seed=0).run()
        np.testing.assert_allclose(r.proportion_history[0], 1.0 / 3.0)

    def test_floor_epsilon_respected_approximately(self):
        eps = 0.05
        r = HybridGA(Sphere(), pop_size=30, n_generations=150, epsilon=eps, seed=4).run()
        bound = eps / (1.0 + 2 * eps)            # plancher exact après renormalisation (K=3)
        self.assertGreaterEqual(float(r.proportion_history.min()), bound - 1e-12)

    def test_flat_fitness_keeps_proportions_unchanged(self):
        r = HybridGA(Flat(), pop_size=20, n_generations=20, seed=0).run()
        np.testing.assert_allclose(r.proportion_history, 1.0 / 3.0)

    def test_best_so_far_never_decreases_and_elitism(self):
        for p in PROBLEMS:
            for cls in (GeneticAlgorithm, HybridGA):
                r = cls(p, pop_size=20, n_generations=40, seed=5).run()
                self.assertTrue(np.all(np.diff(r.best_history) >= 0.0))
                self.assertEqual(r.best_history[-1], r.best_fitness)
                self.assertAlmostEqual(p.fitness(r.best_solution), r.best_fitness)

    def test_reproducible_with_same_seed(self):
        for cls in (GeneticAlgorithm, HybridGA):
            a = cls(Sphere(), pop_size=20, n_generations=25, seed=9).run()
            b = cls(Sphere(), pop_size=20, n_generations=25, seed=9).run()
            np.testing.assert_array_equal(a.best_history, b.best_history)
            np.testing.assert_array_equal(a.proportion_history, b.proportion_history)

    def test_run_twice_on_same_object_gives_same_result(self):
        ga = HybridGA(Sphere(), pop_size=20, n_generations=20, seed=11)
        a, b = ga.run(), ga.run()
        np.testing.assert_array_equal(a.best_history, b.best_history)
        np.testing.assert_array_equal(a.proportion_history, b.proportion_history)

    def test_different_seeds_differ(self):
        a = HybridGA(Sphere(), pop_size=20, n_generations=20, seed=1).run()
        b = HybridGA(Sphere(), pop_size=20, n_generations=20, seed=2).run()
        self.assertFalse(np.array_equal(a.best_history, b.best_history))

    def test_children_values_stay_valid(self):
        r = HybridGA(OneMax(), pop_size=20, n_generations=20, seed=0).run()
        self.assertTrue(set(np.unique(r.best_solution)) <= {0, 1})
        r = HybridGA(Sphere(), pop_size=20, n_generations=20, seed=0).run()
        self.assertTrue(np.all(np.abs(r.best_solution) <= 5.0))

    def test_update_period_reduces_number_of_updates(self):
        r1 = HybridGA(OneMax(), pop_size=20, n_generations=20, update_period=1, seed=0).run()
        r5 = HybridGA(OneMax(), pop_size=20, n_generations=20, update_period=5, seed=0).run()
        self.assertEqual(r1.payoff_history.shape[0], 20)
        self.assertEqual(r5.payoff_history.shape[0], 4)
        # entre deux mises à jour, les proportions restent constantes
        np.testing.assert_allclose(r5.proportion_history[1], r5.proportion_history[0])

    def test_hybrid_learns_in_simulated_environment(self):
        """Si une politique est nettement meilleure, sa proportion monte.

        OneMax avec mutation forte pénalisée : la politique d'exploitation (S3)
        doit prendre le dessus au bout de quelques générations.
        """
        r = HybridGA(OneMax(), pop_size=50, n_generations=60, seed=0).run()
        self.assertEqual(int(np.argmax(r.proportion_history[-1])), 2)

    def test_invalid_parameters_rejected(self):
        with self.assertRaises(ValueError):
            HybridGA(OneMax(), alpha=0.0)
        with self.assertRaises(ValueError):
            HybridGA(OneMax(), epsilon=0.5)
        with self.assertRaises(ValueError):
            HybridGA(OneMax(), update_period=0)
        with self.assertRaises(ValueError):
            HybridGA(OneMax(), pop_size=2)
        with self.assertRaises(ValueError):
            GeneticAlgorithm(OneMax(), n_elite=50, pop_size=50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
