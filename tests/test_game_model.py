"""test_game_model.py

Tests indépendants du modèle de théorie des jeux (Étape 6).
Aucun GA n'est nécessaire : les fitness sont SIMULÉES. Ces tests vérifient la
mécanique du modèle, pas la performance d'un GA.

Lancer :   python -m unittest test_game_model -v
       ou  pytest test_game_model.py        (si pytest est installé)

Compatible Python 3.8+ (bibliothèque standard + NumPy).
"""
import unittest

import numpy as np

try:  # projet commun : game_theory/ à la racine du projet
    from game_theory.strategies import Strategy, StrategyPool, default_strategies
    from game_theory.payoff import (compute_payoffs, improvements,
                                    normalize_gains, raw_gains)
    from game_theory.game_model import GameModel
except ImportError:  # dossier plat (les trois fichiers à côté de ce test)
    from strategies import Strategy, StrategyPool, default_strategies
    from payoff import compute_payoffs, improvements, normalize_gains, raw_gains
    from game_model import GameModel


def assert_valid_proportions(testcase, x):
    """Une proportion valide : finie, >= 0, somme = 1."""
    testcase.assertTrue(np.all(np.isfinite(x)), "NaN ou inf")
    testcase.assertTrue(np.all(x >= 0.0), "proportion négative")
    testcase.assertAlmostEqual(float(np.sum(x)), 1.0, places=9)


def simulate_generation(game, rng, mean_gain, n_children=40):
    """Une génération simulée : child = parents + gain moyen de la stratégie + bruit."""
    idx = game.sample_strategies(n_children)
    parents = rng.normal(50.0, 5.0, size=n_children)
    children = parents + np.asarray(mean_gain)[idx] + rng.normal(0.0, 1.0, size=n_children)
    return game.update(idx, parents, children)


# --------------------------------------------------------------------- #
# 1. Initialisation des stratégies
# --------------------------------------------------------------------- #
class TestStrategies(unittest.TestCase):
    def test_default_strategies(self):
        strategies = default_strategies()
        self.assertEqual(len(strategies), 3)
        self.assertEqual(strategies[1].name, "equilibree")  # référence du GA classique

    def test_initial_proportions_equal_and_valid(self):
        pool = StrategyPool(rng=np.random.default_rng(0))
        assert_valid_proportions(self, pool.proportions)
        np.testing.assert_allclose(pool.proportions, 1.0 / pool.K)

    def test_invalid_strategy_rejected(self):
        with self.assertRaises(ValueError):
            Strategy("x", "inconnu", 0.1, 0.1)
        with self.assertRaises(ValueError):
            Strategy("x", "uniform", 1.5, 0.1)
        with self.assertRaises(ValueError):
            Strategy("x", "uniform", 0.1, -0.1)

    def test_pool_needs_two_strategies(self):
        with self.assertRaises(ValueError):
            StrategyPool([Strategy("seule", "uniform", 0.1, 0.1)])

    def test_set_proportions_rejects_invalid(self):
        pool = StrategyPool(rng=np.random.default_rng(0))
        for bad in ([0.375, 0.3, -0.5],        # négative
                    [0.5, 0.5, float("nan")],  # NaN
                    [0.5, 0.5, 0.5],           # somme != 1
                    [0.5, 0.5]):               # mauvaise taille
            with self.assertRaises(ValueError):
                pool.set_proportions(bad)

    def test_sample_range_and_size(self):
        pool = StrategyPool(rng=np.random.default_rng(0))
        idx = pool.sample(100)
        self.assertEqual(idx.shape, (100,))
        self.assertTrue(np.all((idx >= 0) & (idx < pool.K)))

    def test_sample_respects_zero_proportion(self):
        pool = StrategyPool(rng=np.random.default_rng(0))
        pool.set_proportions([0.0, 0.5, 0.5])
        self.assertNotIn(0, pool.sample(500))

    def test_sample_reproducible_with_same_seed(self):
        a = StrategyPool(rng=np.random.default_rng(7)).sample(50)
        b = StrategyPool(rng=np.random.default_rng(7)).sample(50)
        np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------- #
# 2. Calcul des gains
# --------------------------------------------------------------------- #
class TestPayoff(unittest.TestCase):
    def test_improvements_example(self):
        # parents 4 et 6 (moyenne 5), enfants 6 et 4 -> delta +1 et -1
        np.testing.assert_allclose(improvements([5, 5], [6, 4]), [1.0, -1.0])

    def test_raw_gains_mean_per_strategy(self):
        g, counts = raw_gains(np.array([0, 0, 0, 1]), np.array([1.0, -1.0, 3.0, 2.0]), 3)
        self.assertAlmostEqual(g[0], 1.0)      # (1 - 1 + 3) / 3
        self.assertAlmostEqual(g[1], 2.0)
        np.testing.assert_array_equal(counts, [3, 1, 0])

    def test_strategy_without_children_gets_neutral_gain(self):
        g, counts = raw_gains(np.array([0, 1]), np.array([1.0, 3.0]), 3)
        self.assertAlmostEqual(g[2], 2.0)      # moyenne de tous les delta
        self.assertEqual(counts[2], 0)

    def test_normalization_example(self):
        np.testing.assert_allclose(normalize_gains([-1.0, 0.5, 2.0]), [0.0, 0.5, 1.0],
                                   atol=1e-9)

    def test_normalization_bounds(self):
        rng = np.random.default_rng(0)
        for _ in range(100):
            u = normalize_gains(rng.normal(0, 10, size=3))
            self.assertTrue(np.all(u >= 0.0) and np.all(u <= 1.0))

    def test_equal_gains_give_zeros_no_division_by_zero(self):
        u, _, _ = compute_payoffs([0, 1, 2], [5, 5, 5], [6, 6, 6], 3)
        np.testing.assert_array_equal(u, [0.0, 0.0, 0.0])

    def test_no_children(self):
        u, g, counts = compute_payoffs([], [], [], 3)
        np.testing.assert_array_equal(u, [0.0, 0.0, 0.0])
        np.testing.assert_array_equal(counts, [0, 0, 0])

    def test_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):     # NaN
            compute_payoffs([0, 1], [5, 5], [float("nan"), 6], 3)
        with self.assertRaises(ValueError):     # inf
            compute_payoffs([0, 1], [5, 5], [float("inf"), 6], 3)
        with self.assertRaises(ValueError):     # tailles différentes
            compute_payoffs([0, 1], [5, 5, 5], [6, 6], 3)
        with self.assertRaises(ValueError):     # indice hors limites
            compute_payoffs([0, 3], [5, 5], [6, 6], 3)
        with self.assertRaises(ValueError):     # indice négatif
            compute_payoffs([0, -1], [5, 5], [6, 6], 3)

    def test_payoff_no_nan_with_extreme_scales(self):
        for scale in (1e-12, 1.0, 1e12):
            u, g, _ = compute_payoffs([0, 1, 2], [5 * scale] * 3,
                                      [6 * scale, 5 * scale, 4 * scale], 3)
            self.assertTrue(np.all(np.isfinite(u)))
            self.assertTrue(np.all(np.isfinite(g)))


# --------------------------------------------------------------------- #
# 3. Proportions valides + 4. Mise à jour
# --------------------------------------------------------------------- #
class TestGameModel(unittest.TestCase):
    def test_equation_6_hand_example(self):
        game = GameModel(alpha=0.5, epsilon=0.05, seed=0)
        game.set_proportions([0.5, 0.3, 0.2])
        # delta = (2, 1, 0) -> u = (1, 0.5, 0), u_bar = 0.65
        x = game.update([0, 1, 2], [5, 5, 5], [7, 6, 5])
        np.testing.assert_allclose(x, [0.5875, 0.2775, 0.135], atol=1e-4)

    def test_winner_gains_loser_loses(self):
        game = GameModel(seed=0)
        before = game.proportions
        x = game.update([0, 1, 2], [5, 5, 5], [4, 5, 7])   # u = (0, 0.4545..., 1)
        self.assertGreater(x[2], before[2])
        self.assertLess(x[0], before[0])

    def test_equal_gains_leave_proportions_unchanged(self):
        game = GameModel(seed=0)
        before = game.proportions
        x = game.update([0, 1, 2], [5, 5, 5], [6, 6, 6])
        np.testing.assert_allclose(x, before)

    def test_invalid_parameters_rejected(self):
        for bad in ({"alpha": 0.0}, {"alpha": -0.5}, {"alpha": 1.5},
                    {"epsilon": -0.1}, {"epsilon": 1.0 / 3.0}, {"epsilon": 0.5}):
            with self.assertRaises(ValueError, msg=str(bad)):
                GameModel(**bad)

    def test_update_rejects_bad_data_and_keeps_state(self):
        game = GameModel(seed=0)
        before = game.proportions
        with self.assertRaises(ValueError):
            game.update([0, 1], [5, 5], [float("nan"), 6])
        np.testing.assert_allclose(game.proportions, before)   # état intact

    def test_get_params(self):
        game = GameModel(seed=0)
        params = game.get_params(1)
        self.assertEqual(set(params), {"crossover", "mutation_rate", "mutation_scale"})

    def test_reproducible_with_same_seed(self):
        histories = []
        for _ in range(2):
            rng = np.random.default_rng(5)
            game = GameModel(seed=5)
            for _ in range(30):
                simulate_generation(game, rng, [-1.0, 0.0, 1.0])
            histories.append(game.history)
        np.testing.assert_allclose(histories[0], histories[1])

    def test_reset(self):
        game = GameModel(seed=0)
        game.update([0, 1, 2], [5, 5, 5], [4, 5, 7])
        game.reset()
        np.testing.assert_allclose(game.proportions, 1.0 / game.K)
        self.assertEqual(game.history.shape, (1, game.K))


# --------------------------------------------------------------------- #
# 5. Plusieurs générations avec données simulées + valeurs incohérentes
# --------------------------------------------------------------------- #
class TestMultiGeneration(unittest.TestCase):
    def test_stationary_best_strategy_dominates(self):
        rng = np.random.default_rng(1)
        game = GameModel(seed=1)
        for _ in range(200):
            assert_valid_proportions(self, simulate_generation(game, rng, [-1.0, 0.0, 1.0]))
        self.assertEqual(int(np.argmax(game.proportions)), 2)

    def test_non_stationary_environment_proportions_follow(self):
        rng = np.random.default_rng(2)
        game = GameModel(seed=2)
        for t in range(300):
            gain = [1.0, 0.0, -1.0] if t < 150 else [-1.0, 0.0, 1.0]
            assert_valid_proportions(self, simulate_generation(game, rng, gain))
        self.assertEqual(int(np.argmax(game.history[150])), 0)   # avant le changement
        self.assertEqual(int(np.argmax(game.proportions)), 2)    # après le changement

    def test_floor_epsilon_approximately_respected(self):
        eps = 0.05
        rng = np.random.default_rng(3)
        game = GameModel(epsilon=eps, seed=3)
        for _ in range(300):
            simulate_generation(game, rng, [-1.0, 0.0, 1.0])
        # Après renormalisation, le plancher exact est eps / (1 + (K-1) * eps)
        bound = eps / (1.0 + (game.K - 1) * eps)
        self.assertGreaterEqual(float(game.history.min()), bound - 1e-12)

    def test_never_invalid_over_random_data(self):
        rng = np.random.default_rng(4)
        for alpha in (0.1, 0.5, 1.0):
            game = GameModel(alpha=alpha, seed=4)
            for _ in range(200):
                n = int(rng.integers(0, 50))                      # 0 enfant possible
                idx = game.sample_strategies(n)
                parents = rng.normal(0, 100, size=n)
                children = parents + rng.normal(0, 100, size=n)
                assert_valid_proportions(self, game.update(idx, parents, children))

    def test_extreme_fitness_scales(self):
        for scale in (1e-9, 1e9):
            rng = np.random.default_rng(6)
            game = GameModel(seed=6)
            for _ in range(50):
                n = 30
                idx = game.sample_strategies(n)
                parents = rng.normal(0, 1, size=n) * scale
                children = parents + rng.normal(0, 1, size=n) * scale
                assert_valid_proportions(self, game.update(idx, parents, children))

    def test_history_shapes(self):
        rng = np.random.default_rng(0)
        game = GameModel(seed=0)
        T = 25
        for _ in range(T):
            simulate_generation(game, rng, [0.0, 0.0, 0.0])
        K = game.K
        self.assertEqual(game.history.shape, (T + 1, K))
        self.assertEqual(game.payoff_history.shape, (T, K))
        self.assertEqual(game.raw_gain_history.shape, (T, K))
        self.assertEqual(game.count_history.shape, (T, K))
        np.testing.assert_allclose(game.history.sum(axis=1), 1.0)
        self.assertTrue(np.all(game.count_history.sum(axis=1) == 40))


if __name__ == "__main__":
    unittest.main(verbosity=2)