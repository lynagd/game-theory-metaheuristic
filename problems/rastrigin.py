import numpy as np

from problems.base import Problem


class Rastrigin(Problem):
    def __init__(self, dim=10):
        self.dim = dim
        self.n_genes = dim
        self.encoding = "real"
        self.lower = -5.12
        self.upper = 5.12
        self.minimize = True
        self.optimum = 0.0
        self.success_target = 1.0
        self.name = f"Rastrigin_{dim}D"

    def evaluate(self, x):
        x = np.asarray(x, dtype=float)
        value = 10 * self.dim + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))
        return float(value)

    def random_solution(self, rng):
        return rng.uniform(self.lower, self.upper, self.dim)


if __name__ == "__main__":
    problem = Rastrigin(dim=10)
    print("At the optimum:", problem.evaluate(np.zeros(10)))
    print("fitness at the optimum (GA view):", problem.fitness(np.zeros(10)))