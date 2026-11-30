import numpy as np


class Rastrigin:
    def __init__(self, dim=10):
        self.dim = dim
        self.lower = -5.12
        self.upper = 5.12
        self.type = "continuous"
        self.minimize = True
        self.optimum = 0.0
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

    rng = np.random.default_rng(0)
    x = problem.random_solution(rng)
    print("Random solution:", problem.evaluate(x))