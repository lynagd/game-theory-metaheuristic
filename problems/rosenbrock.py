import numpy as np


class Rosenbrock:
    def __init__(self, dim=10):
        self.dim = dim
        self.lower = -5.0
        self.upper = 10.0
        self.type = "continuous"
        self.minimize = True
        self.optimum = 0.0
        self.name = f"Rosenbrock_{dim}D"

    def evaluate(self, x):
        x = np.asarray(x, dtype=float)
        value = np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)
        return float(value)

    def random_solution(self, rng):
        return rng.uniform(self.lower, self.upper, self.dim)
if __name__ == "__main__":
    problem = Rosenbrock(dim=10)
    print("At the optimum:", problem.evaluate(np.ones(10)))

    rng = np.random.default_rng(0)
    x = problem.random_solution(rng)
    print("Random solution:", problem.evaluate(x))