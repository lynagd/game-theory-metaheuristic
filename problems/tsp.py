import os

import numpy as np

from problems.base import Problem


def read_tsplib(path):
    coords = []
    reading = False

    with open(path) as f:
        for line in f:
            line = line.strip()

            if line.startswith("EDGE_WEIGHT_TYPE"):
                if "EUC" not in line:
                    raise ValueError("Only EUC_2D instances are supported: " + line)

            if line == "NODE_COORD_SECTION":
                reading = True
                continue

            if not reading:
                continue

            if line == "EOF":
                break

            parts = line.split()
            coords.append((float(parts[1]), float(parts[2])))

    return np.array(coords)


def compute_distance_matrix(coords):
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return np.floor(dist + 0.5)


def tour_length(tour, dist):
    return float(dist[tour, np.roll(tour, -1)].sum())


KNOWN_OPTIMA = {
    "berlin52": 7542,
    "eil76": 538,
    "kroA100": 21282,
}

SUCCESS_TOLERANCE = 1.25   # "succès" = tournée <= 125 % de l'optimum connu


class TSP(Problem):
    def __init__(self, path):
        self.coords = read_tsplib(path)
        self.dist = compute_distance_matrix(self.coords)
        self.n = len(self.coords)
        self.dim = self.n
        self.n_genes = self.n
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.encoding = "permutation"
        self.minimize = True
        self.optimum = KNOWN_OPTIMA.get(self.name)
        self.success_target = (self.optimum * SUCCESS_TOLERANCE
                               if self.optimum is not None else None)

    def evaluate(self, tour):
        return tour_length(np.asarray(tour, dtype=int), self.dist)

    def random_solution(self, rng):
        return rng.permutation(self.n)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    for name in ["berlin52", "eil76", "kroA100"]:
        problem = TSP(f"data/{name}.tsp")
        tour = problem.random_solution(rng)
        valid = sorted(tour) == list(range(problem.n))
        print(problem.name, "| cities:", problem.n,
              "| optimum:", problem.optimum,
              "| target:", problem.success_target,
              "| random tour:", problem.evaluate(tour),
              "| valid:", valid)