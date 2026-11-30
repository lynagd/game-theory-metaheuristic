import numpy as np


def blx_alpha(p1, p2, problem, rng, alpha=0.5):
    low = np.minimum(p1, p2)
    high = np.maximum(p1, p2)
    span = high - low
    child = rng.uniform(low - alpha * span, high + alpha * span)
    return np.clip(child, problem.lower, problem.upper)


def arithmetic(p1, p2, problem, rng):
    w = rng.random()
    return w * p1 + (1 - w) * p2

def sbx(p1, p2, problem, rng, eta=15):
    u = rng.random(p1.shape)
    beta = np.where(u <= 0.5,
                    (2 * u) ** (1 / (eta + 1)),
                    (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
    child = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    return np.clip(child, problem.lower, problem.upper)


def gaussian_mutation(x, problem, rng, sigma=0.05):
    mask = rng.random(x.shape) < 1.0 / problem.dim
    mask[rng.integers(problem.dim)] = True
    noise = rng.normal(0, sigma * (problem.upper - problem.lower), x.shape)
    return np.clip(np.where(mask, x + noise, x), problem.lower, problem.upper)

def _ox(p1, p2, a, b):
    n = len(p1)
    child = np.full(n, -1)
    child[a:b + 1] = p1[a:b + 1]
    used = set(child[a:b + 1].tolist())
    fill = [c for c in np.roll(p2, -(b + 1)) if c not in used]
    positions = list(range(b + 1, n)) + list(range(0, a))
    child[positions] = fill
    return child


def order_crossover(p1, p2, problem, rng):
    a, b = np.sort(rng.choice(len(p1), size=2, replace=False))
    return _ox(p1, p2, a, b)


def inversion_mutation(tour, problem, rng):
    i, j = np.sort(rng.choice(len(tour), size=2, replace=False))
    child = tour.copy()
    child[i:j + 1] = child[i:j + 1][::-1]
    return child

def _pmx(p1, p2, a, b):
    n = len(p1)
    child = np.full(n, -1)
    child[a:b + 1] = p1[a:b + 1]
    segment = set(p1[a:b + 1].tolist())
    where = {int(p1[k]): k for k in range(a, b + 1)}

    for i in list(range(0, a)) + list(range(b + 1, n)):
        city = int(p2[i])
        while city in segment:
            city = int(p2[where[city]])
        child[i] = city
    return child


def pmx_crossover(p1, p2, problem, rng):
    a, b = np.sort(rng.choice(len(p1), size=2, replace=False))
    return _pmx(p1, p2, a, b)


def swap_mutation(tour, problem, rng):
    i, j = rng.choice(len(tour), size=2, replace=False)
    child = tour.copy()
    child[i], child[j] = child[j], child[i]
    return child

def get_operators(problem):
    if problem.type == "permutation":
        return {"ox": order_crossover, "pmx": pmx_crossover}, inversion_mutation
    return {"blx": blx_alpha, "sbx": sbx, "arithmetic": arithmetic}, gaussian_mutation

if __name__ == "__main__":
    from problems.rastrigin import Rastrigin

    rng = np.random.default_rng(0)

    # The hand-worked examples from the earlier explanation
    p1 = np.arange(1, 10)
    p2 = np.array([9, 3, 7, 8, 2, 6, 5, 1, 4])
    print("OX :", _ox(p1, p2, 3, 6), "(expect [3 8 2 4 5 6 7 1 9])")
    print("PMX:", _pmx(p1, p2, 3, 6), "(expect [9 3 2 4 5 6 7 1 8])")

    # Validity on random parents
    valid = list(range(1, 10))
    for name, op in [("OX", order_crossover), ("PMX", pmx_crossover)]:
        ok = True
        for _ in range(1000):
            q1 = rng.permutation(9) + 1
            q2 = rng.permutation(9) + 1
            ok &= op(q1, q2, None, rng).tolist() != [] and sorted(op(q1, q2, None, rng).tolist()) == valid
        print(name, "always valid:", ok)
    for name, op in [("inversion", inversion_mutation), ("swap", swap_mutation)]:
        ok = all(sorted(op(rng.permutation(9) + 1, None, rng).tolist()) == valid for _ in range(1000))
        print(name, "always valid:", ok)

    # Continuous operators must respect the bounds
    problem = Rastrigin(dim=10)
    crossovers, mutation = get_operators(problem)
    in_bounds = True
    for _ in range(1000):
        x = problem.random_solution(rng)
        y = problem.random_solution(rng)
        children = [op(x, y, problem, rng) for op in crossovers.values()]
        children.append(mutation(x, problem, rng))
        for child in children:
            in_bounds &= bool(np.all((child >= problem.lower) & (child <= problem.upper)))
    print("Continuous pool:", list(crossovers), "| in bounds:", in_bounds)