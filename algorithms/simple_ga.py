import numpy as np

from algorithms.operators import get_operators

DEFAULT_OPERATOR = {"continuous": "sbx", "permutation": "ox"}


class FixedChooser:
    def __init__(self, name):
        self.name = name

    def choose(self, names, rng):
        return self.name

    def update(self, rewards):
        pass


class UniformChooser:
    def choose(self, names, rng):
        return names[rng.integers(len(names))]

    def update(self, rewards):
        pass

def tournament(fitness, k, rng):
    contenders = rng.integers(len(fitness), size=k)
    return contenders[np.argmin(fitness[contenders])]

def run_ga(problem, budget, seed, chooser,
           pop_size=50, tournament_k=3, mutation_rate=0.2, elite=1):
    if budget < pop_size:
        raise ValueError("budget must be at least the population size")

    rng = np.random.default_rng(seed)
    crossovers, mutation = get_operators(problem)
    names = list(crossovers)

    pop = [problem.random_solution(rng) for _ in range(pop_size)]
    fitness = np.array([problem.evaluate(x) for x in pop])
    evaluations = pop_size
    history = [(evaluations, float(fitness.min()))]
    usage = []

    while evaluations < budget:
        order = np.argsort(fitness)
        new_pop = [pop[i] for i in order[:elite]]
        new_fit = [fitness[i] for i in order[:elite]]
        rewards = {name: [] for name in names}

        n_children = min(pop_size - elite, budget - evaluations)
        for _ in range(n_children):
            i = tournament(fitness, tournament_k, rng)
            j = tournament(fitness, tournament_k, rng)

            name = chooser.choose(names, rng)
            child = crossovers[name](pop[i], pop[j], problem, rng)
            if rng.random() < mutation_rate:
                child = mutation(child, problem, rng)

            value = problem.evaluate(child)
            evaluations += 1

            rewards[name].append(max(0.0, min(fitness[i], fitness[j]) - value))
            new_pop.append(child)
            new_fit.append(value)

        pop = new_pop
        fitness = np.array(new_fit)
        chooser.update(rewards)

        history.append((evaluations, float(fitness.min())))
        usage.append({name: len(r) for name, r in rewards.items()})

    return {"best": float(fitness.min()), "history": history, "usage": usage}

def make_ga(kind, **params):
    def method(problem, budget, seed):
        if kind == "fixed":
            chooser = FixedChooser(DEFAULT_OPERATOR[problem.type])
        elif kind == "uniform":
            chooser = UniformChooser()
        else:
            raise ValueError("unknown kind: " + kind)
        return run_ga(problem, budget, seed, chooser, **params)
    return method
if __name__ == "__main__":
    from problems.rastrigin import Rastrigin
    from problems.rosenbrock import Rosenbrock
    from problems.tsp import TSP

    problems = [Rastrigin(dim=10), Rosenbrock(dim=10), TSP("data/berlin52.tsp")]
    for problem in problems:
        for kind in ["fixed", "uniform"]:
            method = make_ga(kind)
            r1 = method(problem, 5000, 0)
            r2 = method(problem, 5000, 0)
            print(f"{problem.name:<14}{kind:<9}"
                  f"best: {r1['best']:>12.4f} | "
                  f"evals used: {r1['history'][-1][0]} | "
                  f"reproducible: {r1['best'] == r2['best']}")

if __name__ == "__main__":
    from problems.rastrigin import Rastrigin
    from problems.rosenbrock import Rosenbrock
    from problems.tsp import TSP

    problems = [Rastrigin(dim=10), Rosenbrock(dim=10), TSP("data/berlin52.tsp")]
    for problem in problems:
        for kind in ["fixed", "uniform"]:
            method = make_ga(kind)
            r1 = method(problem, 5000, 0)
            r2 = method(problem, 5000, 0)
            print(f"{problem.name:<14}{kind:<9}"
                  f"best: {r1['best']:>12.4f} | "
                  f"evals used: {r1['history'][-1][0]} | "
                  f"reproducible: {r1['best'] == r2['best']}")