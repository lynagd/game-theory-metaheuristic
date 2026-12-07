"""base.py

Interface commune des problèmes. Elle est utilisée À LA FOIS par le GA
(encoding, n_genes, lower/upper, fitness à MAXIMISER) et par les expériences
(evaluate, minimize, optimum, success_target).

Un problème concret doit définir :
    name, encoding ("real" | "permutation" | "binary"), n_genes, dim,
    minimize, optimum, success_target, evaluate(x), random_solution(rng)
    + lower / upper pour l'encodage "real".
"""


class Problem:
    minimize = True

    def fitness(self, x):
        """Fitness vue par le GA : toujours à maximiser."""
        value = self.evaluate(x)
        return -value if self.minimize else value

    def to_value(self, fitness):
        """Inverse de fitness() : retrouve la valeur du problème (f) à partir de la fitness du GA."""
        return -fitness if self.minimize else fitness