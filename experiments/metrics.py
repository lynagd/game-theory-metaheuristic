import numpy as np
from scipy.stats import wilcoxon


def success_threshold(problem):
    """Seuil de succès : défini une fois pour toutes dans chaque problème (problem.success_target)."""
    if problem.success_target is None:
        raise ValueError(f"{problem.name} : pas de success_target (optimum inconnu ?)")
    return problem.success_target


def summarize(bests, problem):
    bests = np.asarray(bests, dtype=float)
    threshold = success_threshold(problem)
    return {
        "best": float(bests.min()),
        "mean": float(bests.mean()),
        "std": float(bests.std(ddof=1)),
        "median": float(np.median(bests)),
        "success_rate": float(np.mean(bests <= threshold)),
    }

def evals_to_target(history, target):
    for evaluations, best in history:
        if best <= target:
            return float(evaluations)
    return np.nan

def resample_history(history, grid):
    evals = np.array([h[0] for h in history])
    bests = np.array([h[1] for h in history])
    idx = np.searchsorted(evals, grid, side="right") - 1
    return np.where(idx >= 0, bests[np.maximum(idx, 0)], np.nan)

def convergence_summary(histories, problem, budget, n_points=100):
    target = success_threshold(problem)

    reached = np.array([evals_to_target(h, target) for h in histories])
    ok = ~np.isnan(reached)

    grid = np.linspace(0, budget, n_points + 1)[1:]
    curves = np.array([resample_history(h, grid) for h in histories])

    return {
        "n_reached": int(ok.sum()),
        "mean_evals_to_target": float(reached[ok].mean()) if ok.any() else np.nan,
        "median_evals_to_target": float(np.median(reached[ok])) if ok.any() else np.nan,
        "grid": grid.tolist(),
        "mean_curve": np.nanmean(curves, axis=0).tolist(),
    }

def compare(a, b, alternative="two-sided"):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b

    if np.all(diff == 0):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(a, b, alternative=alternative).pvalue)

    return {
        "wins": int(np.sum(diff < 0)),
        "ties": int(np.sum(diff == 0)),
        "losses": int(np.sum(diff > 0)),
        "median_diff": float(np.median(diff)),
        "p_value": p_value,
    }


if __name__ == "__main__":
    a = np.arange(10, dtype=float)
    b = a + np.arange(1, 11)
    print("A clearly better:", compare(a, b))
    print("Identical:", compare(a, a))