"""Compare adaptive CNP search with rankings fixed at the initial observations."""

import numpy as np
from sklearn.neural_network import MLPRegressor

from bayesian_optimization import expected_improvement
from cnp import predict


def compare_rankings(model, data, experiments, seed=42):
    """Score fixed rankings and adaptive methods on identical starting molecules."""
    # The supervised model sees only historical training labels.
    mlp = MLPRegressor(
        hidden_layer_sizes=(128, 64), early_stopping=True, random_state=seed,
        max_iter=500,
    )
    mlp.fit(data["X_train"], data["y_train"])
    rows = []
    for split, experiment in experiments.items():
        X, y = data[f"X_{split}"], data[f"y_{split}"]
        supervised = mlp.predict(X)
        settings = experiment["bo_settings"]
        for n, methods in experiment["bo_results"].items():
            for trial, selected in enumerate(methods["CNP"]["indices"]):
                start = selected[:n]
                pool = np.setdiff1d(np.arange(len(y)), start)
                mu, std = predict(model, X[start], y[start], X[pool])
                ei = expected_improvement(mu, std, y[start], settings["xi"], log=True)
                rankings = {
                    "Frozen CNP EI": ei,
                    "Supervised MLP": supervised[pool],
                }
                orders = {name: record["indices"][trial] for name, record in methods.items()}
                for name, scores in rankings.items():
                    ranked = pool[np.argsort(-scores, kind="stable")]
                    orders[name] = np.concatenate([start, ranked[:len(selected) - n]])

                for name, order in orders.items():
                    np.testing.assert_array_equal(order[:n], start)
                    best = np.maximum.accumulate(y[order])[n - 1:]
                    regret = y.max() - best
                    hits = np.flatnonzero(regret == 0)
                    rows.append({
                        "split": split, "initial": n, "trial": trial, "method": name,
                        "final_regret": regret[-1], "mean_regret": regret.mean(),
                        "found_optimum": bool(hits.size),
                        "first_hit_if_found": n + hits[0] if hits.size else np.nan,
                    })
    return rows
