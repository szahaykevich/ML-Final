"""Bayesian optimization over a finite molecular candidate pool.

Molecular GP baselines follow Griffiths et al., GAUCHE (2023), arXiv:2212.04450.
For small EI use the log-domain approach of Ament et al. (2023), arXiv:2310.20708.
"""

from collections import Counter
import time
import re
from scipy.special import erfcx
import warnings

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm
from sklearn.exceptions import ConvergenceWarning

from gaussian_process import N_RESTARTS, predict_latent


SPLIT = "val"
INITIAL_SIZES = [5, 10, 15, 20]
N_TRIALS = 30
TOTAL_BUDGET = 25
XI = 0.01
BASE_SEED = 0

# Additional GPs receive the historical labels used to train the CNP.
INCLUDE_HISTORICAL_GP = True


def _vector(values):
    """Accept one value per candidate, including column vectors."""
    array = np.asarray(values, dtype=float)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or not array.size:
        raise ValueError("Expected a nonempty vector or single column.")
    return array


def _integer(value, minimum=0):
    """Validate counts and seeds before sampling."""
    return (isinstance(value, (int, np.integer)) and
            not isinstance(value, bool) and value >= minimum)


def _margin(xi):
    """Validate the scalar improvement threshold."""
    if not isinstance(xi, (float, np.floating)) and not _integer(xi):
        raise ValueError("Expected a numeric EI margin.")
    if not np.isfinite(xi) or xi < 0:
        raise ValueError("EI margin must be finite and nonnegative.")


def expected_improvement(mu, sigma, y_observed, xi=XI, *, log=False):
    """Return EI for maximizing measured pCMC, optionally on a log scale."""
    mu, sigma, y_observed = map(_vector, (mu, sigma, y_observed))
    if mu.shape != sigma.shape:
        raise ValueError(
            "Prediction means and standard deviations must align."
        )

    if not all(
        np.isfinite(a).all()
        for a in (mu, sigma, y_observed)
    ):
        raise ValueError(
            "Predictions and observed labels must be finite."
        )

    if np.any(sigma < 0) or len(y_observed) == 0:
        raise ValueError(
            "Provide nonnegative SDs and at least one observation."
        )

    _margin(xi)

    improvement = mu - np.max(y_observed) - xi

    # Deterministic limit when uncertainty is zero.
    ei = np.maximum(improvement, 0.0)

    positive = sigma > 0
    z = improvement[positive] / sigma[positive]

    ei[positive] = (
        improvement[positive] * norm.cdf(z)
        + sigma[positive] * norm.pdf(z)
    )

    ei = np.maximum(ei, 0.0)
    if not log:
        return ei

    # Avoid subtracting two tiny normal tail probabilities.
    with np.errstate(divide="ignore"):
        scores = np.log(ei)
    tail = positive & (improvement < -6 * sigma)
    t = -improvement[tail] / sigma[tail]
    correction = np.empty_like(t)
    moderate = t < 1e4
    u = t[moderate]
    correction[moderate] = np.log1p(-u * np.sqrt(np.pi / 2) * erfcx(u / np.sqrt(2)))
    correction[~moderate] = -2 * np.log(t[~moderate])
    scores[tail] = np.log(sigma[tail]) + norm.logpdf(t) + correction
    return scores


def get_split(prep, split):
    """Check a molecular pool before selecting candidates."""
    X = np.asarray(getattr(prep, f"X_{split}"), dtype=float)
    y = _vector(getattr(prep, f"y_{split}"))

    if (
        X.ndim != 2
        or X.shape[1] == 0
        or len(X) != len(y)
        or len(y) == 0
    ):
        raise ValueError(
            f"Invalid feature/target shapes for {split}."
        )

    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError(
            f"Nonfinite features or pCMC values in {split}."
        )

    if np.any(X < 0):
        raise ValueError(
            "Morgan fingerprints must be nonnegative."
        )

    if np.any(np.sum(X, axis=1) == 0):
        raise ValueError(
            f"All-zero fingerprint found in {split}."
        )

    return X, y


def _gp_prediction(gp, X, y, candidates, uncertainty):
    """Fit a GP and capture its kernel, likelihood and warnings."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        start = time.perf_counter()
        gp.fit(X, y)
        if uncertainty == "latent":
            mean, std = predict_latent(gp, candidates)
        else:
            mean, std = gp.predict(candidates, return_std=True)
        elapsed = time.perf_counter() - start
    return mean, std, elapsed, {
        "kernel": str(gp.kernel_),
        "log_marginal_likelihood": float(gp.log_marginal_likelihood_value_),
        "warnings": [str(w.message) for w in caught],
    }


def _acquire(mean, std, observed, remaining, xi, rng):
    """Maximize log EI with seeded tie breaking."""
    scores = expected_improvement(mean, std, observed, xi, log=True)
    if scores.size != remaining.size or np.isnan(scores).any() or np.isposinf(scores).any():
        raise ValueError("Invalid acquisition scores or candidate count.")
    best = scores.max()
    tied = remaining[scores == best]
    return int(rng.choice(tied)), int(np.isneginf(best)), int(len(tied) > 1)


def _trial(name, initial, budget, X, y, rng, predict_fn, xi, verbose):
    """Run one method without exposing unqueried labels to its predictor."""
    chosen = np.empty(budget, dtype=int)
    chosen[:len(initial)] = initial
    available = np.ones(len(X), dtype=bool)
    available[initial] = False
    fits, seconds, acquisition = [], [], []
    zeros = ties = 0
    for n in range(len(initial), budget):
        start = time.perf_counter()
        remaining = np.flatnonzero(available)
        if predict_fn is None:
            index = int(rng.choice(remaining))
        else:
            seen = chosen[:n]
            observed = y[seen]
            mean, std, elapsed, info = predict_fn(X[seen], observed, X[remaining])
            index, zero, tie = _acquire(mean, std, observed, remaining, xi, rng)
            seconds.append(elapsed)
            fits.append(dict(info, evaluated_pool_molecules=n))
            zeros += zero
            ties += tie
        chosen[n] = index
        available[index] = False
        acquisition.append(time.perf_counter() - start)
        if verbose:
            print(f"  {name} | observation {n + 1}/{budget}", flush=True)

    # Reveal the full trajectory only for retrospective scoring.
    values = y[chosen]
    history = np.maximum.accumulate(values)[len(initial) - 1:]
    unique = len({row.tobytes() for row in X[chosen]})
    return dict(indices=chosen, history=history, regret=y.max() - history,
                best_index=int(chosen[np.argmax(values)]), fit_log=fits,
                seconds=np.asarray(seconds), acquisition_seconds=np.asarray(acquisition),
                zero_ei_steps=zeros, tied_ei_steps=ties,
                repeated_fingerprints=len(chosen) - unique)


def run_experiment(
    prep,
    cnp_model=None,
    split=SPLIT,
    initial_sizes=INITIAL_SIZES,
    n_trials=N_TRIALS,
    total_budget=TOTAL_BUDGET,
    restarts=N_RESTARTS,
    xi=XI,
    base_seed=BASE_SEED,
    include_historical_gp=INCLUDE_HISTORICAL_GP,
    verbose=True,
    surrogate_group="all",
    gp_uncertainty="observation",
    fixed_pool_noise=False,
    include_random=True,
):
    """Run paired trials using a CNP trained or loaded by main.

    Observation EI targets measured pCMC, matching the finite pool scores.
    Latent EI excludes fitted white noise. For small pool-only fits,
    fixed_pool_noise holds noise at its initial standardized variance.
    Historical training molecules are outside the candidate pool.
    The budget includes initial pool observations.
    CNP timing excludes offline training.
    """
    if surrogate_group not in ("all", "gp", "cnp"):
        raise ValueError("Choose all, gp, or cnp.")

    if gp_uncertainty not in ("observation", "latent"):
        raise ValueError("gp_uncertainty must be 'observation' or 'latent'.")

    use_gp = surrogate_group in ("all", "gp")
    use_cnp = surrogate_group in ("all", "cnp")

    if use_cnp:
        from cnp import predict as predict_cnp

        if cnp_model is None:
            raise ValueError("Pass the trained CNP model.")

    if split not in ("val", "test"):
        raise ValueError(
            "Choose 'val' for development or 'test' for evaluation."
        )

    X_pool, y_pool = get_split(prep, split)
    try:
        initial_sizes = tuple(initial_sizes)
    except TypeError as exc:
        raise ValueError("Provide a sequence of initial sizes.") from exc
    if not _integer(total_budget, 1) or total_budget > len(X_pool):
        raise ValueError("Budget must be a positive integer within the pool.")
    if (not initial_sizes or not all(_integer(n, 1) and n <= total_budget for n in initial_sizes)
            or len(set(initial_sizes)) != len(initial_sizes)):
        raise ValueError("Use distinct positive integer initial sizes within the budget.")
    if not _integer(n_trials, 1) or not _integer(restarts) or not _integer(base_seed):
        raise ValueError("Invalid trial count, restart count or seed.")
    if int(base_seed) + int(n_trials) + 41 >= 2**32:
        raise ValueError("GP trial seeds exceed the supported range.")
    _margin(xi)

    # Check molecule identity across available splits.
    groups = [
        set(getattr(prep, f"smiles_{s}"))
        for s in ("train", "val", "test")
        if hasattr(prep, f"smiles_{s}")
    ]

    if any(
        groups[a] & groups[b]
        for a in range(len(groups))
        for b in range(a + 1, len(groups))
    ):
        raise ValueError(
            "Canonical SMILES overlap across data splits."
        )

    smiles_pool = getattr(prep, f"smiles_{split}", None)

    if smiles_pool is not None and (
        len(smiles_pool) != len(X_pool)
        or len(set(smiles_pool)) != len(X_pool)
    ):
        raise ValueError(
            "The pool must have one row per canonical molecule."
        )

    factories = {}

    if use_gp:
        from gaussian_process import create_gp1, create_gp2

        factories = {
            "GP-RBF": create_gp1,
            "GP-Tanimoto": create_gp2,
        }

        if include_historical_gp:
            X_train, y_train = get_split(prep, "train")

            if X_train.shape[1] != X_pool.shape[1]:
                raise ValueError("Fingerprint dimensions must align.")

            factories.update({
                "GP-RBF (historical)": create_gp1,
                "GP-Tanimoto (historical)": create_gp2,
            })

    methods = list(factories)

    if use_cnp:
        methods.append("CNP")

    if include_random:
        methods.append("Random search")

    # Separate RNG streams preserve paired comparisons.
    seed_codes = {
        "GP-RBF": 1,
        "GP-Tanimoto": 2,
        "GP-RBF (historical)": 3,
        "GP-Tanimoto (historical)": 4,
        "Random search": 5,
        "CNP": 6,
    }

    def cnp_prediction(X, y, candidates):
        """Condition the fixed CNP on the observations so far."""
        start = time.perf_counter()
        mean, std = predict_cnp(cnp_model, X, y, candidates)
        return mean, std, time.perf_counter() - start, {
            "kernel": None, "log_marginal_likelihood": None, "warnings": []
        }

    def gp_predictor(name, seed):
        """Build a fresh GP per trial and reuse its historical input buffers."""
        gp = factories[name](n_restarts_optimizer=restarts, random_state=42 + seed)
        historical = name.endswith("(historical)")
        if historical:
            offset = len(y_train)
            features = np.empty((offset + total_budget, X_pool.shape[1]))
            labels = np.empty(offset + total_budget)
            features[:offset], labels[:offset] = X_train, y_train
        elif fixed_pool_noise:
            gp.kernel.set_params(k2__noise_level_bounds="fixed")

        def predict(X, y, candidates):
            """Append queried molecules to the historical rows, when enabled."""
            if historical:
                end = offset + len(y)
                features[offset:end], labels[offset:end] = X, y
                X, y = features[:end], labels[:end]
            return _gp_prediction(gp, X, y, candidates, gp_uncertainty)
        return predict

    results = {}
    for n in initial_sizes:
        results[n] = {name: {} for name in methods}
        for trial in range(n_trials):
            seed = int(base_seed) + trial
            initial = np.random.default_rng(seed).permutation(len(X_pool))[:n]
            if verbose:
                print(f"Initial size: {n} | Trial: {trial + 1}/{n_trials}")
            for name in methods:
                rng = np.random.default_rng(np.random.SeedSequence([seed, seed_codes[name]]))
                predictor = None
                if name in factories:
                    predictor = gp_predictor(name, seed)
                elif name == "CNP":
                    predictor = cnp_prediction
                record = _trial(name, initial, total_budget, X_pool, y_pool, rng,
                                predictor, xi, verbose)
                record["seed"] = seed
                for key, value in record.items():
                    results[n][name].setdefault(key, []).append(value)
    return results


def warning_counts(record):
    """Count optimizer warnings by kernel parameter and bound."""
    counts = Counter()
    for trial in record["fit_log"]:
        for fit in trial:
            for message in fit["warnings"]:
                match = re.search(r"parameter (\S+).*?(lower|upper) bound", message)
                counts[" ".join(match.groups()) if match else message] += 1
    return dict(counts)


def summarize_and_plot(results, prep, split, total_budget):
    _, y_pool = get_split(prep, split)
    smiles_pool = getattr(prep, f"smiles_{split}", None)

    if smiles_pool is not None:
        smiles_pool = np.asarray(smiles_pool)

    common_steps = total_budget - max(results)
    for n_initial, records in results.items():
        evaluation_counts = np.arange(
            n_initial, total_budget + 1
        )

        plt.figure()
        print(f"\nInitial observations: {n_initial}")

        for name, record in records.items():
            histories = np.asarray(record["history"])
            regrets = np.asarray(record["regret"])

            if histories.shape[1] != len(evaluation_counts):
                raise ValueError(
                    "Recorded history does not match the budget."
                )

            mean_history = histories.mean(axis=0)
            std_history = histories.std(axis=0)

            plt.plot(
                evaluation_counts, mean_history, label=name
            )
            plt.fill_between(
                evaluation_counts,
                mean_history - std_history,
                mean_history + std_history,
                alpha=0.15,
            )

            print(f"\n{name}")
            print(
                f"Mean final best pCMC: "
                f"{mean_history[-1]:.4f}"
            )
            print(
                f"Final best pCMC SD: "
                f"{std_history[-1]:.4f}"
            )
            print(
                f"Mean final simple regret: "
                f"{regrets[:, -1].mean():.4f}"
            )

            print(f"Mean regret after {common_steps} adaptive queries: "
                  f"{regrets[:, common_steps].mean():.4f}")
            print("Mean repeated fingerprints:", np.mean(record["repeated_fingerprints"]))
            print("Mean total acquisition seconds:",
                  np.mean([sum(t) for t in record["acquisition_seconds"]]))
            if name != "Random search":
                print("Mean tied EI steps:", np.mean(record["tied_ei_steps"]))
                print("Warnings by parameter:", warning_counts(record))
                cumulative = [
                    np.sum(t) for t in record["seconds"]
                ]

                print(
                    "Mean cumulative online fit/predict time per trial: "
                    f"{np.mean(cumulative):.4f} s"
                )
                print(
                    "Mean all-zero EI steps per trial: "
                    f"{np.mean(record['zero_ei_steps']):.2f}"
                )

                n_warnings = sum(
                    len(fit["warnings"])
                    for trial_log in record["fit_log"]
                    for fit in trial_log
                )
                print(
                    f"Captured fitting warnings: {n_warnings}"
                )

            best_trial = int(
                np.argmax(histories[:, -1])
            )
            best_index = record["best_index"][best_trial]

            print(
                f"Best pCMC across trials: "
                f"{y_pool[best_index]:.4f}"
            )

            if smiles_pool is not None:
                print(
                    f"Best molecule (SMILES): "
                    f"{smiles_pool[best_index]}"
                )
            else:
                print(
                    f"Best molecule (pool index): "
                    f"{best_index}"
                )

        plt.axhline(
            np.max(y_pool),
            color="black",
            linestyle="--",
            label="Pool optimum",
        )
        plt.xlabel("Number of evaluated molecules")
        plt.ylabel("Best observed pCMC")
        plt.title(
            f"Bayesian optimization: initial n = {n_initial}; "
            "mean ± SD"
        )
        plt.legend()
        plt.tight_layout()

    plt.show()