

"""Bayesian optimization over a finite molecular candidate pool."""

import time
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


def expected_improvement(mu, sigma, y_observed, xi=0.01):
    """Gaussian EI for maximizing pCMC. sigma is standard deviation."""
    mu = np.asarray(mu, dtype=float).reshape(-1)
    sigma = np.asarray(sigma, dtype=float).reshape(-1)
    y_observed = np.asarray(y_observed, dtype=float).reshape(-1)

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

    if not np.isfinite(xi) or xi < 0:
        raise ValueError("xi must be finite and nonnegative.")

    improvement = mu - np.max(y_observed) - xi

    # Deterministic limit when uncertainty is zero.
    ei = np.maximum(improvement, 0.0)

    positive = sigma > 0
    z = improvement[positive] / sigma[positive]

    ei[positive] = (
        improvement[positive] * norm.cdf(z)
        + sigma[positive] * norm.pdf(z)
    )

    return np.maximum(ei, 0.0)


def get_split(prep, split):
    X = np.asarray(
        getattr(prep, f"X_{split}"), dtype=float
    )
    y = np.asarray(
        getattr(prep, f"y_{split}"), dtype=float
    ).reshape(-1)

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
    initial_sizes = tuple(initial_sizes)

    if (
        not initial_sizes
        or min(initial_sizes) < 1
        or max(initial_sizes) > total_budget
        or total_budget > len(X_pool)
        or len(set(initial_sizes)) != len(initial_sizes)
    ):
        raise ValueError(
            "Initial sizes and total budget must fit the pool."
        )

    if (
        n_trials < 1
        or restarts < 0
        or not np.isfinite(xi)
        or xi < 0
    ):
        raise ValueError(
            "Invalid trial count, restart count, or EI margin."
        )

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

    keys = (
        "history",
        "regret",
        "seconds",
        "best_index",
        "indices",
        "seed",
        "fit_log",
        "zero_ei_steps",
        "tied_ei_steps",
    )

    results = {}

    # Retrospective scoring only; never passed to acquisition.
    true_optimum = float(np.max(y_pool))

    for n_initial in initial_sizes:
        results[n_initial] = {
            name: {key: [] for key in keys}
            for name in methods
        }

        for trial in range(n_trials):
            print(
                f"\nInitial size: {n_initial} | Trial: {trial + 1}/{n_trials}",
                flush=True
            )

            trial_seed = base_seed + trial

            initial_rng = np.random.default_rng(trial_seed)
            initial_indices = initial_rng.permutation(
                len(X_pool)
            )[:n_initial]

            method_rng = {
                name: np.random.default_rng(
                    np.random.SeedSequence(
                        [trial_seed, seed_codes[name]]
                    )
                )
                for name in methods
            }

            # Every method starts with exactly the same observations.
            indices_by_method = {
                name: initial_indices.copy()
                for name in methods
            }
            observed_y = {
                name: y_pool[initial_indices].copy()
                for name in methods
            }
            history = {
                name: [float(np.max(observed_y[name]))]
                for name in methods
            }

            timings = {name: [] for name in methods}
            fit_log = {name: [] for name in methods}
            zero_steps = {name: 0 for name in methods}
            tie_steps = {name: 0 for name in methods}

            # Fresh GP models per trial.
            gp_models = {
                name: factory().set_params(
                    n_restarts_optimizer=restarts,
                    random_state=42 + trial_seed,
                )
                for name, factory in factories.items()
            }

            # Optional stabilization when few labels are available to estimate noise.
            if fixed_pool_noise:
                for name, gp in gp_models.items():
                    if not name.endswith("(historical)"):
                        gp.kernel.set_params(k2__noise_level_bounds="fixed")

            for step in range(total_budget - n_initial):
                for name in methods:
                    print(
                        f"  {name} | Acquisition {step + 1}/"
                        f"{total_budget - n_initial}",
                        flush=True
                    )

                    indices = indices_by_method[name]
                    y_observed = observed_y[name]

                    remaining = np.setdiff1d(
                        np.arange(len(X_pool)), indices
                    )

                    if name == "Random search":
                        next_index = int(
                            method_rng[name].choice(remaining)
                        )

                    else:
                        if name == "CNP":
                            start = time.perf_counter()

                            # Raw pCMC labels; scaling is internal.
                            # The CNP weights remain fixed.
                            mu, sigma = predict_cnp(
                                cnp_model,
                                X_pool[indices],
                                y_observed,
                                X_pool[remaining],
                            )

                            elapsed = time.perf_counter() - start

                            fit_log[name].append({
                                "evaluated_pool_molecules": len(indices),
                                "kernel": None,
                                "log_marginal_likelihood": None,
                                "warnings": [],
                            })

                        else:
                            X_fit = X_pool[indices]
                            y_fit = y_observed

                            if name.endswith("(historical)"):
                                X_fit = np.concatenate(
                                    [X_train, X_fit], axis=0
                                )
                                y_fit = np.concatenate(
                                    [y_train, y_fit]
                                )

                            gp = gp_models[name]

                            with warnings.catch_warnings(
                                record=True
                            ) as caught:
                                warnings.simplefilter(
                                    "always", ConvergenceWarning
                                )

                                start = time.perf_counter()

                                gp.fit(X_fit, y_fit)
                                candidates = X_pool[remaining]
                                if gp_uncertainty == "latent":
                                    mu, sigma = predict_latent(gp, candidates)
                                else:
                                    mu, sigma = gp.predict(candidates, return_std=True)

                                elapsed = (
                                    time.perf_counter() - start
                                )

                            fit_log[name].append({
                                "evaluated_pool_molecules": len(indices),
                                "kernel": str(gp.kernel_),
                                "log_marginal_likelihood": float(
                                    gp.log_marginal_likelihood_value_
                                ),
                                "warnings": [
                                    str(w.message) for w in caught
                                ],
                            })

                        timings[name].append(elapsed)
                        print(f"    Fit/prediction completed in {elapsed:.2f}s", flush=True)

                        mu = np.asarray(mu).reshape(-1)
                        sigma = np.asarray(sigma).reshape(-1)

                        if (
                            len(mu) != len(remaining)
                            or len(sigma) != len(remaining)
                        ):
                            raise ValueError(
                                f"Prediction length mismatch for {name}."
                            )

                        # Best queried molecule within this candidate pool.
                        ei = expected_improvement(
                            mu, sigma, y_observed, xi
                        )

                        if not np.isfinite(ei).all():
                            raise ValueError(
                                f"Nonfinite EI values for {name}."
                            )

                        best_ei = np.max(ei)
                        tied = remaining[ei == best_ei]

                        zero_steps[name] += int(best_ei == 0.0)
                        tie_steps[name] += int(len(tied) > 1)

                        # Includes uniform fallback when all EI values are zero.
                        next_index = int(
                            method_rng[name].choice(tied)
                        )

                    # Reveal only the selected candidate's pCMC.
                    next_y = float(y_pool[next_index])

                    indices_by_method[name] = np.append(
                        indices, next_index
                    )
                    observed_y[name] = np.append(
                        y_observed, next_y
                    )
                    history[name].append(
                        float(np.max(observed_y[name]))
                    )

            for name in methods:
                record = results[n_initial][name]
                values = np.asarray(history[name])
                indices = indices_by_method[name]

                best_index = int(
                    indices[np.argmax(observed_y[name])]
                )

                record["history"].append(values)
                record["regret"].append(true_optimum - values)
                record["seconds"].append(
                    np.asarray(timings[name])
                )
                record["best_index"].append(best_index)
                record["indices"].append(indices.copy())
                record["seed"].append(trial_seed)
                record["fit_log"].append(fit_log[name])
                record["zero_ei_steps"].append(zero_steps[name])
                record["tied_ei_steps"].append(tie_steps[name])

            if verbose:
                print(
                    f"Initial observations: {n_initial} | "
                    f"Trial: {trial + 1}/{n_trials}",
                    flush=True,
                )

    return results


def summarize_and_plot(results, prep, split, total_budget):
    _, y_pool = get_split(prep, split)
    smiles_pool = getattr(prep, f"smiles_{split}", None)

    if smiles_pool is not None:
        smiles_pool = np.asarray(smiles_pool)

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

            if name != "Random search":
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