"""Run the experiment and save outputs for the evaluation notebook."""

import pickle
from pathlib import Path
from time import perf_counter

import preprocessing as prep
import bayesian_optimization as bo


TRAIN_CNP = True
SPLIT = "test"  # Use "val" while choosing settings.
OUTPUT_DIR = Path("results/cnp_train_calibration")
WEIGHTS_PATH = str(OUTPUT_DIR / "cnp_pcmc.weights.h5")

TRAINING_SETTINGS = {
    "steps": 20_000,
    "patience": 20,
    "check_every": 20,
    "attention_scale": 5.0,
    "batch_size": 4,
    "seed": 42,
}

BO_SETTINGS = {
    "initial_sizes": [5],
    "n_trials": 5,
    "total_budget": 25,
    "restarts": bo.N_RESTARTS,
    "gp_uncertainty": "observation",  # Score measured pCMC in the candidate pool.
    "fixed_pool_noise": False,  # Set True to hold small-sample noise at 0.01.
    "xi": 0.01,
    "base_seed": 0,
    "include_historical_gp": True,
}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Run GP Bayesian optimization
    gp_results = bo.run_experiment(
        prep,
        split=SPLIT,
        surrogate_group="gp",
        **BO_SETTINGS
    )

    # Save GP results
    with (OUTPUT_DIR / f"gp_results_{SPLIT}.pkl").open("wb") as f:
        pickle.dump(gp_results, f)

    # Import CNP for training and optimization
    from cnp import create_cnp
    from training_cnp import train_cnp

    training_file = OUTPUT_DIR / "cnp_training.pkl"

    if TRAIN_CNP:
        start = perf_counter()

        cnp_model, history = train_cnp(
            prep.X_train,
            prep.y_train,
            prep.X_val,
            prep.y_val,
            weights_path=WEIGHTS_PATH,
            **TRAINING_SETTINGS,
        )

        training_info = {
            "history": history,
            "summary": {
                **cnp_model.training_summary,
                "selected_steps": list(cnp_model.training_summary["selected_steps"]),
            },
            "averaged_checkpoints": cnp_model.averaged_checkpoints,
            "residual_weight": float(cnp_model.residual_weight.numpy()),
            "std_scale": float(cnp_model.std_scale.numpy()),
            "settings": TRAINING_SETTINGS.copy(),
            "training_seconds": perf_counter() - start,
            "weights_path": WEIGHTS_PATH,
            "n_features": prep.X_train.shape[1],
        }

        # Save before starting the BO experiment.
        with training_file.open("wb") as f:
            pickle.dump(training_info, f)

        print(
            f"CNP training time: "
            f"{training_info['training_seconds']:.2f} seconds"
        )
        print(f"Saved training history: {training_file}")

    else:
        if not training_file.is_file():
            raise FileNotFoundError(
                "Saved training history is missing. Run once with "
                "TRAIN_CNP=True to save both weights and history."
            )

        # Preserve the history and settings from the original training run.
        with training_file.open("rb") as f:
            training_info = pickle.load(f)

        cnp_model = create_cnp(
            prep.X_train.shape[1],
            prep.y_train,
            attention_scale=training_info["settings"]["attention_scale"],
        )
        cnp_model.load_weights(WEIGHTS_PATH)

        print("Loaded CNP weights and preserved training history.")

    # Run CNP Bayesian optimization
    cnp_results = bo.run_experiment(
        prep,
        cnp_model,
        split=SPLIT,
        surrogate_group="cnp",
        **BO_SETTINGS
    )

    # Save CNP results
    with (OUTPUT_DIR / f"cnp_results_{SPLIT}.pkl").open("wb") as f:
        pickle.dump(cnp_results, f)

    # Combine results for evaluation
    results = {
        n: {**gp_results[n], **cnp_results[n]}
        for n in gp_results
    }

    # Validation and test experiments get separate files.
    results_file = OUTPUT_DIR / f"bo_results_{SPLIT}.pkl"

    saved_results = {
        "cnp_training": training_info,
        "bo_results": results,
        "bo_settings": {
            "split": SPLIT,
            **BO_SETTINGS,
        },
        "pool_smiles": getattr(prep, f"smiles_{SPLIT}"),
        "pool_y": getattr(prep, f"y_{SPLIT}"),
    }

    # Save results before opening plots.
    with results_file.open("wb") as f:
        pickle.dump(saved_results, f)

    print(f"Saved experiment results: {results_file}")

    bo.summarize_and_plot(
        results,
        prep,
        SPLIT,
        BO_SETTINGS["total_budget"],
    )

    return results


if __name__ == "__main__":
    results = main()