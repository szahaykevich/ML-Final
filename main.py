"""Run paired SurfPro2 experiments and preserve reproducible evaluation inputs."""

import json
import pickle
import shutil
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import sklearn

import bayesian_optimization as bo
import gaussian_process
from preprocessing import prepare_data


TRAIN_CNP = True
SPLIT = "val"
OUTPUT_DIR = Path("results/runs")
SOURCE_RUN = None  # With TRAIN_CNP=False, None selects the latest completed run.
REUSE_GP = True
WEIGHTS = "cnp_pcmc.weights.h5"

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


# Optional larger study. Keep the development settings for paired comparisons.
FINAL_SETTINGS = {**BO_SETTINGS, "initial_sizes": [5, 10, 15, 20], "n_trials": 30}


def digest(path):
    """Identify the exact contents of a saved file."""
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    """Create a new result file without replacing existing results."""
    with path.open("xb") as stream:
        pickle.dump(value, stream)


def data_id(data):
    """Fingerprint all features, labels and molecule IDs in split order."""
    key = sha256()
    for name, values in sorted(vars(data).items()):
        key.update(str((name, values.shape, values.dtype)).encode())
        key.update(json.dumps(values.tolist()).encode() if name.startswith("smiles")
                   else values.tobytes())
    return key.hexdigest()


def load_run(run=None):
    """Verify a completed run before loading its checkpoint or evaluating it."""
    folder = OUTPUT_DIR / ((OUTPUT_DIR / "latest.txt").read_text().strip() if run is None else run)
    manifest = json.loads((folder / "manifest.json").read_text())
    for filename, expected in manifest["files"].items():
        if digest(folder / filename) != expected:
            raise ValueError(f"Changed experiment file: {filename}")
    info = pickle.loads((folder / "cnp_training.pkl").read_bytes())
    info["weights_path"] = str(folder / WEIGHTS)
    return folder, info, manifest


def prepare_model(data, folder, identity):
    """Train a fresh model or verify and load a compatible checkpoint."""
    from cnp import create_cnp
    from training_cnp import train_cnp

    weights = folder / WEIGHTS
    if TRAIN_CNP:
        start = perf_counter()
        model, history = train_cnp(
            data.X_train, data.y_train, data.X_val, data.y_val,
            weights_path=str(weights), **TRAINING_SETTINGS,
        )
        info = {
            "history": history,
            "summary": {**model.training_summary,
                        "selected_steps": list(model.training_summary["selected_steps"])},
            "averaged_checkpoints": model.averaged_checkpoints,
            "residual_weight": float(model.residual_weight.numpy()),
            "std_scale": float(model.std_scale.numpy()),
            "settings": TRAINING_SETTINGS.copy(),
            "training_seconds": perf_counter() - start,
            "n_features": data.X_train.shape[1],
            "identity": identity,
        }
        source = None
    else:
        source, info, _ = load_run(SOURCE_RUN)
        if info["identity"] != identity or info["settings"] != TRAINING_SETTINGS:
            raise ValueError("Checkpoint data, CNP code or training settings differ.")
        model = create_cnp(data.X_train.shape[1], data.y_train,
                           attention_scale=info["settings"]["attention_scale"])
        model.load_weights(info["weights_path"])
        shutil.copyfile(info["weights_path"], weights)
    info["weights_path"] = str(weights)
    save(folder / "cnp_training.pkl", info)
    return model, info, source


def gp_results(data, dataset, settings):
    """Reuse only matching GP runs, including their paired random baseline."""
    key = {
        "data": dataset, "settings": settings,
        "code": [digest(Path(module.__file__)) for module in (bo, gaussian_process)],
        "versions": [np.__version__, scipy.__version__, sklearn.__version__],
    }
    filename = f"gp_results_{SPLIT}.pkl"
    if REUSE_GP:
        for record in OUTPUT_DIR.glob("*/gp.json"):
            cached = json.loads(record.read_text())
            path = record.parent / filename
            if cached["key"] == key and path.is_file() and digest(path) == cached["hash"]:
                return pickle.loads(path.read_bytes()), key, record.parent.name
    return bo.run_experiment(data, surrogate_group="gp", **settings), key, None


def main():
    """Run one split, preserving the original checkpoint for paired evaluation."""
    start = perf_counter()
    if SPLIT not in ("val", "test"):
        raise ValueError("Choose val or test.")
    folder = OUTPUT_DIR / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    print("Run:", folder)
    data = prepare_data()
    dataset = data_id(data)
    np.savez(folder / "data.npz", **vars(data))
    times = {"preprocessing": perf_counter() - start}

    stage = perf_counter()
    identity = {"data": dataset, "code": [
        digest(Path(__file__).with_name(name))
        for name in ("preprocessing.py", "cnp.py", "training_cnp.py")
    ]}
    model, info, source = prepare_model(data, folder, identity)
    times["training" if TRAIN_CNP else "loading"] = perf_counter() - stage

    settings = {"split": SPLIT, **BO_SETTINGS}
    stage = perf_counter()
    gp, key, reused = gp_results(data, dataset, settings)
    times["gp_cache_load" if reused else "gp_and_random"] = perf_counter() - stage
    gp_path = folder / f"gp_results_{SPLIT}.pkl"
    save(gp_path, gp)
    (folder / "gp.json").write_text(json.dumps({"key": key, "hash": digest(gp_path)}))

    stage = perf_counter()
    neural = bo.run_experiment(data, model, surrogate_group="cnp",
                               include_random=False, **settings)
    times["cnp_search"] = perf_counter() - stage
    save(folder / f"cnp_results_{SPLIT}.pkl", neural)
    results = {n: {**gp[n], **neural[n]} for n in gp}
    save(folder / f"bo_results_{SPLIT}.pkl", {
        "cnp_training": info, "bo_results": results, "bo_settings": settings,
        "pool_smiles": getattr(data, f"smiles_{SPLIT}"),
        "pool_y": getattr(data, f"y_{SPLIT}"),
    })

    # Carry forward only the paired split from this exact checkpoint.
    other = "val" if SPLIT == "test" else "test"
    paired = f"bo_results_{other}.pkl"
    if source and (source / paired).is_file():
        previous = pickle.loads((source / paired).read_bytes())
        if previous["bo_settings"] == {**settings, "split": other}:
            previous["cnp_training"] = info
            save(folder / paired, previous)

    files = {path.name: digest(path) for path in folder.iterdir()}
    times["total_before_plot"] = perf_counter() - start
    manifest = {"files": files, "seconds": times, "gp_source": reused,
                "checkpoint_source": source.name if source else None}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pointer = folder / "latest.tmp"
    pointer.write_text(folder.name)
    pointer.replace(OUTPUT_DIR / "latest.txt")
    print("Seconds:", times)
    bo.summarize_and_plot(results, data, SPLIT, settings["total_budget"])
    return results


if __name__ == "__main__":
    main()
