"""Train the CNP on measured pCMC episodes."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import GroupKFold

from cnp import (
    create_cnp,
    fingerprint_ids,
    local_residual,
    positive_integer,
    gaussian_nll,
    predict,
    evaluate_context_sensitivity,
)


CONTEXT_SIZES = (5, 10, 15, 20, 25)
TARGETS = 20


def _labels(y, rows):
    """Keep one scalar label per molecule."""
    y = np.asarray(y)
    if y.shape not in ((rows,), (rows, 1)):
        raise ValueError("Provide one pCMC label per fingerprint.")
    return y.reshape(rows, 1)


def sample_episode(X, y, rng, batch_size=1, n_context=None, groups=None):
    """Disjoint context/target sets from the same pCMC dataset."""
    if n_context is None:
        n_context = int(rng.integers(5, 26))

    X = np.asarray(X)
    y = _labels(y, len(X))
    if X.ndim != 2:
        raise ValueError("Expected a fingerprint matrix.")

    if not positive_integer(n_context) or not positive_integer(batch_size):
        raise ValueError("Batch and context sizes must be positive integers.")
    if len(X) < n_context + TARGETS:
        raise ValueError("Insufficient aligned molecules for this episode.")
    if groups is None:
        groups = fingerprint_ids(X)
    groups = np.asarray(groups)
    if groups.shape != (len(X),):
        raise ValueError("Expected one group ID per fingerprint.")

    indices = np.stack([
        rng.choice(
            len(X), n_context + TARGETS, replace=False
        )
        for _ in range(batch_size)
    ])

    # Replace only conflicting targets, keeping the sampled context intact.
    for row in indices:
        context, targets = row[:n_context], row[n_context:]
        overlap = np.isin(groups[targets], groups[context])
        if overlap.any():
            available = ~np.isin(groups, groups[context])
            available[targets] = False
            if available.sum() < overlap.sum():
                raise ValueError("Too few fingerprint-disjoint targets for this context.")
            targets[overlap] = rng.choice(
                np.flatnonzero(available), overlap.sum(), replace=False
            )

    x, labels = X[indices], y[indices]

    inputs = (
        x[:, :n_context],
        labels[:, :n_context],
        x[:, n_context:],
    )

    return inputs, labels[:, n_context:]


def _episodes(X, y, rng, repeats):
    """Draw balanced episodes using a dedicated random stream."""
    groups = fingerprint_ids(X)
    return [
        sample_episode(X, y, rng, n_context=size, groups=groups)
        for _ in range(repeats) for size in CONTEXT_SIZES
    ]


def validation_scores(model, episodes):
    """Average the fixed validation episodes."""
    # Batch equal-length contexts and skip unused ranking metrics.
    errors, deviations = [], []
    for size in sorted({inputs[0].shape[1] for inputs, _ in episodes}):
        batch = [(*inputs, targets) for inputs, targets in episodes if inputs[0].shape[1] == size]
        xc, yc, xt, targets = (np.concatenate(items) for items in zip(*batch))
        mu, std = predict(model, xc, yc, xt)
        errors.extend((targets[..., 0].astype(float) - mu).ravel())
        deviations.extend(std.ravel())

    errors = np.asarray(errors)
    std = np.asarray(deviations, dtype=float)
    rmse = np.sqrt(np.mean(errors**2))
    nll = np.mean(0.5 * np.log(2 * np.pi) + np.log(std) + 0.5 * (errors / std)**2)
    if not np.isfinite([nll, rmse]).all():
        raise ValueError("Validation scores must be finite.")
    return float(nll), float(rmse)


def _train_step(model):
    """Build a fresh optimizer and gradient checks for one network."""
    optimizer = keras.optimizers.AdamW(
        learning_rate=1e-4,
        weight_decay=1e-5,
        global_clipnorm=1.0,
    )
    optimizer.build(model.trainable_variables)

    @tf.function(reduce_retracing=True)
    def train_step(inputs, target_y):
        with tf.GradientTape() as tape:
            mean, std = model(inputs, training=True)
            loss = gaussian_nll(target_y, mean, std)

        tf.debugging.assert_all_finite(
            loss, "Non-finite training loss."
        )

        gradients = tape.gradient(
            loss, model.trainable_variables
        )

        if any(g is None for g in gradients):
            raise RuntimeError(
                "A model variable is disconnected from the loss."
            )

        gradients = [
            tf.debugging.check_numerics(g, "Non-finite CNP gradient")
            for g in gradients
        ]
        optimizer.apply_gradients(
            zip(gradients, model.trainable_variables)
        )

        return loss

    return train_step


def calibrate(model, X, y, groups, selected_steps, seed, batch_size):
    """Estimate corrections from out-of-fold predictions on training data."""
    errors, corrections = [], []
    for fold, (fit, held) in enumerate(GroupKFold(n_splits=3).split(X, groups=groups)):
        # Match observations per training molecule, not raw update counts.
        schedule = {round(step * len(fit) / len(X)) for step in selected_steps}
        keras.utils.set_random_seed(seed + 10 + fold)
        rng = np.random.default_rng(seed + 20 + fold)
        features, labels, ids = X[fit], y[fit], groups[fit]
        network = create_cnp(X.shape[1], labels, attention_scale=model.attention_scale)
        update = _train_step(network)
        weights = [network.get_weights()] if 0 in schedule else []
        for step in range(1, max(schedule) + 1):
            update(*sample_episode(features, labels, rng, batch_size, groups=ids))
            if step in schedule:
                weights.append(network.get_weights())
        network.set_weights([np.mean(layer, axis=0) for layer in zip(*weights)])

        episodes = _episodes(X[held], y[held], np.random.default_rng(seed + 30 + fold), 10)
        for inputs, targets in episodes:
            mean, std = network(inputs, training=False)
            errors.append(((targets - mean.numpy()) / std.numpy()).ravel())
            correction = local_residual(network, inputs) / std.numpy()[..., 0]
            corrections.append(correction.ravel())

    # Least squares in standardized units, followed by Gaussian NLL scaling.
    error, delta = np.concatenate(errors), np.concatenate(corrections)
    weight = np.clip((error @ delta) / max(delta @ delta, 1e-12), 0, 1)
    scale = np.sqrt(np.mean((error - weight * delta)**2))
    model.residual_weight.assign(weight)
    model.std_scale.assign(max(scale, 1e-6))


def train_cnp(
    X_train,
    y_train,
    X_val,
    y_val,
    steps=20_000,
    batch_size=4,
    weights_path="cnp_pcmc.weights.h5",
    seed=42,
    attention_scale=5.0,
    patience=20,
    check_every=20,
):
    """Return the best CNP and its training history."""
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)

    if X_train.ndim != 2 or X_val.ndim != 2:
        raise ValueError("Fingerprints must be 2D arrays.")

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            "Train and validation feature counts must match."
        )

    y_train = _labels(y_train, len(X_train)).astype(np.float32)
    y_val = _labels(y_val, len(X_val)).astype(np.float32)
    if not positive_integer(patience) or not positive_integer(check_every):
        raise ValueError("Patience and validation interval must be positive integers.")

    if min(len(X_train), len(X_val)) < 45:
        raise ValueError(
            "Each split needs at least 45 molecules."
        )

    if not all(
        np.isfinite(a).all()
        for a in (X_train, y_train, X_val, y_val)
    ):
        raise ValueError("Data must be finite.")

    if np.any(X_train < 0) or np.any(X_val < 0):
        raise ValueError("Fingerprints must be nonnegative.")
    if not positive_integer(steps) or not positive_integer(batch_size):
        raise ValueError(
            "steps and batch_size must be positive."
        )

    keras.utils.set_random_seed(seed)

    train_rng = np.random.default_rng(seed + 1)
    val_rng = np.random.default_rng(seed + 2)

    train_groups = fingerprint_ids(X_train)
    if len(np.unique(train_groups)) < 3:
        raise ValueError("Cross-fitting requires at least three fingerprint groups.")
    for fit, held in GroupKFold(n_splits=3).split(X_train, groups=train_groups):
        if min(len(fit), len(held)) < TARGETS + max(CONTEXT_SIZES):
            raise ValueError("Each calibration fold needs at least 45 molecules.")
    model = create_cnp(X_train.shape[1], y_train, attention_scale=attention_scale)
    train_step = _train_step(model)

    # These fixed episodes select checkpoints, never calibration parameters.
    val_episodes = _episodes(X_val, y_val, val_rng, 5)
    initial_nll, initial_rmse = validation_scores(
        model, val_episodes
    )

    print(
        f"Before training: NLL={initial_nll:.4f}, "
        f"RMSE={initial_rmse:.4f}"
    )

    best_nll = initial_nll
    best_step = 0
    waiting = 0
    losses = []

    history = [{
        "step": 0,
        "train_nll": np.nan,
        "val_nll": initial_nll,
        "val_rmse": initial_rmse
    }]

    checkpoints = [(initial_nll, 0, model.get_weights())]

    for step in range(1, steps + 1):
        inputs, target_y = sample_episode(
            X_train, y_train, train_rng, batch_size, groups=train_groups
        )

        loss = train_step(inputs, target_y)
        losses.append(float(loss.numpy()))

        if step != 1 and step % check_every != 0 and step != steps:
            continue

        val_nll, val_rmse = validation_scores(
            model, val_episodes
        )
        train_nll = float(np.mean(losses))
        losses.clear()

        history.append({
            "step": step,
            "train_nll": train_nll,
            "val_nll": val_nll,
            "val_rmse": val_rmse,
        })

        print(
            f"Step {step:5d} | "
            f"Train NLL={train_nll:.4f} | "
            f"Val NLL={val_nll:.4f} | "
            f"Val RMSE={val_rmse:.4f}"
        )

        if len(checkpoints) < 5 or val_nll < checkpoints[-1][0]:
            checkpoints.append((val_nll, step, model.get_weights()))
            checkpoints.sort(key=lambda item: item[0])
            checkpoints = checkpoints[:5]
        if val_nll < best_nll:
            best_nll = val_nll
            best_step = step

            waiting = 0

        else:
            waiting += 1

            if waiting >= patience:
                print("Early stopping.")
                break

    # Use the average only if it improves validation likelihood.
    model.set_weights([np.mean(values, axis=0)
                       for values in zip(*(weights for _, _, weights in checkpoints))])
    averaged = validation_scores(model, val_episodes)[0] < best_nll
    if not averaged:
        model.set_weights(checkpoints[0][2])
    selected = [item[1] for item in checkpoints] if averaged else [best_step]
    calibrate(model, X_train, y_train, train_groups, selected, seed, batch_size)
    model.save_weights(weights_path)
    model.averaged_checkpoints = averaged
    final_nll, final_rmse = validation_scores(model, val_episodes)
    diagnostics = _episodes(X_val, y_val, np.random.default_rng(seed + 4), 10)
    effects = [
        evaluate_context_sensitivity(
            model, *inputs, targets, n_shuffles=10, seed=seed + 100 + i
        )["nll_increase"]
        for i, (inputs, targets) in enumerate(diagnostics)
    ]
    model.training_summary = {
        "fit_rows": len(X_train),
        "calibration_folds": 3,
        "best_single_step": best_step,
        "selected_steps": selected,
        "final_val_nll": final_nll,
        "final_val_rmse": final_rmse,
        "sensitivity_episodes": len(effects),
        "shuffle_nll_increase": float(np.mean(effects)),
        "shuffle_nll_sd": float(np.std(effects, ddof=1)),
    }
    print("Final model:", model.training_summary)
    return model, history


if __name__ == "__main__":
    from preprocessing import X_train, y_train, X_val, y_val

    model, history = train_cnp(
        X_train, y_train, X_val, y_val
    )