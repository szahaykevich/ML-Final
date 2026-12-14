"""Train the CNP on measured pCMC episodes."""

import numpy as np
import tensorflow as tf
from tensorflow import keras

from cnp import (
    create_cnp,
    fingerprint_ids,
    local_residual,
    positive_integer,
    gaussian_nll,
    evaluate_cnp,
    evaluate_context_sensitivity,
)


def sample_episode(X, y, rng, batch_size=1, n_context=None, groups=None):
    """Disjoint context/target sets from the same pCMC dataset."""
    if n_context is None:
        n_context = int(rng.integers(5, 26))

    n_target = 20

    if not positive_integer(n_context) or not positive_integer(batch_size):
        raise ValueError("Batch and context sizes must be positive integers.")
    if len(X) != len(y) or len(X) < n_context + n_target:
        raise ValueError("Insufficient aligned molecules for this episode.")
    if groups is None:
        groups = fingerprint_ids(X)

    indices = np.stack([
        rng.choice(
            len(X), n_context + n_target, replace=False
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


def validation_scores(model, episodes):
    """Average the fixed validation episodes."""
    scores = [
        evaluate_cnp(model, *inputs, target_y)
        for inputs, target_y in episodes
    ]

    # Each validation episode has 20 targets.
    nll = np.mean([s["nll"] for s in scores])
    rmse = np.sqrt(
        np.mean([s["rmse"] ** 2 for s in scores])
    )

    return float(nll), float(rmse)


def calibrate(model, episodes):
    """Fit a bounded residual correction and uncertainty scale on validation only."""
    errors, corrections = [], []
    for inputs, targets in episodes:
        mean, std = model(inputs, training=False)
        errors.append(((targets - mean.numpy()) / std.numpy()).ravel())
        corrections.append((local_residual(model, inputs) / std.numpy()[..., 0]).ravel())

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
):
    """Return the best CNP and its training history."""
    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)

    y_train = np.asarray(
        y_train, dtype=np.float32
    ).reshape(-1, 1)

    y_val = np.asarray(
        y_val, dtype=np.float32
    ).reshape(-1, 1)

    if X_train.ndim != 2 or X_val.ndim != 2:
        raise ValueError("Fingerprints must be 2D arrays.")

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            "Train and validation feature counts must match."
        )

    if len(X_train) != len(y_train) or len(X_val) != len(y_val):
        raise ValueError("Each molecule needs one pCMC label.")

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

    # The model handles scaling using training labels only.
    train_groups = fingerprint_ids(X_train)
    val_groups = fingerprint_ids(X_val)
    model = create_cnp(X_train.shape[1], y_train, attention_scale=attention_scale)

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

        optimizer.apply_gradients(
            zip(gradients, model.trainable_variables)
        )

        return loss

    # Fixed validation episodes: five at each context size.
    val_episodes = [
        sample_episode(
            X_val,
            y_val,
            val_rng,
            groups=val_groups,
            n_context=5 * (i % 5 + 1),
        )
        for i in range(25)
    ]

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

    checkpoints = [(initial_nll, model.get_weights())]

    for step in range(1, steps + 1):
        inputs, target_y = sample_episode(
            X_train, y_train, train_rng, batch_size, groups=train_groups
        )

        loss = train_step(inputs, target_y)
        losses.append(float(loss.numpy()))

        if step != 1 and step % 20 != 0 and step != steps:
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

        checkpoints.append((val_nll, model.get_weights()))
        checkpoints.sort(key=lambda item: item[0])
        checkpoints = checkpoints[:5]
        if val_nll < best_nll:
            best_nll = val_nll
            best_step = step

            waiting = 0

        else:
            waiting += 1

            # Stop after 20 validation checks without improvement.
            if waiting >= 20:
                print("Early stopping.")
                break

    # Use the average only if it improves validation likelihood.
    model.set_weights([np.mean(values, axis=0)
                       for values in zip(*(weights for _, weights in checkpoints))])
    averaged = validation_scores(model, val_episodes)[0] < best_nll
    if not averaged:
        model.set_weights(checkpoints[0][1])
    calibrate(model, val_episodes)
    model.save_weights(weights_path)
    model.averaged_checkpoints = averaged
    print("Averaged checkpoints:", averaged)
    print("Calibrated NLL and RMSE:", validation_scores(model, val_episodes))

    print(
        f"Best checkpoint: step {best_step}, "
        f"validation NLL={best_nll:.4f}"
    )

    # Check whether correct molecule-label pairings help predictions.
    checks = [
        evaluate_context_sensitivity(
            model,
            *inputs,
            target_y,
            n_shuffles=5,
            seed=seed + i,
        )
        for i, (inputs, target_y)
        in enumerate(val_episodes[:5])
    ]

    print(
        "Mean NLL increase after shuffling context labels:",
        float(np.mean([
            result["nll_increase"] for result in checks
        ])),
    )

    return model, history


if __name__ == "__main__":
    from preprocessing import X_train, y_train, X_val, y_val

    model, history = train_cnp(
        X_train, y_train, X_val, y_val
    )