"""Fingerprint CNP architecture, prediction, loss, and evaluation helpers."""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scipy.stats import spearmanr


def _mlp(hidden_sizes, output_size):
    blocks = []
    for width in hidden_sizes:
        blocks.extend([
            layers.Dense(width),
            layers.LayerNormalization(epsilon=1e-5),
            layers.Activation("relu"),
            layers.Dropout(0.1),
        ])
    blocks.append(layers.Dense(output_size))
    return keras.Sequential(blocks)


class CNP(keras.Model):
    """Deterministic CNP for molecular fingerprints.

    Batched inputs:
        context_x: (batch, n_context, n_features)
        context_y: (batch, n_context, 1), original pCMC units
        target_x:  (batch, n_target, n_features)

    Returns:
        mean, std: (batch, n_target, 1), original pCMC units.

    Each batch item represents one function/task.
    """

    def __init__(
        self,
        n_features,
        y_mean=0.0,
        y_std=1.0,
        representation_dim=64,
        min_variance=1e-2,
    ):
        super().__init__()

        if n_features < 1 or representation_dim < 1:
            raise ValueError(
                "Feature and representation dimensions must be positive."
            )
        if (
            not np.isfinite(y_mean)
            or not np.isfinite(y_std)
            or y_std <= 0
        ):
            raise ValueError(
                "Target mean must be finite and target std positive."
            )
        if not np.isfinite(min_variance) or min_variance <= 0:
            raise ValueError("min_variance must be finite and positive.")

        self.n_features = int(n_features)
        self.min_variance = float(min_variance)

        # Non-trainable scaling statistics are included in saved weights.
        self.target_mean = self.add_weight(
            name="target_mean",
            shape=(),
            initializer=keras.initializers.Constant(float(y_mean)),
            trainable=False,
        )
        self.target_std = self.add_weight(
            name="target_std",
            shape=(),
            initializer=keras.initializers.Constant(float(y_std)),
            trainable=False,
        )

        self.encoder = _mlp((128, 128), representation_dim)
        self.decoder = _mlp((128, 64), 2)

    def call(self, inputs, training=False):
        context_x, context_y, target_x = [
            tf.cast(value, tf.float32) for value in inputs
        ]

        tf.debugging.assert_shapes([
            (context_x, ("B", "C", self.n_features)),
            (context_y, ("B", "C", 1)),
            (target_x, ("B", "T", self.n_features)),
        ])
        tf.debugging.assert_positive(tf.shape(context_x)[1])
        tf.debugging.assert_positive(tf.shape(target_x)[1])

        context_y_scaled = (
            context_y - self.target_mean
        ) / self.target_std

        # Encode each observed molecule-label pair.
        encoded = self.encoder(
            tf.concat([context_x, context_y_scaled], axis=-1),
            training=training,
        )

        # Calculate target-context Tanimoto similarities
        dot = tf.matmul(target_x, context_x, transpose_b=True)

        target_norm = tf.reduce_sum(
            tf.square(target_x), axis=-1, keepdims=True
        )

        context_norm = tf.reduce_sum(
            tf.square(context_x), axis=-1
        )

        denominator = target_norm + context_norm[:, None, :] - dot

        similarity = tf.math.divide_no_nan(dot, denominator)

        # Similarity-weighted context aggregation
        weights = tf.nn.softmax(similarity * 5.0, axis=-1)
        representation = tf.matmul(weights, encoded)

        # Similarity-weighted average of observed pCMC values
        local_y = tf.matmul(weights, context_y_scaled)

        # Similarity to the closest observed molecule
        max_similarity = tf.reduce_max(
            similarity, axis=-1, keepdims=True
        )

        # Number of context observations
        n_context = tf.cast(
            tf.shape(context_x)[1], tf.float32
        )

        count_feature = (
                tf.ones_like(local_y) * tf.math.log1p(n_context)
        )

        # Predict conditional on the observed molecules
        output = self.decoder(
            tf.concat([
                target_x,
                representation,
                local_y,
                max_similarity,
                count_feature
            ], axis=-1),
            training=training
        )

        mean_scaled = output[..., :1]

        # Positive predictive variance in standardized units.
        variance_scaled = (
            tf.nn.softplus(output[..., 1:])
            + self.min_variance
        )

        mean = mean_scaled * self.target_std + self.target_mean
        std = tf.sqrt(variance_scaled) * self.target_std

        return mean, std


def create_cnp(n_features, y_train, representation_dim=64):
    """Create and build a CNP using training-only target scaling.

    This initializes weights; it does not train the model.
    """
    y_train = np.asarray(
        y_train, dtype=np.float64
    ).reshape(-1)

    if y_train.size < 2 or not np.isfinite(y_train).all():
        raise ValueError(
            "Provide at least two finite training pCMC values."
        )

    scale = float(y_train.std())
    if scale < 1e-8:
        scale = 1.0

    model = CNP(
        n_features=n_features,
        y_mean=float(y_train.mean()),
        y_std=scale,
        representation_dim=representation_dim,
    )

    # Build all layers so weights can be saved or loaded immediately.
    dummy_x = tf.zeros((1, 1, n_features), dtype=tf.float32)
    dummy_y = tf.zeros((1, 1, 1), dtype=tf.float32)
    model((dummy_x, dummy_y, dummy_x))

    return model


def gaussian_nll(y_true, mean, std):
    """Differentiable Gaussian negative log likelihood.

    All three tensors must have matching shapes.
    Pass original pCMC labels; do not standardize them again.
    """
    mean = tf.convert_to_tensor(mean)
    std = tf.cast(std, mean.dtype)
    y_true = tf.cast(y_true, mean.dtype)

    tf.debugging.assert_equal(tf.shape(y_true), tf.shape(mean))
    tf.debugging.assert_equal(tf.shape(std), tf.shape(mean))
    tf.debugging.assert_positive(std)

    return tf.reduce_mean(
        0.5 * tf.math.log(
            tf.cast(2.0 * np.pi, mean.dtype)
        )
        + tf.math.log(std)
        + 0.5 * tf.square((y_true - mean) / std)
    )


def _prepare_inputs(context_x, context_y, target_x):
    xc = np.asarray(context_x, dtype=np.float32)
    yc = np.asarray(context_y, dtype=np.float32)
    xt = np.asarray(target_x, dtype=np.float32)

    if xc.ndim not in (2, 3) or xt.ndim != xc.ndim:
        raise ValueError(
            "Context and target X must both be 2D or both be 3D."
        )

    if yc.ndim == xc.ndim - 1:
        yc = yc[..., None]

    if yc.shape != xc.shape[:-1] + (1,):
        raise ValueError(
            "Context labels must align with context fingerprints."
        )

    single = xc.ndim == 2
    if single:
        xc, yc, xt = xc[None], yc[None], xt[None]

    if (
        xc.shape[0] != xt.shape[0]
        or xc.shape[2] != xt.shape[2]
    ):
        raise ValueError(
            "Context and target batch/feature dimensions must match."
        )

    if (
        xc.shape[0] == 0
        or xc.shape[1] == 0
        or xt.shape[1] == 0
    ):
        raise ValueError(
            "Provide nonempty context and target sets."
        )

    if not all(np.isfinite(a).all() for a in (xc, yc, xt)):
        raise ValueError("Inputs must be finite.")

    return (xc, yc, xt), single


def predict(model, context_x, context_y, target_x):
    """Return NumPy mean and STANDARD DEVIATION in pCMC units.

    With 2D fingerprint inputs:
        returns two arrays shaped (n_target,).

    With 3D batched fingerprint inputs:
        returns two arrays shaped (batch, n_target).

    Context labels can have an optional trailing singleton dimension.
    """
    inputs, single = _prepare_inputs(
        context_x, context_y, target_x
    )

    mean, std = model(inputs, training=False)
    mean = mean.numpy()[..., 0]
    std = std.numpy()[..., 0]

    if single:
        return mean[0], std[0]

    return mean, std


def _prediction_metrics(y_true, mean, std):
    y_true = np.asarray(y_true, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)

    if y_true.shape == mean.shape + (1,):
        y_true = y_true[..., 0]

    if (
        y_true.shape != mean.shape
        or std.shape != mean.shape
    ):
        raise ValueError(
            "Target labels and predictions must have matching shapes."
        )

    if mean.size == 0 or not all(
        np.isfinite(a).all() for a in (y_true, mean, std)
    ):
        raise ValueError(
            "Evaluation arrays must be nonempty and finite."
        )

    if np.any(std <= 0):
        raise ValueError(
            "Predictive standard deviations must be positive."
        )

    # Evaluate ranking within each episode.
    rows_y = y_true.reshape(-1, y_true.shape[-1])
    rows_mean = mean.reshape(-1, mean.shape[-1])

    correlations = [
        float(spearmanr(y, m).statistic)
        for y, m in zip(rows_y, rows_mean)
        if np.ptp(y) > 0 and np.ptp(m) > 0
    ]

    y_true, mean, std = [
        a.reshape(-1) for a in (y_true, mean, std)
    ]
    error = y_true - mean
    sst = np.sum((y_true - y_true.mean()) ** 2)

    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "r2": (
            float(1.0 - np.sum(error ** 2) / sst)
            if sst > 0 else np.nan
        ),
        "nll": float(np.mean(
            0.5 * np.log(2.0 * np.pi)
            + np.log(std)
            + 0.5 * (error / std) ** 2
        )),
        "coverage_95": float(np.mean(
            np.abs(error) <= 1.959964 * std
        )),
        "mean_std": float(np.mean(std)),
        "spearman": (
            float(np.mean(correlations))
            if correlations else np.nan
        ),
    }


def evaluate_cnp(
    model, context_x, context_y, target_x, target_y
):
    """Score held-out targets without updating model weights.

    Context and target molecules should be disjoint.
    Target labels are used only for scoring.

    Errors and uncertainty are reported in original pCMC units.
    NLL uses the original-unit predictive density.
    """
    mean, std = predict(
        model, context_x, context_y, target_x
    )
    return _prediction_metrics(target_y, mean, std)


def evaluate_context_sensitivity(
    model,
    context_x,
    context_y,
    target_x,
    target_y,
    n_shuffles=10,
    seed=42,
):
    """Measure dependence on molecule-label pairings.

    Shuffling preserves the context label distribution while breaking
    the associations between particular molecules and their labels.

    A small effect alone does not prove failed context learning.
    No model weights are updated.
    """
    if (
        not isinstance(n_shuffles, (int, np.integer))
        or n_shuffles < 1
    ):
        raise ValueError(
            "n_shuffles must be a positive integer."
        )

    (_, yc, _), single = _prepare_inputs(
        context_x, context_y, target_x
    )

    mean, std = predict(
        model, context_x, context_y, target_x
    )
    original_nll = _prediction_metrics(
        target_y, mean, std
    )["nll"]

    rng = np.random.default_rng(seed)
    shuffled_nll = []
    mean_changes = []
    std_changes = []

    for _ in range(n_shuffles):
        # Shuffle separately within each function/task.
        shuffled = np.stack([
            rng.permutation(labels, axis=0)
            for labels in yc
        ])
        labels = shuffled[0] if single else shuffled

        new_mean, new_std = predict(
            model, context_x, labels, target_x
        )

        shuffled_nll.append(
            _prediction_metrics(
                target_y, new_mean, new_std
            )["nll"]
        )
        mean_changes.append(
            np.mean(np.abs(new_mean - mean))
        )
        std_changes.append(
            np.mean(np.abs(new_std - std))
        )

    shuffled_nll = float(np.mean(shuffled_nll))

    return {
        "original_nll": original_nll,
        "shuffled_nll": shuffled_nll,
        "nll_increase": shuffled_nll - original_nll,
        "mean_abs_mean_change": float(np.mean(mean_changes)),
        "mean_abs_std_change": float(np.mean(std_changes)),
    }

def evaluate_context_sizes(
    model, X, y, context_sizes=(5, 10, 15, 20, 25),
    n_trials=30, seed=42
):
    rng = np.random.default_rng(seed)
    y = np.asarray(y).reshape(-1)
    results = []

    max_context = max(context_sizes)

    if len(X) <= max_context:
        raise ValueError("Insufficient molecules for evaluation.")

    for trial in range(n_trials):

        indices = rng.permutation(len(X))

        context_pool = indices[:max_context]
        targets = indices[max_context:]

        for size in context_sizes:

            context = context_pool[:size]

            context_labels = y[context]
            shuffled_labels = rng.permutation(context_labels)

            original = evaluate_cnp(
                model,
                X[context],
                context_labels,
                X[targets],
                y[targets]
            )

            shuffled = evaluate_cnp(
                model,
                X[context],
                shuffled_labels,
                X[targets],
                y[targets]
            )

            results.append({
                "trial": trial,
                "context_size": size,
                "rmse": original["rmse"],
                "nll": original["nll"],
                "spearman": original["spearman"],
                "coverage_95": original["coverage_95"],
                "shuffled_rmse": shuffled["rmse"],
                "shuffled_nll": shuffled["nll"]
            })

    return results