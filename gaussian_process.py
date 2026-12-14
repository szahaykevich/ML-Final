"""GP surrogates and evaluation helpers.

Data loading, training calls, and experiments belong in a separate file.
These models are intended for a single target: pCMC.
"""

import numpy as np

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    Kernel,
    RBF,
    ConstantKernel,
    WhiteKernel,
)
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.utils.validation import (
    check_array,
    check_consistent_length,
    check_is_fitted,
)


# ---------------------------------------------------------
# Tanimoto kernel
# ---------------------------------------------------------

class TanimotoKernel(Kernel):
    """Tanimoto similarity for nonnegative fingerprints or count vectors."""

    def __init__(self):
        pass

    def __call__(self, X, Y=None, eval_gradient=False):
        if eval_gradient and Y is not None:
            raise ValueError("Kernel gradients require Y=None.")

        # Convert before multiplication to prevent integer overflow.
        X = check_array(X, dtype=float)
        Y = X if Y is None else check_array(Y, dtype=float)

        if np.any(X < 0) or np.any(Y < 0):
            raise ValueError(
                "Tanimoto inputs must be nonnegative."
            )

        dot = X @ Y.T

        denominator = (
            np.sum(X**2, axis=1)[:, None]
            + np.sum(Y**2, axis=1)[None, :]
            - dot
        )

        # Two all-zero fingerprints are treated as identical.
        K = np.divide(
            dot,
            denominator,
            out=np.ones_like(dot),
            where=denominator > 0,
        )

        if eval_gradient:
            # Tanimoto itself has no trainable hyperparameters.
            # Its surrounding ConstantKernel and WhiteKernel do.
            return K, np.empty(K.shape + (0,))

        return K

    def diag(self, X):
        X = check_array(X, dtype=float)
        return np.ones(X.shape[0])

    def is_stationary(self):
        return False


# ---------------------------------------------------------
# GP surrogate models
# ---------------------------------------------------------

def create_gp1(n_restarts_optimizer=5, random_state=42):
    """Create an unfitted RBF GP surrogate."""

    kernel = (
        ConstantKernel(
            constant_value=1.0,
            constant_value_bounds=(1e-2, 1e2),
        )
        * RBF(
            length_scale=10.0,
            length_scale_bounds=(1e-2, 1e3),
        )
        + WhiteKernel(
            noise_level=0.01,
            noise_level_bounds=(1e-5, 1.0),
        )
    )

    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-8,  # Small diagonal jitter for numerical stability.
        normalize_y=True,
        n_restarts_optimizer=n_restarts_optimizer,
        random_state=random_state,
    )


def create_gp2(n_restarts_optimizer=5, random_state=42):
    """Create an unfitted Tanimoto GP surrogate."""

    kernel = (
        ConstantKernel(
            constant_value=1.0,
            constant_value_bounds=(1e-2, 1e2),
        )
        * TanimotoKernel()
        + WhiteKernel(
            noise_level=0.01,
            noise_level_bounds=(1e-5, 1.0),
        )
    )

    return GaussianProcessRegressor(
        kernel=kernel,
        alpha=1e-8,
        normalize_y=True,
        n_restarts_optimizer=n_restarts_optimizer,
        random_state=random_state,
    )


# ---------------------------------------------------------
# Predictions for Bayesian optimization
# ---------------------------------------------------------

def predict_latent(gp, X, y_fit):
    """
    Return predictive mean and latent standard deviation for GP-based BO.

    gp:
        A fitted model created by create_gp1 or create_gp2.

    X:
        Candidate fingerprints.

    y_fit:
        The exact target vector used in the GP's latest fit.
        Include historical labels if they were included in that fit.

    Observation noise is removed from the returned standard deviation.
    Both outputs remain in the original pCMC units.
    """
    check_is_fitted(gp, "kernel_")

    y_fit = np.asarray(y_fit, dtype=float).reshape(-1)

    if (
        len(y_fit) != len(gp.X_train_)
        or not np.isfinite(y_fit).all()
    ):
        raise ValueError(
            "y_fit must match the targets used to fit this GP."
        )

    mu, observation_std = gp.predict(
        X,
        return_std=True,
    )

    # WhiteKernel noise is expressed in standardized target units
    # when normalize_y=True. Convert it back to original units.
    y_scale = (
        float(np.std(y_fit))
        if gp.normalize_y
        else 1.0
    )

    if y_scale == 0.0:
        y_scale = 1.0

    noise_variance = (
        gp.kernel_.k2.noise_level * y_scale**2
    )

    latent_variance = np.maximum(
        observation_std**2 - noise_variance,
        0.0,
    )

    return mu, np.sqrt(latent_variance)


# ---------------------------------------------------------
# GP evaluation functions
# These are defined here but only run when explicitly called.
# ---------------------------------------------------------

def evaluate_gp(gp, X_eval, y_eval):
    """
    Evaluate an already fitted GP on held-out observations.

    Does not train or modify the GP.

    Returns:
        MAE: lower is better.
        RMSE: lower is better.
        R2: higher is better.
        NLPD: negative log predictive density; lower is better.
        Coverage95: fraction of observations inside the predictive
                    95% intervals; ideally close to 0.95.
    """
    check_is_fitted(gp, "kernel_")

    y_eval = np.asarray(
        y_eval,
        dtype=float,
    ).reshape(-1)

    y_pred, y_std = gp.predict(
        X_eval,
        return_std=True,
    )

    y_pred = np.asarray(y_pred).reshape(-1)
    y_std = np.asarray(y_std).reshape(-1)

    check_consistent_length(
        y_eval,
        y_pred,
        y_std,
    )

    if len(y_eval) == 0 or not np.isfinite(y_eval).all():
        raise ValueError(
            "Evaluation targets must be finite and nonempty."
        )

    # Measured labels are evaluated using observation uncertainty,
    # which includes the fitted WhiteKernel noise.
    # The floor prevents division by zero and log(0) in NLPD.
    variance = np.maximum(y_std**2, 1e-12)
    errors = y_eval - y_pred

    nlpd = np.mean(
        0.5 * (
            np.log(2.0 * np.pi * variance)
            + errors**2 / variance
        )
    )

    coverage95 = np.mean(
        np.abs(errors) <= 1.96 * y_std
    )

    return {
        "MAE": float(
            mean_absolute_error(y_eval, y_pred)
        ),
        "RMSE": float(
            np.sqrt(mean_squared_error(y_eval, y_pred))
        ),
        "R2": (
            float(r2_score(y_eval, y_pred))
            if len(y_eval) > 1
            else np.nan
        ),
        "NLPD": float(nlpd),
        "Coverage95": float(coverage95),
    }


def evaluate_gp_models(models, X_eval, y_eval):
    """
    Evaluate a dictionary of already fitted GP models.

    models maps model names to fitted GP instances.
    Returns a dictionary of metrics for each model.
    """
    return {
        name: evaluate_gp(gp, X_eval, y_eval)
        for name, gp in models.items()
    }