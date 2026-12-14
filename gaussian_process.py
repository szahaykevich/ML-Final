"""Gaussian process models for surfactant pCMC prediction and optimization."""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Kernel, WhiteKernel
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.utils.validation import check_array, check_consistent_length, check_is_fitted


N_RESTARTS = 0


class TanimotoKernel(Kernel):
    """Tanimoto similarity for nonnegative fingerprints or count vectors."""

    def __init__(self):
        """Declare the empty parameter list required by scikit-learn."""
        super().__init__()

    @staticmethod
    def _validate(X):
        """Check fingerprint values before computing similarities."""
        X = check_array(X, dtype=float)
        if np.any(X < 0):
            raise ValueError("Tanimoto inputs must be nonnegative.")
        return X

    def __call__(self, X, Y=None, eval_gradient=False):
        """Compute pairwise Tanimoto similarities."""
        if eval_gradient and Y is not None:
            raise ValueError("Kernel gradients require Y=None.")

        X = self._validate(X)
        Y = X if Y is None else self._validate(Y)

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
            # This kernel has no trainable parameters.
            return K, np.empty(K.shape + (0,))
        return K

    def diag(self, X):
        """Return each fingerprint's similarity to itself."""
        return np.ones(len(self._validate(X)))

    def is_stationary(self):
        """Tanimoto similarity depends on both fingerprint magnitudes."""
        return False


def _create_gp(base_kernel, n_restarts_optimizer, random_state):
    """Apply the same signal, noise and fitting settings to both GPs."""
    signal = ConstantKernel(1.0, constant_value_bounds=(1e-2, 1e2))
    noise = WhiteKernel(0.01, noise_level_bounds=(1e-5, 1.0))
    return GaussianProcessRegressor(
        kernel=signal * base_kernel + noise,
        alpha=1e-8,  # Stabilize the kernel matrix.
        normalize_y=True,
        n_restarts_optimizer=n_restarts_optimizer,
        random_state=random_state,
    )


def create_gp1(n_restarts_optimizer=N_RESTARTS, random_state=42):
    """Create the RBF model."""
    kernel = RBF(length_scale=10.0, length_scale_bounds=(1e-2, 1e3))
    return _create_gp(kernel, n_restarts_optimizer, random_state)


def create_gp2(n_restarts_optimizer=N_RESTARTS, random_state=42):
    """Create the Tanimoto model."""
    return _create_gp(TanimotoKernel(), n_restarts_optimizer, random_state)


def predict_latent(gp, X):
    """Return the fitted GP mean and noise-free standard deviation in pCMC units."""
    check_is_fitted(gp, "kernel_")
    mu, observation_std = gp.predict(X, return_std=True)

    # Use the normalization from fit, so callers cannot pass mismatched labels.
    scale = np.asarray(gp._y_train_std).item() if gp.normalize_y else 1.0
    noise_variance = gp.kernel_.k2.noise_level * scale**2
    return mu, np.sqrt(np.maximum(observation_std**2 - noise_variance, 0.0))


def evaluate_gp(gp, X_eval, y_eval):
    """Score pCMC predictions and uncertainty on held-out molecules."""
    check_is_fitted(gp, "kernel_")
    y_eval = np.asarray(y_eval, dtype=float).ravel()
    y_pred, y_std = gp.predict(X_eval, return_std=True)
    y_pred, y_std = y_pred.ravel(), y_std.ravel()
    check_consistent_length(y_eval, y_pred, y_std)

    if not y_eval.size or not np.isfinite(y_eval).all():
        raise ValueError("Evaluation targets must be finite and nonempty.")

    # Include observation noise and guard against log(0).
    variance = np.maximum(y_std**2, 1e-12)
    errors = y_eval - y_pred
    nlpd = 0.5 * (np.log(2.0 * np.pi * variance) + errors**2 / variance)

    return {
        "MAE": float(mean_absolute_error(y_eval, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_eval, y_pred))),
        "R2": float(r2_score(y_eval, y_pred)) if y_eval.size > 1 else np.nan,
        "NLPD": float(np.mean(nlpd)),
        "Coverage95": float(np.mean(np.abs(errors) <= 1.96 * y_std)),
    }


def evaluate_gp_models(models, X_eval, y_eval):
    """Compare fitted models on the same molecules."""
    return {
        name: evaluate_gp(gp, X_eval, y_eval)
        for name, gp in models.items()
    }
