"""Scalar, equal-weight prediction-powered mean inference.

The PPI++ conventions follow the pinned upstream implementation documented in
THIRD_PARTY_NOTICES.md. This is a small reproduction, not the full ppi_py package.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, t

METHODS = ("classical_t", "ppi_fixed", "ppi_pp")


def intervals(y, f, u, alpha=0.05):
    """Return arrays with columns [estimate, lower, upper, weight].

    Inputs are (replicates, labeled_size), (replicates, labeled_size),
    and (replicates, unlabeled_size). Labels must not be used to train the
    predictor on these same observations.
    """
    y, f, u = (np.asarray(a, dtype=float) for a in (y, f, u))
    if y.ndim != 2 or f.shape != y.shape or u.ndim != 2:
        raise ValueError("Expected 2D arrays with y.shape == f.shape")
    if y.shape[0] != u.shape[0] or y.shape[0] < 1:
        raise ValueError("All inputs must have the same nonzero replicate count")
    if y.shape[1] < 2 or u.shape[1] < 2:
        raise ValueError("Both sample sizes must be at least two")
    if not 0 < alpha < 1 or not all(np.isfinite(a).all() for a in (y, f, u)):
        raise ValueError("Require finite input values and 0 < alpha < 1")

    n, N = y.shape[1], u.shape[1]
    point = y.mean(axis=1)
    half = t.ppf(1 - alpha / 2, n - 1) * y.std(axis=1, ddof=1) / np.sqrt(n)
    result = {"classical_t": np.column_stack((point, point-half, point+half, np.zeros(len(y))))}

    cov0 = np.mean((y-y.mean(1, keepdims=True)) * (f-f.mean(1, keepdims=True)), axis=1)
    pooled_var = np.concatenate((f, u), axis=1).var(axis=1, ddof=1)
    # A documented local guard for constant predictions; upstream divides directly.
    weight = np.divide(cov0, (1+n/N)*pooled_var,
                       out=np.zeros_like(cov0), where=pooled_var > 1e-24)
    weight = np.clip(weight, 0, 1)
    z = norm.ppf(1-alpha/2)
    for method, lam in (("ppi_fixed", np.ones(len(y))), ("ppi_pp", weight)):
        residual = y-lam[:, None]*f
        point = residual.mean(1)+lam*u.mean(1)
        # ddof=0 intentionally matches the reviewed upstream mean interval.
        se = np.sqrt(residual.var(1)/n + lam**2*u.var(1)/N)
        result[method] = np.column_stack((point, point-z*se, point+z*se, lam))
    return result


def summarize(arr, target, classical):
    """Summarize paired replicates; coverage is against a fixed empirical mean."""
    error = arr[:, 0]-target
    square = error**2
    base_square = (classical[:, 0]-target)**2
    covered = (arr[:, 1] <= target) & (target <= arr[:, 2])
    p, R = covered.mean(), len(arr)
    z = norm.ppf(.975)
    center = (p+z*z/(2*R))/(1+z*z/R)
    half = z*np.sqrt(p*(1-p)/R+z*z/(4*R*R))/(1+z*z/R)
    delta = square-base_square
    return {
        "coverage": float(p),
        "coverage_mcse": float(np.sqrt(p*(1-p)/R)),
        "coverage_wilson_low": float(center-half),
        "coverage_wilson_high": float(center+half),
        "width": float(np.mean(arr[:, 2]-arr[:, 1])),
        "bias": float(error.mean()),
        "bias_mcse": float(error.std(ddof=1)/np.sqrt(R)),
        "mse": float(square.mean()),
        "mse_ratio": float(square.mean()/base_square.mean()) if base_square.mean() > 0 else None,
        "paired_mse_difference": float(delta.mean()),
        "paired_mse_difference_mcse": float(delta.std(ddof=1)/np.sqrt(R)),
        "mean_lambda": float(arr[:, 3].mean()),
        "lambda_zero_fraction": float(np.mean(arr[:, 3] == 0)),
        "lambda_one_fraction": float(np.mean(arr[:, 3] == 1)),
    }
