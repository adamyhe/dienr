"""Legacy least-squares solvers, for parity with the published DENR method.

Two objectives over a nonnegative abundance vector ``a``:

.. math::
    L_\\text{identity}(a) = \\sum_b [y_b - (Ma)_b]^2

.. math::
    L_\\text{log}(a) = \\sum_b [\\log(y_b + \\epsilon) - \\log((Ma)_b + \\epsilon)]^2

with :math:`\\epsilon = 10^{-3}`. ``log`` is the reference implementation's
default because residuals on that scale are closer to Gaussian, which is what a
sum-of-squares objective assumes.

Unlike the reference, every fit returns its convergence status, iteration count,
final gradient norm, objective value and optimizer message. Discarding those is
what allows a numerical failure to be mistaken for a biological zero.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from scipy import optimize

from ..status import FitStatus, is_failure
from ._lbfgsb import minimize_bounded

Transform = Literal["identity", "log"]

#: Offset inside the log transform, matching the published method.
LOG_OFFSET = 1e-3

#: Upper bound standing in for "free". Large but finite, so L-BFGS-B stays in a
#: box and cannot walk off to values that overflow the objective.
_FREE_UPPER = 1e9

#: Upper bound for a model pinned inactive. Exactly zero makes the log
#: objective's gradient undefined at the bound, so a tiny positive value is used
#: and the estimate is snapped to zero afterwards.
_INACTIVE_UPPER = 1e-100


@dataclass(frozen=True)
class LocusFit:
    """Result of fitting one locus for one sample.

    Attributes:
        abundance: Estimated abundance per identifiable model. All-NaN when
            `status` is a failure.
        status: Outcome of the fit.
        objective: Final objective value.
        gradient_norm: Infinity norm of the final gradient.
        iterations: Optimizer iterations used.
        converged: Whether the optimizer met its convergence criteria.
        message: Optimizer message, verbatim.
        failure_reason: Populated when `status` is a failure.
        standard_error: Wald standard error per model, or None when the
            likelihood does not supply one. The legacy objectives leave it
            None: a sum of squares on either scale implies no variance model,
            so any error derived from it would be inventing one. NaN entries
            mean the error is undefined for that model -- see
            `dienr.solvers.inference.standard_errors`.
        fitted_total: Sum of the fitted mean over the locus's bins, set by a
            solver whose mean is not plain ``M a`` (Poisson: ``c e M a + b``).
            None means ``M a``, which `dienr.results.collect_results` computes.
        residual_sum_of_squares: ``sum (y - mu)^2`` against that same mean;
            None under the same convention.
        penalty_value: The penalty term included in `objective`; 0.0 for an
            unpenalized fit.
    """

    abundance: np.ndarray
    status: FitStatus
    objective: float
    gradient_norm: float
    iterations: int
    converged: bool
    message: str
    failure_reason: str | None = None
    standard_error: np.ndarray | None = None
    fitted_total: float | None = None
    residual_sum_of_squares: float | None = None
    penalty_value: float = 0.0


def predict(models: np.ndarray, abundance: np.ndarray) -> np.ndarray:
    """Predicted signal ``M @ a`` for one locus."""
    return models @ abundance


def objective(
    abundance: np.ndarray,
    models: np.ndarray,
    observed: np.ndarray,
    transform: Transform,
    *,
    log_offset: float = LOG_OFFSET,
) -> float:
    """Legacy sum-of-squares objective."""
    predicted = models @ abundance
    if transform == "identity":
        residual = observed - predicted
    elif transform == "log":
        residual = np.log(observed + log_offset) - np.log(predicted + log_offset)
    else:
        raise ValueError(f"transform must be 'identity' or 'log', got {transform!r}")
    return float(residual @ residual)


def gradient(
    abundance: np.ndarray,
    models: np.ndarray,
    observed: np.ndarray,
    transform: Transform,
    *,
    log_offset: float = LOG_OFFSET,
) -> np.ndarray:
    """Analytic gradient of `objective` with respect to `abundance`."""
    predicted = models @ abundance
    if transform == "identity":
        return -2.0 * (models.T @ (observed - predicted))
    if transform == "log":
        residual = np.log(observed + log_offset) - np.log(predicted + log_offset)
        return -2.0 * (models.T @ (residual / (predicted + log_offset)))
    raise ValueError(f"transform must be 'identity' or 'log', got {transform!r}")


def _value_and_grad(
    models: np.ndarray, observed: np.ndarray, transform: Transform, log_offset: float = LOG_OFFSET
) -> Callable[[np.ndarray], tuple[float, np.ndarray]]:
    """Build a fused objective-and-gradient closure for one locus.

    Two profiled savings over calling `objective` and `gradient` separately,
    which is what the optimizer would otherwise do at every iteration:

    - ``M @ a`` is computed once per evaluation instead of twice. It is 16-45%
      of a single objective call depending on locus size.
    - ``log(observed + eps)`` is hoisted out of the loop. It does not depend on
      the abundance, yet accounted for roughly a quarter of every call.
    - every temporary is preallocated and reused. Once the optimizer
      scaffolding was removed this closure became 63% of the fitting stage, at
      which point per-call allocation was worth eliminating.

    The standalone `objective` and `gradient` remain the readable reference
    definitions, and the equivalence is asserted in the tests.
    """
    n_bins = models.shape[0]
    # Reused across evaluations. The optimizer calls this ~50 times per locus,
    # and allocating three temporaries per call was measurably more expensive
    # than the arithmetic at realistic locus sizes.
    residual = np.empty(n_bins)
    scratch = np.empty(n_bins)

    if transform == "identity":

        def fused(abundance: np.ndarray) -> tuple[float, np.ndarray]:
            np.matmul(models, abundance, out=residual)
            np.subtract(observed, residual, out=residual)
            gradient_value = models.T @ residual
            gradient_value *= -2.0
            return float(residual @ residual), gradient_value

    elif transform == "log":
        log_observed = np.log(observed + log_offset)

        def fused(abundance: np.ndarray) -> tuple[float, np.ndarray]:
            np.matmul(models, abundance, out=scratch)
            np.add(scratch, log_offset, out=scratch)
            np.log(scratch, out=residual)
            np.subtract(log_observed, residual, out=residual)
            value = float(residual @ residual)
            np.divide(residual, scratch, out=residual)
            gradient_value = models.T @ residual
            gradient_value *= -2.0
            return value, gradient_value

    else:
        raise ValueError(f"transform must be 'identity' or 'log', got {transform!r}")

    return fused


def _fit_single_model(
    models: np.ndarray, observed: np.ndarray, transform: Transform, log_offset: float = LOG_OFFSET
) -> tuple[np.ndarray, float, float, int, bool, str]:
    """Fit a locus that has exactly one model, without the general optimizer.

    Profiling showed that on a median realistic locus (64 bins, 1 model) about
    91% of the runtime was L-BFGS-B scaffolding rather than arithmetic, and
    single-model loci are the common case in a real annotation. This path
    avoids that overhead entirely.

    For the identity transform the minimizer is available in closed form: the
    objective is a nonnegative-constrained one-dimensional least squares, so
    ``a = max(0, m . y / m . m)``. For the log transform on a constant-weight
    column (every default binary design), ``log(c a + eps)`` is identical
    across all supported bins, so the minimizer is also closed form:
    ``a = max(0, (exp(mean(log(y_S + eps))) - eps) / c)``. Non-constant single
    columns (shape profiles, run-on tails) fall back to a bounded 1-D scalar
    search over supported bins only.

    Returns:
        ``(abundance, objective, gradient_norm, iterations, converged, message)``.
    """
    column = models[:, 0]
    denominator = float(column @ column)
    if denominator <= 0:  # pragma: no cover - caller checks model support first
        return np.zeros(1), float("nan"), float("nan"), 0, False, "model has no support"

    if transform == "identity":
        value = max(0.0, float(column @ observed) / denominator)
        estimate = np.array([value])
        residual = observed - value * column
        return (
            estimate,
            float(residual @ residual),
            abs(-2.0 * float(column @ residual)),
            1,
            True,
            "closed-form nonnegative least squares",
        )

    support = column != 0.0
    vals = column[support]
    y_s = observed[support]
    c = float(vals[0])
    if c > 0.0 and np.all(vals == c) and np.all(y_s + log_offset > 0.0):
        z_s = np.log(y_s + log_offset)
        estimate_val = max(0.0, (float(np.exp(float(z_s.mean()))) - log_offset) / c)
        if np.isfinite(estimate_val) and estimate_val <= _FREE_UPPER:
            estimate = np.array([estimate_val])
            pred_shifted = c * estimate_val + log_offset
            diff_s = z_s - np.log(pred_shifted)
            obj = float(diff_s @ diff_s)
            if not support.all():
                diff_off = np.log(observed[~support] + log_offset) - np.log(log_offset)
                obj += float(diff_off @ diff_off)
            grad_norm = abs(-2.0 * c * float(diff_s.sum()) / pred_shifted)
            return (
                estimate,
                obj,
                grad_norm,
                1,
                True,
                "closed-form single-model log least squares",
            )

    # Non-constant single column: bracket using the identity-transform solution
    # and minimize over supported bins without computing a discarded gradient.
    scale = max(1.0, float(column @ observed) / denominator)
    z_s = np.log(y_s + log_offset)
    off_const = 0.0
    if not support.all():
        diff_off = np.log(observed[~support] + log_offset) - np.log(log_offset)
        off_const = float(diff_off @ diff_off)
    scratch = np.empty(vals.size)

    def scalar_obj(a: float) -> float:
        np.multiply(vals, a, out=scratch)
        np.add(scratch, log_offset, out=scratch)
        np.log(scratch, out=scratch)
        np.subtract(z_s, scratch, out=scratch)
        return float(scratch @ scratch)

    result = optimize.minimize_scalar(
        scalar_obj,
        bounds=(0.0, min(scale * 1e3, _FREE_UPPER)),
        method="bounded",
        options={"xatol": 1e-10},
    )
    estimate_val = max(0.0, float(result.x))
    estimate = np.array([estimate_val])
    pred_s = vals * estimate_val + log_offset
    diff_s = z_s - np.log(pred_s)
    grad_norm = abs(-2.0 * float(vals @ (diff_s / pred_s)))
    return (
        estimate,
        float(result.fun) + off_const,
        grad_norm,
        int(result.nit),
        bool(result.success),
        str(result.message),
    )


def fit_locus(
    models: np.ndarray,
    observed: np.ndarray,
    *,
    transform: Transform = "log",
    inactive: np.ndarray | None = None,
    initial: np.ndarray | None = None,
    max_iterations: int = 15_000,
    min_unmasked_bins: int = 1,
    prior_status: FitStatus | None = None,
    log_offset: float = LOG_OFFSET,
) -> LocusFit:
    """Fit one locus by nonnegative least squares.

    Args:
        models: ``(n_bins, n_models)`` design matrix, masked bins already zeroed.
        observed: Length ``n_bins`` signal vector, masked bins already zeroed.
        transform: ``"log"`` (default, as published) or ``"identity"``.
        log_offset: The constant added inside the log transform. ``1e-3``, the
            published value, keeps R parity; it sets how much empty bins weigh
            and has never been tuned (plan 18.23).
        inactive: Boolean array over models to pin at zero, for example from
            external TSS evidence.
        initial: Starting abundance. Defaults to zeros, matching the reference.
        max_iterations: Optimizer iteration cap.
        min_unmasked_bins: Fewer usable bins than this yields
            `FitStatus.INSUFFICIENT_BINS` rather than an unconstrained fit.
        prior_status: A status already determined upstream, such as
            `FitStatus.MISSING_CONTIG` from signal extraction. Failure statuses
            are returned unchanged without attempting a fit.
            `FitStatus.ALL_ZERO` is deliberately *not* short-circuited: it is a
            valid observation, and falls through to return zeros.

    Returns:
        A `LocusFit`. On failure the abundance is all-NaN, never zeros.
    """
    n_bins, n_models = models.shape
    if not log_offset > 0:
        raise ValueError(f"log_offset must be positive, got {log_offset}")

    # Only genuine failures skip the fit. An upstream ALL_ZERO must still
    # produce zeros rather than NaN, or a quiet locus would be reported as a
    # numerical failure (plan section 10).
    if prior_status is not None and is_failure(prior_status):
        return _short_circuit(n_models, prior_status)

    if n_models == 0:
        return _short_circuit(0, FitStatus.INSUFFICIENT_BINS, "locus has no models")

    unsupported = ~models.any(axis=0)
    if unsupported.any() and not unsupported.all():
        return fit_supported_models(
            fit_locus,
            models,
            observed,
            unsupported,
            inactive=inactive,
            initial=initial,
            transform=transform,
            max_iterations=max_iterations,
            min_unmasked_bins=min_unmasked_bins,
            log_offset=log_offset,
        )

    if not np.all(np.isfinite(observed)):
        return _short_circuit(
            n_models, FitStatus.NUMERICAL_ERROR, "observed signal contains non-finite values"
        )

    # A bin can only constrain the fit if some model reaches it.
    usable = int(np.count_nonzero(models.any(axis=1)))
    if usable < max(min_unmasked_bins, 1):
        return _short_circuit(
            n_models,
            FitStatus.INSUFFICIENT_BINS,
            f"{usable} bin(s) with model support, need {min_unmasked_bins}",
        )

    pinned = (
        np.zeros(n_models, dtype=bool) if inactive is None else np.asarray(inactive, dtype=bool)
    )
    if pinned.shape != (n_models,):
        raise ValueError(f"inactive must have shape ({n_models},), got {pinned.shape}")

    if not observed.any():
        # A genuine zero, distinguishable from a failure. Report it as such
        # rather than letting the optimizer return zeros for an unclear reason.
        return LocusFit(
            abundance=np.zeros(n_models),
            status=FitStatus.ALL_ZERO,
            objective=objective(
                np.zeros(n_models), models, observed, transform, log_offset=log_offset
            ),
            gradient_norm=0.0,
            iterations=0,
            converged=True,
            message="no observed signal at locus",
        )

    if n_models == 1 and not pinned[0] and initial is None:
        estimate, value, gradient_norm, iterations, converged, message = _fit_single_model(
            models, observed, transform, log_offset
        )
        return LocusFit(
            abundance=estimate,
            status=FitStatus.OK if converged else FitStatus.NONCONVERGED,
            objective=value,
            gradient_norm=gradient_norm,
            iterations=iterations,
            converged=converged,
            message=message,
            failure_reason=None if converged else message,
        )

    start = np.zeros(n_models) if initial is None else np.array(initial, dtype=np.float64)
    start[pinned] = 0.0
    upper = np.where(pinned, _INACTIVE_UPPER, _FREE_UPPER)

    try:
        # The lean driver, not scipy.optimize.minimize: same Fortran routine
        # and same defaults, without the per-call Python scaffolding that made
        # us slower than R on many small loci (plan section 14.2). Verified
        # bit-identical in test_lean_driver_matches_scipy_minimize.
        abundance, value, final_gradient, iterations, converged, message = minimize_bounded(
            _value_and_grad(models, observed, transform, log_offset),
            start,
            np.zeros(n_models),
            upper,
            maxiter=max_iterations,
        )
    except (ValueError, FloatingPointError) as error:  # pragma: no cover - defensive
        return _short_circuit(n_models, FitStatus.NUMERICAL_ERROR, str(error))

    # Pinned models may drift by the tiny bound; snap them back.
    abundance[pinned] = 0.0
    if pinned.any():
        final_gradient = gradient(abundance, models, observed, transform, log_offset=log_offset)
    gradient_norm = free_gradient_norm(final_gradient, pinned)

    if not np.all(np.isfinite(abundance)):
        return _short_circuit(
            n_models, FitStatus.INVALID_MEAN, "optimizer returned non-finite abundance"
        )

    return LocusFit(
        abundance=abundance,
        status=FitStatus.OK if converged else FitStatus.NONCONVERGED,
        objective=value,
        gradient_norm=gradient_norm,
        iterations=iterations,
        converged=converged,
        message=message,
        failure_reason=None if converged else message,
    )


def free_gradient_norm(final_gradient: np.ndarray, pinned: np.ndarray) -> float:
    """Infinity norm of the gradient over the models the fit was free to move.

    A pinned model sits at its bound by construction, so its gradient says
    nothing about convergence; included, a converged fit reported 1.6e14.
    """
    free = final_gradient[~pinned]
    return float(np.abs(free).max()) if free.size else 0.0


def fit_supported_models(
    fit: Callable[..., LocusFit],
    models: np.ndarray,
    observed: np.ndarray,
    unsupported: np.ndarray,
    *,
    inactive: np.ndarray | None,
    initial: np.ndarray | None,
    **options: Any,
) -> LocusFit:
    """Fit only the models that occupy an unmasked bin; NaN for the rest.

    A model whose every bin is masked (or rounded away) has an all-zero
    column: any abundance fits it equally well. Fitted alongside the others it
    came back as the optimizer's start (Poisson) or zero (legacy) with status
    ``ok``, and as an interior parameter it made the information matrix
    singular, so every other model at the locus lost its standard error.
    Dropping a zero column changes no objective, so the others' fit is the
    one they would get anyway. `Design.unsupported_models` lists these.
    """
    n_models = models.shape[1]
    keep = ~unsupported
    for name, array in (("inactive", inactive), ("initial", initial)):
        if array is not None and np.shape(array) != (n_models,):
            raise ValueError(f"{name} must have shape ({n_models},), got {np.shape(array)}")
    reduced = fit(
        models[:, keep],
        observed,
        inactive=None if inactive is None else np.asarray(inactive, dtype=bool)[keep],
        initial=None if initial is None else np.asarray(initial, dtype=np.float64)[keep],
        **options,
    )
    abundance = np.full(n_models, np.nan)
    abundance[keep] = reduced.abundance
    errors = None
    if reduced.standard_error is not None:
        errors = np.full(n_models, np.nan)
        errors[keep] = reduced.standard_error
    n_dropped = int(unsupported.sum())
    return replace(
        reduced,
        abundance=abundance,
        standard_error=errors,
        message=(
            f"{reduced.message}; {n_dropped} model(s) with no unmasked bins not estimated (NaN)"
        ),
    )


def _short_circuit(n_models: int, status: FitStatus, reason: str | None = None) -> LocusFit:
    """A fit that never ran: NaN abundance plus a reason, never zeros."""
    return LocusFit(
        abundance=np.full(n_models, np.nan),
        status=status,
        objective=float("nan"),
        gradient_norm=float("nan"),
        iterations=0,
        converged=False,
        message=reason or status.value,
        failure_reason=reason or status.value,
    )
