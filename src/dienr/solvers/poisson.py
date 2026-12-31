"""Nonnegative Poisson fitting for raw bin counts.

Section 4.2 of the plan. For counts ``y_b ~ Poisson(mu_b)`` the negative
log-likelihood, dropping the ``log y!`` term that does not depend on the
parameters, is

    L(a) = sum_b [ mu_b - y_b log mu_b ],    mu_b = c e_b (M a)_b + beta_b

with gradient

    dL/da_k = sum_b M_bk c e_b (1 - y_b / mu_b).

With a fixed nonnegative design, fixed exposure and fixed background, this is
convex in ``a``, and stays convex under nonnegativity and L1/L2 penalties. That
does not make every parameter identifiable: rank deficiency is a property of
``M``, so collapsing exact duplicates and reporting conditioning remain
necessary (plan section 5).

Zero counts are handled exactly. `scipy.special.xlogy` gives ``0`` when
``y == 0`` whatever the mean is, so empty bins contribute only their ``mu``
term and no pseudocount is introduced anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import xlogy

from ..status import FitStatus, is_failure
from ._glm import (
    MU_FLOOR,
    Exposure,
    abundance_unit,
    mean,
    moment_initialization,
    nan_to_zero,
    usable_bins,
)
from ._lbfgsb import minimize_bounded
from .legacy import (
    _FREE_UPPER,
    _INACTIVE_UPPER,
    LocusFit,
    _short_circuit,
    fit_supported_models,
    free_gradient_norm,
)
from .penalties import NO_PENALTY, Penalty

#: Threshold for declaring the fitted mean collapsed. An order of magnitude
#: above `_glm.MU_FLOOR`, so hitting it means the optimizer genuinely drove the
#: mean to nothing rather than merely brushing the numerical guard.
MU_FLOOR_CHECK = 1e-11


def negative_log_likelihood(
    abundance: np.ndarray,
    models: np.ndarray,
    observed: np.ndarray,
    *,
    exposure: Exposure | None = None,
    penalty: Penalty = NO_PENALTY,
) -> float:
    """Poisson negative log-likelihood, plus any penalty.

    The ``log y!`` normalizing term is omitted: it is constant in `abundance`,
    so it shifts the objective without changing the optimum. Deviance
    comparisons that need it should use `deviance`.
    """
    exposure = exposure or Exposure()
    n_bins = models.shape[0]
    scale = exposure.scale(n_bins)
    offset = exposure.offset(n_bins)
    usable = usable_bins(models, exposure)

    mu = mean(abundance, models, scale, offset)
    value = float(np.sum(mu[usable] - xlogy(observed[usable], mu[usable])))
    return value + penalty.value(abundance)


def gradient(
    abundance: np.ndarray,
    models: np.ndarray,
    observed: np.ndarray,
    *,
    exposure: Exposure | None = None,
    penalty: Penalty = NO_PENALTY,
) -> np.ndarray:
    """Analytic gradient of `negative_log_likelihood`."""
    exposure = exposure or Exposure()
    n_bins = models.shape[0]
    scale = exposure.scale(n_bins)
    offset = exposure.offset(n_bins)
    usable = usable_bins(models, exposure)

    mu = mean(abundance, models, scale, offset)
    weight = np.zeros(n_bins)
    weight[usable] = scale[usable] * (1.0 - observed[usable] / mu[usable])
    return models.T @ weight + penalty.gradient(abundance)


def deviance(
    abundance: np.ndarray,
    models: np.ndarray,
    observed: np.ndarray,
    *,
    exposure: Exposure | None = None,
) -> float:
    """Poisson deviance, ``2 * sum[y log(y/mu) - (y - mu)]``.

    Zero at a saturated fit, and the quantity to compare across models. Unlike
    `negative_log_likelihood` this is on an absolute scale, so it is what the
    plan's held-out comparisons should use.
    """
    exposure = exposure or Exposure()
    n_bins = models.shape[0]
    usable = usable_bins(models, exposure)
    mu = mean(abundance, models, exposure.scale(n_bins), exposure.offset(n_bins))
    y = observed[usable]
    m = mu[usable]
    # xlogy handles y == 0, where the limit of y log(y/mu) is 0.
    return float(2.0 * np.sum(xlogy(y, y) - xlogy(y, m) - (y - m)))


def _value_and_grad(
    models: np.ndarray,
    observed: np.ndarray,
    exposure: Exposure,
    penalty: Penalty,
    pinned: np.ndarray | None = None,
    *,
    usable: np.ndarray | None = None,
    scale: np.ndarray | None = None,
    offset: np.ndarray | None = None,
):
    """Fused objective and gradient, sharing one ``M a`` product per call.

    Same reasoning as the legacy solver: the optimizer needs both at the same
    point, and computing them separately doubles the matrix-vector work.
    """
    n_bins = models.shape[0]
    unit_exposure = (
        exposure.bin_exposure is None
        and exposure.sample_scale == 1.0
        and exposure.background is None
    )

    # The usable mask is folded into precomputed vectors rather than applied by
    # boolean indexing per call. Fancy indexing allocates, and this closure is
    # the single largest cost in a Poisson fit.
    keep_mask = usable if usable is not None else usable_bins(models, exposure, pinned)
    keep = keep_mask.astype(np.float64)
    observed_keep = observed * keep

    mu = np.empty(n_bins)
    weight = np.empty(n_bins)
    scratch = np.empty(n_bins)

    if unit_exposure:

        def fused_unit(abundance: np.ndarray) -> tuple[float, np.ndarray]:
            np.matmul(models, abundance, out=mu)
            np.maximum(mu, MU_FLOOR, out=mu)
            np.log(mu, out=scratch)
            value = float(keep @ mu - observed_keep @ scratch)
            np.divide(observed_keep, mu, out=weight)
            np.subtract(keep, weight, out=weight)
            grad = models.T @ weight
            if penalty.is_active:
                value += penalty.value(abundance)
                grad += penalty.gradient(abundance)
            return value, grad

        return fused_unit

    scale_arr = scale if scale is not None else exposure.scale(n_bins)
    offset_arr = offset if offset is not None else exposure.offset(n_bins)
    scale_keep = scale_arr * keep
    observed_scaled = observed_keep * scale_arr

    def fused(abundance: np.ndarray) -> tuple[float, np.ndarray]:
        np.matmul(models, abundance, out=mu)
        np.multiply(mu, scale_arr, out=mu)
        np.add(mu, offset_arr, out=mu)
        np.maximum(mu, MU_FLOOR, out=mu)

        # sum over usable bins of (mu - y log mu); the log is finite everywhere
        # thanks to the floor, and observed_keep is zero outside the mask, so
        # excluded bins contribute nothing to either term.
        np.log(mu, out=scratch)
        value = float(keep @ mu - observed_keep @ scratch)

        np.divide(observed_scaled, mu, out=weight)
        np.subtract(scale_keep, weight, out=weight)
        grad = models.T @ weight
        if penalty.is_active:
            value += penalty.value(abundance)
            grad += penalty.gradient(abundance)
        return value, grad

    return fused


def _fit_single_model(
    models: np.ndarray,
    observed: np.ndarray,
    scale: np.ndarray,
    usable: np.ndarray,
) -> LocusFit | None:
    """Closed-form fit for one free model with no penalty or background.

    The Poisson score for ``mu_b = a s_b m_b`` is ``sum_b (y_b / a - s_b m_b)``
    over usable bins, so the MLE is ``a = sum y / sum s m`` -- for *any*
    nonnegative column, graded or run-on tailed, not only a 0/1 one. It is
    exactly `moment_initialization`'s start, so the general path would begin at
    the answer and spend its L-BFGS-B setup confirming it; single-model loci are
    the common case, which is why that cost is worth skipping (section 14.4).

    Returns None, sending the caller to the general optimizer, where the closed
    form isn't the optimum of the objective actually minimized: if the
    `MU_FLOOR` guard would bind in some usable bin, or the estimate exceeds
    the upper bound.
    """
    column = models[:, 0]
    exposure_mass = float(scale[usable] @ column[usable])
    if exposure_mass <= 0:  # pragma: no cover - usable bins have support
        return None
    estimate = float(observed[usable].sum()) / exposure_mass
    if not np.isfinite(estimate) or estimate > _FREE_UPPER:
        return None
    if float(np.min(estimate * scale[usable] * column[usable])) <= MU_FLOOR:
        return None
    # The fused objective's value and gradient, restricted to the usable bins it
    # sums over; the floor doesn't bind here, so mu is exactly a * s * m.
    exposure_col = scale[usable] * column[usable]
    y = observed[usable]
    mu = estimate * exposure_col
    value = float(mu.sum() - y @ np.log(mu))
    grad = float(exposure_mass - (y * exposure_col) @ (1.0 / mu))
    # Fitted signal is 0 outside usable bins (no background, one free model),
    # so fitted_total and RSS follow directly without a second matmul.
    residual_u = y - mu
    rss = float(residual_u @ residual_u)
    if not usable.all():
        y_off = observed[~usable]
        rss += float(y_off @ y_off)
    return LocusFit(
        abundance=np.array([estimate]),
        status=FitStatus.OK,
        objective=value,
        gradient_norm=abs(grad),
        iterations=1,
        converged=True,
        message="closed-form single-model Poisson MLE",
        fitted_total=float(mu.sum()),
        residual_sum_of_squares=rss,
    )


def fit_locus(
    models: np.ndarray,
    observed: np.ndarray,
    *,
    exposure: Exposure | None = None,
    penalty: Penalty = NO_PENALTY,
    inactive: np.ndarray | None = None,
    initial: np.ndarray | None = None,
    max_iterations: int = 15_000,
    min_unmasked_bins: int = 1,
    prior_status: FitStatus | None = None,
) -> LocusFit:
    """Fit one locus by nonnegative Poisson maximum likelihood.

    Args:
        models: ``(n_bins, n_models)`` design matrix, masked bins zeroed.
        observed: Raw counts per bin. Must be count-equivalent: see
            `dienr.counts.SignalFile.require_count_equivalent`, which rejects a
            per-base mean summary here.
        exposure: Known scale and background. Defaults to unit scale.
        penalty: Named penalty; unpenalized by default.
        inactive: Models to pin at zero.
        initial: Starting abundance. Defaults to a positive moment estimate.
        max_iterations: Optimizer iteration cap.
        min_unmasked_bins: Minimum usable bins to attempt a fit.
        prior_status: A failure status decided upstream, returned unchanged.

    Returns:
        A `LocusFit`. Failures carry NaN abundance and a reason, never zeros.
    """
    fit, _ = fit_locus_with_mean(
        models,
        observed,
        exposure=exposure,
        penalty=penalty,
        inactive=inactive,
        initial=initial,
        max_iterations=max_iterations,
        min_unmasked_bins=min_unmasked_bins,
        prior_status=prior_status,
    )
    return fit


@dataclass(frozen=True)
class FittedMean:
    """The mean a general-path fit ended at, kept for the work that follows it.

    `raw` is ``c * e * (M a) + beta`` without the `MU_FLOOR` floor -- the
    fitted signal on the scale of the counts -- and `usable` the bins the fit
    used. `fit_locus`'s fitted total and `inference.dispersion_term` each
    rebuilt both, once per locus (plan 14.7). Internal: it is not a field of
    `LocusFit`, which every worker pickles back.
    """

    raw: np.ndarray
    usable: np.ndarray

    @property
    def floored(self) -> np.ndarray:
        """What `_glm.mean` returns for the same fit: `raw` floored at `MU_FLOOR`."""
        return np.maximum(self.raw, MU_FLOOR)


def fit_locus_with_mean(
    models: np.ndarray,
    observed: np.ndarray,
    *,
    exposure: Exposure | None = None,
    penalty: Penalty = NO_PENALTY,
    inactive: np.ndarray | None = None,
    initial: np.ndarray | None = None,
    max_iterations: int = 15_000,
    min_unmasked_bins: int = 1,
    prior_status: FitStatus | None = None,
) -> tuple[LocusFit, FittedMean | None]:
    """`fit_locus`, plus the fitted mean when the general path computed one.

    The mean is None for failures and for every shortcut (single-model closed
    form, all-zero locus, unsupported columns); callers recompute it then.
    """
    mean_out: list[FittedMean] = []
    fit = _fit_locus(
        models,
        observed,
        exposure=exposure,
        penalty=penalty,
        inactive=inactive,
        initial=initial,
        max_iterations=max_iterations,
        min_unmasked_bins=min_unmasked_bins,
        prior_status=prior_status,
        mean_out=mean_out,
    )
    fitted_mean = mean_out[0] if mean_out else None
    if is_failure(fit.status) or fit.fitted_total is not None:
        return fit, fitted_mean
    # Report the fitted signal on the scale of the counts. `collect_results`
    # used to compute it as ``M a``, which ignores the exposure: 1/c of the
    # observed total at sample scale c, 1/250 with 250 bp bin exposure.
    estimate = nan_to_zero(fit.abundance)
    if fitted_mean is not None:
        fitted = fitted_mean.raw
    else:
        exposure = exposure or Exposure()
        n_bins = models.shape[0]
        fitted = exposure.scale(n_bins) * (models @ estimate) + exposure.offset(n_bins)
    residual = observed - fitted
    fit = replace(
        fit,
        fitted_total=float(fitted.sum()),
        residual_sum_of_squares=float(residual @ residual),
        penalty_value=penalty.value(estimate),
    )
    return fit, fitted_mean


def _fit_locus(
    models: np.ndarray,
    observed: np.ndarray,
    *,
    exposure: Exposure | None = None,
    penalty: Penalty = NO_PENALTY,
    inactive: np.ndarray | None = None,
    initial: np.ndarray | None = None,
    max_iterations: int = 15_000,
    min_unmasked_bins: int = 1,
    prior_status: FitStatus | None = None,
    mean_out: list[FittedMean] | None = None,
) -> LocusFit:
    """`fit_locus` without the fitted-signal summary.

    A general-path fit that returns OK or NONCONVERGED appends its
    `FittedMean` to `mean_out`; every other return leaves it empty.
    """
    exposure = exposure or Exposure()
    n_bins, n_models = models.shape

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
            exposure=exposure,
            penalty=penalty,
            max_iterations=max_iterations,
            min_unmasked_bins=min_unmasked_bins,
        )
    if not np.all(np.isfinite(observed)):
        return _short_circuit(
            n_models, FitStatus.NUMERICAL_ERROR, "observed signal contains non-finite values"
        )
    if np.any(observed < 0):
        return _short_circuit(
            n_models,
            FitStatus.NUMERICAL_ERROR,
            "Poisson fitting requires non-negative counts; got negative values",
        )

    invalid = exposure.validate(n_bins)
    if invalid is not None:
        return _short_circuit(
            n_models, invalid, "exposure must be finite, with positive bin exposure"
        )

    pinned = (
        np.zeros(n_models, dtype=bool) if inactive is None else np.asarray(inactive, dtype=bool)
    )
    if pinned.shape != (n_models,):
        raise ValueError(f"inactive must have shape ({n_models},), got {pinned.shape}")

    usable = usable_bins(models, exposure, pinned)
    n_usable = int(usable.sum())
    if n_usable < max(min_unmasked_bins, 1):
        return _short_circuit(
            n_models,
            FitStatus.INSUFFICIENT_BINS,
            f"{n_usable} free-model bin(s) with support, need {min_unmasked_bins}",
        )

    if not observed[usable].any():
        # A true zero, and the Poisson MLE is exactly zero abundance. Reported
        # as ALL_ZERO rather than OK so it is not confused with a fit that
        # happened to land on zero.
        zeros = np.zeros(n_models)
        return LocusFit(
            abundance=zeros,
            status=FitStatus.ALL_ZERO,
            objective=negative_log_likelihood(
                zeros, models, observed, exposure=exposure, penalty=penalty
            ),
            gradient_norm=0.0,
            iterations=0,
            converged=True,
            message="no observed counts at locus",
        )

    scale = exposure.scale(n_bins)
    offset = exposure.offset(n_bins)
    if (
        n_models == 1
        and initial is None
        and not penalty.is_active
        and exposure.background is None
        and not pinned[0]
    ):
        single = _fit_single_model(models, observed, scale, usable)
        if single is not None:
            return single

    unit = abundance_unit(models, scale)
    if initial is None:
        start = moment_initialization(models, observed, scale, offset, unit=unit)
    else:
        start = np.array(initial, dtype=np.float64)
    start[pinned] = 0.0
    upper = np.where(pinned, _INACTIVE_UPPER, _FREE_UPPER)

    fused = _value_and_grad(
        models,
        observed,
        exposure,
        penalty,
        pinned,
        usable=usable,
        scale=scale,
        offset=offset,
    )
    driven = fused
    if unit != 1.0:
        # Optimize b = a * unit, so the problem L-BFGS-B sees is O(1) whatever
        # the exposure (see `abundance_unit`). The objective is unchanged; only
        # the variable is rescaled, so penalties need no adjustment.

        def driven(scaled: np.ndarray) -> tuple[float, np.ndarray]:
            value, grad = fused(scaled / unit)
            return value, grad / unit

    try:
        abundance, value, final_gradient, iterations, converged, message = minimize_bounded(
            driven, start * unit, np.zeros(n_models), upper * unit, maxiter=max_iterations
        )
    except (ValueError, FloatingPointError) as error:  # pragma: no cover - defensive
        return _short_circuit(n_models, FitStatus.NUMERICAL_ERROR, str(error))
    if unit != 1.0:
        abundance = abundance / unit
        final_gradient = final_gradient * unit

    abundance[pinned] = 0.0
    if pinned.any():
        final_gradient = gradient(abundance, models, observed, exposure=exposure, penalty=penalty)

    if not np.all(np.isfinite(abundance)):
        return _short_circuit(
            n_models, FitStatus.INVALID_MEAN, "optimizer returned non-finite abundance"
        )

    # `_glm.mean`'s expression, kept unfloored for the fitted total.
    raw = scale * (models @ abundance) + offset
    mu = np.maximum(raw, MU_FLOOR)
    if np.any(observed[usable] > 0) and np.any(mu[usable & (observed > 0)] <= MU_FLOOR_CHECK):
        # The mean collapsed where counts exist; the likelihood is unbounded
        # there and the estimate is meaningless.
        return _short_circuit(
            n_models,
            FitStatus.INVALID_MEAN,
            "fitted mean vanished in a bin with nonzero counts",
        )

    if mean_out is not None:
        mean_out.append(FittedMean(raw=raw, usable=usable))
    return LocusFit(
        abundance=abundance,
        status=FitStatus.OK if converged else FitStatus.NONCONVERGED,
        objective=value,
        gradient_norm=free_gradient_norm(final_gradient, pinned),
        iterations=iterations,
        converged=converged,
        message=message,
        failure_reason=None if converged else message,
    )
