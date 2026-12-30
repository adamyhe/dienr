"""Top-level orchestration: many samples against one reusable design.

The three stages stay separate — `build_design`, `count_sample`, `fit` — so
annotation geometry is computed once and reused across samples and cohorts, and
so a workflow engine can cache each stage independently (plan section 11).
"""

from __future__ import annotations

import multiprocessing as mp
import threading
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from itertools import repeat
from typing import Any, Literal

import numpy as np
import polars as pl
from threadpoolctl import threadpool_limits

from .counts import COUNT_LIKELIHOODS, SampleCounts, require_count_equivalent
from .design import Design
from .diagnostics import LocusConditioning, assess
from .results import FitResult, collect_results
from .solvers import inference, poisson
from .solvers._glm import Exposure, nan_to_zero
from .solvers.legacy import LOG_OFFSET, LocusFit, Transform, _short_circuit, fit_locus
from .solvers.penalties import NO_PENALTY, Penalty
from .status import FitStatus, is_failure

Likelihood = Literal["legacy", "poisson", "quasi_poisson"]
SolverBackend = Literal["auto", "scipy", "numba"]

#: Minimum eligible multi-model tasks before ``backend="auto"`` imports Numba.
#: Below this, SciPy L-BFGS-B finishes before Numba's ~1.5 s cold import/cache
#: load pays off; genome-scale and multi-sample runs sit well above it.
_NATIVE_MIN_TASKS = 2_000
#: Mirror of `_native.MAX_NATIVE_MODELS`, kept here so eligibility checks never
#: import Numba on small or SciPy-only runs.
_MAX_NATIVE_MODELS = 64

# Every count likelihood takes its point estimate from the Poisson solver.
# quasi-Poisson is not a different estimator -- it is the same fit with an
# honest variance -- so it must not be implemented as a separate objective.


def fit(
    design: Design,
    counts: SampleCounts | list[SampleCounts],
    *,
    likelihood: Likelihood = "legacy",
    transform: Transform = "log",
    penalty: Penalty = NO_PENALTY,
    use_bin_exposure: bool = False,
    inactive_transcripts: set[str] | None = None,
    max_iterations: int = 15_000,
    min_unmasked_bins: int = 1,
    provenance: dict[str, Any] | None = None,
    blas_threads: int | None = 1,
    n_jobs: int = 1,
    log_offset: float = LOG_OFFSET,
    backend: SolverBackend = "auto",
) -> FitResult:
    """Fit every locus of every sample and assemble the output tables.

    Args:
        design: Reusable locus geometry.
        counts: One or more samples counted against `design`.
        likelihood: ``"legacy"`` (default, and the only one with established R
            parity), ``"poisson"`` or ``"quasi_poisson"``.

            ``"quasi_poisson"`` gives **the same abundances as** ``"poisson"``
            and differs only in the reported standard errors, which are scaled
            by ``sqrt(phi)`` for a dispersion pooled across loci. That is the
            recommended choice when the counts are overdispersed: a Poisson
            standard error understates the true spread by 23% at ``phi = 0.1``
            and 64% at ``phi = 1.0``, while quasi-Poisson tracks it to within a
            few percent and needs no second likelihood.

            There is no negative binomial: it was removed (plan Gate D). On a
            binary design it cannot move a point estimate at any dispersion,
            and quasi-Poisson matched its standard errors to within 1-4%.
        transform: Legacy objective; ignored by the count likelihoods.
        penalty: Named penalty. Only the count likelihoods accept one; the
            legacy solver has no penalty support, matching the reference.
        use_bin_exposure: Pass each locus's effective bin lengths as exposure.
            Only meaningful for count likelihoods, where a partial terminal bin
            genuinely had less opportunity to accumulate reads.
        inactive_transcripts: Transcripts whose abundance is pinned to zero. A
            model is only pinned when **every** transcript mapped to it is
            listed, since one active member makes the shared model active.
        max_iterations: Optimizer iteration cap per locus.
        min_unmasked_bins: Minimum bins with model support to attempt a fit.
        provenance: Extra manifest fields.
        blas_threads: Threads BLAS may use while fitting; None leaves the
            library's own setting alone. Defaults to 1 because every locus is
            a tiny independent problem: on a whole-genome run, multithreaded
            BLAS made fitting 1.26-1.46x *slower* (plan 14.4). Results do not
            depend on it.
        log_offset: The constant inside the legacy log transform, ``log(y + c)``.
            The published ``1e-3`` (default) keeps R parity. Legacy ``log``
            only.
        n_jobs: Worker processes (or Numba threads under the native backend)
            fitting loci in parallel. Every locus is an independent problem, so
            results are identical for any value of `n_jobs`; 1 fits in this
            process. Under ``backend="scipy"``, if other Python threads are
            running when `fit` is called, workers start by `forkserver` and a
            calling script needs an ``if __name__ == "__main__":`` guard (see
            `_start_context`).
        backend: Multi-model solver backend: ``"auto"`` (default), ``"scipy"``
            (Fortran L-BFGS-B via `_lbfgsb`), or ``"numba"`` (lazy-imported
            Numba Projected-Newton loop with row-run compression). ``"auto"``
            selects ``"numba"`` once at least 256 eligible multi-model tasks
            are present, avoiding Numba import overhead on small runs while
            accelerating genome-scale fits.

    Returns:
        A `FitResult` covering all samples.

    Raises:
        ValueError: For an unknown likelihood, a penalty on the legacy solver,
            or count-likelihood input that is not count-equivalent.
    """
    if blas_threads is not None and blas_threads < 1:
        raise ValueError(f"blas_threads must be >= 1 or None, got {blas_threads}")
    limit = (
        threadpool_limits(limits=blas_threads, user_api="blas")
        if blas_threads is not None
        else nullcontext()
    )
    with limit:
        return _fit(
            design,
            counts,
            likelihood=likelihood,
            transform=transform,
            penalty=penalty,
            use_bin_exposure=use_bin_exposure,
            inactive_transcripts=inactive_transcripts,
            max_iterations=max_iterations,
            min_unmasked_bins=min_unmasked_bins,
            provenance=provenance,
            blas_threads=blas_threads,
            n_jobs=n_jobs,
            log_offset=log_offset,
            backend=backend,
        )


def _fit(
    design: Design,
    counts: SampleCounts | list[SampleCounts],
    *,
    likelihood: Likelihood,
    transform: Transform,
    penalty: Penalty,
    use_bin_exposure: bool,
    inactive_transcripts: set[str] | None,
    max_iterations: int,
    min_unmasked_bins: int,
    provenance: dict[str, Any] | None,
    blas_threads: int | None,
    n_jobs: int,
    log_offset: float,
    backend: SolverBackend,
) -> FitResult:
    """`fit`'s body, run inside its BLAS limit; workers apply the same limit."""
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be >= 1, got {n_jobs}")
    if backend not in ("auto", "scipy", "numba"):
        raise ValueError(f"backend must be 'auto', 'scipy' or 'numba', got {backend!r}")
    samples = [counts] if isinstance(counts, SampleCounts) else list(counts)
    if likelihood != "legacy" and likelihood not in COUNT_LIKELIHOODS:
        raise ValueError(
            f"likelihood must be 'legacy', 'poisson' or 'quasi_poisson', got {likelihood!r}"
        )
    if log_offset != LOG_OFFSET and not (likelihood == "legacy" and transform == "log"):
        raise ValueError("log_offset applies only to likelihood='legacy' with transform='log'")
    if likelihood == "legacy":
        if penalty.is_active:
            raise ValueError(
                "the legacy least-squares solver takes no penalty; the reference "
                "implementation rejects a nonzero lambda too. Use likelihood="
                "'poisson' for a penalized fit."
            )
        if use_bin_exposure:
            raise ValueError(
                "use_bin_exposure applies only to the count likelihoods; the "
                "legacy objective has no exposure term"
            )
    if likelihood in COUNT_LIKELIHOODS:
        for sample in samples:
            # The reference's add_data hardcodes a per-base *mean* summary, so
            # count_sample defaults to it for parity; handing that to a count
            # likelihood is the likeliest misuse, and it is refused here.
            files = sample.provenance.get("signal_files", [])
            require_count_equivalent(
                likelihood,
                summary=str(sample.provenance.get("summary", "sum")),
                value_kinds=[str(entry.get("value_kind", "raw")) for entry in files],
                source=f"sample {sample.sample_id!r}",
            )

    pinned = _pinned_models(design, inactive_transcripts)
    options = _FitOptions(
        likelihood=likelihood,
        transform=transform,
        penalty=penalty,
        max_iterations=max_iterations,
        min_unmasked_bins=min_unmasked_bins,
        log_offset=log_offset,
    )
    tasks = [
        _LocusTask(
            models=design.models[locus_id],
            observed=sample.values[locus_id],
            inactive=pinned[locus_id],
            prior=sample.locus_status[locus_id],
            exposure=(
                _sample_exposure(design, sample, locus_id, use_bin_exposure)
                if likelihood != "legacy"
                else None
            ),
            mask=None,
        )
        for sample in samples
        for locus_id in range(design.n_loci)
    ]

    native_indices: list[int] = []
    n_multi_eligible = 0
    if backend != "scipy" and tasks:
        for idx, task in enumerate(tasks):
            if _is_native_candidate(task):
                native_indices.append(idx)
                if task.models.shape[1] >= 2:
                    n_multi_eligible += 1
    use_native = (backend == "numba" and bool(native_indices)) or (
        backend == "auto" and n_multi_eligible >= _NATIVE_MIN_TASKS
    )

    dispersion_record: dict[str, Any] = {}
    conditioning: list[LocusConditioning] | None
    if use_native:
        from .solvers import _native

        packed = _native.pack_design(design.models, design.masks)
        fits, dispersion_record = _fit_native(
            packed,
            design.n_loci,
            tasks,
            native_indices,
            options,
            n_jobs=n_jobs,
        )
        if not samples:
            conditioning = None
        else:
            unmasked, ranks, conds, min_svs, r_defs, ill_cs = _native.assess_batch(
                packed, n_jobs=n_jobs
            )
            conditioning = [
                LocusConditioning(
                    n_bins=design.models[i].shape[0],
                    n_unmasked_bins=int(unmasked[i]),
                    n_models=design.models[i].shape[1],
                    matrix_rank=int(ranks[i]),
                    condition_number=float(conds[i]),
                    smallest_singular_value=float(min_svs[i]),
                    rank_deficient=bool(r_defs[i]),
                    ill_conditioned=bool(ill_cs[i]),
                )
                for i in range(design.n_loci)
            ]
    else:
        # With process workers, conditioning is assessed alongside each locus's
        # first fit so the SVDs run in parallel (14.6). In one process that
        # interleaving made every fit ~5% slower -- same calls, colder caches --
        # so there it is a separate pass after fitting instead (14.7).
        assess_with_fit = n_jobs > 1
        if assess_with_fit and samples:
            for locus_id in range(design.n_loci):
                tasks[locus_id] = replace(tasks[locus_id], mask=design.mask(locus_id))
        cost = np.array([t.models.shape[0] * max(t.models.shape[1], 1) ** 2 for t in tasks], float)

        with _Workers(n_jobs=n_jobs, blas_threads=blas_threads) as workers:
            outputs = workers.map(_fit_task, tasks, cost, options)
            fits = [output.fit for output in outputs]

            if likelihood in COUNT_LIKELIHOODS:
                # Quasi-Poisson needs a second pass: the dispersion is pooled
                # over every locus of every sample, which cannot be known while
                # fitting one locus. Section 4.3 forbids per-locus dispersion.
                estimate = (
                    inference.POISSON_DISPERSION
                    if likelihood == "poisson"
                    else inference.pool_dispersion(output.dispersion_term for output in outputs)
                )
                dispersion_record = dict(estimate.describe())
                if likelihood == "poisson":
                    dispersion_record["dispersion_method"] = "poisson_assumed"
                wanted = [i for i, f in enumerate(fits) if not is_failure(f.status)]
                errors = workers.map(
                    _standard_error_task,
                    [
                        _ErrorTask(tasks[i].models, fits[i].abundance, tasks[i].exposure)
                        for i in wanted
                    ],
                    cost[wanted],
                    estimate.dispersion,
                )
                for i, error in zip(wanted, errors, strict=True):
                    fits[i] = replace(fits[i], standard_error=error)

        if not samples:
            conditioning = None
        elif assess_with_fit:
            conditioning = [o.conditioning for o in outputs[: design.n_loci] if o.conditioning]
        else:
            conditioning = [assess(design.models[i], design.mask(i)) for i in range(design.n_loci)]

    fitted: list[tuple[SampleCounts, list[LocusFit]]] = [
        (sample, fits[index * design.n_loci : (index + 1) * design.n_loci])
        for index, sample in enumerate(samples)
    ]

    merged: dict[str, Any] = {
        "likelihood": likelihood,
        "solver_backend": "numba" if use_native else "scipy",
    }
    merged.update(dispersion_record)
    if likelihood == "legacy":
        merged["transform"] = transform
        if transform == "log":
            merged["log_offset"] = log_offset
    else:
        merged.update(penalty.describe())
        merged["use_bin_exposure"] = use_bin_exposure
    if inactive_transcripts:
        # Only identifiers in the design pin anything; a typo'd list pinned
        # nothing while the manifest still reported its full length.
        known = set(design.transcript_map["transcript_id"].to_list())
        unknown = len(set(inactive_transcripts) - known)
        merged["n_inactive_transcripts"] = len(set(inactive_transcripts)) - unknown
        if unknown:
            merged["n_inactive_transcripts_not_in_design"] = unknown
            warnings.warn(
                f"{unknown} of {len(set(inactive_transcripts))} inactive transcript(s) "
                "are not in the design and pin nothing",
                stacklevel=3,
            )
    if provenance:
        merged.update(provenance)
    return collect_results(
        design,
        fitted,
        provenance=merged,
        conditioning=conditioning,
    )


@dataclass(frozen=True)
class _FitOptions:
    """Everything a locus fit needs besides its own data. Picklable."""

    likelihood: str
    transform: Transform
    penalty: Penalty
    max_iterations: int
    min_unmasked_bins: int
    log_offset: float


@dataclass(frozen=True)
class _LocusTask:
    models: np.ndarray
    observed: np.ndarray
    inactive: np.ndarray | None
    prior: FitStatus
    exposure: Exposure | None
    #: The locus's design mask, set on exactly one task per locus: the one
    #: that also assesses the locus's conditioning.
    mask: np.ndarray | None = None


@dataclass(frozen=True)
class _TaskOutput:
    """A locus fit plus what the main process would otherwise compute serially."""

    fit: LocusFit
    conditioning: LocusConditioning | None
    dispersion_term: inference.DispersionTerm | None


@dataclass(frozen=True)
class _ErrorTask:
    models: np.ndarray
    abundance: np.ndarray
    exposure: Exposure | None


def _fit_task(task: _LocusTask, options: _FitOptions) -> _TaskOutput:
    fit: LocusFit
    fitted_mean: poisson.FittedMean | None = None
    if options.likelihood == "legacy":
        fit = fit_locus(
            task.models,
            task.observed,
            transform=options.transform,
            inactive=task.inactive,
            max_iterations=options.max_iterations,
            min_unmasked_bins=options.min_unmasked_bins,
            prior_status=task.prior,
            log_offset=options.log_offset,
        )
        if not is_failure(fit.status) and fit.fitted_total is None:
            estimate = nan_to_zero(fit.abundance)
            predicted = task.models @ estimate
            residual = task.observed - predicted
            fit = replace(
                fit,
                fitted_total=float(predicted.sum()),
                residual_sum_of_squares=float(residual @ residual),
            )
    else:
        fit, fitted_mean = poisson.fit_locus_with_mean(
            task.models,
            task.observed,
            exposure=task.exposure,
            penalty=options.penalty,
            inactive=task.inactive,
            max_iterations=options.max_iterations,
            min_unmasked_bins=options.min_unmasked_bins,
            prior_status=task.prior,
        )
    term = None
    if options.likelihood == "quasi_poisson" and not (
        is_failure(fit.status) or fit.status is FitStatus.ALL_ZERO
    ):
        # Failed loci have NaN abundance, and an all-zero locus carries no
        # residual information about overdispersion. The residuals are taken
        # at the exposure the locus was fitted under: at unit exposure they
        # measured the fit against the wrong mean, inflating phi ~c-fold for a
        # sample scale c and ~bin-length-fold with bin exposure (plan 14.6).
        term = inference.dispersion_term(
            task.models,
            task.observed,
            fit.abundance,
            exposure=task.exposure,
            pinned=task.inactive,
            # The fit's own mean and usable bins, when it has them: the same
            # arrays this would rebuild, since the fit used the same `inactive`.
            fitted=fitted_mean.floored if fitted_mean is not None else None,
            usable=fitted_mean.usable if fitted_mean is not None else None,
        )
    return _TaskOutput(
        fit=fit,
        conditioning=assess(task.models, task.mask) if task.mask is not None else None,
        dispersion_term=term,
    )


def _standard_error_task(task: _ErrorTask, dispersion: float) -> np.ndarray:
    return inference.standard_errors(
        task.models, task.abundance, exposure=task.exposure, dispersion=dispersion
    )


def _is_native_candidate(task: _LocusTask) -> bool:
    """Fast O(1) filter for tasks that can enter the compiled batch loop.

    All per-bin validation, ALL_ZERO short-circuiting, and unsupported-column
    checks happen inside the parallel Numba kernel with zero Python overhead;
    any invalid or stalled locus returns `STATUS_FALLBACK` / `STATUS_STALLED`
    and delegates to `_fit_task`.
    """
    if is_failure(task.prior):
        return False
    n_models = task.models.shape[1]
    return 1 <= n_models <= _MAX_NATIVE_MODELS


def _fit_native(
    packed: Any,
    n_loci: int,
    tasks: list[_LocusTask],
    native_indices: list[int],
    options: _FitOptions,
    *,
    n_jobs: int,
) -> tuple[list[LocusFit], dict[str, Any]]:
    """Fit eligible tasks in parallel Numba, and edge/fallback loci via `_fit_task`."""
    from .solvers import _native

    n_tasks = len(tasks)
    fits: list[LocusFit | None] = [None] * n_tasks
    terms: list[inference.DispersionTerm | None] = [None] * n_tasks
    native_set = set(native_indices)

    # Prior failures, zero-model loci, or k > _MAX_NATIVE_MODELS.
    for idx in range(n_tasks):
        if idx not in native_set:
            out = _fit_task(tasks[idx], options)
            fits[idx] = out.fit
            terms[idx] = out.dispersion_term

    native_lids = [i % n_loci for i in native_indices]
    if options.likelihood == "legacy":
        res = _native.solve_legacy_batch(
            packed,
            native_lids,
            [tasks[i].observed for i in native_indices],
            [tasks[i].inactive for i in native_indices],
            is_log=options.transform == "log",
            log_offset=options.log_offset,
            max_iterations=options.max_iterations,
            min_unmasked_bins=options.min_unmasked_bins,
            n_jobs=n_jobs,
        )
        a_off = res["a_off"]
        ab_all = res["abundance"]
        unsup_arr = res["n_unsupported"]
        st_arr = res["status"]
        obj_arr = res["objective"]
        gnorm_arr = res["gradient_norm"]
        iters_arr = res["iterations"]
        ftot_arr = res["fitted_total"]
        rss_arr = res["rss"]
        for batch_pos, task_idx in enumerate(native_indices):
            st = int(st_arr[batch_pos])
            if st == _native.STATUS_STALLED or st == _native.STATUS_FALLBACK:
                fits[task_idx] = _fit_task(tasks[task_idx], options).fit
                continue
            ab = ab_all[a_off[batch_pos] : a_off[batch_pos + 1]].copy()
            n_u = int(unsup_arr[batch_pos])
            if st == _native.STATUS_ALL_ZERO:
                msg = "no observed signal at locus"
                if n_u:
                    msg = f"{msg}; {n_u} model(s) with no unmasked bins not estimated (NaN)"
                fits[task_idx] = LocusFit(
                    abundance=ab,
                    status=FitStatus.ALL_ZERO,
                    objective=float(obj_arr[batch_pos]),
                    gradient_norm=0.0,
                    iterations=0,
                    converged=True,
                    message=msg,
                    fitted_total=0.0,
                    residual_sum_of_squares=0.0,
                )
                continue
            check_ab = ab[~np.isnan(ab)] if n_u else ab
            if not np.all(np.isfinite(check_ab)):
                fits[task_idx] = _short_circuit(
                    ab.size, FitStatus.INVALID_MEAN, "optimizer returned non-finite abundance"
                )
                continue
            converged = st == _native.STATUS_CONVERGED
            message = (
                "CONVERGENCE"
                if converged
                else "STOP: TOTAL NO. of ITERATIONS or FUNCTION EVALUATIONS EXCEEDS LIMIT"
            )
            if n_u:
                message = f"{message}; {n_u} model(s) with no unmasked bins not estimated (NaN)"
            fits[task_idx] = LocusFit(
                abundance=ab,
                status=FitStatus.OK if converged else FitStatus.NONCONVERGED,
                objective=float(obj_arr[batch_pos]),
                gradient_norm=float(gnorm_arr[batch_pos]),
                iterations=int(iters_arr[batch_pos]),
                converged=converged,
                message=message,
                failure_reason=None if converged else message,
                fitted_total=float(ftot_arr[batch_pos]),
                residual_sum_of_squares=float(rss_arr[batch_pos]),
            )
        return [f for f in fits if f is not None], {}

    need_disp = options.likelihood == "quasi_poisson"
    exposures = [tasks[i].exposure or Exposure() for i in native_indices]
    res = _native.solve_poisson_batch(
        packed,
        native_lids,
        [tasks[i].observed for i in native_indices],
        [tasks[i].inactive for i in native_indices],
        [e.sample_scale for e in exposures],
        [e.bin_exposure for e in exposures],
        [e.background for e in exposures],
        lambda1=options.penalty.effective_l1,
        lambda2=options.penalty.effective_l2,
        max_iterations=options.max_iterations,
        min_unmasked_bins=options.min_unmasked_bins,
        need_dispersion=need_disp,
        n_jobs=n_jobs,
    )
    a_off = res["a_off"]
    ab_all = res["abundance"]
    unsup_arr = res["n_unsupported"]
    st_arr = res["status"]
    obj_arr = res["objective"]
    gnorm_arr = res["gradient_norm"]
    iters_arr = res["iterations"]
    ftot_arr = res["fitted_total"]
    rss_arr = res["rss"]
    pen_arr = res["penalty_value"]
    chisq_arr = res["chi_squared"]
    nu_arr = res["n_usable"]
    np_arr = res["n_parameters"]

    # Collect per-task abundances and metadata first so we compute standard
    # errors before constructing frozen `LocusFit` objects (avoiding 10k+
    # `dataclasses.replace` copies).
    native_ab: list[np.ndarray | None] = [None] * len(native_indices)
    native_failed = np.zeros(len(native_indices), dtype=np.bool_)
    fallback_pos: list[int] = []

    for batch_pos, task_idx in enumerate(native_indices):
        st = int(st_arr[batch_pos])
        if st == _native.STATUS_STALLED or st == _native.STATUS_FALLBACK:
            out = _fit_task(tasks[task_idx], options)
            fits[task_idx] = out.fit
            terms[task_idx] = out.dispersion_term
            fallback_pos.append(batch_pos)
            continue
        ab = ab_all[a_off[batch_pos] : a_off[batch_pos + 1]].copy()
        n_u = int(unsup_arr[batch_pos])
        check_ab = ab[~np.isnan(ab)] if n_u else ab
        if st == _native.STATUS_INVALID_MEAN or not np.all(np.isfinite(check_ab)):
            fits[task_idx] = _short_circuit(
                ab.size,
                FitStatus.INVALID_MEAN,
                "fitted mean vanished in a bin with nonzero counts",
            )
            native_failed[batch_pos] = True
            continue
        native_ab[batch_pos] = ab
        if need_disp and st == _native.STATUS_CONVERGED and int(nu_arr[batch_pos]) > 0:
            terms[task_idx] = inference.DispersionTerm(
                chi_squared=float(chisq_arr[batch_pos]),
                n_bins=int(nu_arr[batch_pos]),
                n_parameters=int(np_arr[batch_pos]),
            )

    estimate = (
        inference.POISSON_DISPERSION
        if options.likelihood == "poisson"
        else inference.pool_dispersion(terms)
    )
    dispersion_record = dict(estimate.describe())
    if options.likelihood == "poisson":
        dispersion_record["dispersion_method"] = "poisson_assumed"

    # Compute standard errors in one parallel batch reusing `packed`.
    # Only non-failure statuses (OK and ALL_ZERO) receive standard errors.
    se_task_ids: list[int] = []
    se_lids: list[int] = []
    se_abs: list[np.ndarray] = []
    se_scales: list[float] = []
    se_bes: list[np.ndarray | None] = []
    se_bgs: list[np.ndarray | None] = []
    native_se_slot: dict[int, int] = {}

    for batch_pos, task_idx in enumerate(native_indices):
        ab_opt = native_ab[batch_pos]
        st = int(st_arr[batch_pos])
        if ab_opt is not None and (st == _native.STATUS_CONVERGED or st == _native.STATUS_ALL_ZERO):
            native_se_slot[batch_pos] = len(se_task_ids)
            se_task_ids.append(task_idx)
            se_lids.append(task_idx % n_loci)
            se_abs.append(ab_opt)
            exp_i = exposures[batch_pos]
            se_scales.append(exp_i.sample_scale)
            se_bes.append(exp_i.bin_exposure)
            se_bgs.append(exp_i.background)

    fallback_se_tasks: list[int] = []
    for idx in range(n_tasks):
        f_existing = fits[idx]
        if f_existing is not None and not is_failure(f_existing.status):
            fallback_se_tasks.append(idx)
            se_task_ids.append(idx)
            se_lids.append(idx % n_loci)
            se_abs.append(f_existing.abundance)
            exp_i = tasks[idx].exposure or Exposure()
            se_scales.append(exp_i.sample_scale)
            se_bes.append(exp_i.bin_exposure)
            se_bgs.append(exp_i.background)

    all_errors = _native.standard_errors_batch(
        packed,
        se_lids,
        se_abs,
        se_scales,
        se_bes,
        se_bgs,
        dispersion=estimate.dispersion,
        n_jobs=n_jobs,
    )

    n_native_se = len(native_se_slot)
    for offset, task_idx in enumerate(fallback_se_tasks):
        f_existing = fits[task_idx]
        assert f_existing is not None
        fits[task_idx] = replace(f_existing, standard_error=all_errors[n_native_se + offset])

    for batch_pos, task_idx in enumerate(native_indices):
        ab_opt = native_ab[batch_pos]
        if ab_opt is None:
            continue
        se_slot = native_se_slot.get(batch_pos)
        se_arr = all_errors[se_slot] if se_slot is not None else None
        st = int(st_arr[batch_pos])
        n_u = int(unsup_arr[batch_pos])
        if st == _native.STATUS_ALL_ZERO:
            msg = "no observed counts at locus"
            if n_u:
                msg = f"{msg}; {n_u} model(s) with no unmasked bins not estimated (NaN)"
            fits[task_idx] = LocusFit(
                abundance=ab_opt,
                status=FitStatus.ALL_ZERO,
                objective=float(obj_arr[batch_pos]),
                gradient_norm=0.0,
                iterations=0,
                converged=True,
                message=msg,
                standard_error=se_arr,
                fitted_total=float(ftot_arr[batch_pos]),
                residual_sum_of_squares=float(rss_arr[batch_pos]),
                penalty_value=0.0,
            )
            continue
        converged = st == _native.STATUS_CONVERGED
        message = (
            "CONVERGENCE"
            if converged
            else "STOP: TOTAL NO. of ITERATIONS or FUNCTION EVALUATIONS EXCEEDS LIMIT"
        )
        if n_u:
            message = f"{message}; {n_u} model(s) with no unmasked bins not estimated (NaN)"
        fits[task_idx] = LocusFit(
            abundance=ab_opt,
            status=FitStatus.OK if converged else FitStatus.NONCONVERGED,
            objective=float(obj_arr[batch_pos]),
            gradient_norm=float(gnorm_arr[batch_pos]),
            iterations=int(iters_arr[batch_pos]),
            converged=converged,
            message=message,
            failure_reason=None if converged else message,
            standard_error=se_arr,
            fitted_total=float(ftot_arr[batch_pos]),
            residual_sum_of_squares=float(rss_arr[batch_pos]),
            penalty_value=float(pen_arr[batch_pos]),
        )

    return [f for f in fits if f is not None], dispersion_record


def _run_chunk(
    items: list[Any], function: Callable[..., Any], args: tuple[Any, ...], blas_threads: int | None
) -> list[Any]:
    """Worker entry point: run a chunk of items under the same BLAS limit."""
    if blas_threads is None:
        return [function(item, *args) for item in items]
    with threadpool_limits(limits=blas_threads, user_api="blas"):
        return [function(item, *args) for item in items]


#: Chunks per worker. More than one lets fast workers take up the slack of
#: slow ones (a few loci with thousands of bins and dozens of models dominate
#: the cost); many more would spend the time pickling instead.
_CHUNKS_PER_WORKER = 8


class _Workers:
    """Per-locus work, in this process or in one pool shared by every pass.

    The pool starts on the first `map` that needs it and lives until the
    ``with`` block ends, so the standard-error pass reuses the fitting workers
    instead of starting new ones. Each item is sent to exactly one worker, once
    per pass; the design is never copied whole.
    """

    def __init__(self, *, n_jobs: int, blas_threads: int | None) -> None:
        self.n_jobs = n_jobs
        self.blas_threads = blas_threads
        self._pool: ProcessPoolExecutor | None = None

    def __enter__(self) -> _Workers:
        return self

    def __exit__(self, *exc_info: object) -> None:
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None

    def map(
        self, function: Callable[..., Any], items: list[Any], cost: np.ndarray, *args: Any
    ) -> list[Any]:
        """``[function(item, *args) for item in items]``, in order.

        Chunks are contiguous runs of items balanced by `cost`, an estimate of
        each item's work (bins x models^2).
        """
        if self.n_jobs == 1 or len(items) < 2:
            return [function(item, *args) for item in items]
        n_chunks = min(len(items), self.n_jobs * _CHUNKS_PER_WORKER)
        edges = np.searchsorted(np.cumsum(cost), np.linspace(0, cost.sum(), n_chunks + 1)[1:-1])
        bounds = [0, *sorted(set(int(e) + 1 for e in edges)), len(items)]
        chunks = [items[a:b] for a, b in zip(bounds[:-1], bounds[1:], strict=True) if b > a]
        with warnings.catch_warnings():
            # Python 3.12+ warns before any fork in a process with more than
            # one OS thread, and NumPy's OpenBLAS starts idle worker threads at
            # import, so it would fire on every call. `_start_context` only
            # forks when no other *Python* thread exists; the native pools left
            # are OpenBLAS's, which reinitializes itself in the child via
            # pthread_atfork, and the workers never call numba or figwig.
            warnings.filterwarnings(
                "ignore",
                message=r".*use of fork\(\) may lead to deadlocks",
                category=DeprecationWarning,
            )
            if self._pool is None:
                self._pool = ProcessPoolExecutor(
                    max_workers=self.n_jobs, mp_context=_start_context()
                )
            parts = self._pool.map(
                _run_chunk, chunks, repeat(function), repeat(args), repeat(self.blas_threads)
            )
            return [result for part in parts for result in part]


def _start_context() -> mp.context.BaseContext:
    """How to start fitting workers.

    `fork` when it is safe, because it is the only method that doesn't
    re-import the caller's ``__main__``: with `forkserver` or `spawn`, a script
    calling ``fit(n_jobs=4)`` without an ``if __name__ == "__main__":`` guard
    crashes as soon as the pool starts. Forking while another thread is mid-work
    can deadlock the child (Python 3.14 stopped defaulting to it for that
    reason), so it is used only when every other Python thread is a
    `concurrent.futures` pool worker. In practice those are figwig's: it keeps
    a shared reader pool between reads, so any session that counted before
    fitting still has it. Its workers are idle once `count` returns, the
    fitting workers never call figwig, and figwig rebuilds its pool in a new
    process (it is keyed by PID). Otherwise `forkserver` (or `spawn`), and the
    caller needs the guard. The `dienr fit` command never loads figwig at all.
    """
    methods = mp.get_all_start_methods()
    others = [t for t in threading.enumerate() if t is not threading.current_thread()]
    if "fork" in methods and all(t.name.startswith("ThreadPoolExecutor-") for t in others):
        return mp.get_context("fork")
    return mp.get_context("forkserver" if "forkserver" in methods else "spawn")


def _sample_exposure(
    design: Design, sample: SampleCounts, locus_id: int, use_bin_exposure: bool
) -> Exposure:
    """The exposure a given locus of a given sample was fitted under."""
    return Exposure(
        sample_scale=sample.exposure,
        bin_exposure=design.bin_lengths[locus_id] if use_bin_exposure else None,
    )


def _pinned_models(
    design: Design, inactive_transcripts: set[str] | None
) -> list[np.ndarray | None]:
    """Per-locus boolean arrays marking models to pin at zero.

    A model is pinned only when every transcript in its equivalence class is
    inactive. Pinning a model because one of several transcripts is inactive
    would suppress signal that another member explains.
    """
    if not inactive_transcripts:
        return [None] * design.n_loci

    flagged = design.transcript_map.with_columns(
        _inactive=pl.col("transcript_id").is_in(list(inactive_transcripts))
    )
    per_model = flagged.group_by("locus_id", "model_index").agg(
        all_inactive=pl.col("_inactive").all()
    )

    pinned: list[np.ndarray | None] = [
        np.zeros(design.models[i].shape[1], dtype=bool) for i in range(design.n_loci)
    ]
    for row in per_model.iter_rows(named=True):
        if row["all_inactive"]:
            pinned[row["locus_id"]][row["model_index"]] = True
    return pinned


def status_report(result: FitResult) -> pl.DataFrame:
    """Status tally as a table, for logging or a CLI summary."""
    summary = result.summary
    return pl.DataFrame(
        {
            "status": list(summary.by_status),
            "n": [summary.by_status[k] for k in summary.by_status],
        }
    ).sort("n", descending=True)


def all_statuses_accounted_for(result: FitResult) -> bool:
    """True when every QC row carries a recognized status.

    A guard against a status string leaking into the output that
    `FitStatus` does not define.
    """
    known = {str(s) for s in FitStatus}
    return set(result.locus_qc["solver_status"].unique().to_list()) <= known
