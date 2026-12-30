"""Numba-compiled native batch solvers, conditioning, and standard errors.

This module is **imported lazily** from `dienr.pipeline` so `import dienr`,
`dienr build-design`, and small `dienr fit` runs never pay the `numba` /
`llvmlite` import cost (plan 14.5).

Why this exists alongside `solvers/_lbfgsb.py`:
    After removing pure-Python scaffolding, multi-model L-BFGS-B in Python
    spends >60% of wall time in per-iteration NumPy dispatch and
    Python<->Fortran `setulb` callbacks, rather than arithmetic. Putting a
    self-contained Bertsekas two-metric Projected Newton loop — plus closed-form
    single-model paths, row-run-compressed conditioning (`assess_batch`), and
    Fisher standard errors (`standard_errors_batch`) — inside
    `@njit(parallel=True, cache=True)`:

    - eliminates all Python callbacks per iteration, all `ProcessPoolExecutor`
      fork/pickling overhead, and all GIL contention across cores;
    - pairs naturally with O(n_bins) row-run compression on piecewise-constant
      designs (shrinking 50-9,000 bins down to <= 2*k distinct runs), avoiding
      the large-matrix BLAS regression documented in plan 14.3;
    - converges quadratically in ~5-12 iterations using exact (or Fisher-
      regularized / PSD-clamped) Hessians on the small k <= 64 model spaces.

Any locus that stalls or exceeds the native dimension cap falls back cleanly
to the SciPy L-BFGS-B path in `pipeline.py`, guaranteeing zero regressions.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numba as nb
import numpy as np

from ._glm import MU_FLOOR
from .inference import BOUNDARY_RELATIVE_TOLERANCE, MAX_INFORMATION_CONDITION
from .legacy import _FREE_UPPER
from .poisson import MU_FLOOR_CHECK

#: Maximum model count routed to the dense O(k^3) Cholesky Projected Newton loop.
#: Real genomes top out around ~32 models per locus; larger exotic loci fall back
#: to L-BFGS-B.
MAX_NATIVE_MODELS = 64

#: Outcome status codes returned per locus by the compiled batch kernels.
STATUS_CONVERGED = 0
STATUS_MAXITER = 1
STATUS_STALLED = 2
STATUS_INVALID_MEAN = 3
STATUS_ALL_ZERO = 4
STATUS_FALLBACK = 5


@dataclass(frozen=True)
class PackedDesign:
    """Design matrices and masks packed into flat contiguous arrays once per `fit`.

    Shared across fitting, conditioning (`assess_batch`), and standard-error
    computation (`standard_errors_batch`) so multi-sample runs never copy `M`
    per sample or per pass.
    """

    M_flat: np.ndarray
    m_off: np.ndarray
    n_bins: np.ndarray
    n_models: np.ndarray
    mask_flat: np.ndarray
    mask_off: np.ndarray


def pack_design(
    models_list: Sequence[np.ndarray],
    masks_list: Sequence[np.ndarray] | None = None,
) -> PackedDesign:
    """Pack per-locus design matrices (and optional masks) into contiguous buffers."""
    n = len(models_list)
    n_bins_arr = np.array([m.shape[0] for m in models_list], dtype=np.int64)
    n_models_arr = np.array([m.shape[1] for m in models_list], dtype=np.int64)
    m_off = np.zeros(n + 1, dtype=np.int64)
    mask_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(n_bins_arr * n_models_arr, out=m_off[1:])
    np.cumsum(n_bins_arr, out=mask_off[1:])
    M_flat = (
        np.concatenate([np.ascontiguousarray(m, dtype=np.float64).ravel() for m in models_list])
        if n
        else np.empty(0, dtype=np.float64)
    )
    if masks_list is not None and n:
        mask_flat = np.concatenate([np.ascontiguousarray(mk, dtype=np.bool_) for mk in masks_list])
    else:
        mask_flat = np.empty(0, dtype=np.bool_)
    return PackedDesign(
        M_flat=M_flat,
        m_off=m_off,
        n_bins=n_bins_arr,
        n_models=n_models_arr,
        mask_flat=mask_flat,
        mask_off=mask_off,
    )


@contextmanager
def _numba_threads(n_jobs: int) -> Iterator[None]:
    """Temporarily set Numba's thread count, clamped to the configured maximum."""
    prev = nb.get_num_threads()
    max_thr = int(getattr(nb.config, "NUMBA_NUM_THREADS", 1))
    target = max(1, min(int(n_jobs), max_thr))
    if target != prev:
        nb.set_num_threads(target)
    try:
        yield
    finally:
        if target != prev:
            nb.set_num_threads(prev)


@nb.njit(cache=True)
def _cholesky_solve_damped(
    H: np.ndarray, g: np.ndarray, free_idx: np.ndarray, m: int, out_d: np.ndarray
) -> bool:
    """Solve ``(H_FF + tau * I) d = g_F`` via Cholesky with adaptive LM damping."""
    A = np.empty((m, m), dtype=np.float64)
    b = np.empty(m, dtype=np.float64)
    L = np.empty((m, m), dtype=np.float64)
    max_diag = 0.0
    for i in range(m):
        fi = free_idx[i]
        b[i] = g[fi]
        for j in range(i + 1):
            fj = free_idx[j]
            v = H[fi, fj]
            A[i, j] = v
            A[j, i] = v
        if A[i, i] > max_diag:
            max_diag = A[i, i]

    tau = 0.0
    base_tau = max(1e-10 * max_diag, 1e-12)
    solved = False
    for attempt in range(16):
        ok = True
        for i in range(m):
            for j in range(i + 1):
                s = A[i, j]
                if i == j:
                    s += tau
                for r in range(j):
                    s -= L[i, r] * L[j, r]
                if i == j:
                    if s <= 1e-30:
                        ok = False
                        break
                    L[i, j] = np.sqrt(s)
                else:
                    L[i, j] = s / L[j, j]
            if not ok:
                break
        if ok:
            solved = True
            break
        tau = base_tau if attempt == 0 else tau * 10.0

    if not solved:
        return False

    y = np.empty(m, dtype=np.float64)
    for i in range(m):
        s = b[i]
        for j in range(i):
            s -= L[i, j] * y[j]
        y[i] = s / L[i, i]

    for i in range(m - 1, -1, -1):
        s = y[i]
        for j in range(i + 1, m):
            s -= L[j, i] * out_d[j]
        out_d[i] = s / L[i, i]
    return True


@nb.njit(cache=True)
def _find_unsupported(M: np.ndarray) -> tuple[np.ndarray, int]:
    """Boolean mask of all-zero columns in ``M``, plus their count."""
    n_bins, k = M.shape
    unsup = np.empty(k, dtype=np.bool_)
    n_unsup = 0
    for j in range(k):
        has_nz = False
        for b in range(n_bins):
            if M[b, j] != 0.0:
                has_nz = True
                break
        unsup[j] = not has_nz
        if not has_nz:
            n_unsup += 1
    return unsup, n_unsup


# ---------------------------------------------------------------------------
# Legacy log least squares
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def _compress_legacy_log(
    M: np.ndarray, y: np.ndarray, fixed: np.ndarray, eps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Row-run compress ``(M, y)`` for legacy log using Welford within-run SS."""
    n_bins, k = M.shape
    log_eps = np.log(eps)
    U = np.empty((n_bins, k), dtype=np.float64)
    w = np.empty(n_bins, dtype=np.float64)
    z_mean = np.empty(n_bins, dtype=np.float64)

    n_runs = 0
    c_const = 0.0
    b = 0
    while b < n_bins:
        nonzero = False
        for j in range(k):
            if not fixed[j] and M[b, j] != 0.0:
                nonzero = True
                break
        if not nonzero:
            diff = np.log(y[b] + eps) - log_eps
            c_const += diff * diff
            b += 1
            continue

        for j in range(k):
            U[n_runs, j] = 0.0 if fixed[j] else M[b, j]
        cnt = 1.0
        mean = np.log(y[b] + eps)
        m2 = 0.0
        b += 1
        while b < n_bins:
            same = True
            for j in range(k):
                val_j = 0.0 if fixed[j] else M[b, j]
                if val_j != U[n_runs, j]:
                    same = False
                    break
            if not same:
                break
            z = np.log(y[b] + eps)
            cnt += 1.0
            delta = z - mean
            mean += delta / cnt
            m2 += delta * (z - mean)
            b += 1
        w[n_runs] = cnt
        z_mean[n_runs] = mean
        c_const += m2
        n_runs += 1

    return U[:n_runs], w[:n_runs], z_mean[:n_runs], c_const


@nb.njit(cache=True)
def _eval_legacy_log_val(
    U: np.ndarray, w: np.ndarray, z_mean: np.ndarray, c_const: float, eps: float, a: np.ndarray
) -> float:
    n_runs, k = U.shape
    val = c_const
    for r in range(n_runs):
        pred = 0.0
        for j in range(k):
            pred += U[r, j] * a[j]
        diff = z_mean[r] - np.log(pred + eps)
        val += w[r] * diff * diff
    return val


@nb.njit(cache=True)
def _eval_legacy_log_vgh(
    U: np.ndarray,
    w: np.ndarray,
    z_mean: np.ndarray,
    c_const: float,
    eps: float,
    a: np.ndarray,
    g: np.ndarray,
    H: np.ndarray,
) -> float:
    n_runs, k = U.shape
    for j in range(k):
        g[j] = 0.0
        for l_idx in range(j + 1):
            H[j, l_idx] = 0.0

    val = c_const
    for r in range(n_runs):
        pred = 0.0
        for j in range(k):
            pred += U[r, j] * a[j]
        denom = pred + eps
        inv_d = 1.0 / denom
        diff = z_mean[r] - np.log(denom)
        wr = w[r]
        val += wr * diff * diff
        g_coeff = -2.0 * wr * diff * inv_d
        curv = 1.0 + diff
        if curv < 0.1:
            curv = 0.1
        h_coeff = 2.0 * wr * curv * inv_d * inv_d
        for j in range(k):
            uj = U[r, j]
            if uj != 0.0:
                g[j] += g_coeff * uj
                hc_uj = h_coeff * uj
                for l_idx in range(j + 1):
                    ul = U[r, l_idx]
                    if ul != 0.0:
                        H[j, l_idx] += hc_uj * ul

    for j in range(k):
        for l_idx in range(j):
            H[l_idx, j] = H[j, l_idx]
    return val


@nb.njit(cache=True)
def _solve_legacy_log_one(
    M: np.ndarray,
    y: np.ndarray,
    pinned: np.ndarray,
    eps: float,
    maxiter: int,
    min_unmasked_bins: int,
) -> tuple[np.ndarray, float, float, int, int, float, float, int]:
    n_bins, k = M.shape
    unsup, n_unsup = _find_unsupported(M)
    if n_unsup == k or eps <= 0.0:
        return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup

    all_zero = True
    n_sup_bins = 0
    for b in range(n_bins):
        yb = y[b]
        if not np.isfinite(yb) or yb + eps <= 0.0:
            return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup
        if yb != 0.0:
            all_zero = False
        for j in range(k):
            if M[b, j] != 0.0:
                n_sup_bins += 1
                break

    min_req = min_unmasked_bins if min_unmasked_bins > 1 else 1
    if n_sup_bins < min_req:
        return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup

    if all_zero:
        a_zero = np.zeros(k, dtype=np.float64)
        for j in range(k):
            if unsup[j]:
                a_zero[j] = np.nan
        return a_zero, 0.0, 0.0, 0, STATUS_ALL_ZERO, 0.0, 0.0, n_unsup

    fixed = np.empty(k, dtype=np.bool_)
    n_free = 0
    sole_free = -1
    for j in range(k):
        f = pinned[j] or unsup[j]
        fixed[j] = f
        if not f:
            n_free += 1
            sole_free = j
    if n_free == 0:
        return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup

    # Single active supported model: check constant-weight closed form.
    if n_free == 1:
        c = 0.0
        const_c = True
        cnt = 0
        z_sum = 0.0
        for b in range(n_bins):
            mb = M[b, sole_free]
            if mb != 0.0:
                if cnt == 0:
                    c = mb
                    if c <= 0.0:
                        const_c = False
                        break
                elif mb != c:
                    const_c = False
                    break
                cnt += 1
                z_sum += np.log(y[b] + eps)
        if const_c and cnt > 0:
            est_val = (np.exp(z_sum / cnt) - eps) / c
            if est_val < 0.0:
                est_val = 0.0
            if np.isfinite(est_val) and est_val <= _FREE_UPPER:
                pred_s = c * est_val + eps
                log_ps = np.log(pred_s)
                log_eps = np.log(eps)
                obj = 0.0
                diff_sum = 0.0
                ftot = 0.0
                rss = 0.0
                for b in range(n_bins):
                    mb = M[b, sole_free]
                    zb = np.log(y[b] + eps)
                    if mb != 0.0:
                        df = zb - log_ps
                        obj += df * df
                        diff_sum += df
                        p = mb * est_val
                    else:
                        df = zb - log_eps
                        obj += df * df
                        p = 0.0
                    ftot += p
                    r_b = y[b] - p
                    rss += r_b * r_b
                gnorm = abs(-2.0 * c * diff_sum / pred_s)
                a = np.zeros(k, dtype=np.float64)
                for j in range(k):
                    if unsup[j]:
                        a[j] = np.nan
                a[sole_free] = est_val
                return a, obj, gnorm, 1, STATUS_CONVERGED, ftot, rss, n_unsup

    U, w, z_mean, c_const = _compress_legacy_log(M, y, fixed, eps)
    a = np.zeros(k, dtype=np.float64)
    g = np.empty(k, dtype=np.float64)
    H = np.empty((k, k), dtype=np.float64)
    d = np.empty(k, dtype=np.float64)
    d_free = np.empty(k, dtype=np.float64)
    free_idx = np.empty(k, dtype=np.int64)
    a_trial = np.empty(k, dtype=np.float64)

    gtol = 1e-8
    ftol = 1e-13
    status = STATUS_MAXITER
    iters = 0
    stall_count = 0
    val = _eval_legacy_log_vgh(U, w, z_mean, c_const, eps, a, g, H)

    for it in range(maxiter):
        pg_inf = 0.0
        pg_l2_sq = 0.0
        for j in range(k):
            if fixed[j]:
                continue
            gj = g[j]
            p = a[j] - gj
            if p < 0.0:
                p = 0.0
            elif p > _FREE_UPPER:
                p = _FREE_UPPER
            diff_p = a[j] - p
            pg_l2_sq += diff_p * diff_p
            if (a[j] <= 0.0 and gj > 0.0) or (a[j] >= _FREE_UPPER and gj < 0.0):
                continue
            ag = abs(gj)
            if ag > pg_inf:
                pg_inf = ag

        if pg_inf <= gtol:
            status = STATUS_CONVERGED
            iters = it
            break

        eps_act = np.sqrt(pg_l2_sq)
        if eps_act > 1e-6:
            eps_act = 1e-6

        m_free = 0
        for j in range(k):
            if fixed[j]:
                d[j] = 0.0
                continue
            gj = g[j]
            if (a[j] <= eps_act and gj > 0.0) or (a[j] >= _FREE_UPPER - eps_act and gj < 0.0):
                diag_j = H[j, j]
                d[j] = gj / (diag_j if diag_j > 1.0 else 1.0)
            else:
                free_idx[m_free] = j
                m_free += 1

        if m_free > 0:
            ok = _cholesky_solve_damped(H, g, free_idx, m_free, d_free)
            dot_gd = 0.0
            if ok:
                for i in range(m_free):
                    dot_gd += g[free_idx[i]] * d_free[i]
            if ok and dot_gd > 0.0:
                for i in range(m_free):
                    d[free_idx[i]] = d_free[i]
            else:
                for i in range(m_free):
                    fi = free_idx[i]
                    diag_j = H[fi, fi]
                    d[fi] = g[fi] / (diag_j if diag_j > 1.0 else 1.0)

        accepted = False
        new_val = val
        for mode in range(2):
            if mode == 1:
                for j in range(k):
                    if fixed[j]:
                        d[j] = 0.0
                    else:
                        diag_j = H[j, j]
                        d[j] = g[j] / (diag_j if diag_j > 1.0 else 1.0)
            alpha = 1.0
            for _ in range(45):
                slope = 0.0
                for j in range(k):
                    if fixed[j]:
                        a_trial[j] = 0.0
                        continue
                    cand = a[j] - alpha * d[j]
                    if cand < 0.0:
                        cand = 0.0
                    elif cand > _FREE_UPPER:
                        cand = _FREE_UPPER
                    a_trial[j] = cand
                    slope += g[j] * (a[j] - cand)
                new_val = _eval_legacy_log_val(U, w, z_mean, c_const, eps, a_trial)
                if new_val <= val - 1e-4 * slope or (new_val <= val and slope <= 1e-15):
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break

        if not accepted:
            status = STATUS_CONVERGED if pg_inf <= 1e-4 else STATUS_STALLED
            iters = it + 1
            break

        max_step = 0.0
        max_a = 1.0
        for j in range(k):
            st = abs(a_trial[j] - a[j])
            if st > max_step:
                max_step = st
            a[j] = a_trial[j]
            if a[j] > max_a:
                max_a = a[j]

        rel_dec = abs(val - new_val) / max(1.0, abs(val))
        val = _eval_legacy_log_vgh(U, w, z_mean, c_const, eps, a, g, H)
        iters = it + 1
        if rel_dec <= ftol and max_step <= 1e-9 * max_a:
            if pg_inf <= 1e-4:
                status = STATUS_CONVERGED
                break
            stall_count += 1
            if stall_count >= 5:
                status = STATUS_STALLED
                break
        else:
            stall_count = 0

    gnorm = 0.0
    for j in range(k):
        if not fixed[j]:
            ag = abs(g[j])
            if ag > gnorm:
                gnorm = ag

    fitted_total = 0.0
    rss = 0.0
    for b in range(n_bins):
        pred = 0.0
        for j in range(k):
            if not fixed[j]:
                pred += M[b, j] * a[j]
        fitted_total += pred
        diff = y[b] - pred
        rss += diff * diff

    for j in range(k):
        if unsup[j]:
            a[j] = np.nan

    return a, val, gnorm, iters, status, fitted_total, rss, n_unsup


# ---------------------------------------------------------------------------
# Legacy identity least squares (NNLS via Projected Newton on the k x k Gram)
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def _solve_legacy_identity_one(
    M: np.ndarray,
    y: np.ndarray,
    pinned: np.ndarray,
    maxiter: int,
    min_unmasked_bins: int,
) -> tuple[np.ndarray, float, float, int, int, float, float, int]:
    n_bins, k = M.shape
    unsup, n_unsup = _find_unsupported(M)
    if n_unsup == k:
        return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup

    all_zero = True
    n_sup_bins = 0
    for b in range(n_bins):
        yb = y[b]
        if not np.isfinite(yb):
            return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup
        if yb != 0.0:
            all_zero = False
        for j in range(k):
            if M[b, j] != 0.0:
                n_sup_bins += 1
                break

    min_req = min_unmasked_bins if min_unmasked_bins > 1 else 1
    if n_sup_bins < min_req:
        return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup

    if all_zero:
        a_zero = np.zeros(k, dtype=np.float64)
        for j in range(k):
            if unsup[j]:
                a_zero[j] = np.nan
        return a_zero, 0.0, 0.0, 0, STATUS_ALL_ZERO, 0.0, 0.0, n_unsup

    fixed = np.empty(k, dtype=np.bool_)
    n_free = 0
    sole_free = -1
    for j in range(k):
        f = pinned[j] or unsup[j]
        fixed[j] = f
        if not f:
            n_free += 1
            sole_free = j
    if n_free == 0:
        return np.empty(k, dtype=np.float64), 0.0, 0.0, 0, STATUS_FALLBACK, 0.0, 0.0, n_unsup

    # Single active supported model: exact closed form max(0, m.y / m.m).
    if n_free == 1:
        num = 0.0
        den = 0.0
        for b in range(n_bins):
            mb = M[b, sole_free]
            if mb != 0.0:
                num += mb * y[b]
                den += mb * mb
        est_val = num / den if num > 0.0 else 0.0
        ftot = 0.0
        rss = 0.0
        grad_s = 0.0
        for b in range(n_bins):
            mb = M[b, sole_free]
            p = mb * est_val
            ftot += p
            r_b = y[b] - p
            rss += r_b * r_b
            grad_s += mb * r_b
        a = np.zeros(k, dtype=np.float64)
        for j in range(k):
            if unsup[j]:
                a[j] = np.nan
        a[sole_free] = est_val
        return a, rss, abs(-2.0 * grad_s), 1, STATUS_CONVERGED, ftot, rss, n_unsup

    G = np.zeros((k, k), dtype=np.float64)
    b_vec = np.zeros(k, dtype=np.float64)
    yy = 0.0
    for b in range(n_bins):
        yb = y[b]
        yy += yb * yb
        for j in range(k):
            if fixed[j]:
                continue
            mj = M[b, j]
            if mj != 0.0:
                b_vec[j] += mj * yb
                for l_idx in range(j + 1):
                    if not fixed[l_idx]:
                        ml = M[b, l_idx]
                        if ml != 0.0:
                            G[j, l_idx] += mj * ml
    H = np.empty((k, k), dtype=np.float64)
    for j in range(k):
        for l_idx in range(j + 1):
            v = 2.0 * G[j, l_idx]
            H[j, l_idx] = v
            H[l_idx, j] = v
            G[l_idx, j] = G[j, l_idx]

    a = np.zeros(k, dtype=np.float64)
    g = np.empty(k, dtype=np.float64)
    d = np.empty(k, dtype=np.float64)
    d_free = np.empty(k, dtype=np.float64)
    free_idx = np.empty(k, dtype=np.int64)
    a_trial = np.empty(k, dtype=np.float64)

    def eval_val(x: np.ndarray) -> float:
        q = yy
        for j in range(k):
            xj = x[j]
            if xj != 0.0:
                q -= 2.0 * b_vec[j] * xj
                s = 0.0
                for l_idx in range(k):
                    s += G[j, l_idx] * x[l_idx]
                q += xj * s
        return q if q > 0.0 else 0.0

    def eval_grad(x: np.ndarray, out_g: np.ndarray) -> None:
        for j in range(k):
            if fixed[j]:
                out_g[j] = 0.0
                continue
            s = -b_vec[j]
            for l_idx in range(k):
                s += G[j, l_idx] * x[l_idx]
            out_g[j] = 2.0 * s

    gtol = 1e-8
    ftol = 1e-13
    status = STATUS_MAXITER
    iters = 0
    stall_count = 0
    val = eval_val(a)
    eval_grad(a, g)

    for it in range(maxiter):
        pg_inf = 0.0
        pg_l2_sq = 0.0
        for j in range(k):
            if fixed[j]:
                continue
            gj = g[j]
            p = a[j] - gj
            if p < 0.0:
                p = 0.0
            elif p > _FREE_UPPER:
                p = _FREE_UPPER
            diff_p = a[j] - p
            pg_l2_sq += diff_p * diff_p
            if (a[j] <= 0.0 and gj > 0.0) or (a[j] >= _FREE_UPPER and gj < 0.0):
                continue
            ag = abs(gj)
            if ag > pg_inf:
                pg_inf = ag

        if pg_inf <= gtol:
            status = STATUS_CONVERGED
            iters = it
            break

        eps_act = np.sqrt(pg_l2_sq)
        if eps_act > 1e-6:
            eps_act = 1e-6

        m_free = 0
        for j in range(k):
            if fixed[j]:
                d[j] = 0.0
                continue
            gj = g[j]
            if (a[j] <= eps_act and gj > 0.0) or (a[j] >= _FREE_UPPER - eps_act and gj < 0.0):
                diag_j = H[j, j]
                d[j] = gj / (diag_j if diag_j > 1.0 else 1.0)
            else:
                free_idx[m_free] = j
                m_free += 1

        if m_free > 0:
            ok = _cholesky_solve_damped(H, g, free_idx, m_free, d_free)
            dot_gd = 0.0
            if ok:
                for i in range(m_free):
                    dot_gd += g[free_idx[i]] * d_free[i]
            if ok and dot_gd > 0.0:
                for i in range(m_free):
                    d[free_idx[i]] = d_free[i]
            else:
                for i in range(m_free):
                    fi = free_idx[i]
                    diag_j = H[fi, fi]
                    d[fi] = g[fi] / (diag_j if diag_j > 1.0 else 1.0)

        accepted = False
        new_val = val
        for mode in range(2):
            if mode == 1:
                for j in range(k):
                    if fixed[j]:
                        d[j] = 0.0
                    else:
                        diag_j = H[j, j]
                        d[j] = g[j] / (diag_j if diag_j > 1.0 else 1.0)
            alpha = 1.0
            for _ in range(45):
                slope = 0.0
                for j in range(k):
                    if fixed[j]:
                        a_trial[j] = 0.0
                        continue
                    cand = a[j] - alpha * d[j]
                    if cand < 0.0:
                        cand = 0.0
                    elif cand > _FREE_UPPER:
                        cand = _FREE_UPPER
                    a_trial[j] = cand
                    slope += g[j] * (a[j] - cand)
                new_val = eval_val(a_trial)
                if new_val <= val - 1e-4 * slope or (new_val <= val and slope <= 1e-15):
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break

        if not accepted:
            status = STATUS_CONVERGED if pg_inf <= 1e-4 else STATUS_STALLED
            iters = it + 1
            break

        max_step = 0.0
        max_a = 1.0
        for j in range(k):
            st = abs(a_trial[j] - a[j])
            if st > max_step:
                max_step = st
            a[j] = a_trial[j]
            if a[j] > max_a:
                max_a = a[j]

        rel_dec = abs(val - new_val) / max(1.0, abs(val))
        val = new_val
        eval_grad(a, g)
        iters = it + 1
        if rel_dec <= ftol and max_step <= 1e-9 * max_a:
            if pg_inf <= 1e-4:
                status = STATUS_CONVERGED
                break
            stall_count += 1
            if stall_count >= 5:
                status = STATUS_STALLED
                break
        else:
            stall_count = 0

    gnorm = 0.0
    for j in range(k):
        if not fixed[j]:
            ag = abs(g[j])
            if ag > gnorm:
                gnorm = ag

    fitted_total = 0.0
    rss = 0.0
    for b in range(n_bins):
        pred = 0.0
        for j in range(k):
            if not fixed[j]:
                pred += M[b, j] * a[j]
        fitted_total += pred
        diff = y[b] - pred
        rss += diff * diff

    for j in range(k):
        if unsup[j]:
            a[j] = np.nan

    return a, rss, gnorm, iters, status, fitted_total, rss, n_unsup


@nb.njit(parallel=True, cache=True)
def _solve_legacy_batch_kernel(
    M_flat: np.ndarray,
    m_off: np.ndarray,
    d_n_bins: np.ndarray,
    d_n_models: np.ndarray,
    locus_idx: np.ndarray,
    y_flat: np.ndarray,
    pinned_flat: np.ndarray,
    y_off: np.ndarray,
    a_off: np.ndarray,
    is_log: bool,
    log_offset: float,
    maxiter: int,
    min_unmasked_bins: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n_tasks = locus_idx.size
    out_a = np.empty(a_off[n_tasks], dtype=np.float64)
    out_obj = np.empty(n_tasks, dtype=np.float64)
    out_gnorm = np.empty(n_tasks, dtype=np.float64)
    out_iters = np.empty(n_tasks, dtype=np.int64)
    out_status = np.empty(n_tasks, dtype=np.int64)
    out_fitted = np.empty(n_tasks, dtype=np.float64)
    out_rss = np.empty(n_tasks, dtype=np.float64)
    out_unsup = np.empty(n_tasks, dtype=np.int64)

    for idx in nb.prange(n_tasks):
        lid = locus_idx[idx]
        nb_i = d_n_bins[lid]
        nm_i = d_n_models[lid]
        M = M_flat[m_off[lid] : m_off[lid + 1]].reshape(nb_i, nm_i)
        y = y_flat[y_off[idx] : y_off[idx + 1]]
        ao = a_off[idx]
        pinned = pinned_flat[ao : a_off[idx + 1]]
        if is_log:
            a, obj, gnorm, iters, st, ftot, rss, n_u = _solve_legacy_log_one(
                M, y, pinned, log_offset, maxiter, min_unmasked_bins
            )
        else:
            a, obj, gnorm, iters, st, ftot, rss, n_u = _solve_legacy_identity_one(
                M, y, pinned, maxiter, min_unmasked_bins
            )
        for j in range(nm_i):
            out_a[ao + j] = a[j]
        out_obj[idx] = obj
        out_gnorm[idx] = gnorm
        out_iters[idx] = iters
        out_status[idx] = st
        out_fitted[idx] = ftot
        out_rss[idx] = rss
        out_unsup[idx] = n_u

    return out_a, out_obj, out_gnorm, out_iters, out_status, out_fitted, out_rss, out_unsup


# ---------------------------------------------------------------------------
# Poisson / quasi-Poisson (with exposure, background, penalties, dispersion)
# ---------------------------------------------------------------------------


@nb.njit(cache=True)
def _compress_poisson(
    M: np.ndarray,
    y: np.ndarray,
    scale_val: float,
    bin_exp: np.ndarray,
    has_bin_exp: bool,
    bg: np.ndarray,
    has_bg: bool,
    fixed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """Compress usable bins into runs and compute abundance_unit + moment start."""
    n_bins, k = M.shape
    U = np.empty((n_bins, k), dtype=np.float64)
    w = np.empty(n_bins, dtype=np.float64)
    s_run = np.empty(n_bins, dtype=np.float64)
    beta_run = np.empty(n_bins, dtype=np.float64)
    ysum = np.empty(n_bins, dtype=np.float64)

    nz_sum = 0.0
    nz_count = 0
    num = np.zeros(k, dtype=np.float64)
    den = np.zeros(k, dtype=np.float64)
    res_sum = 0.0
    for b in range(n_bins):
        sb = scale_val * bin_exp[b] if has_bin_exp else scale_val
        ob = bg[b] if has_bg else 0.0
        rb = y[b] - ob
        if rb < 0.0:
            rb = 0.0
        res_sum += rb
        for j in range(k):
            mj = M[b, j]
            if mj != 0.0:
                nz_sum += abs(mj) * sb
                nz_count += 1
                den[j] += mj * sb
                if mj > 0.0:
                    num[j] += rb

    unit = 1.0
    if nz_count > 0:
        mean_entry = nz_sum / nz_count
        if np.isfinite(mean_entry) and mean_entry > 0.0:
            unit = 2.0 ** round(np.log2(mean_entry))

    typical = res_sum / n_bins if n_bins > 0 else 0.0
    floor_start = (typical if typical > 1.0 else 1.0) * 1e-6 / unit
    start = np.empty(k, dtype=np.float64)
    for j in range(k):
        if fixed[j]:
            start[j] = 0.0
        else:
            st = num[j] / den[j] if den[j] > 0.0 else 0.0
            start[j] = st if st > floor_start else floor_start

    n_runs = 0
    b = 0
    while b < n_bins:
        ob = bg[b] if has_bg else 0.0
        usable_b = ob > 0.0
        if not usable_b:
            for j in range(k):
                if not fixed[j] and M[b, j] != 0.0:
                    usable_b = True
                    break
        if not usable_b:
            b += 1
            continue

        sb = scale_val * bin_exp[b] if has_bin_exp else scale_val
        for j in range(k):
            U[n_runs, j] = 0.0 if fixed[j] else M[b, j]
        s_run[n_runs] = sb
        beta_run[n_runs] = ob
        cnt = 1.0
        ys = y[b]
        b += 1
        while b < n_bins:
            ob2 = bg[b] if has_bg else 0.0
            if ob2 != ob:
                break
            sb2 = scale_val * bin_exp[b] if has_bin_exp else scale_val
            if sb2 != sb:
                break
            same = True
            for j in range(k):
                val_j = 0.0 if fixed[j] else M[b, j]
                if val_j != U[n_runs, j]:
                    same = False
                    break
            if not same:
                break
            cnt += 1.0
            ys += y[b]
            b += 1
        w[n_runs] = cnt
        ysum[n_runs] = ys
        n_runs += 1

    return U[:n_runs], w[:n_runs], s_run[:n_runs], beta_run[:n_runs], ysum[:n_runs], unit, start


@nb.njit(cache=True)
def _eval_poisson_val(
    U: np.ndarray,
    w: np.ndarray,
    s_scaled: np.ndarray,
    beta: np.ndarray,
    ysum: np.ndarray,
    l1_b: float,
    l2_b: float,
    b_vec: np.ndarray,
    reject_floor: bool,
) -> float:
    n_runs, k = U.shape
    val = 0.0
    for r in range(n_runs):
        pred = 0.0
        for j in range(k):
            pred += U[r, j] * b_vec[j]
        mu = s_scaled[r] * pred + beta[r]
        yr = ysum[r]
        if mu <= MU_FLOOR:
            if reject_floor and yr > 0.0:
                return np.inf
            mu = MU_FLOOR
        val += w[r] * mu
        if yr > 0.0:
            val -= yr * np.log(mu)
    if l1_b > 0.0 or l2_b > 0.0:
        for j in range(k):
            bj = b_vec[j]
            val += l1_b * bj + l2_b * bj * bj
    return val


@nb.njit(cache=True)
def _eval_poisson_vgh(
    U: np.ndarray,
    w: np.ndarray,
    s_scaled: np.ndarray,
    beta: np.ndarray,
    ysum: np.ndarray,
    l1_b: float,
    l2_b: float,
    b_vec: np.ndarray,
    g: np.ndarray,
    H: np.ndarray,
) -> float:
    n_runs, k = U.shape
    for j in range(k):
        g[j] = 0.0
        for l_idx in range(j + 1):
            H[j, l_idx] = 0.0
    val = 0.0
    for r in range(n_runs):
        pred = 0.0
        for j in range(k):
            pred += U[r, j] * b_vec[j]
        sr = s_scaled[r]
        mu = sr * pred + beta[r]
        if mu < MU_FLOOR:
            mu = MU_FLOOR
        wr = w[r]
        yr = ysum[r]
        val += wr * mu
        if yr > 0.0:
            val -= yr * np.log(mu)
        inv_mu = 1.0 / mu
        g_coeff = sr * (wr - yr * inv_mu)
        obs_h = yr * inv_mu * inv_mu
        fish_h = wr * inv_mu
        h_base = obs_h if obs_h > 0.05 * fish_h else 0.05 * fish_h
        h_coeff = sr * sr * h_base
        for j in range(k):
            uj = U[r, j]
            if uj != 0.0:
                g[j] += g_coeff * uj
                hc_uj = h_coeff * uj
                for l_idx in range(j + 1):
                    ul = U[r, l_idx]
                    if ul != 0.0:
                        H[j, l_idx] += hc_uj * ul
    if l1_b > 0.0 or l2_b > 0.0:
        for j in range(k):
            bj = b_vec[j]
            val += l1_b * bj + l2_b * bj * bj
            g[j] += l1_b + 2.0 * l2_b * bj
            H[j, j] += 2.0 * l2_b
    for j in range(k):
        for l_idx in range(j):
            H[l_idx, j] = H[j, l_idx]
    return val


@nb.njit(cache=True)
def _solve_poisson_one(
    M: np.ndarray,
    y: np.ndarray,
    scale_val: float,
    bin_exp: np.ndarray,
    has_bin_exp: bool,
    bg: np.ndarray,
    has_bg: bool,
    pinned: np.ndarray,
    l1: float,
    l2: float,
    maxiter: int,
    min_unmasked_bins: int,
    need_dispersion: bool,
) -> tuple[np.ndarray, float, float, int, int, float, float, float, float, int, int, int]:
    n_bins, k = M.shape
    unsup, n_unsup = _find_unsupported(M)
    if n_unsup == k or not np.isfinite(scale_val) or scale_val <= 0.0:
        return (
            np.empty(k, dtype=np.float64),
            0.0,
            0.0,
            0,
            STATUS_FALLBACK,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            n_unsup,
        )

    fixed = np.empty(k, dtype=np.bool_)
    n_free = 0
    sole_free = -1
    any_pinned = False
    for j in range(k):
        if pinned[j]:
            any_pinned = True
        f = pinned[j] or unsup[j]
        fixed[j] = f
        if not f:
            n_free += 1
            sole_free = j

    n_usable_check = 0
    all_zero_usable = True
    for b in range(n_bins):
        yb = y[b]
        if not np.isfinite(yb) or yb < 0.0:
            return (
                np.empty(k, dtype=np.float64),
                0.0,
                0.0,
                0,
                STATUS_FALLBACK,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
                0,
                n_unsup,
            )
        if has_bin_exp:
            beb = bin_exp[b]
            if not np.isfinite(beb) or beb <= 0.0:
                return (
                    np.empty(k, dtype=np.float64),
                    0.0,
                    0.0,
                    0,
                    STATUS_FALLBACK,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0,
                    0,
                    n_unsup,
                )
        ob = 0.0
        if has_bg:
            ob = bg[b]
            if not np.isfinite(ob) or ob < 0.0:
                return (
                    np.empty(k, dtype=np.float64),
                    0.0,
                    0.0,
                    0,
                    STATUS_FALLBACK,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0,
                    0,
                    n_unsup,
                )
        usable_b = ob > 0.0
        if not usable_b:
            for j in range(k):
                if not fixed[j] and M[b, j] != 0.0:
                    usable_b = True
                    break
        if usable_b:
            n_usable_check += 1
            if yb != 0.0:
                all_zero_usable = False

    min_req = min_unmasked_bins if min_unmasked_bins > 1 else 1
    if n_usable_check < min_req:
        return (
            np.empty(k, dtype=np.float64),
            0.0,
            0.0,
            0,
            STATUS_FALLBACK,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            n_unsup,
        )

    if all_zero_usable:
        if any_pinned:
            return (
                np.empty(k, dtype=np.float64),
                0.0,
                0.0,
                0,
                STATUS_FALLBACK,
                0.0,
                0.0,
                0.0,
                0.0,
                0,
                0,
                n_unsup,
            )
        a_zero = np.zeros(k, dtype=np.float64)
        for j in range(k):
            if unsup[j]:
                a_zero[j] = np.nan
        if not has_bg:
            obj_z = n_usable_check * MU_FLOOR
            rss_z = 0.0
            for b in range(n_bins):
                rss_z += y[b] * y[b]
            chi_z = obj_z if need_dispersion else 0.0
            return (
                a_zero,
                obj_z,
                0.0,
                0,
                STATUS_ALL_ZERO,
                0.0,
                rss_z,
                0.0,
                chi_z,
                n_usable_check,
                0,
                n_unsup,
            )
        obj_z = 0.0
        ftot_z = 0.0
        rss_z = 0.0
        for b in range(n_bins):
            ob = bg[b]
            ftot_z += ob
            diff_z = y[b] - ob
            rss_z += diff_z * diff_z
            usable_b = ob > 0.0
            if not usable_b:
                for j in range(k):
                    if not fixed[j] and M[b, j] != 0.0:
                        usable_b = True
                        break
            if usable_b:
                obj_z += ob if ob > MU_FLOOR else MU_FLOOR
        chi_z = obj_z if need_dispersion else 0.0
        return (
            a_zero,
            obj_z,
            0.0,
            0,
            STATUS_ALL_ZERO,
            ftot_z,
            rss_z,
            0.0,
            chi_z,
            n_usable_check,
            0,
            n_unsup,
        )

    if n_free == 0:
        return (
            np.empty(k, dtype=np.float64),
            0.0,
            0.0,
            0,
            STATUS_FALLBACK,
            0.0,
            0.0,
            0.0,
            0.0,
            0,
            0,
            n_unsup,
        )

    # Single active supported model, unpenalized, no background: exact closed-form MLE.
    if n_free == 1 and l1 == 0.0 and l2 == 0.0 and not has_bg:
        exp_mass = 0.0
        y_sum_u = 0.0
        for b in range(n_bins):
            mb = M[b, sole_free]
            if mb != 0.0:
                sb = scale_val * bin_exp[b] if has_bin_exp else scale_val
                exp_mass += sb * mb
                y_sum_u += y[b]
        if exp_mass > 0.0:
            est_val = y_sum_u / exp_mass
            if np.isfinite(est_val) and est_val <= _FREE_UPPER:
                above = True
                for b in range(n_bins):
                    mb = M[b, sole_free]
                    if mb != 0.0:
                        sb = scale_val * bin_exp[b] if has_bin_exp else scale_val
                        if est_val * sb * mb <= MU_FLOOR:
                            above = False
                            break
                if above:
                    obj = 0.0
                    grad_num = 0.0
                    ftot = 0.0
                    rss = 0.0
                    chi_sq = 0.0
                    n_usable_b = 0
                    for b in range(n_bins):
                        mb = M[b, sole_free]
                        yb = y[b]
                        if mb != 0.0:
                            sb = scale_val * bin_exp[b] if has_bin_exp else scale_val
                            sm = sb * mb
                            mu_b = est_val * sm
                            n_usable_b += 1
                            obj += mu_b
                            if yb > 0.0:
                                obj -= yb * np.log(mu_b)
                            grad_num += (yb * sm) / mu_b
                            ftot += mu_b
                            r_b = yb - mu_b
                            rss += r_b * r_b
                            if need_dispersion:
                                chi_sq += (r_b * r_b) / mu_b
                        else:
                            rss += yb * yb
                    a = np.zeros(k, dtype=np.float64)
                    for j in range(k):
                        if unsup[j]:
                            a[j] = np.nan
                    a[sole_free] = est_val
                    n_nz = 1 if est_val != 0.0 else 0
                    return (
                        a,
                        obj,
                        abs(exp_mass - grad_num),
                        1,
                        STATUS_CONVERGED,
                        ftot,
                        rss,
                        0.0,
                        chi_sq,
                        n_usable_b,
                        n_nz,
                        n_unsup,
                    )

    U, w, s_run, beta_run, ysum, unit, start = _compress_poisson(
        M, y, scale_val, bin_exp, has_bin_exp, bg, has_bg, fixed
    )
    n_runs = U.shape[0]
    s_scaled = np.empty(n_runs, dtype=np.float64)
    for r in range(n_runs):
        s_scaled[r] = s_run[r] / unit

    upper_b = _FREE_UPPER * unit
    l1_b = l1 / unit
    l2_b = l2 / (unit * unit)

    b_vec = np.empty(k, dtype=np.float64)
    for j in range(k):
        b_vec[j] = 0.0 if fixed[j] else start[j] * unit

    g = np.empty(k, dtype=np.float64)
    H = np.empty((k, k), dtype=np.float64)
    d = np.empty(k, dtype=np.float64)
    d_free = np.empty(k, dtype=np.float64)
    free_idx = np.empty(k, dtype=np.int64)
    b_trial = np.empty(k, dtype=np.float64)

    gtol = 1e-8
    ftol = 1e-13
    status = STATUS_MAXITER
    iters = 0
    stall_count = 0
    val = _eval_poisson_vgh(U, w, s_scaled, beta_run, ysum, l1_b, l2_b, b_vec, g, H)

    for it in range(maxiter):
        pg_inf = 0.0
        pg_l2_sq = 0.0
        for j in range(k):
            if fixed[j]:
                continue
            gj = g[j]
            p = b_vec[j] - gj
            if p < 0.0:
                p = 0.0
            elif p > upper_b:
                p = upper_b
            diff_p = b_vec[j] - p
            pg_l2_sq += diff_p * diff_p
            if (b_vec[j] <= 0.0 and gj > 0.0) or (b_vec[j] >= upper_b and gj < 0.0):
                continue
            ag = abs(gj)
            if ag > pg_inf:
                pg_inf = ag

        if pg_inf <= gtol:
            status = STATUS_CONVERGED
            iters = it
            break

        eps_act = np.sqrt(pg_l2_sq)
        if eps_act > 1e-6:
            eps_act = 1e-6
        m_free = 0
        for j in range(k):
            if fixed[j]:
                d[j] = 0.0
                continue
            gj = g[j]
            if (b_vec[j] <= eps_act and gj > 0.0) or (b_vec[j] >= upper_b - eps_act and gj < 0.0):
                diag_j = H[j, j]
                d[j] = gj / (diag_j if diag_j > 1e-6 else 1.0)
            else:
                free_idx[m_free] = j
                m_free += 1

        if m_free > 0:
            ok = _cholesky_solve_damped(H, g, free_idx, m_free, d_free)
            dot_gd = 0.0
            if ok:
                for i in range(m_free):
                    dot_gd += g[free_idx[i]] * d_free[i]
            if ok and dot_gd > 0.0:
                for i in range(m_free):
                    d[free_idx[i]] = d_free[i]
            else:
                for i in range(m_free):
                    fi = free_idx[i]
                    diag_j = H[fi, fi]
                    d[fi] = g[fi] / (diag_j if diag_j > 1e-6 else 1.0)

        cur_above_floor = True
        for r in range(n_runs):
            if ysum[r] > 0.0:
                pred = 0.0
                for j in range(k):
                    pred += U[r, j] * b_vec[j]
                if s_scaled[r] * pred + beta_run[r] <= MU_FLOOR:
                    cur_above_floor = False
                    break

        accepted = False
        new_val = val
        for mode in range(2):
            if mode == 1:
                for j in range(k):
                    if fixed[j]:
                        d[j] = 0.0
                    else:
                        diag_j = H[j, j]
                        d[j] = g[j] / (diag_j if diag_j > 1.0 else 1.0)
            alpha = 1.0
            for _ in range(50):
                slope = 0.0
                for j in range(k):
                    if fixed[j]:
                        b_trial[j] = 0.0
                        continue
                    cand = b_vec[j] - alpha * d[j]
                    if cand < 0.0:
                        cand = 0.0
                    elif cand > upper_b:
                        cand = upper_b
                    b_trial[j] = cand
                    slope += g[j] * (b_vec[j] - cand)
                new_val = _eval_poisson_val(
                    U, w, s_scaled, beta_run, ysum, l1_b, l2_b, b_trial, cur_above_floor
                )
                if new_val <= val - 1e-4 * slope or (new_val <= val and slope <= 1e-15):
                    accepted = True
                    break
                alpha *= 0.5
            if accepted:
                break

        if not accepted:
            status = STATUS_CONVERGED if (pg_inf <= 1e-4 and cur_above_floor) else STATUS_STALLED
            iters = it + 1
            break

        max_step = 0.0
        max_b = 1.0
        for j in range(k):
            st = abs(b_trial[j] - b_vec[j])
            if st > max_step:
                max_step = st
            b_vec[j] = b_trial[j]
            if b_vec[j] > max_b:
                max_b = b_vec[j]

        rel_dec = abs(val - new_val) / max(1.0, abs(val))
        val = _eval_poisson_vgh(U, w, s_scaled, beta_run, ysum, l1_b, l2_b, b_vec, g, H)
        iters = it + 1
        if rel_dec <= ftol and max_step <= 1e-9 * max_b:
            if pg_inf <= 1e-4 and cur_above_floor:
                status = STATUS_CONVERGED
                break
            stall_count += 1
            if stall_count >= 5:
                status = STATUS_STALLED
                break
        else:
            stall_count = 0

    a = np.empty(k, dtype=np.float64)
    gnorm = 0.0
    n_nonzero = 0
    pen_val = 0.0
    all_finite = True
    for j in range(k):
        if unsup[j]:
            a[j] = np.nan
        elif pinned[j]:
            a[j] = 0.0
        else:
            aj = b_vec[j] / unit
            if not np.isfinite(aj):
                all_finite = False
            a[j] = aj
            if aj != 0.0:
                n_nonzero += 1
            pen_val += l1 * aj + l2 * aj * aj
            ag = abs(g[j] * unit)
            if ag > gnorm:
                gnorm = ag

    if not all_finite:
        return a, val, gnorm, iters, STATUS_INVALID_MEAN, 0.0, 0.0, pen_val, 0.0, 0, 0, n_unsup

    fitted_total = 0.0
    rss = 0.0
    chi_sq = 0.0
    n_usable_bins = 0
    collapsed = False
    for b in range(n_bins):
        sb = scale_val * bin_exp[b] if has_bin_exp else scale_val
        ob = bg[b] if has_bg else 0.0
        usable_b = ob > 0.0
        pred = 0.0
        for j in range(k):
            mj = M[b, j]
            if not fixed[j] and mj != 0.0:
                usable_b = True
                pred += mj * a[j]
        raw_mu = sb * pred + ob
        fitted_total += raw_mu
        diff = y[b] - raw_mu
        rss += diff * diff
        if usable_b:
            n_usable_bins += 1
            mu_f = raw_mu if raw_mu > MU_FLOOR else MU_FLOOR
            if y[b] > 0.0 and mu_f <= MU_FLOOR_CHECK:
                collapsed = True
            if need_dispersion:
                d_res = y[b] - mu_f
                chi_sq += (d_res * d_res) / mu_f

    if collapsed:
        status = STATUS_INVALID_MEAN

    return (
        a,
        val,
        gnorm,
        iters,
        status,
        fitted_total,
        rss,
        pen_val,
        chi_sq,
        n_usable_bins,
        n_nonzero,
        n_unsup,
    )


@nb.njit(parallel=True, cache=True)
def _solve_poisson_batch_kernel(
    M_flat: np.ndarray,
    m_off: np.ndarray,
    d_n_bins: np.ndarray,
    d_n_models: np.ndarray,
    locus_idx: np.ndarray,
    y_flat: np.ndarray,
    pinned_flat: np.ndarray,
    scale_arr: np.ndarray,
    bin_exp_flat: np.ndarray,
    has_bin_exp_arr: np.ndarray,
    bg_flat: np.ndarray,
    has_bg_arr: np.ndarray,
    y_off: np.ndarray,
    a_off: np.ndarray,
    l1: float,
    l2: float,
    maxiter: int,
    min_unmasked_bins: int,
    need_dispersion: bool,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    n_tasks = locus_idx.size
    out_a = np.empty(a_off[n_tasks], dtype=np.float64)
    out_obj = np.empty(n_tasks, dtype=np.float64)
    out_gnorm = np.empty(n_tasks, dtype=np.float64)
    out_iters = np.empty(n_tasks, dtype=np.int64)
    out_status = np.empty(n_tasks, dtype=np.int64)
    out_fitted = np.empty(n_tasks, dtype=np.float64)
    out_rss = np.empty(n_tasks, dtype=np.float64)
    out_pen = np.empty(n_tasks, dtype=np.float64)
    out_chisq = np.empty(n_tasks, dtype=np.float64)
    out_n_usable = np.empty(n_tasks, dtype=np.int64)
    out_n_params = np.empty(n_tasks, dtype=np.int64)
    out_unsup = np.empty(n_tasks, dtype=np.int64)

    for idx in nb.prange(n_tasks):
        lid = locus_idx[idx]
        nb_i = d_n_bins[lid]
        nm_i = d_n_models[lid]
        M = M_flat[m_off[lid] : m_off[lid + 1]].reshape(nb_i, nm_i)
        yo0, yo1 = y_off[idx], y_off[idx + 1]
        y = y_flat[yo0:yo1]
        ao = a_off[idx]
        pinned = pinned_flat[ao : a_off[idx + 1]]
        has_be = bool(has_bin_exp_arr[idx])
        be = bin_exp_flat[yo0:yo1] if has_be else y[:0]
        has_b = bool(has_bg_arr[idx])
        bg = bg_flat[yo0:yo1] if has_b else y[:0]
        a, obj, gnorm, iters, st, ftot, rss, pval, chisq, nu, np_i, n_u = _solve_poisson_one(
            M,
            y,
            scale_arr[idx],
            be,
            has_be,
            bg,
            has_b,
            pinned,
            l1,
            l2,
            maxiter,
            min_unmasked_bins,
            need_dispersion,
        )
        for j in range(nm_i):
            out_a[ao + j] = a[j]
        out_obj[idx] = obj
        out_gnorm[idx] = gnorm
        out_iters[idx] = iters
        out_status[idx] = st
        out_fitted[idx] = ftot
        out_rss[idx] = rss
        out_pen[idx] = pval
        out_chisq[idx] = chisq
        out_n_usable[idx] = nu
        out_n_params[idx] = np_i
        out_unsup[idx] = n_u

    return (
        out_a,
        out_obj,
        out_gnorm,
        out_iters,
        out_status,
        out_fitted,
        out_rss,
        out_pen,
        out_chisq,
        out_n_usable,
        out_n_params,
        out_unsup,
    )


# ---------------------------------------------------------------------------
# Parallel conditioning (assess) and Fisher standard errors (zero GIL)
# ---------------------------------------------------------------------------


@nb.njit(parallel=True, cache=True)
def _assess_batch_kernel(
    M_flat: np.ndarray,
    mask_flat: np.ndarray,
    m_off: np.ndarray,
    y_off: np.ndarray,
    n_bins_arr: np.ndarray,
    n_models_arr: np.ndarray,
    condition_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_loci = n_bins_arr.size
    out_unmasked = np.empty(n_loci, dtype=np.int64)
    out_rank = np.empty(n_loci, dtype=np.int64)
    out_cond = np.empty(n_loci, dtype=np.float64)
    out_min_sv = np.empty(n_loci, dtype=np.float64)
    out_rank_def = np.empty(n_loci, dtype=np.bool_)
    out_ill_cond = np.empty(n_loci, dtype=np.bool_)
    eps = np.finfo(np.float64).eps

    for idx in nb.prange(n_loci):
        nb_i = n_bins_arr[idx]
        nm_i = n_models_arr[idx]
        M = M_flat[m_off[idx] : m_off[idx + 1]].reshape(nb_i, nm_i)
        mask = mask_flat[y_off[idx] : y_off[idx + 1]]

        n_u = 0
        for b in range(nb_i):
            if not mask[b]:
                n_u += 1
        out_unmasked[idx] = n_u

        if n_u == 0 or nm_i == 0:
            out_rank[idx] = 0
            out_cond[idx] = np.inf
            out_min_sv[idx] = 0.0
            out_rank_def[idx] = nm_i > 0
            out_ill_cond[idx] = True
            continue

        # Supported columns among unmasked rows
        sup_idx = np.empty(nm_i, dtype=np.int64)
        n_est = 0
        for j in range(nm_i):
            for b in range(nb_i):
                if not mask[b] and M[b, j] != 0.0:
                    sup_idx[n_est] = j
                    n_est += 1
                    break

        if n_est == 0:
            out_rank[idx] = 0
            out_cond[idx] = np.inf
            out_min_sv[idx] = 0.0
            out_rank_def[idx] = True
            out_ill_cond[idx] = True
            continue

        if n_est == 1:
            col_j = sup_idx[0]
            ss = 0.0
            for b in range(nb_i):
                if not mask[b]:
                    v = M[b, col_j]
                    ss += v * v
            norm = np.sqrt(ss)
            out_rank[idx] = 1
            out_cond[idx] = 1.0
            out_min_sv[idx] = norm
            out_rank_def[idx] = False
            out_ill_cond[idx] = condition_threshold < 1.0
            continue

        # Row-run compression of unmasked rows weighted by sqrt(w_r): orthogonal
        # projection Q^T M has the exact same singular values as M.
        U = np.empty((n_u, n_est), dtype=np.float64)
        w = np.empty(n_u, dtype=np.float64)
        n_runs = 0
        b = 0
        while b < nb_i:
            if mask[b]:
                b += 1
                continue
            for j in range(n_est):
                U[n_runs, j] = M[b, sup_idx[j]]
            cnt = 1.0
            b += 1
            while b < nb_i:
                if mask[b]:
                    b += 1
                    continue
                same = True
                for j in range(n_est):
                    if M[b, sup_idx[j]] != U[n_runs, j]:
                        same = False
                        break
                if not same:
                    break
                cnt += 1.0
                b += 1
            w[n_runs] = np.sqrt(cnt)
            n_runs += 1

        mat = np.empty((n_runs, n_est), dtype=np.float64)
        for r in range(n_runs):
            wr = w[r]
            for j in range(n_est):
                mat[r, j] = U[r, j] * wr

        _, sv, _ = np.linalg.svd(mat, full_matrices=False)
        largest = sv[0]
        smallest = 0.0 if sv.size < n_est else sv[sv.size - 1]
        # Match numpy.linalg.matrix_rank tolerance over the unmasked (n_u, n_est) matrix.
        dim_max = n_u if n_u > n_est else n_est
        tol = largest * dim_max * eps
        rank = 0
        for r in range(sv.size):
            if sv[r] > tol:
                rank += 1
        cond = np.inf if smallest <= 0.0 else largest / smallest
        out_rank[idx] = rank
        out_cond[idx] = cond
        out_min_sv[idx] = smallest
        out_rank_def[idx] = rank < n_est
        out_ill_cond[idx] = cond > condition_threshold

    return out_unmasked, out_rank, out_cond, out_min_sv, out_rank_def, out_ill_cond


@nb.njit(parallel=True, cache=True)
def _standard_errors_batch_kernel(
    M_flat: np.ndarray,
    m_off: np.ndarray,
    d_n_bins: np.ndarray,
    d_n_models: np.ndarray,
    locus_idx: np.ndarray,
    ab_flat: np.ndarray,
    scale_arr: np.ndarray,
    bin_exp_flat: np.ndarray,
    has_bin_exp_arr: np.ndarray,
    bg_flat: np.ndarray,
    has_bg_arr: np.ndarray,
    y_off: np.ndarray,
    a_off: np.ndarray,
    dispersion: float,
) -> np.ndarray:
    n_tasks = locus_idx.size
    out_se = np.full(a_off[n_tasks], np.nan, dtype=np.float64)

    for idx in nb.prange(n_tasks):
        lid = locus_idx[idx]
        nb_i = d_n_bins[lid]
        nm_i = d_n_models[lid]
        if nm_i == 0:
            continue
        ao = a_off[idx]
        M = M_flat[m_off[lid] : m_off[lid + 1]].reshape(nb_i, nm_i)
        yo0 = y_off[idx]
        scale_val = scale_arr[idx]
        has_be = bool(has_bin_exp_arr[idx])
        has_b = bool(has_bg_arr[idx])

        ab = np.empty(nm_i, dtype=np.float64)
        est_any = False
        all_est_fin = True
        largest = -np.inf
        for j in range(nm_i):
            v = ab_flat[ao + j]
            if np.isnan(v):
                ab[j] = 0.0
            else:
                est_any = True
                if not np.isfinite(v):
                    all_est_fin = False
                    break
                ab[j] = v
                if v > largest:
                    largest = v
        if not est_any or not all_est_fin:
            continue

        thresh = (largest if largest > 1.0 else 1.0) * BOUNDARY_RELATIVE_TOLERANCE
        int_idx = np.empty(nm_i, dtype=np.int64)
        n_int = 0
        for j in range(nm_i):
            if not np.isnan(ab_flat[ao + j]) and ab[j] > thresh:
                int_idx[n_int] = j
                n_int += 1
        if n_int == 0:
            continue

        if n_int == 1:
            k_j = int_idx[0]
            info = 0.0
            for b in range(nb_i):
                mk = M[b, k_j]
                if mk != 0.0:
                    pred = 0.0
                    for j in range(nm_i):
                        pred += M[b, j] * ab[j]
                    sb = scale_val * bin_exp_flat[yo0 + b] if has_be else scale_val
                    ob = bg_flat[yo0 + b] if has_b else 0.0
                    mu = sb * pred + ob
                    if mu < MU_FLOOR:
                        mu = MU_FLOOR
                    var = dispersion * mu
                    if var < MU_FLOOR:
                        var = MU_FLOOR
                    info += (sb * sb * mk * mk) / var
            if info > 0.0:
                out_se[ao + k_j] = 1.0 / np.sqrt(info)
            continue

        block = np.zeros((n_int, n_int), dtype=np.float64)
        for b in range(nb_i):
            ob = bg_flat[yo0 + b] if has_b else 0.0
            usable_b = ob > 0.0
            if not usable_b:
                for j in range(nm_i):
                    if M[b, j] != 0.0:
                        usable_b = True
                        break
            if not usable_b:
                continue
            pred = 0.0
            for j in range(nm_i):
                pred += M[b, j] * ab[j]
            sb = scale_val * bin_exp_flat[yo0 + b] if has_be else scale_val
            mu = sb * pred + ob
            if mu < MU_FLOOR:
                mu = MU_FLOOR
            var = dispersion * mu
            if var < MU_FLOOR:
                var = MU_FLOOR
            w_b = (sb * sb) / var
            for i in range(n_int):
                mi = M[b, int_idx[i]]
                if mi != 0.0:
                    w_mi = w_b * mi
                    for j in range(i + 1):
                        mj = M[b, int_idx[j]]
                        if mj != 0.0:
                            block[i, j] += w_mi * mj
        for i in range(n_int):
            for j in range(i):
                block[j, i] = block[i, j]

        _, sv, _ = np.linalg.svd(block, full_matrices=False)
        if sv[n_int - 1] <= 0.0 or sv[0] / sv[n_int - 1] > MAX_INFORMATION_CONDITION:
            continue
        cov = np.linalg.inv(block)
        ok = True
        for i in range(n_int):
            if cov[i, i] < 0.0:
                ok = False
                break
        if not ok:
            continue
        for i in range(n_int):
            out_se[ao + int_idx[i]] = np.sqrt(cov[i, i])

    return out_se


# ---------------------------------------------------------------------------
# Public batch wrappers (packing + thread management)
# ---------------------------------------------------------------------------


def solve_legacy_batch(
    packed: PackedDesign,
    locus_indices: Sequence[int] | np.ndarray,
    observed_list: Sequence[np.ndarray],
    pinned_list: Sequence[np.ndarray | None],
    *,
    is_log: bool,
    log_offset: float,
    max_iterations: int,
    min_unmasked_bins: int = 1,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Pack per-sample observations and solve legacy loci in parallel Numba."""
    locus_idx = np.asarray(locus_indices, dtype=np.int64)
    n = locus_idx.size
    y_off = np.zeros(n + 1, dtype=np.int64)
    a_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(packed.n_bins[locus_idx], out=y_off[1:])
    np.cumsum(packed.n_models[locus_idx], out=a_off[1:])

    y_flat = (
        np.concatenate([np.ascontiguousarray(y, dtype=np.float64) for y in observed_list])
        if n
        else np.empty(0, dtype=np.float64)
    )
    pinned_flat = np.zeros(int(a_off[n]), dtype=np.bool_)
    for idx, p in enumerate(pinned_list):
        if p is not None:
            pinned_flat[a_off[idx] : a_off[idx + 1]] = p

    with _numba_threads(n_jobs):
        out_a, out_obj, out_gnorm, out_iters, out_status, out_fitted, out_rss, out_unsup = (
            _solve_legacy_batch_kernel(
                packed.M_flat,
                packed.m_off,
                packed.n_bins,
                packed.n_models,
                locus_idx,
                y_flat,
                pinned_flat,
                y_off,
                a_off,
                is_log,
                float(log_offset),
                int(max_iterations),
                int(min_unmasked_bins),
            )
        )

    return {
        "a_off": a_off,
        "abundance": out_a,
        "objective": out_obj,
        "gradient_norm": out_gnorm,
        "iterations": out_iters,
        "status": out_status,
        "fitted_total": out_fitted,
        "rss": out_rss,
        "n_unsupported": out_unsup,
    }


def solve_poisson_batch(
    packed: PackedDesign,
    locus_indices: Sequence[int] | np.ndarray,
    observed_list: Sequence[np.ndarray],
    pinned_list: Sequence[np.ndarray | None],
    sample_scales: Sequence[float],
    bin_exposures: Sequence[np.ndarray | None],
    backgrounds: Sequence[np.ndarray | None],
    *,
    lambda1: float,
    lambda2: float,
    max_iterations: int,
    min_unmasked_bins: int = 1,
    need_dispersion: bool,
    n_jobs: int = 1,
) -> dict[str, Any]:
    """Pack per-sample observations and solve Poisson loci in parallel Numba."""
    locus_idx = np.asarray(locus_indices, dtype=np.int64)
    n = locus_idx.size
    y_off = np.zeros(n + 1, dtype=np.int64)
    a_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(packed.n_bins[locus_idx], out=y_off[1:])
    np.cumsum(packed.n_models[locus_idx], out=a_off[1:])

    y_flat = (
        np.concatenate([np.ascontiguousarray(y, dtype=np.float64) for y in observed_list])
        if n
        else np.empty(0, dtype=np.float64)
    )
    pinned_flat = np.zeros(int(a_off[n]), dtype=np.bool_)
    for idx, p in enumerate(pinned_list):
        if p is not None:
            pinned_flat[a_off[idx] : a_off[idx + 1]] = p

    scale_arr = np.asarray(sample_scales, dtype=np.float64)
    has_be = np.array([be is not None for be in bin_exposures], dtype=np.bool_)
    has_bg = np.array([bg is not None for bg in backgrounds], dtype=np.bool_)
    total_y = int(y_off[n])
    if has_be.any():
        bin_exp_flat = np.ones(total_y, dtype=np.float64)
        for idx, be in enumerate(bin_exposures):
            if be is not None:
                bin_exp_flat[y_off[idx] : y_off[idx + 1]] = be
    else:
        bin_exp_flat = np.empty(0, dtype=np.float64)
    if has_bg.any():
        bg_flat = np.zeros(total_y, dtype=np.float64)
        for idx, bg in enumerate(backgrounds):
            if bg is not None:
                bg_flat[y_off[idx] : y_off[idx + 1]] = bg
    else:
        bg_flat = np.empty(0, dtype=np.float64)

    with _numba_threads(n_jobs):
        (
            out_a,
            out_obj,
            out_gnorm,
            out_iters,
            out_status,
            out_fitted,
            out_rss,
            out_pen,
            out_chisq,
            out_n_usable,
            out_n_params,
            out_unsup,
        ) = _solve_poisson_batch_kernel(
            packed.M_flat,
            packed.m_off,
            packed.n_bins,
            packed.n_models,
            locus_idx,
            y_flat,
            pinned_flat,
            scale_arr,
            bin_exp_flat,
            has_be,
            bg_flat,
            has_bg,
            y_off,
            a_off,
            float(lambda1),
            float(lambda2),
            int(max_iterations),
            int(min_unmasked_bins),
            bool(need_dispersion),
        )

    return {
        "a_off": a_off,
        "abundance": out_a,
        "objective": out_obj,
        "gradient_norm": out_gnorm,
        "iterations": out_iters,
        "status": out_status,
        "fitted_total": out_fitted,
        "rss": out_rss,
        "penalty_value": out_pen,
        "chi_squared": out_chisq,
        "n_usable": out_n_usable,
        "n_parameters": out_n_params,
        "n_unsupported": out_unsup,
    }


def assess_batch(
    packed: PackedDesign,
    *,
    condition_threshold: float = 1e8,
    n_jobs: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assess conditioning for every locus in parallel Numba without the GIL."""
    with _numba_threads(n_jobs):
        return _assess_batch_kernel(
            packed.M_flat,
            packed.mask_flat,
            packed.m_off,
            packed.mask_off,
            packed.n_bins,
            packed.n_models,
            float(condition_threshold),
        )


def standard_errors_batch(
    packed: PackedDesign,
    locus_indices: Sequence[int] | np.ndarray,
    abundances_list: Sequence[np.ndarray],
    sample_scales: Sequence[float],
    bin_exposures: Sequence[np.ndarray | None],
    backgrounds: Sequence[np.ndarray | None],
    *,
    dispersion: float,
    n_jobs: int = 1,
) -> list[np.ndarray]:
    """Compute Wald standard errors for a batch of loci in parallel Numba."""
    locus_idx = np.asarray(locus_indices, dtype=np.int64)
    n = locus_idx.size
    if n == 0:
        return []
    y_off = np.zeros(n + 1, dtype=np.int64)
    a_off = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(packed.n_bins[locus_idx], out=y_off[1:])
    np.cumsum(packed.n_models[locus_idx], out=a_off[1:])

    ab_flat = np.concatenate([np.ascontiguousarray(a, dtype=np.float64) for a in abundances_list])
    scale_arr = np.asarray(sample_scales, dtype=np.float64)
    has_be = np.array([be is not None for be in bin_exposures], dtype=np.bool_)
    has_bg = np.array([bg is not None for bg in backgrounds], dtype=np.bool_)
    total_y = int(y_off[n])
    if has_be.any():
        bin_exp_flat = np.ones(total_y, dtype=np.float64)
        for idx, be in enumerate(bin_exposures):
            if be is not None:
                bin_exp_flat[y_off[idx] : y_off[idx + 1]] = be
    else:
        bin_exp_flat = np.empty(0, dtype=np.float64)
    if has_bg.any():
        bg_flat = np.zeros(total_y, dtype=np.float64)
        for idx, bg in enumerate(backgrounds):
            if bg is not None:
                bg_flat[y_off[idx] : y_off[idx + 1]] = bg
    else:
        bg_flat = np.empty(0, dtype=np.float64)

    with _numba_threads(n_jobs):
        out_se = _standard_errors_batch_kernel(
            packed.M_flat,
            packed.m_off,
            packed.n_bins,
            packed.n_models,
            locus_idx,
            ab_flat,
            scale_arr,
            bin_exp_flat,
            has_be,
            bg_flat,
            has_bg,
            y_off,
            a_off,
            float(dispersion),
        )

    return [out_se[a_off[i] : a_off[i + 1]].copy() for i in range(n)]
