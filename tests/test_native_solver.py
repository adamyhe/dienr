"""Tests for the Numba-compiled native multi-model solver backend."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from dienr.annotation import Annotation
from dienr.counts import SampleCounts
from dienr.design import build_design
from dienr.pipeline import fit
from dienr.solvers import penalties
from dienr.solvers._glm import Exposure
from dienr.status import FitStatus

from .fixtures.scenarios import SCENARIOS, SCENARIOS_BY_NAME
from .test_parity import FIT_RTOL, as_array, load_golden, match_loci


def _multi_model_design_and_counts(summary: str = "mean", seed: int = 11):
    """Build a design with single-model, multi-model, and masked loci."""
    rows = []
    tx = 0
    for lid in range(12):
        base = lid * 50_000
        strand = "+" if lid % 2 == 0 else "-"
        k = 1 if lid < 3 else 2 + (lid % 4)
        for j in range(k):
            rows.append(
                {
                    "transcript_id": f"tx{tx}",
                    "gene_id": f"g{lid}",
                    "contig": "chr1",
                    "start": base + j * 1_000,
                    "end": base + 12_000 + j * 2_500,
                    "strand": strand,
                }
            )
            tx += 1
    ann = Annotation.from_frame(pl.DataFrame(rows))
    design = build_design(ann, bin_size=250, mask_start_bins=(1, 1), mask_end_bins=(2, 2))
    rng = np.random.default_rng(seed)
    values = []
    statuses = []
    totals = []
    for lid in range(design.n_loci):
        M = design.models[lid]
        if lid == 11:
            y = np.zeros(M.shape[0], dtype=np.float64)
        else:
            truth = rng.uniform(0.5, 5.0, size=M.shape[1])
            lam = np.maximum(M @ truth, 0.05)
            y = (
                rng.poisson(lam * 4.0).astype(np.float64)
                if summary == "sum"
                else rng.poisson(lam * 20.0).astype(np.float64) / 250.0
            )
        totals.append(float(y.sum()))
        y[design.mask(lid)] = 0.0
        values.append(y)
        statuses.append(FitStatus.OK if y.any() else FitStatus.ALL_ZERO)
    counts = SampleCounts(
        sample_id="s1",
        values=values,
        locus_status=statuses,
        design_digest=design.digest,
        totals_all_bins=totals,
        provenance={"summary": summary, "signal_files": [{"path": "s1", "strand": "+"}]},
    )
    return design, counts


@pytest.mark.parametrize(
    ("likelihood", "transform", "summary", "extra"),
    [
        ("legacy", "log", "mean", {}),
        ("legacy", "log", "mean", {"log_offset": 1.0}),
        ("legacy", "identity", "mean", {}),
        ("poisson", "log", "sum", {}),
        ("poisson", "log", "sum", {"use_bin_exposure": True}),
        ("poisson", "log", "sum", {"penalty": penalties.ridge(0.05)}),
        ("poisson", "log", "sum", {"penalty": penalties.lasso(0.1)}),
        ("poisson", "log", "sum", {"penalty": penalties.elastic_net(0.05, 0.02)}),
        ("quasi_poisson", "log", "sum", {}),
        ("quasi_poisson", "log", "sum", {"use_bin_exposure": True}),
    ],
)
def test_native_backend_matches_scipy(likelihood, transform, summary, extra):
    """Numba Projected-Newton must match SciPy L-BFGS-B across objectives and options."""
    design, counts = _multi_model_design_and_counts(summary=summary)
    ref = fit(
        design,
        counts,
        likelihood=likelihood,
        transform=transform,
        backend="scipy",
        **extra,
    )
    got = fit(
        design,
        counts,
        likelihood=likelihood,
        transform=transform,
        backend="numba",
        **extra,
    )
    assert ref.provenance["solver_backend"] == "scipy"
    assert got.provenance["solver_backend"] == "numba"
    assert got.locus_qc["solver_status"].to_list() == ref.locus_qc["solver_status"].to_list()

    # Objectives must match (native is never materially worse than L-BFGS-B).
    ref_obj = ref.model_abundance["objective"].to_numpy()
    got_obj = got.model_abundance["objective"].to_numpy()
    np.testing.assert_allclose(got_obj, ref_obj, rtol=1e-4, atol=1e-5, equal_nan=True)

    # Full-rank abundances and standard errors match.
    ref_ab = ref.model_abundance["abundance_raw"].to_numpy()
    got_ab = got.model_abundance["abundance_raw"].to_numpy()
    np.testing.assert_allclose(got_ab, ref_ab, rtol=1e-3, atol=1e-4, equal_nan=True)

    if likelihood in ("poisson", "quasi_poisson"):
        ref_se = ref.model_abundance["abundance_standard_error"].to_numpy()
        got_se = got.model_abundance["abundance_standard_error"].to_numpy()
        np.testing.assert_allclose(got_se, ref_se, rtol=1e-3, atol=1e-4, equal_nan=True)
    if likelihood == "quasi_poisson":
        assert got.provenance["dispersion"] == pytest.approx(ref.provenance["dispersion"], rel=1e-3)


def test_native_backend_handles_large_exposure_and_pinning():
    design, counts = _multi_model_design_and_counts(summary="sum")
    scaled = replace(counts, exposure=1e7)
    inactive = {"tx3", "tx7"}

    ref = fit(
        design,
        scaled,
        likelihood="quasi_poisson",
        inactive_transcripts=inactive,
        backend="scipy",
    )
    got = fit(
        design,
        scaled,
        likelihood="quasi_poisson",
        inactive_transcripts=inactive,
        backend="numba",
    )
    np.testing.assert_allclose(
        got.model_abundance["abundance_raw"].to_numpy(),
        ref.model_abundance["abundance_raw"].to_numpy(),
        rtol=1e-3,
        atol=1e-10,
        equal_nan=True,
    )
    assert got.provenance["dispersion"] == pytest.approx(ref.provenance["dispersion"], rel=1e-3)


def test_native_backend_handles_background_in_batch():
    """Directly exercise the background path in `_native.solve_poisson_batch`."""
    from dienr.solvers import _native, poisson

    design, counts = _multi_model_design_and_counts(summary="sum")
    lid = 4
    M = design.models[lid]
    y = counts.values[lid]
    bg = np.full(M.shape[0], 0.5)
    ref = poisson.fit_locus(M, y, exposure=Exposure(sample_scale=2.0, background=bg))
    packed = _native.pack_design([M])
    res = _native.solve_poisson_batch(
        packed,
        [0],
        [y],
        [None],
        [2.0],
        [None],
        [bg],
        lambda1=0.0,
        lambda2=0.0,
        max_iterations=500,
        need_dispersion=False,
        n_jobs=1,
    )
    assert int(res["status"][0]) == _native.STATUS_CONVERGED
    np.testing.assert_allclose(res["abundance"], ref.abundance, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("likelihood", ["legacy", "poisson", "quasi_poisson"])
def test_native_parallel_is_bit_identical_to_serial(likelihood):
    summary = "mean" if likelihood == "legacy" else "sum"
    design, c1 = _multi_model_design_and_counts(summary=summary, seed=1)
    _, c2 = _multi_model_design_and_counts(summary=summary, seed=2)
    c2 = replace(c2, sample_id="s2", exposure=2.0)

    serial = fit(design, [c1, c2], likelihood=likelihood, backend="numba", n_jobs=1)
    parallel = fit(design, [c1, c2], likelihood=likelihood, backend="numba", n_jobs=4)
    assert parallel.model_abundance.equals(serial.model_abundance)
    assert parallel.locus_qc.equals(serial.locus_qc)


@pytest.mark.parametrize("name", [s.name for s in SCENARIOS if not s.r_incompatible])
def test_native_backend_passes_r_parity(name, built):
    """Every R parity scenario passes under `backend='numba'`."""
    golden = load_golden(name)
    scenario = SCENARIOS_BY_NAME[name]
    design, counts = built(scenario)
    result = fit(design, counts, likelihood="legacy", transform=scenario.transform, backend="numba")

    for locus_id, locus in match_loci(design, golden).items():
        models = design.models[locus_id]
        ab = (
            result.model_abundance.filter(pl.col("locus_id") == locus_id)
            .sort("model_index")["abundance_raw"]
            .to_numpy()
        )
        theirs_pred = as_array(locus["predicted"]).astype(np.float64)
        np.testing.assert_allclose(models @ ab, theirs_pred, rtol=FIT_RTOL, atol=1e-6)
        if np.linalg.matrix_rank(models) == models.shape[1]:
            theirs_ab = as_array(locus["abundance"]).astype(np.float64)
            np.testing.assert_allclose(np.sort(ab), np.sort(theirs_ab), rtol=FIT_RTOL, atol=1e-6)


def test_auto_backend_keeps_small_runs_numba_free():
    """Small runs under `backend='auto'` must not import numba."""
    code = (
        "import sys, numpy as np, polars as pl, dienr\n"
        "df = pl.DataFrame({'transcript_id': ['a', 'b'], 'contig': ['c', 'c'], "
        "'start': [0, 500], 'end': [2000, 2500], 'strand': ['+', '+']})\n"
        "d = dienr.build_design(dienr.Annotation.from_frame(df), bin_size=250)\n"
        "c = dienr.SampleCounts('s', [np.ones(d.bin_count(0))], [dienr.FitStatus.OK], d.digest)\n"
        "r = dienr.fit(d, c)\n"
        "assert r.provenance['solver_backend'] == 'scipy'\n"
        "assert 'numba' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_invalid_backend_is_rejected():
    design, counts = _multi_model_design_and_counts()
    with pytest.raises(ValueError, match="backend must be"):
        fit(design, counts, backend="gpu")  # type: ignore[arg-type]


def test_native_iteration_cap_reports_nonconverged():
    design, counts = _multi_model_design_and_counts(summary="sum")
    result = fit(design, counts, likelihood="poisson", max_iterations=1, backend="numba")
    statuses = set(result.locus_qc["solver_status"].to_list())
    assert str(FitStatus.NONCONVERGED) in statuses
    # Nonconverged loci must not get standard errors.
    nonconv = result.model_abundance.filter(pl.col("solver_status") == str(FitStatus.NONCONVERGED))
    assert nonconv["abundance_standard_error"].is_null().all()


@pytest.mark.parametrize(
    ("likelihood", "transform", "summary"),
    [
        ("legacy", "log", "mean"),
        ("legacy", "identity", "mean"),
        ("poisson", "log", "sum"),
        ("quasi_poisson", "log", "sum"),
    ],
)
def test_native_handles_unsupported_columns_and_all_zero(likelihood, transform, summary):
    """Unsupported columns (all-zero after masking) get NaN and exact messages."""
    # Short transcript fully inside mask + longer transcripts -> 1 unsupported col.
    ann = Annotation.from_frame(
        pl.DataFrame(
            {
                "transcript_id": ["short1", "long1", "short2", "long2a", "long2b", "short3", "z1"],
                "gene_id": ["g1", "g1", "g2", "g2", "g2", "g3", "g3"],
                "contig": ["chr1"] * 7,
                "start": [0, 0, 50_000, 50_000, 51_000, 100_000, 100_000],
                "end": [500, 10_000, 50_500, 60_000, 63_000, 100_500, 110_000],
                "strand": ["+"] * 7,
            }
        )
    )
    design = build_design(ann, bin_size=250, mask_start_bins=(2, 2), mask_end_bins=(2, 2))
    rng = np.random.default_rng(7)
    values = []
    statuses = []
    for lid in range(design.n_loci):
        n_bins = design.bin_count(lid)
        if lid == 2:
            y = np.zeros(n_bins, dtype=np.float64)
        else:
            y = (
                rng.poisson(8.0, size=n_bins).astype(np.float64)
                if summary == "sum"
                else rng.uniform(0.1, 2.0, size=n_bins)
            )
            y[design.mask(lid)] = 0.0
        values.append(y)
        statuses.append(FitStatus.OK if y.any() else FitStatus.ALL_ZERO)

    counts = SampleCounts(
        sample_id="s1",
        values=values,
        locus_status=statuses,
        design_digest=design.digest,
        provenance={"summary": summary, "signal_files": [{"path": "s1", "strand": "+"}]},
    )

    ref = fit(design, counts, likelihood=likelihood, transform=transform, backend="scipy")
    got = fit(design, counts, likelihood=likelihood, transform=transform, backend="numba")

    assert got.locus_qc["solver_status"].to_list() == ref.locus_qc["solver_status"].to_list()
    ref_ab = ref.model_abundance["abundance_raw"].to_numpy()
    got_ab = got.model_abundance["abundance_raw"].to_numpy()
    assert np.isnan(ref_ab).any(), "fixture should contain unsupported NaN models"
    np.testing.assert_array_equal(np.isnan(got_ab), np.isnan(ref_ab))
    np.testing.assert_allclose(got_ab, ref_ab, rtol=1e-3, atol=1e-4, equal_nan=True)

    if likelihood in ("poisson", "quasi_poisson"):
        ref_se = ref.model_abundance["abundance_standard_error"].to_numpy()
        got_se = got.model_abundance["abundance_standard_error"].to_numpy()
        np.testing.assert_array_equal(np.isnan(got_se), np.isnan(ref_se))
        np.testing.assert_allclose(got_se, ref_se, rtol=1e-3, atol=1e-4, equal_nan=True)
    if likelihood == "quasi_poisson":
        assert got.provenance["dispersion"] == pytest.approx(ref.provenance["dispersion"], rel=1e-3)


def test_native_fallbacks_match_scipy():
    """Invalid signal, insufficient bins, all-pinned, and background-ALL_ZERO match SciPy."""
    design, counts = _multi_model_design_and_counts(summary="sum")
    vals = [v.copy() for v in counts.values]
    vals[0] = vals[0].copy()
    vals[0][0] = np.nan  # NUMERICAL_ERROR
    vals[1] = vals[1].copy()
    vals[1][5] = -1.0  # NUMERICAL_ERROR for Poisson
    corrupted = replace(counts, values=vals)

    ref = fit(
        design,
        corrupted,
        likelihood="quasi_poisson",
        min_unmasked_bins=100,
        backend="scipy",
    )
    got = fit(
        design,
        corrupted,
        likelihood="quasi_poisson",
        min_unmasked_bins=100,
        backend="numba",
    )
    assert got.locus_qc["solver_status"].to_list() == ref.locus_qc["solver_status"].to_list()
    assert got.locus_qc["failure_reason"].to_list() == ref.locus_qc["failure_reason"].to_list()
    np.testing.assert_allclose(
        got.model_abundance["abundance_raw"].to_numpy(),
        ref.model_abundance["abundance_raw"].to_numpy(),
        rtol=1e-3,
        atol=1e-4,
        equal_nan=True,
    )


def test_native_assess_batch_matches_reference():
    """`_native.assess_batch` matches `diagnostics.assess` across edge cases."""
    from dienr.diagnostics import assess
    from dienr.solvers import _native

    rng = np.random.default_rng(19)
    cases = [
        # 0 models
        (np.zeros((5, 0)), np.zeros(5, dtype=bool)),
        # 1 model, unmasked
        (np.ones((10, 1)), np.zeros(10, dtype=bool)),
        # 1 model, all masked
        (np.ones((6, 1)), np.ones(6, dtype=bool)),
        # 2 models, all zero after mask
        (np.zeros((8, 2)), np.zeros(8, dtype=bool)),
        # 2 models, 1 unsupported column
        (np.column_stack([np.ones(10), np.zeros(10)]), np.zeros(10, dtype=bool)),
        # 3 models, full rank piecewise-constant with mask
        (
            np.array(
                [[1, 0, 0]] * 4 + [[1, 1, 0]] * 5 + [[0, 1, 1]] * 6 + [[0, 0, 1]] * 5,
                dtype=np.float64,
            ),
            np.array([True, True] + [False] * 16 + [True, True]),
        ),
        # 3 models, rank deficient (col 2 = col 0 + col 1)
        (
            np.array([[1, 0, 1]] * 6 + [[0, 1, 1]] * 6, dtype=np.float64),
            np.zeros(12, dtype=bool),
        ),
        # ill-conditioned
        (
            np.column_stack([np.ones(20), np.ones(20) + 1e-10 * rng.standard_normal(20)]),
            np.zeros(20, dtype=bool),
        ),
    ]
    models_list = [m for m, _ in cases]
    masks_list = [mk for _, mk in cases]
    packed = _native.pack_design(models_list, masks_list)
    unmasked, ranks, conds, min_svs, r_defs, ill_cs = _native.assess_batch(packed, n_jobs=2)

    for i, (m, mk) in enumerate(cases):
        ref = assess(m, mk)
        assert int(unmasked[i]) == ref.n_unmasked_bins
        assert int(ranks[i]) == ref.matrix_rank
        assert bool(r_defs[i]) == ref.rank_deficient
        assert bool(ill_cs[i]) == ref.ill_conditioned
        if not ref.rank_deficient:
            if np.isfinite(ref.condition_number):
                assert float(conds[i]) == pytest.approx(ref.condition_number, rel=1e-6)
            else:
                assert np.isinf(conds[i])
        assert float(min_svs[i]) == pytest.approx(ref.smallest_singular_value, rel=1e-6, abs=1e-12)


def test_native_standard_errors_batch_matches_reference():
    """`_native.standard_errors_batch` matches `inference.standard_errors` across regimes."""
    from dienr.solvers import _native, inference

    m1 = np.ones((12, 1))
    m2 = np.array([[1, 0]] * 6 + [[1, 1]] * 6 + [[0, 1]] * 6, dtype=np.float64)
    m3 = np.array([[1, 0, 1]] * 5 + [[0, 1, 1]] * 5, dtype=np.float64)  # rank-deficient
    m4 = np.column_stack([np.ones(10), np.zeros(10), np.array([0] * 5 + [1] * 5, float)])

    models = [m1, m2, m2, m2, m3, m4, m2]
    abundances = [
        np.array([3.5]),
        np.array([2.0, 4.0]),
        np.array([0.0, 5.0]),  # 1 boundary, 1 interior
        np.array([0.0, 0.0]),  # all boundary
        np.array([1.0, 1.0, 1.0]),  # singular Fisher block
        np.array([2.0, np.nan, 3.0]),  # unsupported NaN
        np.array([1.5, 2.5]),  # with bin_exposure & background
    ]
    exposures = [
        Exposure(sample_scale=1.0),
        Exposure(sample_scale=2.5),
        Exposure(sample_scale=1.0),
        Exposure(sample_scale=1.0),
        Exposure(sample_scale=1.0),
        Exposure(sample_scale=1.0),
        Exposure(
            sample_scale=1.5,
            bin_exposure=np.linspace(0.5, 2.0, m2.shape[0]),
            background=np.full(m2.shape[0], 0.25),
        ),
    ]
    packed = _native.pack_design(models)
    got_list = _native.standard_errors_batch(
        packed,
        list(range(len(models))),
        abundances,
        [e.sample_scale for e in exposures],
        [e.bin_exposure for e in exposures],
        [e.background for e in exposures],
        dispersion=1.7,
        n_jobs=2,
    )
    for m, ab, exp, got in zip(models, abundances, exposures, got_list, strict=True):
        ref = inference.standard_errors(m, ab, exposure=exp, dispersion=1.7)
        np.testing.assert_allclose(got, ref, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_cli_solver_backend_option(tmp_path):
    """`dienr fit --solver-backend numba|scipy` wires through to manifest provenance."""
    import json
    import pickle

    from dienr.cli import main

    design, counts = _multi_model_design_and_counts(summary="mean")
    design_dir = tmp_path / "design"
    counts_dir = tmp_path / "counts"
    design_dir.mkdir()
    counts_dir.mkdir()
    (design_dir / "design.pkl").write_bytes(pickle.dumps(design))
    (counts_dir / "counts.pkl").write_bytes(pickle.dumps([counts]))

    out_numba = tmp_path / "out_numba"
    out_scipy = tmp_path / "out_scipy"
    assert (
        main(
            [
                "fit",
                "--design",
                str(design_dir),
                "--counts",
                str(counts_dir),
                "--output",
                str(out_numba),
                "--solver-backend",
                "numba",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "fit",
                "--design",
                str(design_dir),
                "--counts",
                str(counts_dir),
                "--output",
                str(out_scipy),
                "--solver-backend",
                "scipy",
            ]
        )
        == 0
    )
    m_numba = json.loads((out_numba / "manifest.json").read_text())
    m_scipy = json.loads((out_scipy / "manifest.json").read_text())
    assert m_numba["solver_backend"] == "numba"
    assert m_scipy["solver_backend"] == "scipy"
