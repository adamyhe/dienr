"""Tests for figwig (.fw) support across counting, strand checks, shape, runon, and CLI."""

from __future__ import annotations

import pickle
from pathlib import Path

import figwig
import numpy as np
import polars as pl
import pytest

from dienr.annotation import Annotation
from dienr.cli import main
from dienr.counts import (
    SignalFile,
    count_sample,
    count_samples,
    declared_contigs,
    open_signal,
    read_binned,
    read_loci_binned,
)
from dienr.design import build_design
from dienr.pipeline import fit
from dienr.runon import RunonConfig, fit_runon_tail
from dienr.shape import ShapeConfig, fit_shape_profile
from dienr.status import FitStatus
from dienr.strand import check_strand_orientation

from .fixtures.bigwig import write_intervals

_SUMMARIES = ("sum", "mean", "min", "max", "std")


def _write_bw_and_fw_nan(
    tmp_path: Path,
    chrom_sizes: dict[str, int],
    intervals: list[tuple[str, int, int, float]],
    *,
    stem: str = "sig",
) -> tuple[Path, Path]:
    """Write identical sparse intervals to a BigWig and a missing=nan .fw."""
    bw = write_intervals(tmp_path / f"{stem}.bw", chrom_sizes, intervals)
    fw = tmp_path / f"{stem}.fw"
    with figwig.FigWigWriter(
        str(fw),
        chrom_sizes,
        [{"name": stem, "dtype": "float32"}],
        attributes={"missing": "nan"},
    ) as w:
        for chrom, length in chrom_sizes.items():
            arr = np.full(length, np.nan, dtype=np.float32)
            for c, start, end, val in intervals:
                if c == chrom:
                    arr[start:end] = val
            w.write(chrom, [0], arr[None, None, :])
    return bw, fw


def _write_cohort_fw(
    path: Path,
    chrom_sizes: dict[str, int],
    samples_data: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]],
    *,
    order: str = "positions",
    negate_minus: bool = False,
) -> Path:
    """Write a multi-sample stranded `.fw` file mimicking `figwig bam2fw`.

    `samples_data[sample_id][strand][chrom] = (positions, counts)`.
    """
    tracks = []
    track_order: list[tuple[str, str]] = []
    for sample_id in samples_data:
        for strand in ("+", "-"):
            dtype = "int16" if (strand == "-" and negate_minus) else "uint16"
            tracks.append({"name": f"{sample_id}.{strand}", "strand": strand, "dtype": dtype})
            track_order.append((sample_id, strand))

    with figwig.FigWigWriter(str(path), chrom_sizes, tracks, order=order) as w:
        if order == "positions":
            for chrom in chrom_sizes:
                pos_parts = []
                tr_parts = []
                val_parts = []
                for t_idx, (sample_id, strand) in enumerate(track_order):
                    pos, vals = samples_data[sample_id][strand].get(
                        chrom, (np.empty(0, np.int64), np.empty(0, np.int32))
                    )
                    if pos.size:
                        pos_parts.append(pos.astype(np.int64))
                        tr_parts.append(np.full(pos.size, t_idx, dtype=np.int32))
                        v = vals.astype(np.int32)
                        if strand == "-" and negate_minus:
                            v = -v
                        val_parts.append(v)
                if pos_parts:
                    w.write_sparse(
                        chrom,
                        np.concatenate(pos_parts),
                        np.concatenate(tr_parts),
                        np.concatenate(val_parts),
                    )
        else:
            for t_idx, (sample_id, strand) in enumerate(track_order):
                for chrom in chrom_sizes:
                    pos, vals = samples_data[sample_id][strand].get(
                        chrom, (np.empty(0, np.int64), np.empty(0, np.int32))
                    )
                    if pos.size:
                        v = vals.astype(np.int32)
                        if strand == "-" and negate_minus:
                            v = -v
                        w.write_sparse(
                            chrom,
                            pos.astype(np.int64),
                            np.full(pos.size, t_idx, dtype=np.int32),
                            v,
                        )
    return path


@pytest.mark.parametrize("summary", _SUMMARIES)
@pytest.mark.parametrize("bin_size", [37, 250])
def test_fw_missing_nan_matches_bigwig_for_every_summary(tmp_path, summary, bin_size):
    """A `.fw` written with `missing=nan` matches BigWig bit-for-bit on all 5 summaries."""
    sizes = {"c1": 20_003, "c2": 12_011}
    rng = np.random.default_rng(13)
    intervals = []
    for chrom, length in sizes.items():
        pos = 0
        while True:
            pos += int(rng.integers(0, 80))
            if pos >= length:
                break
            end = min(pos + int(rng.integers(1, 50)), length)
            val = float(rng.choice([0.0, 1.0, 3.0, -2.0, -4.5]))
            intervals.append((chrom, pos, end, val))
            pos = end

    bw, fw = _write_bw_and_fw_nan(tmp_path, sizes, intervals)
    assert declared_contigs(fw) == declared_contigs(bw)

    windows = [
        ("c1", 0, 20),
        ("c1", 5_000, 35),
        ("c2", 1_000, 18),
        ("c1", sizes["c1"] - 7 * bin_size, 7),
    ]
    bw_reader = open_signal(bw)
    fw_reader = open_signal(fw)
    batched_bw = read_loci_binned(bw_reader, windows, bin_size, summary=summary, n_jobs=2)
    batched_fw = read_loci_binned(fw_reader, windows, bin_size, summary=summary, n_jobs=2)

    for (chrom, start, n_bins), got_bw, got_fw in zip(windows, batched_bw, batched_fw, strict=True):
        np.testing.assert_allclose(got_fw, got_bw, rtol=1e-6, atol=1e-6)
        single_fw = read_binned(
            fw, chrom, start, start + n_bins * bin_size, n_bins, summary=summary
        )
        np.testing.assert_allclose(single_fw, got_fw, rtol=1e-12, atol=1e-12)

    # Non-multiple width and contig overrun match BigWig too.
    overrun_bw = read_binned(bw, "c1", sizes["c1"] - 300, sizes["c1"] + 700, 4, summary=summary)
    overrun_fw = read_binned(fw, "c1", sizes["c1"] - 300, sizes["c1"] + 700, 4, summary=summary)
    np.testing.assert_allclose(overrun_fw, overrun_bw, rtol=1e-6, atol=1e-6)

    uneven_bw = read_binned(bw, "c1", 100, 1_000, 7, summary=summary)
    uneven_fw = read_binned(fw, "c1", 100, 1_000, 7, summary=summary)
    np.testing.assert_allclose(uneven_fw, uneven_bw, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("order", ["positions", "tracks"])
@pytest.mark.parametrize("negate_minus", [False, True])
def test_cohort_fw_count_samples_matches_bigwigs_and_fits(tmp_path, order, negate_minus):
    """Multi-sample `.fw` batched counting matches per-sample BigWigs identically."""
    chrom_sizes = {"chr1": 60_000, "chr2": 40_000}
    ann = Annotation.from_frame(
        pl.DataFrame(
            {
                "transcript_id": ["p1", "p2", "m1", "m2", "edge", "absent"],
                "gene_id": ["g1", "g1", "g2", "g2", "g3", "g4"],
                "contig": ["chr1", "chr1", "chr1", "chr1", "chr2", "chrMissing"],
                "start": [2_000, 3_000, 30_000, 31_000, 39_100, 1_000],
                "end": [12_000, 15_000, 42_000, 46_000, 40_200, 8_000],
                "strand": ["+", "+", "-", "-", "+", "+"],
            }
        )
    )
    design = build_design(ann, bin_size=250, mask_start_bins=(1, 1), mask_end_bins=(1, 1))

    rng = np.random.default_rng(42)
    samples_data: dict[str, dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]] = {}
    bw_specs: list[tuple[str, tuple[SignalFile, SignalFile], float]] = []
    for s_idx, sid in enumerate(["s1", "s2", "s3"]):
        samples_data[sid] = {"+": {}, "-": {}}
        bw_pair = []
        for strand in ("+", "-"):
            intervals = []
            for chrom, length in chrom_sizes.items():
                pos = np.sort(rng.choice(length, size=1_500, replace=False)).astype(np.int64)
                vals = rng.integers(1, 6, size=pos.size, dtype=np.int32)
                samples_data[sid][strand][chrom] = (pos, vals)
                sign = -1.0 if (strand == "-" and negate_minus) else 1.0
                for p, v in zip(pos, vals, strict=True):
                    intervals.append((chrom, int(p), int(p) + 1, sign * float(v)))
            bw_p = write_intervals(tmp_path / f"{sid}_{strand}.bw", chrom_sizes, intervals)
            bw_pair.append(SignalFile(bw_p, strand))
        bw_specs.append((sid, (bw_pair[0], bw_pair[1]), 1.0 + 0.5 * s_idx))

    cohort_fw = _write_cohort_fw(
        tmp_path / f"cohort_{order}.fw",
        chrom_sizes,
        samples_data,
        order=order,
        negate_minus=negate_minus,
    )
    fw_specs = [
        (
            sid,
            (
                SignalFile(cohort_fw, "+", track=f"{sid}.+"),
                SignalFile(cohort_fw, "-", track=f"{sid}.-"),
            ),
            exp,
        )
        for sid, _, exp in bw_specs
    ]

    # Sum must match BigWig bit-for-bit across every sample (including overrun and missing contig).
    bw_counts = count_samples(design, bw_specs, summary="sum", n_jobs=2)
    fw_counts = count_samples(design, fw_specs, summary="sum", n_jobs=2)
    for bc, fc in zip(bw_counts, fw_counts, strict=True):
        assert fc.sample_id == bc.sample_id
        assert fc.exposure == bc.exposure
        assert fc.locus_status == bc.locus_status
        assert fc.provenance["signal_files"][0]["format"] == "figwig"
        assert fc.provenance["signal_files"][0]["track"] == f"{bc.sample_id}.+"
        for bv, fv in zip(bc.values, fc.values, strict=True):
            np.testing.assert_allclose(fv, bv, rtol=1e-12, atol=1e-12, equal_nan=True)
        np.testing.assert_allclose(
            fc.totals_all_bins, bc.totals_all_bins, rtol=1e-12, atol=1e-12, equal_nan=True
        )

    # Integer-track mean fast path equals per-base mean over in-contig bases.
    fw_mean = count_samples(design, fw_specs, summary="mean", n_jobs=2)
    for fc_sum, fc_mean in zip(fw_counts, fw_mean, strict=True):
        for lid in range(design.n_loci):
            if fc_sum.locus_status[lid] is FitStatus.MISSING_CONTIG:
                assert np.isnan(fc_mean.values[lid]).all()
                continue
            contig = design.loci["contig"][lid]
            win_start = design.window_start(lid)
            nb = design.bin_count(lid)
            clen = chrom_sizes[contig]
            b_starts = win_start + np.arange(nb, dtype=np.int64) * 250
            n_in = np.clip(clen - b_starts, 0, 250)
            expected = np.divide(
                fc_sum.values[lid], n_in, out=np.zeros(nb, dtype=np.float64), where=n_in > 0
            )
            np.testing.assert_allclose(fc_mean.values[lid], expected, rtol=1e-12, atol=1e-12)

    # End-to-end Poisson fit agrees identically.
    r_bw = fit(design, bw_counts, likelihood="quasi_poisson")
    r_fw = fit(design, fw_counts, likelihood="quasi_poisson")
    np.testing.assert_allclose(
        r_fw.model_abundance["abundance_raw"].to_numpy(),
        r_bw.model_abundance["abundance_raw"].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )


def test_two_track_stranded_fw_auto_resolves_by_strand(tmp_path):
    """A 2-track `.fw` file with `strand` attributes resolves tracks without specifying `track`."""
    chrom_sizes = {"chr1": 20_000}
    data = {
        "s1": {
            "+": {"chr1": (np.arange(1_000, 6_000, 10), np.full(500, 3, dtype=np.int32))},
            "-": {"chr1": (np.arange(11_000, 16_000, 10), np.full(500, 4, dtype=np.int32))},
        }
    }
    fw = _write_cohort_fw(tmp_path / "single_sample.fw", chrom_sizes, data, negate_minus=True)
    ann = Annotation.from_frame(
        pl.DataFrame(
            {
                "transcript_id": ["p", "m"],
                "contig": ["chr1", "chr1"],
                "start": [1_000, 11_000],
                "end": [6_000, 16_000],
                "strand": ["+", "-"],
            }
        )
    )
    design = build_design(ann, bin_size=250)
    # No `track=` passed: auto-resolved via track["strand"] attribute!
    counts = count_sample(
        design, "s1", (SignalFile(fw, "+"), SignalFile(fw, "-")), summary="sum", n_jobs=1
    )
    assert counts.values[0].sum() == pytest.approx(500 * 3)
    assert counts.values[1].sum() == pytest.approx(500 * 4)


def test_fw_track_resolution_errors_and_bw_track_rejection(tmp_path):
    """Ambiguous multi-track `.fw`, bad track name/index, and `track=` on `.bw` fail loudly."""
    chrom_sizes = {"chr1": 5_000}
    bw = write_intervals(tmp_path / "a.bw", chrom_sizes, [("chr1", 0, 100, 1.0)])
    with pytest.raises(ValueError, match="only valid for figwig"):
        open_signal(SignalFile(bw, "+", track="t0"))
    with pytest.raises(ValueError, match="only valid for figwig"):
        read_binned(bw, "chr1", 0, 500, 2, track="t0")

    data = {
        "s1": {"+": {"chr1": (np.array([10]), np.array([1]))}, "-": {}},
        "s2": {"+": {"chr1": (np.array([20]), np.array([2]))}, "-": {}},
    }
    fw = _write_cohort_fw(tmp_path / "multi.fw", chrom_sizes, data)
    with pytest.raises(ValueError, match="figwig file has 4 tracks"):
        open_signal(SignalFile(fw, "+"))
    with pytest.raises(ValueError, match="not found"):
        open_signal(SignalFile(fw, "+", track="does_not_exist"))
    with pytest.raises(ValueError, match="out of range"):
        open_signal(SignalFile(fw, "+", track=99))
    with pytest.raises(KeyError):
        read_binned(fw, "chrNope", 0, 500, 2, track="s1.+")

    # Direct FigWigReader works in read_loci_binned and read_binned too.
    r = figwig.FigWigReader(str(fw))
    got = read_loci_binned(r, [("chr1", 0, 2)], 250, summary="sum", track="s2.+", n_jobs=1)
    assert got[0][0] == 2.0
    assert read_binned(fw, "chr1", 0, 500, 2, summary="sum", reader=r, track=0)[0] == 1.0


def test_fw_works_with_strand_check_runon_and_shape(tmp_path):
    """`check_strand_orientation`, `fit_runon_tail`, and `fit_shape_profile` accept `.fw`."""
    chrom_sizes = {"chr1": 1_500_000}
    rows = []
    plus_pos = []
    plus_val = []
    minus_pos = []
    minus_val = []
    for i in range(25):
        base = 20_000 + i * 50_000
        strand = "+" if i % 2 == 0 else "-"
        start, end = base, base + 20_000
        rows.append(
            {
                "transcript_id": f"tx{i}",
                "gene_id": f"g{i}",
                "contig": "chr1",
                "start": start,
                "end": end,
                "strand": strand,
            }
        )
        # Body signal + decaying run-on tail past PAS.
        body = np.arange(start, end, 25, dtype=np.int64)
        tail = (
            np.arange(end, end + 5_000, 50, dtype=np.int64)
            if strand == "+"
            else np.arange(start - 5_000, start, 50, dtype=np.int64)
        )
        if strand == "+":
            plus_pos.extend([body, tail])
            plus_val.extend([np.full(body.size, 4, np.int32), np.full(tail.size, 2, np.int32)])
        else:
            minus_pos.extend([body, tail])
            minus_val.extend([np.full(body.size, 4, np.int32), np.full(tail.size, 2, np.int32)])

    ann = Annotation.from_frame(pl.DataFrame(rows))
    design = build_design(ann, bin_size=250)
    fw = _write_cohort_fw(
        tmp_path / "exp.fw",
        chrom_sizes,
        {
            "exp": {
                "+": {"chr1": (np.sort(np.concatenate(plus_pos)), np.concatenate(plus_val))},
                "-": {"chr1": (np.sort(np.concatenate(minus_pos)), np.concatenate(minus_val))},
            }
        },
        negate_minus=True,
    )
    signal = (SignalFile(fw, "+"), SignalFile(fw, "-"))

    check = check_strand_orientation(design, signal, n_jobs=2)
    assert check.verdict == "ok"
    assert check.sense_fraction > 0.95

    tail_fit = fit_runon_tail(
        ann,
        signal,
        config=RunonConfig(bin_size=250, tail_bases=5_000, min_length=15_000, buffer_bases=5_000),
        n_jobs=2,
    )
    assert tail_fit.n_genes >= 20
    assert tail_fit.mass > 0.0

    profile = fit_shape_profile(
        ann,
        signal,
        config=ShapeConfig(
            bin_size=250, head_bases=5_000, tail_bases=5_000, min_covered_fraction=0.1
        ),
    )
    assert profile.n_genes >= 20


def test_cli_count_accepts_cohort_figwig_csv(tmp_path):
    """`dienr count` accepts a `figwig` + `track_plus`/`track_minus` sample sheet."""
    chrom_sizes = {"chr1": 1_200_000}
    rows = []
    plus_pos = []
    minus_pos = []
    for i in range(24):
        base = 10_000 + i * 45_000
        strand = "+" if i % 2 == 0 else "-"
        rows.append(
            {
                "transcript_id": f"tx{i}",
                "gene_id": f"g{i}",
                "contig": "chr1",
                "start": base,
                "end": base + 10_000,
                "strand": strand,
            }
        )
        pts = np.arange(base, base + 10_000, 50, dtype=np.int64)
        if strand == "+":
            plus_pos.append(pts)
        else:
            minus_pos.append(pts)

    ann = Annotation.from_frame(pl.DataFrame(rows))
    design = build_design(ann, bin_size=250)
    design_dir = tmp_path / "design"
    design_dir.mkdir()
    (design_dir / "design.pkl").write_bytes(pickle.dumps(design))

    p_all = np.sort(np.concatenate(plus_pos))
    m_all = np.sort(np.concatenate(minus_pos))
    cohort = _write_cohort_fw(
        tmp_path / "cohort.fw",
        chrom_sizes,
        {
            "s1": {
                "+": {"chr1": (p_all, np.full(p_all.size, 3, np.int32))},
                "-": {"chr1": (m_all, np.full(m_all.size, 2, np.int32))},
            },
            "s2": {
                "+": {"chr1": (p_all, np.full(p_all.size, 5, np.int32))},
                "-": {"chr1": (m_all, np.full(m_all.size, 4, np.int32))},
            },
        },
        negate_minus=True,
    )

    csv_path = tmp_path / "samples.csv"
    csv_path.write_text(
        "sample_id,figwig,track_plus,track_minus,exposure\n"
        f"s1,{cohort},s1.+,s1.-,1.0\n"
        f"s2,{cohort},s2.+,s2.-,2.0\n"
    )
    out_dir = tmp_path / "counts"
    assert (
        main(
            [
                "count",
                "--design",
                str(design_dir),
                "--samples",
                str(csv_path),
                "--output",
                str(out_dir),
                "--summary",
                "sum",
                "--threads",
                "2",
            ]
        )
        == 0
    )
    samples = pickle.loads((out_dir / "counts.pkl").read_bytes())
    assert [s.sample_id for s in samples] == ["s1", "s2"]
    assert samples[1].exposure == 2.0
    assert samples[1].total_signal() > samples[0].total_signal()
