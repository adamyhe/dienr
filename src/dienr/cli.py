"""Workflow-oriented command-line interface.

Build, count and fit are separate subcommands so annotation geometry is
computed once and cached by a workflow engine, rather than recomputed per
cohort (plan section 11).

The process exits nonzero when the fraction of failed loci exceeds
``--max-failure-fraction``, so a run that quietly failed most of its loci
cannot pass for a successful one.
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from . import __version__
from .annotation import Annotation, read_annotation
from .contigs import ContigMap, check_stranded_contigs, rename_contigs
from .counts import VALUE_KINDS, SignalFile, count_samples, declared_contigs
from .design import Design, build_design
from .pipeline import fit, status_report
from .results import FitResult
from .runon import RunonConfig, RunonTail, apply_runon_tail
from .runon import fit_runon_tail as _fit_runon_tail
from .shape import ShapeConfig, ShapeProfile, applied_dynamic_range, apply_shape_profile
from .shape import fit_shape_profile as _fit_shape_profile
from .solvers.legacy import LOG_OFFSET
from .solvers.penalties import Penalty
from .strand import check_strand_orientation

#: Filename for a serialized `Design` inside a design directory.
DESIGN_FILENAME = "design.pkl"

#: Filename for serialized `SampleCounts` inside a counts directory.
COUNTS_FILENAME = "counts.pkl"

#: Filename for a serialized `ShapeProfile` inside a profile directory.
SHAPE_FILENAME = "shape_profile.pkl"

#: Filename for a serialized `RunonTail` inside a run-on directory.
RUNON_FILENAME = "runon_tail.pkl"


def _add_design_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--bin-size", type=int, default=250, help="bin width in bases")
    parser.add_argument(
        "--distance",
        type=int,
        default=None,
        help="locus-grouping gap threshold (default: bin size)",
    )
    parser.add_argument(
        "--mask-start-bins",
        type=int,
        nargs=2,
        default=(0, 0),
        metavar=("INSIDE", "OUTSIDE"),
        help="bins masked at each transcript's 5' end",
    )
    parser.add_argument(
        "--mask-end-bins",
        type=int,
        nargs=2,
        default=(0, 0),
        metavar=("INSIDE", "OUTSIDE"),
        help="bins masked at each transcript's 3' end",
    )
    parser.add_argument(
        "--mask-tss",
        type=int,
        nargs=2,
        default=None,
        metavar=("UPSTREAM", "DOWNSTREAM"),
        help="bases masked around each TSS, along the direction of "
        "transcription (preferred over --mask-start-bins)",
    )
    parser.add_argument(
        "--mask-pas",
        type=int,
        nargs=2,
        default=None,
        metavar=("UPSTREAM", "DOWNSTREAM"),
        help="bases masked around each PAS",
    )
    parser.add_argument(
        "--bin-operation",
        choices=("round", "floor", "ceiling"),
        default="round",
        help="rounding applied to fractional bin occupancy",
    )


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser."""
    parser = argparse.ArgumentParser(
        prog="dienr",
        description="Deconvolution of Isoform Expression from Nascent RNAs",
    )
    parser.add_argument("--version", action="version", version=f"dienr {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    design = subparsers.add_parser(
        "build-design", help="build reusable locus geometry from an annotation"
    )
    design.add_argument("--gtf", required=True, type=Path, help="GTF/GFF annotation")
    _add_contig_map_argument(design)
    design.add_argument("--output", required=True, type=Path, help="output directory")
    design.add_argument(
        "--shape-profile",
        type=Path,
        default=None,
        help=(
            "NOT RECOMMENDED. Directory from 'dienr shape-profile'. Reweights "
            "every model column by measured relative density. In validation "
            "this was a wash on simulated data, did not improve on a run-on "
            "tail, and made held-out fit 16%% worse on real PRO-seq (plan "
            "18.8, 18.13, 18.14). Fit a profile to inspect it; use "
            "--runon-tail to change the design"
        ),
    )
    design.add_argument(
        "--runon-tail",
        type=Path,
        default=None,
        help=(
            "EXPERIMENTAL, not recommended. Directory from 'dienr runon-tail'. "
            "Adds the fitted read-through signal past each model's PAS; it made "
            "isoform calls worse on real data (plan 18.26)"
        ),
    )
    _add_design_options(design)

    count = subparsers.add_parser(
        "count", help="aggregate stranded BigWig or figwig (.fw) signal into bins"
    )
    count.add_argument("--design", required=True, type=Path, help="design directory")
    count.add_argument(
        "--samples",
        required=True,
        type=Path,
        help="CSV with sample_id plus either (bigwig_plus, bigwig_minus) or figwig, "
        "and optionally track_plus, track_minus, value_kind, exposure",
    )
    count.add_argument("--output", required=True, type=Path)
    count.add_argument(
        "--summary",
        choices=("sum", "mean"),
        default="mean",
        help="per-bin statistic. 'mean' (default) matches the R reference, "
        "whose add_data hardcodes it, so the default pipeline reproduces it. "
        "Count likelihoods need 'sum'; 'dienr fit' rejects the mismatch.",
    )
    count.add_argument(
        "--threads",
        type=_positive_int,
        default=8,
        help="threads for reading and binning each BigWig (default 8). Samples "
        "are counted one after another; this parallelizes within a sample.",
    )
    count.add_argument(
        "--allow-contig-mismatch",
        action="store_true",
        help=(
            "count even if no locus's contig is in the BigWigs (every locus is then "
            "missing_contig). By default that is refused, since it almost always means "
            "the annotation and BigWigs use different naming; see --contig-map"
        ),
    )
    count.add_argument(
        "--allow-strand-mismatch",
        action="store_true",
        help=(
            "count even if the plus/minus files look swapped. By default each sample's "
            "gene-body signal is checked for being mostly in the declared-sense file, "
            "and a sample that fails is refused"
        ),
    )

    fit_parser = subparsers.add_parser("fit", help="estimate abundances")
    fit_parser.add_argument("--design", required=True, type=Path)
    fit_parser.add_argument("--counts", required=True, type=Path)
    fit_parser.add_argument("--output", required=True, type=Path)
    fit_parser.add_argument(
        "--log-offset",
        type=float,
        default=LOG_OFFSET,
        help=(
            "EXPERIMENTAL. Constant c in the legacy log transform log(y + c), on "
            "the scale of --summary (default 0.001, DENR's; keep it for R parity)"
        ),
    )
    fit_parser.add_argument(
        "--jobs",
        type=_positive_int,
        default=_default_jobs(),
        help=(
            "worker processes fitting loci in parallel (default: 4, or fewer if "
            "fewer CPUs are available to this process). Results are identical for "
            "any value; beyond 4 the single-threaded remainder dominates (plan 14.5)"
        ),
    )
    fit_parser.add_argument(
        "--blas-threads",
        type=_blas_threads,
        default=1,
        metavar="N|auto",
        help=(
            "threads BLAS may use while fitting (default 1: each locus is a tiny "
            "problem, and more threads made fitting slower, plan 14.4); 'auto' "
            "leaves the BLAS library's own setting"
        ),
    )
    fit_parser.add_argument(
        "--solver-backend",
        choices=("auto", "scipy", "numba"),
        default="auto",
        help=(
            "multi-model solver backend (default: auto, which uses the compiled "
            "Numba Projected-Newton loop for genome-scale batches and SciPy "
            "L-BFGS-B for small runs)"
        ),
    )
    fit_parser.add_argument(
        "--likelihood",
        choices=("legacy", "poisson", "quasi_poisson"),
        default="legacy",
        help="legacy least squares (default: DENR's objective, with R parity); "
        "EXPERIMENTAL: poisson, or quasi_poisson, which gives the same abundances "
        "as poisson with standard errors scaled by a pooled dispersion",
    )
    fit_parser.add_argument("--transform", choices=("log", "identity"), default="log")
    fit_parser.add_argument(
        "--penalty",
        choices=("none", "ridge", "lasso", "elastic_net"),
        default="none",
        help="EXPERIMENTAL and unvalidated; count likelihoods only",
    )
    fit_parser.add_argument("--lambda1", type=float, default=0.0, help="L1 weight")
    fit_parser.add_argument("--lambda2", type=float, default=0.0, help="L2 weight")
    fit_parser.add_argument(
        "--use-bin-exposure",
        action="store_true",
        help="treat effective bin length as exposure (count likelihoods only)",
    )
    fit_parser.add_argument(
        "--inactive-transcripts",
        type=Path,
        default=None,
        help="file with one transcript id per line to pin at zero",
    )
    fit_parser.add_argument(
        "--max-failure-fraction",
        type=float,
        default=1.0,
        help="exit nonzero if more than this fraction of fits failed",
    )

    shape = subparsers.add_parser(
        "shape-profile",
        help=(
            "measure relative polymerase density along isolated genes "
            "(for inspection; applying it to a design isn't recommended)"
        ),
    )
    shape.add_argument("--gtf", required=True, type=Path, help="GTF/GFF annotation")
    _add_contig_map_argument(shape)
    shape.add_argument("--bigwig-plus", required=True, type=Path)
    shape.add_argument(
        "--bigwig-minus",
        required=True,
        type=Path,
        help=(
            "minus-strand BigWig or figwig (.fw). Required, and genuinely used: the R "
            "reference reads minus-strand genes from the plus file, which "
            "leaves most training curves empty and the profile flat"
        ),
    )
    shape.add_argument("--track-plus", default=None, help="track name inside a .fw plus file")
    shape.add_argument("--track-minus", default=None, help="track name inside a .fw minus file")
    shape.add_argument("--output", required=True, type=Path, help="output directory")
    shape.add_argument("--bin-size", type=int, default=250)
    shape.add_argument("--head-bases", type=int, default=10_000)
    shape.add_argument("--tail-bases", type=int, default=5_000)
    shape.add_argument(
        "--span",
        type=float,
        default=ShapeConfig().span,
        help=(
            "fraction of observations per smoothing neighbourhood. The "
            "reference's 0.4 is thirty times wider than a pausing peak and "
            "flattens it; the default here is smaller on purpose"
        ),
    )
    shape.add_argument(
        "--min-bandwidth",
        type=float,
        default=None,
        help=(
            "floor on the smoothing half-width in rescaled-position units; "
            "defaults to two head bins, so the profile is never fitted more "
            "finely than the bins it multiplies"
        ),
    )
    shape.add_argument(
        "--min-length",
        type=int,
        default=None,
        help="shortest training gene; defaults to head + tail",
    )
    shape.add_argument("--min-locus-fraction", type=float, default=0.9)
    shape.add_argument("--min-covered-fraction", type=float, default=0.5)
    shape.add_argument("--min-mean-signal", type=float, default=0.1)
    shape.add_argument(
        "--normalization", choices=("body_median", "whole_mean"), default="body_median"
    )
    shape.add_argument(
        "--allow-short-genes",
        action="store_true",
        help="accept genes shorter than head + tail, which contribute no body positions",
    )

    runon = subparsers.add_parser(
        "runon-tail",
        help="(experimental) fit a shared read-through tail past the PAS from isolated genes",
    )
    runon.add_argument("--gtf", required=True, type=Path, help="GTF/GFF annotation")
    _add_contig_map_argument(runon)
    runon.add_argument("--bigwig-plus", required=True, type=Path)
    runon.add_argument("--bigwig-minus", required=True, type=Path)
    runon.add_argument("--track-plus", default=None, help="track name inside a .fw plus file")
    runon.add_argument("--track-minus", default=None, help="track name inside a .fw minus file")
    runon.add_argument("--output", required=True, type=Path, help="output directory")
    defaults = RunonConfig()
    runon.add_argument("--bin-size", type=int, default=defaults.bin_size)
    runon.add_argument(
        "--tail-bases",
        type=int,
        default=defaults.tail_bases,
        help="tail length past the PAS, a multiple of --bin-size (default 15 kb)",
    )
    runon.add_argument(
        "--buffer-bases",
        type=int,
        default=defaults.buffer_bases,
        help="training genes need no other same-strand transcript this close",
    )
    runon.add_argument("--min-length", type=int, default=defaults.min_length)
    runon.add_argument(
        "--min-body-signal",
        type=float,
        default=defaults.min_body_signal,
        help="minimum mean summed signal per body bin for a training gene",
    )
    runon.add_argument("--threads", type=_positive_int, default=8)

    validate = subparsers.add_parser("validate", help="check a results directory")
    validate.add_argument("--results", required=True, type=Path)
    validate.add_argument("--max-failure-fraction", type=float, default=1.0)

    return parser


def _load_design(directory: Path) -> Design:
    path = directory / DESIGN_FILENAME
    if not path.exists():
        raise SystemExit(f"{directory}: no {DESIGN_FILENAME}; run 'dienr build-design' first")
    with path.open("rb") as handle:
        return pickle.load(handle)


def _default_jobs() -> int:
    """4 fitting workers, capped by the CPUs this process may use (Slurm-aware)."""
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not on Linux
        available = os.cpu_count() or 1
    return max(1, min(4, available))


def _blas_threads(value: str) -> int | None:
    if value == "auto":
        return None
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("--blas-threads must be >= 1 or 'auto'")
    return number


def _add_contig_map_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--contig-map",
        default=None,
        metavar="FILE|PRESET",
        help=(
            "rename annotation contigs to match the BigWigs: a two-column "
            "old<TAB>new file, or a preset (ensembl-to-ucsc, ucsc-to-ensembl; "
            "primary chromosomes only). Recorded in the design and results"
        ),
    )


def _read_annotation(args: argparse.Namespace) -> Annotation:
    annotation = read_annotation(args.gtf)
    if args.contig_map is None:
        return annotation
    try:
        contig_map = ContigMap.load(args.contig_map)
        annotation, report = rename_contigs(annotation, contig_map)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error
    print(f"contig map {contig_map.source} ({contig_map.digest}): {report.message()}")
    return annotation


def _load_shape_profile(directory: Path) -> ShapeProfile:
    path = directory / SHAPE_FILENAME
    if not path.exists():
        raise SystemExit(f"{directory}: no {SHAPE_FILENAME}; run 'dienr shape-profile' first")
    with path.open("rb") as handle:
        profile: ShapeProfile = pickle.load(handle)
    return profile


def cmd_shape_profile(args: argparse.Namespace) -> int:
    annotation = _read_annotation(args)
    config = ShapeConfig(
        bin_size=args.bin_size,
        head_bases=args.head_bases,
        tail_bases=args.tail_bases,
        span=args.span,
        min_bandwidth=args.min_bandwidth,
        min_length=args.min_length,
        min_locus_fraction=args.min_locus_fraction,
        min_covered_fraction=args.min_covered_fraction,
        min_mean_signal=args.min_mean_signal,
        normalization=args.normalization,
        allow_short_genes=args.allow_short_genes,
    )
    signal = (
        SignalFile(path=args.bigwig_plus, strand="+", track=args.track_plus),
        SignalFile(path=args.bigwig_minus, strand="-", track=args.track_minus),
    )
    try:
        profile = _fit_shape_profile(annotation, signal, config=config)
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / SHAPE_FILENAME).open("wb") as handle:
        pickle.dump(profile, handle)
    profile.table().write_parquet(args.output / "shape_profile.parquet")

    print(
        f"shape profile {profile.digest}: {profile.n_genes} training genes, "
        f"{profile.n_observations} bins, dynamic range {profile.dynamic_range:.2f}x"
    )
    dropped = ", ".join(f"{reason}={count}" for reason, count in profile.rejected.items() if count)
    if dropped:
        print(f"  genes dropped: {dropped}")
    # Print the curve so a flat or inverted profile is visible without plotting.
    sample = profile.evaluate(np.array([0.0, 0.02, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]))
    print("  position  0.00  0.02  0.05  0.10  0.25  0.50  0.75  1.00")
    print("  density  " + " ".join(f"{value:5.2f}" for value in sample))
    if profile.n_floored:
        print(
            f"warning: {profile.n_floored} of {len(profile.grid)} grid nodes were "
            "clamped to the profile floor, meaning the smoother undershot below "
            "zero there. Raise --span",
            file=sys.stderr,
        )
    if profile.dynamic_range < 1.2:
        print(
            f"warning: the profile spans only {profile.dynamic_range:.3f}x, so "
            "reshaping a design with it will barely change the fit. Check that "
            "--bigwig-plus and --bigwig-minus are the right way round and that "
            "the training genes are expressed",
            file=sys.stderr,
        )
    return 0


def _load_runon_tail(directory: Path) -> RunonTail:
    path = directory / RUNON_FILENAME
    if not path.exists():
        raise SystemExit(f"{directory}: no {RUNON_FILENAME}; run 'dienr runon-tail' first")
    with path.open("rb") as handle:
        tail: RunonTail = pickle.load(handle)
    return tail


def cmd_runon_tail(args: argparse.Namespace) -> int:
    annotation = _read_annotation(args)
    try:
        config = RunonConfig(
            bin_size=args.bin_size,
            tail_bases=args.tail_bases,
            buffer_bases=args.buffer_bases,
            min_length=args.min_length,
            min_body_signal=args.min_body_signal,
        )
        tail = _fit_runon_tail(
            annotation,
            (
                SignalFile(path=args.bigwig_plus, strand="+", track=args.track_plus),
                SignalFile(path=args.bigwig_minus, strand="-", track=args.track_minus),
            ),
            config=config,
            n_jobs=args.threads,
        )
    except ValueError as error:
        raise SystemExit(f"error: {error}") from error

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / RUNON_FILENAME).open("wb") as handle:
        pickle.dump(tail, handle)
    tail.table().write_parquet(args.output / "runon_tail.parquet")
    print(
        f"run-on tail {tail.digest}: {tail.n_genes} training genes, "
        f"mass {tail.mass:.1f} body-bins, peak {tail.values.max():.2f}x"
    )
    dropped = ", ".join(f"{reason}={count}" for reason, count in tail.rejected.items() if count)
    if dropped:
        print(f"  genes dropped: {dropped}")
    # Print the curve so an empty or implausible tail is visible without plotting.
    step = max(tail.values.size // 8, 1)
    marks = range(0, tail.values.size, step)
    print("  kb past PAS " + " ".join(f"{(d + 0.5) * args.bin_size / 1000:5.2f}" for d in marks))
    print("  density     " + " ".join(f"{tail.values[d]:5.2f}" for d in marks))
    return 0


def cmd_build_design(args: argparse.Namespace) -> int:
    annotation = _read_annotation(args)
    design = build_design(
        annotation,
        bin_size=args.bin_size,
        distance=args.distance,
        mask_start_bins=tuple(args.mask_start_bins),
        mask_end_bins=tuple(args.mask_end_bins),
        mask_tss=tuple(args.mask_tss) if args.mask_tss else None,
        mask_pas=tuple(args.mask_pas) if args.mask_pas else None,
        bin_operation=args.bin_operation,
    )
    # The tail first: it rebuilds each locus, which would discard a reshaping.
    if args.runon_tail is not None:
        tail = _load_runon_tail(args.runon_tail)
        try:
            design = apply_runon_tail(design, tail)
        except ValueError as error:
            raise SystemExit(f"error: {error}") from error
    if args.shape_profile is not None:
        profile = _load_shape_profile(args.shape_profile)
        design = apply_shape_profile(design, profile)

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / DESIGN_FILENAME).open("wb") as handle:
        pickle.dump(design, handle)
    design.bins.write_parquet(args.output / "bins.parquet")
    design.loci.write_parquet(args.output / "loci.parquet")
    design.model_table.write_parquet(args.output / "models.parquet")

    print(
        f"design {design.digest}: {len(annotation)} transcripts, {design.n_loci} loci, "
        f"{design.model_table.height} models"
    )
    if design.shape_digest is not None:
        applied = applied_dynamic_range(design)
        print(f"  reshaped by profile {design.shape_digest}; applied range {applied:.2f}x")
        print(
            "warning: applying a shape profile is not recommended. It did not "
            "improve accuracy on simulated data and made held-out fit 16% worse "
            "on real PRO-seq (plan 18.8, 18.14); --runon-tail is the validated "
            "design change",
            file=sys.stderr,
        )
        if applied < 1.2:
            print(
                f"warning: only {applied:.3f}x of the profile's grading survives in "
                "this design. A shape profile and TSS masking compete for the same "
                "bins -- the pausing peak is the biggest thing the profile measures "
                "and the first thing a mask removes. Reduce --mask-tss/"
                "--mask-start-bins if the profile is meant to do work",
                file=sys.stderr,
            )
    if design.runon_digest is not None:
        print(f"  run-on tail {design.runon_digest} added past each model's PAS")
        print(
            "warning: a run-on tail improves the fit to signal but made dominant-isoform "
            "calls worse against K562 long-read data in every configuration tried "
            "(plan 18.26). Leave it out to call isoforms",
            file=sys.stderr,
        )
        if design.shape_digest is not None:
            print(
                "warning: a shape profile and a run-on tail together did not beat the "
                "tail alone in validation (plan 18.13); drop the profile",
                file=sys.stderr,
            )
    heavy = design.heavily_masked_loci(threshold=0.5)
    if heavy.height:
        worst = heavy.row(0, named=True)
        print(
            f"warning: {heavy.height} locus/loci lost more than half their bins "
            f"to masking (worst: {worst['locus_name']} at "
            f"{100 * worst['masked_fraction']:.0f}%). Masking is a union over "
            "every transcript in a locus, so narrow loci with several isoforms "
            "are fitted on much less data than their bin count suggests.",
            file=sys.stderr,
        )
    unsupported = design.unsupported_models.height
    if unsupported:
        print(
            f"warning: {unsupported} model(s) have no bin support at bin size "
            f"{design.config.bin_size} and cannot be estimated; "
            "lower --bin-size or exclude those transcripts",
            file=sys.stderr,
        )
    return 0


def _positive_int(text: str) -> int:
    """argparse type for a count that must be at least 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _sample_exposure(row: dict[str, Any], source: Path) -> float:
    """The sample sheet's `exposure`, 1.0 when the column or cell is empty.

    Only a blank means "unit": ``row.get("exposure") or 1.0`` also turned an
    explicit 0 into 1.0, fitting at unit exposure a sample that should have
    been reported `invalid_exposure`.
    """
    value = row.get("exposure")
    if value is None or (isinstance(value, str) and not value.strip()):
        return 1.0
    try:
        return float(value)
    except ValueError:
        raise SystemExit(
            f"{source}: sample {row['sample_id']!r} has exposure {value!r}, expected a number"
        ) from None


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def cmd_count(args: argparse.Namespace) -> int:
    design = _load_design(args.design)
    table = pl.read_csv(args.samples)
    cols = set(table.columns)
    if "sample_id" not in cols:
        raise SystemExit(f"{args.samples}: missing column(s) ['sample_id']")
    has_bw_cols = {"bigwig_plus", "bigwig_minus"}.issubset(cols)
    has_fw_col = "figwig" in cols
    if not has_bw_cols and not has_fw_col:
        missing = sorted({"bigwig_plus", "bigwig_minus"} - cols)
        raise SystemExit(
            f"{args.samples}: missing column(s) {missing} (or provide a 'figwig' column)"
        )

    contig_cache: dict[Path, set[str]] = {}
    specs: list[tuple[str, tuple[SignalFile, SignalFile], float]] = []
    checks = []

    for row in table.iter_rows(named=True):
        sample_id = str(row["sample_id"])
        kind = str(row.get("value_kind") or "raw")
        if kind not in VALUE_KINDS:
            raise SystemExit(
                f"{args.samples}: sample {sample_id!r} has value_kind "
                f"{kind!r}, expected one of {list(VALUE_KINDS)}"
            )
        fw_path = _optional_str(row.get("figwig")) if has_fw_col else None
        plus_path = _optional_str(row.get("bigwig_plus")) if has_bw_cols else None
        minus_path = _optional_str(row.get("bigwig_minus")) if has_bw_cols else None
        if plus_path is None and minus_path is None:
            if fw_path is None:
                raise SystemExit(
                    f"{args.samples}: sample {sample_id!r} has no signal path "
                    "(set bigwig_plus/bigwig_minus or figwig)"
                )
            plus_path = fw_path
            minus_path = fw_path
        elif plus_path is None or minus_path is None:
            raise SystemExit(
                f"{args.samples}: sample {sample_id!r} must set both bigwig_plus and bigwig_minus"
            )

        track_plus = _optional_str(row.get("track_plus"))
        track_minus = _optional_str(row.get("track_minus"))
        signal = (
            SignalFile(plus_path, "+", value_kind=kind, track=track_plus),  # type: ignore[arg-type]
            SignalFile(minus_path, "-", value_kind=kind, track=track_minus),  # type: ignore[arg-type]
        )

        strand_contigs: dict[str, set[str]] = {}
        for f in signal:
            key = Path(f.path).resolve()
            if key not in contig_cache:
                contig_cache[key] = set(declared_contigs(f.path))
            strand_contigs[f.strand] = contig_cache[key]

        contigs = check_stranded_contigs(
            design.loci["contig"].to_list(),
            design.loci["strand"].to_list(),
            strand_contigs,
        )
        if contigs.none_match and not args.allow_contig_mismatch:
            raise SystemExit(
                f"error: sample {sample_id!r}: {contigs.message()}. "
                "Pass --allow-contig-mismatch to count anyway."
            )
        if contigs.missing:
            print(
                f"warning: sample {sample_id!r}: {contigs.message()}; those loci "
                "will be reported as missing_contig",
                file=sys.stderr,
            )
        check = check_strand_orientation(design, signal, n_jobs=args.threads)
        print(f"{sample_id}: {check.message()}")
        if check.verdict == "swapped" and not args.allow_strand_mismatch:
            raise SystemExit(
                f"error: sample {sample_id!r}: most gene-body signal is in the "
                "opposite-strand file, so plus and minus look swapped. "
                "Single-end PRO-seq reads are the reverse complement of the RNA; check how "
                "the signal files were made. Pass --allow-strand-mismatch to count anyway."
            )
        if check.verdict in ("low", "swapped", "insufficient"):
            print(
                f"warning: sample {sample_id!r}: strand orientation is "
                f"{check.verdict}; check the plus/minus assignment",
                file=sys.stderr,
            )
        specs.append((sample_id, signal, _sample_exposure(row, args.samples)))
        checks.append(check)

    collected = count_samples(
        design,
        specs,
        summary=args.summary,
        n_jobs=args.threads,
    )
    for counts, check in zip(collected, checks, strict=True):
        counts.provenance.update(check.describe())

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / COUNTS_FILENAME).open("wb") as handle:
        pickle.dump(collected, handle)
    print(f"counted {len(collected)} sample(s) against design {design.digest}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    design = _load_design(args.design)
    counts_path = args.counts / COUNTS_FILENAME
    if not counts_path.exists():
        raise SystemExit(f"{args.counts}: no {COUNTS_FILENAME}; run 'dienr count' first")
    with counts_path.open("rb") as handle:
        samples = pickle.load(handle)

    inactive = None
    if args.inactive_transcripts:
        inactive = {
            line.strip()
            for line in args.inactive_transcripts.read_text().splitlines()
            if line.strip()
        }

    if args.likelihood == "legacy" and getattr(design, "runon_digest", None) is not None:
        print(
            "warning: this design has a run-on tail, and fitting it with the legacy "
            "least-squares objective made dominant-isoform calls worse against K562 "
            "long reads (plan 18.21). The tail was validated with --likelihood poisson",
            file=sys.stderr,
        )
    result = fit(
        design,
        samples,
        likelihood=args.likelihood,
        transform=args.transform,
        penalty=Penalty(kind=args.penalty, lambda1=args.lambda1, lambda2=args.lambda2),
        use_bin_exposure=args.use_bin_exposure,
        inactive_transcripts=inactive,
        blas_threads=args.blas_threads,
        n_jobs=args.jobs,
        log_offset=args.log_offset,
        backend=args.solver_backend,
    )
    result.write(args.output)
    return _report(result, args.max_failure_fraction)


def cmd_validate(args: argparse.Namespace) -> int:
    result = FitResult.read(args.results)
    print(f"schema_version {result.provenance.get('schema_version')}")
    print(f"design_digest  {result.provenance.get('design_digest')}")
    return _report(result, args.max_failure_fraction)


def _report(result: FitResult, threshold: float) -> int:
    """Print the status tally and decide the exit code."""
    summary = result.summary
    print(status_report(result))
    print(
        f"{summary.n_fits} fits, {summary.n_failures} failed "
        f"({100 * summary.failure_fraction:.1f}%)"
    )
    if summary.exceeds(threshold):
        print(
            f"error: failure fraction {summary.failure_fraction:.3f} exceeds "
            f"threshold {threshold:.3f}",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code."""
    args = build_parser().parse_args(argv)
    handlers = {
        "build-design": cmd_build_design,
        "count": cmd_count,
        "fit": cmd_fit,
        "runon-tail": cmd_runon_tail,
        "shape-profile": cmd_shape_profile,
        "validate": cmd_validate,
    }
    return handlers[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
