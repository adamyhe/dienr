"""Result objects and schema-validated writers.

Every output carries `SCHEMA_VERSION`, the software version, and the annotation,
design and configuration digests, so a table on disk can always be traced back
to the inputs that produced it (plan section 9).

Raw abundance is always present. Normalization is a separate operation and its
factors live in their own table; nothing here silently rescales an estimate.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import polars as pl

from .solvers._glm import nan_to_zero
from .status import FitStatus, is_failure

if TYPE_CHECKING:
    from .counts import SampleCounts
    from .design import Design
    from .diagnostics import LocusConditioning
    from .solvers.legacy import LocusFit

#: Bumped whenever an output schema changes incompatibly.
SCHEMA_VERSION = "1"

#: Polars accepts either dtype classes or instances in a schema, and its own
#: alias for that union is private, so the output schemas are typed loosely
#: here rather than scattering per-call ignores.
Schema = dict[str, Any]

MODEL_ABUNDANCE_SCHEMA: Schema = {
    "sample_id": pl.String,
    "locus_id": pl.UInt32,
    "model_id": pl.String,
    "model_index": pl.UInt32,
    "abundance_raw": pl.Float64,
    "abundance_standard_error": pl.Float64,
    "abundance_normalized": pl.Float64,
    "normalization_method": pl.String,
    "equivalence_class_size": pl.UInt32,
    "solver_status": pl.String,
    "objective": pl.Float64,
    "penalty_value": pl.Float64,
    "iterations": pl.UInt32,
    "converged": pl.Boolean,
}

TRANSCRIPT_MODEL_MAP_SCHEMA: Schema = {
    "transcript_id": pl.String,
    "gene_id": pl.String,
    "locus_id": pl.UInt32,
    "model_id": pl.String,
    "contig": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "strand": pl.String,
    "equivalence_class_size": pl.UInt32,
    "exactly_identifiable": pl.Boolean,
    "has_support": pl.Boolean,
}

LOCUS_QC_SCHEMA: Schema = {
    "sample_id": pl.String,
    "locus_id": pl.UInt32,
    "locus_name": pl.String,
    "n_bins": pl.UInt32,
    "n_unmasked_bins": pl.UInt32,
    "n_models_before_collapse": pl.UInt32,
    "n_models_after_collapse": pl.UInt32,
    "matrix_rank": pl.UInt32,
    "condition_number": pl.Float64,
    "total_observed": pl.Float64,
    "total_observed_all_bins": pl.Float64,
    "masked_bin_fraction": pl.Float64,
    "total_fitted": pl.Float64,
    "residual_sum_of_squares": pl.Float64,
    "gradient_norm": pl.Float64,
    "solver_status": pl.String,
    "failure_reason": pl.String,
}

NORMALIZATION_FACTORS_SCHEMA: Schema = {
    "sample_id": pl.String,
    "method": pl.String,
    "factor": pl.Float64,
    "source": pl.String,
    "is_external": pl.Boolean,
}

#: Written alongside the tables so a directory is self-describing.
MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class RunSummary:
    """Counts of each status across a run.

    Attributes:
        by_status: Number of sample x locus fits per status value.
        n_fits: Total fits attempted.
    """

    by_status: dict[str, int]
    n_fits: int

    @property
    def n_failures(self) -> int:
        """Fits whose status means no estimate exists."""
        return sum(count for name, count in self.by_status.items() if is_failure(FitStatus(name)))

    @property
    def failure_fraction(self) -> float:
        """Failures as a fraction of all fits, 0.0 for an empty run."""
        return self.n_failures / self.n_fits if self.n_fits else 0.0

    def exceeds(self, threshold: float) -> bool:
        """True when `failure_fraction` is above `threshold`.

        The CLI exits nonzero on this, so a run that quietly failed most of its
        loci cannot be mistaken for a successful one.
        """
        return self.failure_fraction > threshold


@dataclass(frozen=True)
class FitResult:
    """Fitted abundances plus diagnostics and provenance for one or more samples.

    Attributes:
        model_abundance: One row per sample and identifiable model.
        transcript_model_map: Many-to-one transcript-to-model mapping.
        locus_qc: One row per sample and locus. ``total_observed`` covers only
            the bins the fit used; ``total_observed_all_bins`` is coverage
            before masking, and ``masked_bin_fraction`` the share removed.
        normalization_factors: Between-sample factors, empty until computed.
        provenance: Digests, versions and configuration.
    """

    model_abundance: pl.DataFrame
    transcript_model_map: pl.DataFrame
    locus_qc: pl.DataFrame
    normalization_factors: pl.DataFrame
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> RunSummary:
        """Status tally over the locus QC table."""
        if self.locus_qc.height == 0:
            return RunSummary(by_status={}, n_fits=0)
        counts = self.locus_qc.group_by("solver_status").len()
        return RunSummary(
            by_status=dict(zip(counts["solver_status"], counts["len"], strict=True)),
            n_fits=self.locus_qc.height,
        )

    def to_numpy(self, *, value: str = "abundance_raw") -> tuple[np.ndarray, list[str], list[str]]:
        """Pivot to a dense sample-by-model matrix for downstream ML.

        Args:
            value: Column to fill the matrix with.

        Returns:
            ``(matrix, sample_ids, model_ids)`` where ``matrix`` is
            ``(n_samples, n_models)``. Absent combinations are NaN, never zero.
        """
        wide = self.model_abundance.pivot(
            on="model_id", index="sample_id", values=value, aggregate_function="first"
        ).sort("sample_id")
        sample_ids = wide["sample_id"].to_list()
        model_ids = [c for c in wide.columns if c != "sample_id"]
        matrix = wide.select(model_ids).to_numpy().astype(np.float64)
        return matrix, sample_ids, model_ids

    def write(
        self,
        directory: str | Path,
        *,
        compression: Literal["zstd", "snappy", "gzip", "lz4", "brotli", "uncompressed"] = "zstd",
    ) -> Path:
        """Write all tables plus a manifest to `directory`.

        Parquet carries the schema version and digests as key-value metadata, so
        a single file remains traceable even when separated from the manifest.
        """
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        metadata = {k: str(v) for k, v in self.provenance.items() if not isinstance(v, dict)}

        for name, frame in (
            ("model_abundance", self.model_abundance),
            ("transcript_model_map", self.transcript_model_map),
            ("locus_qc", self.locus_qc),
            ("normalization_factors", self.normalization_factors),
        ):
            frame.write_parquet(out / f"{name}.parquet", compression=compression, metadata=metadata)

        manifest = dict(self.provenance)
        manifest["summary"] = {
            "by_status": self.summary.by_status,
            "n_fits": self.summary.n_fits,
            "n_failures": self.summary.n_failures,
        }
        # Strict JSON: a non-finite float (no JSON spelling) is written as null
        # rather than as the non-standard `Infinity`/`NaN` other readers reject.
        text = json.dumps(_finite_or_null(manifest), indent=2, sort_keys=True, allow_nan=False)
        (out / MANIFEST_FILENAME).write_text(text + "\n")
        return out

    @classmethod
    def read(cls, directory: str | Path) -> FitResult:
        """Read back a directory written by `write`."""
        source = Path(directory)
        manifest_path = source / MANIFEST_FILENAME
        provenance = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        found = provenance.get("schema_version")
        if found is not None and str(found) != SCHEMA_VERSION:
            raise ValueError(
                f"{source}: schema_version {found!r} was written by a different "
                f"version of dienr; this build reads {SCHEMA_VERSION!r}"
            )
        return cls(
            model_abundance=pl.read_parquet(source / "model_abundance.parquet"),
            transcript_model_map=pl.read_parquet(source / "transcript_model_map.parquet"),
            locus_qc=pl.read_parquet(source / "locus_qc.parquet"),
            normalization_factors=pl.read_parquet(source / "normalization_factors.parquet"),
            provenance=provenance,
        )

    def legacy_transcript_abundance(self) -> pl.DataFrame:
        """Repeat each model's abundance across every transcript mapped to it.

        This matches the reference implementation's convention and exists only
        for comparison against it. The repeated rows carry
        ``equivalence_class_size`` and ``exactly_identifiable`` so a reader
        cannot mistake a shared value for transcript-level resolution.
        """
        return (
            self.transcript_model_map.join(
                self.model_abundance, on=["locus_id", "model_id"], how="inner"
            )
            .select(
                "sample_id",
                "transcript_id",
                "gene_id",
                "locus_id",
                "model_id",
                "abundance_raw",
                "equivalence_class_size",
                "exactly_identifiable",
                "solver_status",
            )
            .sort("sample_id", "transcript_id")
        )


def _empty(schema: Schema) -> pl.DataFrame:
    return pl.DataFrame(schema=schema)


def build_transcript_model_map(design: Design) -> pl.DataFrame:
    """The transcript-to-model mapping with each transcript's own coordinates.

    One row per transcript, so `start`/`end` are that transcript's 0-based
    half-open span -- as DENR keeps each transcript's own range alongside its
    group and model. They used to be the *locus* span, repeated for every
    transcript in it. A design pickled before `Design.transcripts` existed
    has no per-transcript coordinates and still gets the locus span, with a
    warning.
    """
    transcripts = getattr(design, "transcripts", None)
    if transcripts is not None:
        spans = transcripts.select("transcript_id", "start", "end")
        loci = design.loci.select("locus_id", "contig", "strand")
        joined = design.transcript_map.join(spans, on="transcript_id", how="left").join(
            loci, on="locus_id", how="left"
        )
    else:
        warnings.warn(
            "design predates per-transcript coordinates; transcript_model_map "
            "start/end are the locus span. Rebuild the design to get each transcript's.",
            stacklevel=3,
        )
        loci = design.loci.select("locus_id", "contig", "strand", "start", "end")
        joined = design.transcript_map.join(loci, on="locus_id", how="left")
    return (
        joined.select(
            "transcript_id",
            "gene_id",
            "locus_id",
            "model_id",
            "contig",
            "start",
            "end",
            "strand",
            "equivalence_class_size",
            "exactly_identifiable",
            "has_support",
        )
        .cast(pl.Schema(TRANSCRIPT_MODEL_MAP_SCHEMA))
        .sort("locus_id", "transcript_id")
    )


def collect_results(
    design: Design,
    samples: list[tuple[SampleCounts, list[LocusFit]]],
    *,
    provenance: dict[str, Any] | None = None,
    conditioning: Sequence[LocusConditioning] | None = None,
) -> FitResult:
    """Assemble per-locus fits into the versioned output tables.

    Args:
        design: The design the fits were made against.
        samples: One ``(counts, fits)`` pair per sample, where ``fits`` is
            indexed by ``locus_id``.
        provenance: Extra fields to merge into the manifest.
        conditioning: ``assess(design.models[i], design.mask(i))`` for every
            locus, if already computed (`dienr.pipeline.fit` does it in its
            workers). Otherwise computed here, once per locus: it depends on
            the design alone, so it is the same for every sample.

    Returns:
        A `FitResult`.

    Raises:
        ValueError: If a sample's counts were built against a different design,
            or if its fit list does not cover every locus.
    """
    from .diagnostics import assess

    if conditioning is None:
        conditioning = (
            [assess(design.models[i], design.mask(i)) for i in range(design.n_loci)]
            if samples
            else []
        )
    elif len(conditioning) != design.n_loci:
        raise ValueError(
            f"conditioning covers {len(conditioning)} loci, design has {design.n_loci}"
        )

    # Index `model_table` by locus slices rather than scanning it twice via
    # `iter_rows(named=True)`. `model_table` is ordered by (locus_id, model_index).
    mt = design.model_table
    if mt.height:
        mt_lids = mt["locus_id"].to_numpy()
        mt_mids = mt["model_id"].to_list()
        mt_sizes = mt["equivalence_class_size"].to_list()
        locus_ids_arr = design.loci["locus_id"].to_numpy()
        m_first = np.searchsorted(mt_lids, locus_ids_arr, side="left")
    else:
        mt_mids = []
        mt_sizes = []
        m_first = np.zeros(design.n_loci, dtype=np.int64)

    locus_names = design.loci["locus_name"].to_list()
    # Pre-collapse model counts come from the annotation, not the reduced matrix.
    before_collapse = design.loci["n_transcripts"].to_list()
    masked_fractions = [design.masked_fraction(i) for i in range(design.n_loci)]

    # Columnar buffers so Polars ingests lists directly instead of transposing
    # tens of thousands of per-row Python dicts.
    qc_sample_id: list[str] = []
    qc_locus_id: list[int] = []
    qc_locus_name: list[str] = []
    qc_n_bins: list[int] = []
    qc_n_unmasked_bins: list[int] = []
    qc_before: list[int] = []
    qc_after: list[int] = []
    qc_rank: list[int] = []
    qc_cond: list[float] = []
    qc_obs: list[float] = []
    qc_obs_all: list[float] = []
    qc_masked_frac: list[float] = []
    qc_fitted: list[float] = []
    qc_rss: list[float] = []
    qc_grad: list[float] = []
    qc_status: list[str] = []
    qc_reason: list[str | None] = []

    ab_sample_id: list[str] = []
    ab_locus_id: list[int] = []
    ab_model_id: list[str] = []
    ab_model_index: list[int] = []
    ab_raw: list[float] = []
    ab_se: list[float | None] = []
    ab_eq_size: list[int] = []
    ab_status: list[str] = []
    ab_objective: list[float] = []
    ab_penalty: list[float] = []
    ab_iterations: list[int] = []
    ab_converged: list[bool] = []

    for counts, fits in samples:
        if counts.design_digest != design.digest:
            raise ValueError(
                f"sample {counts.sample_id!r} was counted against design "
                f"{counts.design_digest!r}, not {design.digest!r}"
            )
        if len(fits) != design.n_loci:
            raise ValueError(
                f"sample {counts.sample_id!r} has {len(fits)} fits for {design.n_loci} loci"
            )

        sample_id = counts.sample_id
        totals_all = counts.totals_all_bins
        n_totals = len(totals_all)

        for locus_id, fit in enumerate(fits):
            observed = counts.values[locus_id]
            locus_conditioning = conditioning[locus_id]
            failed = is_failure(fit.status)

            if failed:
                total_fitted = float("nan")
                rss = float("nan")
                total_observed = float("nan")
            else:
                # A count-likelihood fit reports its own, on the exposure it
                # was fitted under; otherwise compute ``M a`` once for both
                # fitted total and RSS. NaN marks an unsupported model column.
                if fit.fitted_total is not None and fit.residual_sum_of_squares is not None:
                    total_fitted = fit.fitted_total
                    rss = fit.residual_sum_of_squares
                else:
                    estimate = nan_to_zero(fit.abundance)
                    predicted = design.models[locus_id] @ estimate
                    total_fitted = (
                        fit.fitted_total if fit.fitted_total is not None else float(predicted.sum())
                    )
                    if fit.residual_sum_of_squares is not None:
                        rss = fit.residual_sum_of_squares
                    else:
                        residual = observed - predicted
                        rss = float(residual @ residual)
                # Signal in the bins the fit actually used. Masked bins are
                # already zeroed in `observed`, so this is not locus coverage;
                # `total_observed_all_bins` alongside it is.
                total_observed = float(observed.sum())

            qualified = _qualified_status(fit.status, locus_conditioning)
            qc_sample_id.append(sample_id)
            qc_locus_id.append(locus_id)
            qc_locus_name.append(locus_names[locus_id])
            qc_n_bins.append(locus_conditioning.n_bins)
            qc_n_unmasked_bins.append(locus_conditioning.n_unmasked_bins)
            qc_before.append(before_collapse[locus_id])
            qc_after.append(locus_conditioning.n_models)
            qc_rank.append(locus_conditioning.matrix_rank)
            qc_cond.append(locus_conditioning.condition_number)
            qc_obs.append(total_observed)
            qc_obs_all.append(totals_all[locus_id] if locus_id < n_totals else float("nan"))
            qc_masked_frac.append(masked_fractions[locus_id])
            qc_fitted.append(total_fitted)
            qc_rss.append(rss)
            qc_grad.append(fit.gradient_norm)
            qc_status.append(qualified)
            qc_reason.append(fit.failure_reason)

            row_base = int(m_first[locus_id])
            penalty_val = float("nan") if failed else fit.penalty_value
            se = fit.standard_error
            for model_index, value in enumerate(fit.abundance):
                ab_sample_id.append(sample_id)
                ab_locus_id.append(locus_id)
                ab_model_id.append(mt_mids[row_base + model_index])
                ab_model_index.append(model_index)
                ab_raw.append(float(value))
                # NaN where a Wald error is undefined: a model at the
                # nonnegativity boundary, a singular information matrix, or a
                # likelihood with no variance model at all (legacy objectives).
                ab_se.append(float(se[model_index]) if se is not None else None)
                ab_eq_size.append(mt_sizes[row_base + model_index])
                # Same qualified status as the locus's QC row.
                ab_status.append(qualified)
                ab_objective.append(fit.objective)
                ab_penalty.append(penalty_val)
                ab_iterations.append(fit.iterations)
                ab_converged.append(fit.converged)

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "annotation_digest": design.annotation_digest,
        "design_digest": design.digest,
        # getattr: designs pickled before these fields existed lack them.
        "shape_digest": getattr(design, "shape_digest", None),
        "runon_digest": getattr(design, "runon_digest", None),
        "contig_map": dict(getattr(design, "contig_map", None) or ()) or None,
        "bin_size": design.config.bin_size,
        "distance": design.config.effective_distance,
        "mask_start_bins": list(design.config.mask_start_bins),
        "mask_end_bins": list(design.config.mask_end_bins),
        "bin_operation": design.config.bin_operation,
        "n_loci": design.n_loci,
        "samples": [counts.sample_id for counts, _ in samples],
    }
    from . import __version__

    manifest["dienr_version"] = __version__
    if provenance:
        manifest.update(provenance)

    n_ab = len(ab_sample_id)
    model_abundance = (
        pl.DataFrame(
            {
                "sample_id": ab_sample_id,
                "locus_id": ab_locus_id,
                "model_id": ab_model_id,
                "model_index": ab_model_index,
                "abundance_raw": ab_raw,
                "abundance_standard_error": ab_se,
                "abundance_normalized": [None] * n_ab,
                "normalization_method": [None] * n_ab,
                "equivalence_class_size": ab_eq_size,
                "solver_status": ab_status,
                "objective": ab_objective,
                "penalty_value": ab_penalty,
                "iterations": ab_iterations,
                "converged": ab_converged,
            },
            schema=MODEL_ABUNDANCE_SCHEMA,
        )
        if n_ab
        else _empty(MODEL_ABUNDANCE_SCHEMA)
    )
    locus_qc = (
        pl.DataFrame(
            {
                "sample_id": qc_sample_id,
                "locus_id": qc_locus_id,
                "locus_name": qc_locus_name,
                "n_bins": qc_n_bins,
                "n_unmasked_bins": qc_n_unmasked_bins,
                "n_models_before_collapse": qc_before,
                "n_models_after_collapse": qc_after,
                "matrix_rank": qc_rank,
                "condition_number": qc_cond,
                "total_observed": qc_obs,
                "total_observed_all_bins": qc_obs_all,
                "masked_bin_fraction": qc_masked_frac,
                "total_fitted": qc_fitted,
                "residual_sum_of_squares": qc_rss,
                "gradient_norm": qc_grad,
                "solver_status": qc_status,
                "failure_reason": qc_reason,
            },
            schema=LOCUS_QC_SCHEMA,
        )
        if qc_sample_id
        else _empty(LOCUS_QC_SCHEMA)
    )

    return FitResult(
        model_abundance=model_abundance,
        transcript_model_map=build_transcript_model_map(design),
        locus_qc=locus_qc,
        normalization_factors=_empty(NORMALIZATION_FACTORS_SCHEMA),
        provenance=manifest,
    )


def _finite_or_null(value: Any) -> Any:
    """`value` with every non-finite float, at any depth, replaced by None."""
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite_or_null(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_finite_or_null(item) for item in value]
    return value


def _qualified_status(status: FitStatus, conditioning: Any) -> str:
    """Escalate an OK fit to a conditioning warning where warranted.

    A converged fit on a rank-deficient design is still numerically fine but its
    parameter allocation is not unique, so reporting plain ``ok`` would overstate
    what was learned.
    """
    if status is not FitStatus.OK:
        return str(status)
    if conditioning.rank_deficient:
        return str(FitStatus.RANK_DEFICIENT)
    if conditioning.ill_conditioned:
        return str(FitStatus.ILL_CONDITIONED)
    return str(status)
