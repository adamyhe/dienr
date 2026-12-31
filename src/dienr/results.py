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

    n_loci = design.n_loci
    n_samples = len(samples)

    for counts, fits in samples:
        if counts.design_digest != design.digest:
            raise ValueError(
                f"sample {counts.sample_id!r} was counted against design "
                f"{counts.design_digest!r}, not {design.digest!r}"
            )
        if len(fits) != n_loci:
            raise ValueError(f"sample {counts.sample_id!r} has {len(fits)} fits for {n_loci} loci")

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
        "n_loci": n_loci,
        "samples": [counts.sample_id for counts, _ in samples],
    }
    from . import __version__

    manifest["dienr_version"] = __version__
    if provenance:
        manifest.update(provenance)

    if n_samples == 0 or n_loci == 0:
        return FitResult(
            model_abundance=_empty(MODEL_ABUNDANCE_SCHEMA),
            transcript_model_map=build_transcript_model_map(design),
            locus_qc=_empty(LOCUS_QC_SCHEMA),
            normalization_factors=_empty(NORMALIZATION_FACTORS_SCHEMA),
            provenance=manifest,
        )

    # Per-design locus columns are identical for every sample; compute once and
    # tile across samples instead of appending per-locus / per-model in Python.
    locus_ids_1 = np.arange(n_loci, dtype=np.uint32)
    locus_names_1 = design.loci["locus_name"].to_list()
    before_collapse_1 = design.loci["n_transcripts"].to_numpy().astype(np.uint32, copy=False)
    n_bins_1 = np.fromiter((c.n_bins for c in conditioning), dtype=np.uint32, count=n_loci)
    n_unmasked_1 = np.fromiter(
        (c.n_unmasked_bins for c in conditioning), dtype=np.uint32, count=n_loci
    )
    n_models_1 = np.fromiter((c.n_models for c in conditioning), dtype=np.uint32, count=n_loci)
    ranks_1 = np.fromiter((c.matrix_rank for c in conditioning), dtype=np.uint32, count=n_loci)
    conds_1 = np.fromiter(
        (c.condition_number for c in conditioning), dtype=np.float64, count=n_loci
    )
    masked_frac_1 = np.where(n_bins_1 > 0, (n_bins_1 - n_unmasked_1) / np.maximum(n_bins_1, 1), 0.0)

    n_qc = n_samples * n_loci
    qc_sample_id: list[str] = []
    qc_obs = np.empty(n_qc, dtype=np.float64)
    qc_obs_all = np.empty(n_qc, dtype=np.float64)
    qc_fitted = np.empty(n_qc, dtype=np.float64)
    qc_rss = np.empty(n_qc, dtype=np.float64)
    qc_grad = np.empty(n_qc, dtype=np.float64)
    qc_status: list[str] = []
    qc_reason: list[str | None] = []

    qc_obj = np.empty(n_qc, dtype=np.float64)
    qc_pen = np.empty(n_qc, dtype=np.float64)
    qc_iters = np.empty(n_qc, dtype=np.uint32)
    qc_conv = np.empty(n_qc, dtype=np.bool_)

    ab_chunks: list[np.ndarray] = []
    se_any = False
    se_all = True
    se_chunks: list[np.ndarray | None] = []
    ab_status: list[str] = []
    ab_counts_per_locus = np.empty(n_qc, dtype=np.int64)
    ab_sample_id: list[str] = []

    pos = 0
    for counts, fits in samples:
        sample_id = counts.sample_id
        qc_sample_id.extend([sample_id] * n_loci)
        totals_all = counts.totals_all_bins
        n_totals = len(totals_all)
        if n_totals >= n_loci:
            qc_obs_all[pos : pos + n_loci] = totals_all[:n_loci]
        else:
            if n_totals:
                qc_obs_all[pos : pos + n_totals] = totals_all
            qc_obs_all[pos + n_totals : pos + n_loci] = np.nan

        sample_ab_rows = 0
        for locus_id, fit in enumerate(fits):
            idx = pos + locus_id
            observed = counts.values[locus_id]
            locus_conditioning = conditioning[locus_id]
            failed = is_failure(fit.status)

            if failed:
                total_fitted = float("nan")
                rss = float("nan")
                total_observed = float("nan")
            else:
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
                total_observed = float(observed.sum())

            qualified = _qualified_status(fit.status, locus_conditioning)
            qc_obs[idx] = total_observed
            qc_fitted[idx] = total_fitted
            qc_rss[idx] = rss
            qc_grad[idx] = fit.gradient_norm
            qc_status.append(qualified)
            qc_reason.append(fit.failure_reason)

            qc_obj[idx] = fit.objective
            qc_pen[idx] = float("nan") if failed else fit.penalty_value
            qc_iters[idx] = fit.iterations
            qc_conv[idx] = fit.converged

            k_models = fit.abundance.size
            ab_counts_per_locus[idx] = k_models
            sample_ab_rows += k_models
            if k_models:
                ab_chunks.append(fit.abundance)
                ab_status.extend([qualified] * k_models)
                se = fit.standard_error
                if se is not None:
                    se_any = True
                    se_chunks.append(se)
                else:
                    se_all = False
                    se_chunks.append(None)

        ab_sample_id.extend([sample_id] * sample_ab_rows)
        pos += n_loci

    n_ab = len(ab_sample_id)
    if n_ab:
        mt = design.model_table
        if mt.height == int(n_models_1.sum()) and np.array_equal(
            ab_counts_per_locus, np.tile(n_models_1, n_samples)
        ):
            ab_locus_id_col: Any = (
                mt["locus_id"] if n_samples == 1 else pl.concat([mt["locus_id"]] * n_samples)
            )
            ab_model_id_col: Any = (
                mt["model_id"] if n_samples == 1 else pl.concat([mt["model_id"]] * n_samples)
            )
            ab_model_index_col: Any = (
                mt["model_index"] if n_samples == 1 else pl.concat([mt["model_index"]] * n_samples)
            )
            ab_eq_size_col: Any = (
                mt["equivalence_class_size"]
                if n_samples == 1
                else pl.concat([mt["equivalence_class_size"]] * n_samples)
            )
        else:
            mt_lids = mt["locus_id"].to_numpy()
            mt_mids = mt["model_id"].to_list()
            mt_sizes = mt["equivalence_class_size"].to_list()
            m_first = np.searchsorted(mt_lids, design.loci["locus_id"].to_numpy(), side="left")
            ab_lid_list: list[int] = []
            ab_mid_list: list[str] = []
            ab_mix_list: list[int] = []
            ab_eq_list: list[int] = []
            for _, fits in samples:
                for locus_id, fit in enumerate(fits):
                    base = int(m_first[locus_id])
                    for m_i in range(fit.abundance.size):
                        ab_lid_list.append(locus_id)
                        ab_mid_list.append(mt_mids[base + m_i])
                        ab_mix_list.append(m_i)
                        ab_eq_list.append(mt_sizes[base + m_i])
            ab_locus_id_col = ab_lid_list
            ab_model_id_col = ab_mid_list
            ab_model_index_col = ab_mix_list
            ab_eq_size_col = ab_eq_list

        ab_raw_col = np.concatenate(ab_chunks)
        if not se_any:
            ab_se_col: Any = pl.repeat(None, n_ab, dtype=pl.Float64, eager=True)
        elif se_all:
            ab_se_col = np.concatenate([c for c in se_chunks if c is not None])
        else:
            ab_se_list: list[float | None] = []
            for ab_c, se_c in zip(ab_chunks, se_chunks, strict=True):
                if se_c is not None:
                    ab_se_list.extend(se_c.tolist())
                else:
                    ab_se_list.extend([None] * ab_c.size)
            ab_se_col = ab_se_list

        model_abundance = pl.DataFrame(
            {
                "sample_id": ab_sample_id,
                "locus_id": ab_locus_id_col,
                "model_id": ab_model_id_col,
                "model_index": ab_model_index_col,
                "abundance_raw": ab_raw_col,
                "abundance_standard_error": ab_se_col,
                "abundance_normalized": pl.repeat(None, n_ab, dtype=pl.Float64, eager=True),
                "normalization_method": pl.repeat(None, n_ab, dtype=pl.String, eager=True),
                "equivalence_class_size": ab_eq_size_col,
                "solver_status": ab_status,
                "objective": np.repeat(qc_obj, ab_counts_per_locus),
                "penalty_value": np.repeat(qc_pen, ab_counts_per_locus),
                "iterations": np.repeat(qc_iters, ab_counts_per_locus),
                "converged": np.repeat(qc_conv, ab_counts_per_locus),
            },
            schema=MODEL_ABUNDANCE_SCHEMA,
        )
    else:
        model_abundance = _empty(MODEL_ABUNDANCE_SCHEMA)

    locus_qc = pl.DataFrame(
        {
            "sample_id": qc_sample_id,
            "locus_id": locus_ids_1 if n_samples == 1 else np.tile(locus_ids_1, n_samples),
            "locus_name": locus_names_1 if n_samples == 1 else locus_names_1 * n_samples,
            "n_bins": n_bins_1 if n_samples == 1 else np.tile(n_bins_1, n_samples),
            "n_unmasked_bins": (
                n_unmasked_1 if n_samples == 1 else np.tile(n_unmasked_1, n_samples)
            ),
            "n_models_before_collapse": (
                before_collapse_1 if n_samples == 1 else np.tile(before_collapse_1, n_samples)
            ),
            "n_models_after_collapse": (
                n_models_1 if n_samples == 1 else np.tile(n_models_1, n_samples)
            ),
            "matrix_rank": ranks_1 if n_samples == 1 else np.tile(ranks_1, n_samples),
            "condition_number": conds_1 if n_samples == 1 else np.tile(conds_1, n_samples),
            "total_observed": qc_obs,
            "total_observed_all_bins": qc_obs_all,
            "masked_bin_fraction": (
                masked_frac_1 if n_samples == 1 else np.tile(masked_frac_1, n_samples)
            ),
            "total_fitted": qc_fitted,
            "residual_sum_of_squares": qc_rss,
            "gradient_norm": qc_grad,
            "solver_status": qc_status,
            "failure_reason": qc_reason,
        },
        schema=LOCUS_QC_SCHEMA,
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
