"""Bins, masks, transcript-model matrices, and exact-equivalence collapsing.

A `Design` is the reusable, annotation-only half of the pipeline: it depends on
the annotation, bin size, masking and bin operation, but not on any sample. One
`Design` serves many samples (plan section 7).

Geometry, per locus:

- Bins are anchored at the locus start, each of full ``bin_size`` width, with
  ``ceil(locus_width / bin_size)`` of them. The final bin therefore overhangs
  the locus end; its true usable extent is recorded as ``effective_length``.
- ``M[b, t]`` is transcript ``t``'s fractional occupancy of bin ``b``, that is
  overlap width divided by ``bin_size``, so a fully covered bin holds 1.0.
- `bin_operation` then rounds those fractions to integers, which is what makes
  "exactly identical model" a meaningful test rather than a float coincidence.
- Masked bins are zeroed in ``M`` and must be zeroed in the count vector too.
- Finally, identical columns collapse into one identifiable model.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Literal

import numpy as np
import polars as pl

from .annotation import Annotation
from .loci import assign_loci, locus_table

BinOperation = Literal["round", "floor", "ceiling"]

_BIN_OPERATIONS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "round": np.round,
    "floor": np.floor,
    "ceiling": np.ceil,
}


@dataclass(frozen=True)
class DesignConfig:
    """Design-construction parameters.

    Attributes:
        bin_size: Bin width in bases.
        distance: Locus-grouping gap threshold. Defaults to `bin_size` when
            None, matching the reference implementation.
        mask_start_bins: ``(inside, outside)`` bin counts masked at each
            transcript's 5' end. "Inside" bins start at the transcript's first
            occupied bin and run into the transcript; "outside" bins run away
            from it.
        mask_end_bins: The same at the 3' end.
        mask_tss: ``(upstream, downstream)`` bases masked around each
            transcript's TSS, measured along the direction of transcription. A
            bin is masked when it overlaps that genomic window, which includes
            the anchor base, so ``(n, n)`` spans ``2n + 1`` bases. ``(0, 0)``
            disables masking at that end rather than masking the single anchor
            base. Preferred over
            `mask_start_bins`: the masked span is then a fixed number of bases
            rather than a count of bins, so it does not change meaning when
            `bin_size` changes and does not jitter by up to a bin depending on
            where the TSS happens to fall inside one.
        mask_pas: The same around the PAS.
        bin_operation: How fractional bin occupancies are rounded before
            equivalence testing.
    """

    bin_size: int = 250
    distance: int | None = None
    mask_start_bins: tuple[int, int] = (0, 0)
    mask_end_bins: tuple[int, int] = (0, 0)
    mask_tss: tuple[int, int] | None = None
    mask_pas: tuple[int, int] | None = None
    bin_operation: BinOperation = "round"

    def __post_init__(self) -> None:
        if self.bin_size <= 0:
            raise ValueError(f"bin_size must be positive, got {self.bin_size}")
        if self.bin_operation not in _BIN_OPERATIONS:
            raise ValueError(
                f"bin_operation must be one of {sorted(_BIN_OPERATIONS)}, "
                f"got {self.bin_operation!r}"
            )
        for name in ("mask_start_bins", "mask_end_bins"):
            value = getattr(self, name)
            if len(value) != 2 or any(v < 0 for v in value):
                raise ValueError(f"{name} must be two non-negative integers, got {value!r}")
        for name in ("mask_tss", "mask_pas"):
            value = getattr(self, name)
            if value is None:
                continue
            if len(value) != 2 or any(v < 0 for v in value):
                raise ValueError(f"{name} must be two non-negative integers, got {value!r}")
        if self.uses_base_windows and self.uses_bin_counts:
            raise ValueError(
                "mask_tss/mask_pas (bases) and mask_start_bins/mask_end_bins "
                "(bin counts) are alternative ways to specify the same masking "
                "and cannot be combined. Use the base form unless you need "
                "parity with the R reference."
            )
        if self.distance is not None and self.distance < 0:
            raise ValueError(f"distance must be non-negative, got {self.distance}")

    @property
    def uses_bin_counts(self) -> bool:
        """True when masking is specified as bin counts, the legacy form."""
        return any(self.mask_start_bins) or any(self.mask_end_bins)

    @property
    def uses_base_windows(self) -> bool:
        """True when masking is specified as base windows."""
        return self.mask_tss is not None or self.mask_pas is not None

    @property
    def effective_distance(self) -> int:
        """Locus-grouping distance, defaulting to `bin_size`."""
        return self.bin_size if self.distance is None else self.distance


@dataclass(frozen=True)
class Design:
    """Immutable, sample-independent locus geometry.

    Attributes:
        bins: One row per bin: ``locus_id``, ``bin_index``, ``contig``,
            ``start``, ``end``, ``effective_length``, ``masked``.
        models: Per-locus reduced design matrices, each ``(n_bins, n_models)``
            with masked bins zeroed. Indexed by ``locus_id``.
        masks: Per-locus boolean bin masks, indexed by ``locus_id``. Held
            alongside `bins` so per-locus access is a list index rather than a
            DataFrame filter, which would otherwise be paid once per locus per
            sample.
        bin_lengths: Per-locus usable bin widths, indexed by ``locus_id``.
        model_spans: Per-locus ``(n_models, 2)`` arrays of the first and last
            bin each model occupies *before* masking, or ``(-1, -1)`` for a
            model with no occupied bin at all. Recorded at build time because
            masking destroys it: a TSS mask zeroes the first bins of a column,
            so the surviving nonzero span starts a mask-width into the
            transcript and no longer says where the transcript began. Anything
            that needs a position along the transcript -- the shape profile --
            needs the pre-mask span, and it cannot be recovered afterwards.
        transcript_map: Many-to-one transcript-to-model mapping, carrying
            ``equivalence_class_size`` and ``exactly_identifiable``.
        loci: One row per locus, from `dienr.loci.locus_table`.
        model_table: One row per identifiable model: ``locus_id``,
            ``model_index``, ``model_id``, ``equivalence_class_size``,
            ``has_support``.
        config: The `DesignConfig` used.
        annotation_digest: Digest of the source annotation.
        shape_digest: Digest of the `dienr.shape.ShapeProfile` applied to
            `models`, or None while they are plain occupancies. Reshaping
            changes what an abundance means, so it must be visible on the
            object and in `digest` rather than inferred from whether the
            matrices happen to hold non-integer values.
        runon_digest: Digest of the `dienr.runon.RunonTail` added past each
            model's PAS, or None. Like `shape_digest`, it changes what a model
            column predicts, so it is recorded on the object and in `digest`.
        digest: Digest over annotation, config and resulting geometry. A change
            to any input yields a new value.
        window_starts: Genomic start of each locus's bin window, or None when
            every window starts at its locus's transcript span (`loci`
            ``start``), as built. `dienr.runon.apply_runon_tail` extends
            minus-strand windows downstream -- to lower coordinates -- so
            their windows start before their spans. Read it through
            `window_start`, never from `loci`.
        transcripts: Every transcript's ``transcript_id``, ``gene_id``,
            ``locus_id``, ``start``, ``end`` and ``strand``, ordered by locus.
            The collapsed models lose each transcript's own geometry, and
            `dienr.runon.apply_runon_tail` needs it to rebuild a locus over a
            wider window. None for a design pickled before it was recorded.
        contig_map: The ``(old, new)`` contig renaming applied to the
            annotation, or None. Already reflected in `annotation_digest` (the
            contig names changed); kept here so results can record it.
    """

    bins: pl.DataFrame
    models: list[np.ndarray]
    masks: list[np.ndarray]
    bin_lengths: list[np.ndarray]
    model_spans: list[np.ndarray]
    transcript_map: pl.DataFrame
    loci: pl.DataFrame
    model_table: pl.DataFrame
    config: DesignConfig
    annotation_digest: str
    digest: str
    shape_digest: str | None = None
    runon_digest: str | None = None
    contig_map: tuple[tuple[str, str], ...] | None = None
    window_starts: list[int] | None = None
    transcripts: pl.DataFrame | None = None

    @property
    def n_loci(self) -> int:
        return len(self.models)

    def bin_count(self, locus_id: int) -> int:
        """Number of bins in `locus_id`, masked bins included."""
        return self.models[locus_id].shape[0]

    def mask(self, locus_id: int) -> np.ndarray:
        """Boolean mask over the bins of `locus_id`; True means masked out.

        A list index, not a filter over `bins`. This is called once per locus
        per sample, so filtering here cost 5.57 s of a 5.92 s fitting stage on
        the 955-locus benchmark -- more than the optimizer itself.
        """
        return self.masks[locus_id]

    def masked_fraction(self, locus_id: int) -> float:
        """Fraction of `locus_id`'s bins removed by masking.

        Worth watching: masking is a union across every transcript in the
        locus, so a short locus with several isoforms can lose most of its
        bins. On the benchmark annotation, the reference's recommended
        ±4 bins discarded 22.7% of all bins and 46% at the worst locus.
        `Design.heavily_masked_loci` lists the offenders.
        """
        mask = self.masks[locus_id]
        return float(mask.sum()) / mask.size if mask.size else 0.0

    def heavily_masked_loci(self, threshold: float = 0.5) -> pl.DataFrame:
        """Loci where masking removed more than `threshold` of the bins.

        Such loci are still fitted, but on much less data than their bin count
        suggests, so the estimate leans harder on the model. Reported rather
        than silently accepted.
        """
        fractions = [self.masked_fraction(i) for i in range(self.n_loci)]
        return (
            self.loci.with_columns(masked_fraction=pl.Series(fractions, dtype=pl.Float64))
            .filter(pl.col("masked_fraction") > threshold)
            .sort("masked_fraction", descending=True)
        )

    @property
    def unsupported_models(self) -> pl.DataFrame:
        """Models with no nonzero bin, which no data can constrain.

        A transcript shorter than roughly half a bin rounds away to an all-zero
        column under ``bin_operation="round"``, and any abundance fits it
        equally well. Such models are reported rather than dropped: silently
        discarding them would hide a transcript, and silently keeping them
        would emit a meaningless estimate. Callers should either lower
        `bin_size` or exclude these transcripts deliberately.
        """
        return self.model_table.filter(~pl.col("has_support"))

    def window_start(self, locus_id: int) -> int:
        """Genomic start of `locus_id`'s first bin. Bins are `bin_size` wide from here.

        The locus's transcript span start unless a run-on tail extended the
        window (see `window_starts`). An index, not a scan.
        """
        starts = getattr(self, "window_starts", None)  # absent on old pickles
        if starts is not None:
            return starts[locus_id]
        return int(self._span_starts[locus_id])

    @cached_property
    def _span_starts(self) -> np.ndarray:
        return self.loci["start"].to_numpy()

    def model_span(self, locus_id: int, model_index: int) -> tuple[int, int]:
        """Pre-mask ``(first_bin, last_bin)`` of one model, or ``(-1, -1)``.

        A list index, never a scan; see `mask`.
        """
        first, last = self.model_spans[locus_id][model_index]
        return int(first), int(last)

    def effective_lengths(self, locus_id: int) -> np.ndarray:
        """Usable width of each bin in `locus_id`, in bases."""
        return self.bin_lengths[locus_id]


def build_design(
    annotation: Annotation,
    *,
    bin_size: int = 250,
    distance: int | None = None,
    mask_start_bins: tuple[int, int] = (0, 0),
    mask_end_bins: tuple[int, int] = (0, 0),
    mask_tss: tuple[int, int] | None = None,
    mask_pas: tuple[int, int] | None = None,
    bin_operation: BinOperation = "round",
) -> Design:
    """Build a reusable `Design` from an `Annotation`.

    Args:
        annotation: Source transcripts, 0-based half-open.
        bin_size: Bin width in bases.
        distance: Locus-grouping gap threshold; defaults to `bin_size`.
        mask_start_bins: ``(inside, outside)`` bins masked at the 5' end.
        mask_end_bins: ``(inside, outside)`` bins masked at the 3' end.
        mask_tss: ``(upstream, downstream)`` **bases** masked around each TSS.
            Preferred over `mask_start_bins`; mutually exclusive with it.
        mask_pas: ``(upstream, downstream)`` bases masked around each PAS.
        bin_operation: Rounding applied to fractional bin occupancies.

    Returns:
        A `Design` whose per-locus matrices are masked and collapsed.
    """
    config = DesignConfig(
        bin_size=bin_size,
        distance=distance,
        mask_start_bins=mask_start_bins,
        mask_end_bins=mask_end_bins,
        mask_tss=mask_tss,
        mask_pas=mask_pas,
        bin_operation=bin_operation,
    )
    return _build(annotation, config)


def _build(annotation: Annotation, config: DesignConfig) -> Design:
    width = config.bin_size
    grouped = assign_loci(annotation.transcripts, distance=config.effective_distance)
    loci = locus_table(grouped)
    n_loci = loci.height

    models: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    bin_lengths: list[np.ndarray] = []
    model_spans: list[np.ndarray] = []

    # Per-locus transcript slices from one stable sort: within a locus,
    # transcripts keep their input order, exactly as `partition_by(...,
    # maintain_order=True)` gave them. Plain arrays, because building a
    # DataFrame per locus was a third of the whole stage at genome scale
    # (plan 14.4).
    order = np.argsort(grouped["locus_id"].to_numpy(), kind="stable")
    transcripts = grouped.select(_TRANSCRIPT_COLUMNS)[order]
    tx_locus = grouped["locus_id"].to_numpy()[order]
    tx_start = grouped["start"].to_numpy()[order]
    tx_end = grouped["end"].to_numpy()[order]
    tx_plus = grouped["strand"].to_numpy()[order] == "+"
    raw_tx_id = grouped["transcript_id"].to_list()
    tx_id = [raw_tx_id[i] for i in order]
    raw_tx_gene = grouped["gene_id"].to_list()
    tx_gene = [raw_tx_gene[i] for i in order]
    locus_ids = loci["locus_id"].to_numpy()
    first = np.searchsorted(tx_locus, locus_ids, side="left")
    last = np.searchsorted(tx_locus, locus_ids, side="right")
    locus_lo = loci["start"].to_numpy()
    locus_hi = loci["end"].to_numpy()
    locus_names = loci["locus_name"].to_list()
    n_bins_all = -(-(locus_hi - locus_lo) // width)  # ceil division

    tables = DesignTableAccumulator()
    for row in range(n_loci):
        a, b = int(first[row]), int(last[row])
        lo, hi = int(locus_lo[row]), int(locus_hi[row])
        built = build_locus(
            LocusTranscripts(
                starts=tx_start[a:b],
                ends=tx_end[a:b],
                plus=tx_plus[a:b],
                transcript_ids=tx_id[a:b],
                gene_ids=tx_gene[a:b],
            ),
            locus_id=int(locus_ids[row]),
            locus_name=locus_names[row],
            window_start=lo,
            n_bins=int(n_bins_all[row]),
            clip_end=hi,
            config=config,
            tables=tables,
        )
        models.append(built.model)
        masks.append(built.mask)
        bin_lengths.append(built.bin_lengths)
        model_spans.append(built.spans)

    bins = _bins_table(loci, n_bins_all, width, masks)

    transcript_map, model_table = tables.build()

    return Design(
        bins=bins,
        models=models,
        masks=masks,
        bin_lengths=bin_lengths,
        model_spans=model_spans,
        transcript_map=transcript_map,
        loci=loci,
        model_table=model_table,
        config=config,
        annotation_digest=annotation.digest,
        digest=_design_digest(annotation.digest, config, model_table),
        contig_map=annotation.contig_map,
        transcripts=transcripts,
    )


_TRANSCRIPT_COLUMNS = ["transcript_id", "gene_id", "locus_id", "start", "end", "strand"]

_TRANSCRIPT_MAP_SCHEMA = {
    "transcript_id": pl.String,
    "gene_id": pl.String,
    "locus_id": pl.UInt32,
    "model_index": pl.UInt32,
    "model_id": pl.String,
    "equivalence_class_size": pl.UInt32,
    "exactly_identifiable": pl.Boolean,
    "has_support": pl.Boolean,
}

_MODEL_TABLE_SCHEMA = {
    "locus_id": pl.UInt32,
    "model_index": pl.UInt32,
    "model_id": pl.String,
    "equivalence_class_size": pl.UInt32,
    "has_support": pl.Boolean,
}


class DesignTableAccumulator:
    """Columnar accumulator for `Design.transcript_map` and `Design.model_table`.

    Collecting parallel column lists instead of per-row Python dicts avoids
    tens of thousands of dict allocations and lets Polars ingest columns
    directly without row transposition.
    """

    def __init__(self) -> None:
        self.m_locus_id: list[int] = []
        self.m_model_index: list[int] = []
        self.m_model_id: list[str] = []
        self.m_eq_size: list[int] = []
        self.m_has_support: list[bool] = []

        self.t_transcript_id: list[str] = []
        self.t_gene_id: list[str | None] = []
        self.t_locus_id: list[int] = []
        self.t_model_index: list[int] = []
        self.t_model_id: list[str] = []
        self.t_eq_size: list[int] = []
        self.t_identifiable: list[bool] = []
        self.t_has_support: list[bool] = []

    def build(self) -> tuple[pl.DataFrame, pl.DataFrame]:
        """Materialize sorted ``(transcript_map, model_table)`` frames."""
        transcript_map = pl.DataFrame(
            {
                "transcript_id": self.t_transcript_id,
                "gene_id": self.t_gene_id,
                "locus_id": self.t_locus_id,
                "model_index": self.t_model_index,
                "model_id": self.t_model_id,
                "equivalence_class_size": self.t_eq_size,
                "exactly_identifiable": self.t_identifiable,
                "has_support": self.t_has_support,
            },
            schema=_TRANSCRIPT_MAP_SCHEMA,
        ).sort("locus_id", "model_index", "transcript_id")
        model_table = pl.DataFrame(
            {
                "locus_id": self.m_locus_id,
                "model_index": self.m_model_index,
                "model_id": self.m_model_id,
                "equivalence_class_size": self.m_eq_size,
                "has_support": self.m_has_support,
            },
            schema=_MODEL_TABLE_SCHEMA,
        ).sort("locus_id", "model_index")
        return transcript_map, model_table


def transcript_map_frame(rows: list[dict]) -> pl.DataFrame:
    """`Design.transcript_map` from per-transcript rows."""
    return pl.DataFrame(rows, schema=_TRANSCRIPT_MAP_SCHEMA).sort(
        "locus_id", "model_index", "transcript_id"
    )


def model_table_frame(rows: list[dict]) -> pl.DataFrame:
    """`Design.model_table` from per-model rows."""
    return pl.DataFrame(rows, schema=_MODEL_TABLE_SCHEMA).sort("locus_id", "model_index")


@dataclass(frozen=True)
class LocusTranscripts:
    """One locus's transcripts, as parallel sequences in input order."""

    starts: np.ndarray
    ends: np.ndarray
    plus: np.ndarray
    transcript_ids: Sequence[str] | np.ndarray
    gene_ids: Sequence[str | None] | np.ndarray


@dataclass(frozen=True)
class BuiltLocus:
    """Everything `build_locus` derives for one locus window."""

    model: np.ndarray
    mask: np.ndarray
    bin_lengths: np.ndarray
    spans: np.ndarray
    model_rows: list[dict]
    map_rows: list[dict]


_MODEL_ID_PREFIX = b"dienr.model.v1\x00"


def build_locus(
    transcripts: LocusTranscripts,
    *,
    locus_id: int,
    locus_name: str,
    window_start: int,
    n_bins: int,
    clip_end: int,
    config: DesignConfig,
    tail: np.ndarray | None = None,
    tables: DesignTableAccumulator | None = None,
) -> BuiltLocus:
    """Bins, masks, models and equivalence classes for one locus window.

    The single definition, used by `build_design` and -- over a window
    extended downstream, with a run-on tail -- by
    `dienr.runon.apply_runon_tail`, so the two can't drift apart.

    Args:
        transcripts: The locus's transcripts.
        locus_id, locus_name: Identify the locus in the output rows.
        window_start: Genomic start of the first bin.
        n_bins: Bins in the window, each `config.bin_size` wide.
        clip_end: Coordinate past which a bin's usable length is cut.
        config: Binning, masking and rounding.
        tail: Optional run-on tail, one value per bin past the PAS, added to
            each *transcript's* column past its own pre-mask span before masks
            zero masked bins and before equivalence classes are formed --
            members of a class can have different PAS bins once masking hides
            the difference, and then their tails differ.
        tables: Optional columnar accumulator to append model/transcript rows
            into directly, skipping per-row dict creation.
    """
    width = config.bin_size
    starts, ends, plus = transcripts.starts, transcripts.ends, transcripts.plus
    n_tx = starts.size

    # A bin overhanging `clip_end` has a shorter usable extent.
    window_end = window_start + n_bins * width
    if clip_end >= window_end:
        effective = np.full(n_bins, float(width), dtype=np.float64)
    elif n_bins > 0 and clip_end > window_end - width:
        effective = np.full(n_bins, float(width), dtype=np.float64)
        effective[-1] = float(clip_end - (window_end - width))
    else:
        bin_starts = window_start + np.arange(n_bins, dtype=np.int64) * width
        effective = (np.minimum(bin_starts + width, clip_end) - bin_starts).astype(np.float64)

    # Every transcript is a contiguous interval, so its unrounded bin range
    # [l0, h0] and its rounded bin range [f, last_b] are determined in O(n_tx)
    # from its two endpoints without materializing an (n_bins, n_tx) fractional
    # occupancy matrix. Masks still come from the *unrounded* bounds [l0, h0]
    # before rounding: a transcript whose first bin is less than half covered
    # rounds to zero there, and anchoring the 5' mask on the rounded matrix
    # shifts every masked bin by one.
    raw_b0 = (starts - window_start) // width
    raw_b1 = (ends - 1 - window_start) // width

    masked = np.zeros(n_bins, dtype=bool)
    if config.uses_base_windows:
        _mask_bins_by_bases_direct(masked, starts, ends, plus, window_start, width, n_bins, config)
    elif config.uses_bin_counts:
        start_in, start_out = config.mask_start_bins
        end_in, end_out = config.mask_end_bins
        for j in range(n_tx):
            s, e = int(starts[j]), int(ends[j])
            if s >= e:
                continue
            rb0, rb1 = int(raw_b0[j]), int(raw_b1[j])
            if rb1 < 0 or rb0 >= n_bins:
                continue
            l0 = 0 if rb0 < 0 else rb0
            h0 = n_bins - 1 if rb1 >= n_bins else rb1
            if plus[j]:
                if start_in or start_out:
                    masked[max(0, l0 - start_out) : min(n_bins, l0 + start_in)] = True
                if end_in or end_out:
                    masked[max(0, h0 - end_in + 1) : min(n_bins, h0 + end_out + 1)] = True
            else:
                if start_in or start_out:
                    masked[max(0, h0 - start_in + 1) : min(n_bins, h0 + start_out + 1)] = True
                if end_in or end_out:
                    masked[max(0, l0 - end_out) : min(n_bins, l0 + end_in)] = True

    # Build the rounded matrix row-major as (n_tx, n_bins) so each transcript's
    # bin vector is C-contiguous for hashing and model_id generation, then
    # transpose only the surviving representative columns into (n_bins, n_models).
    bin_op = config.bin_operation
    rows_mat = np.zeros((n_tx, n_bins), dtype=np.float64)
    spans = np.full((n_tx, 2), -1, dtype=np.int64)
    for j in range(n_tx):
        s, e = int(starts[j]), int(ends[j])
        if s >= e:
            continue
        rb0, rb1 = int(raw_b0[j]), int(raw_b1[j])
        if rb1 < 0 or rb0 >= n_bins:
            continue
        l0 = 0 if rb0 < 0 else rb0
        h0 = n_bins - 1 if rb1 >= n_bins else rb1
        if l0 == h0:
            b_start = window_start + l0 * width
            ov = min(b_start + width, e) - max(b_start, s)
            if bin_op == "round":
                # IEEE round-half-to-even maps 0.5 -> 0.0, so round(ov/width) == 1 iff 2*ov > width.
                keep = 2 * ov > width
            elif bin_op == "floor":
                keep = ov >= width
            else:
                keep = ov > 0
            if keep:
                rows_mat[j, l0] = 1.0
                spans[j, 0] = l0
                spans[j, 1] = l0
        else:
            b0_start = window_start + l0 * width
            ov0 = min(b0_start + width, e) - max(b0_start, s)
            b1_start = window_start + h0 * width
            ov1 = min(b1_start + width, e) - max(b1_start, s)
            if bin_op == "round":
                f = l0 if 2 * ov0 > width else l0 + 1
                last_b = h0 if 2 * ov1 > width else h0 - 1
            elif bin_op == "floor":
                f = l0 if ov0 >= width else l0 + 1
                last_b = h0 if ov1 >= width else h0 - 1
            else:
                f = l0 if ov0 > 0 else l0 + 1
                last_b = h0 if ov1 > 0 else h0 - 1
            if f <= last_b:
                rows_mat[j, f : last_b + 1] = 1.0
                spans[j, 0] = f
                spans[j, 1] = last_b

    if tail is not None:
        tail_len = tail.size
        for j in range(n_tx):
            f, last_b = int(spans[j, 0]), int(spans[j, 1])
            if f < 0:
                continue  # no occupied bin even before masking
            if plus[j]:
                hi_t = min(last_b + 1 + tail_len, n_bins)
                if hi_t > last_b + 1:
                    rows_mat[j, last_b + 1 : hi_t] += tail[: hi_t - (last_b + 1)]
            else:
                lo_t = max(f - tail_len, 0)
                n_add = f - lo_t
                if n_add > 0:
                    rows_mat[j, lo_t:f] += tail[n_add - 1 :: -1]

    if masked.any():
        rows_mat[:, masked] = 0.0

    if n_tx == 1:
        representatives = [0]
        class_members = [[0]]
        rep_keys = [rows_mat[0].tobytes()]
    else:
        classes: dict[bytes, list[int]] = {}
        for j in range(n_tx):
            key = rows_mat[j].tobytes()
            group = classes.get(key)
            if group is None:
                classes[key] = [j]
            else:
                group.append(j)
        rep_keys = list(classes.keys())
        class_members = list(classes.values())
        representatives = [group[0] for group in class_members]

    reduced = np.ascontiguousarray(rows_mat[representatives].T)
    locus_name_bytes = locus_name.encode()

    model_rows: list[dict] = []
    map_rows: list[dict] = []
    tx_ids = transcripts.transcript_ids
    gene_ids = transcripts.gene_ids
    for model_index, (member_columns, key_bytes) in enumerate(
        zip(class_members, rep_keys, strict=True)
    ):
        size = len(member_columns)
        hasher = hashlib.sha256(_MODEL_ID_PREFIX)
        hasher.update(locus_name_bytes)
        hasher.update(b"\x00")
        hasher.update(key_bytes)
        model_id = hasher.hexdigest()[:16]
        has_support = bool(rows_mat[member_columns[0]].any())
        identifiable = size == 1
        if tables is not None:
            tables.m_locus_id.append(locus_id)
            tables.m_model_index.append(model_index)
            tables.m_model_id.append(model_id)
            tables.m_eq_size.append(size)
            tables.m_has_support.append(has_support)
            for column in member_columns:
                tables.t_transcript_id.append(tx_ids[column])
                tables.t_gene_id.append(gene_ids[column])
                tables.t_locus_id.append(locus_id)
                tables.t_model_index.append(model_index)
                tables.t_model_id.append(model_id)
                tables.t_eq_size.append(size)
                tables.t_identifiable.append(identifiable)
                tables.t_has_support.append(has_support)
        else:
            model_rows.append(
                {
                    "locus_id": locus_id,
                    "model_index": model_index,
                    "model_id": model_id,
                    "equivalence_class_size": size,
                    "has_support": has_support,
                }
            )
            for column in member_columns:
                map_rows.append(
                    {
                        "transcript_id": tx_ids[column],
                        "gene_id": gene_ids[column],
                        "locus_id": locus_id,
                        "model_index": model_index,
                        "model_id": model_id,
                        "equivalence_class_size": size,
                        "exactly_identifiable": identifiable,
                        "has_support": has_support,
                    }
                )
    return BuiltLocus(
        model=reduced,
        mask=masked,
        bin_lengths=effective,
        spans=spans[representatives, :],
        model_rows=model_rows,
        map_rows=map_rows,
    )


def _mask_bins_by_bases_direct(
    masked: np.ndarray,
    tx_starts: np.ndarray,
    tx_ends: np.ndarray,
    plus: np.ndarray,
    window_start: int,
    width: int,
    n_bins: int,
    config: DesignConfig,
) -> None:
    """Set `masked` in place for base-specified TSS and PAS windows.

    A bin is masked when it overlaps the genomic window around any
    transcript's TSS or PAS, oriented along the direction of transcription and
    clipped to the locus window. The union across transcripts is deliberate:
    an initiation spike from one transcript's TSS contaminates that bin for
    every transcript running through it.
    """
    n_tx = tx_starts.size
    for window, is_tss in ((config.mask_tss, True), (config.mask_pas, False)):
        # (0, 0) disables that end rather than masking the single anchor base.
        if window is None or window == (0, 0):
            continue
        upstream, downstream = window
        for j in range(n_tx):
            is_plus = bool(plus[j])
            if is_tss:
                anchor = int(tx_starts[j]) if is_plus else int(tx_ends[j]) - 1
            else:
                anchor = int(tx_ends[j]) - 1 if is_plus else int(tx_starts[j])
            if is_plus:
                lo = anchor - upstream
                hi = anchor + downstream + 1
            else:
                lo = anchor - downstream
                hi = anchor + upstream + 1
            if hi <= lo:
                continue
            b_lo = (lo - window_start) // width
            b_hi = (hi - 1 - window_start) // width
            if b_hi >= 0 and b_lo < n_bins:
                masked[max(0, b_lo) : min(n_bins, b_hi + 1)] = True


def _bins_table(
    loci: pl.DataFrame, n_bins: np.ndarray, width: int, masks: list[np.ndarray]
) -> pl.DataFrame:
    """The design's bin table, built once for every locus."""
    total = int(n_bins.sum())
    locus_index = np.repeat(np.arange(loci.height), n_bins)
    offsets = np.concatenate([[0], np.cumsum(n_bins)[:-1]]).astype(np.int64)
    bin_index = np.arange(total, dtype=np.int64) - np.repeat(offsets, n_bins)
    lo = loci["start"].to_numpy().astype(np.int64)[locus_index]
    hi = loci["end"].to_numpy().astype(np.int64)[locus_index]
    starts = lo + bin_index * width
    ends = starts + width
    return pl.DataFrame(
        {
            "locus_id": loci["locus_id"].to_numpy()[locus_index].astype(np.uint32),
            "bin_index": bin_index.astype(np.uint32),
            "contig": loci["contig"].gather(pl.Series(locus_index, dtype=pl.UInt32)),
            "start": starts,
            "end": ends,
            "effective_length": np.minimum(ends, hi) - starts,
            "masked": np.concatenate(masks) if masks else np.zeros(0, dtype=bool),
        },
        schema={
            "locus_id": pl.UInt32,
            "bin_index": pl.UInt32,
            "contig": pl.String,
            "start": pl.Int64,
            "end": pl.Int64,
            "effective_length": pl.Int64,
            "masked": pl.Boolean,
        },
    )


def _design_digest(annotation_digest: str, config: DesignConfig, model_table: pl.DataFrame) -> str:
    """Digest over annotation, configuration and resulting model identities."""
    hasher = hashlib.sha256()
    hasher.update(b"dienr.design.v1\x00")
    hasher.update(annotation_digest.encode())
    hasher.update(
        repr(
            (
                config.bin_size,
                config.effective_distance,
                config.mask_start_bins,
                config.mask_end_bins,
                config.mask_tss,
                config.mask_pas,
                config.bin_operation,
            )
        ).encode()
    )
    hasher.update(b"\x00")
    hasher.update("\x00".join(model_table["model_id"].to_list()).encode())
    return hasher.hexdigest()[:16]
