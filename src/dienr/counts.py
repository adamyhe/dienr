"""BigWig aggregation into per-bin signal, with exposure and provenance.

All BigWig access in this package goes through `read_binned`, built on
`figwig`. figwig reads exact per-base values and has no zoom-level path, so the
binning -- and therefore every semantic choice about it -- happens here, in
plain NumPy, where it is visible and tested:

Uncovered bases
    A base no interval covers is read as ``NaN`` (``missing=nan``) so it can be
    told apart from an interval whose value is ``0``. It contributes nothing to
    any summary, and a bin with no covered base summarizes to ``0``: in a
    nascent-RNA BigWig an absent interval means zero observed polymerase, and a
    leaked ``NaN`` would surface as a spurious numerical failure rather than a
    legitimate zero.

Covered-base statistics
    ``mean``, ``min``, ``max`` and ``std`` are taken over *covered* bases only,
    a zero-valued interval counting as covered; ``std`` is the sample standard
    deviation, ``0`` for fewer than two bases. These are the semantics the
    package had under `pybigtools` (``values(..., exact=True, fillna=0)``),
    measured base by base, and R parity was established against them.

Bin edges
    Bin ``i`` of a window ``[start, end)`` is
    ``[start + floor(i * w / n), start + floor((i + 1) * w / n))`` with
    ``w = end - start``, so a window that is not a multiple of ``n`` gives the
    remainder to later bins rather than reading fractional bases.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

import numpy as np

from .design import Design
from .status import FitStatus

if TYPE_CHECKING:
    from figwig import BigWigReader, FigWigReader


@dataclass(frozen=True)
class _FigWigTrackReader:
    """One resolved track inside an open `FigWigReader`.

    Exposes `.chrom_sizes` and `.path` to mirror `BigWigReader` so callers
    (`strand`, `runon`, `shape`, `counts`) work uniformly across `.bw` and `.fw`.
    """

    reader: FigWigReader
    track_index: int
    track_name: str
    is_single_sign: bool
    is_negative: bool
    is_float: bool

    @property
    def chrom_sizes(self) -> dict[str, int]:
        return dict(self.reader.chrom_sizes)

    @property
    def path(self) -> str:
        return str(self.reader.path)


SignalReader = "BigWigReader | FigWigReader | _FigWigTrackReader"


def open_bigwig(path: str | Path) -> BigWigReader:
    """Open a BigWig with figwig, importing it only now.

    figwig pulls in numba and llvmlite, which cost seconds to import -- far
    more from a virtualenv on a network filesystem (plan 14.4) -- and only the
    commands that read signal files need them. Every signal file in the package
    is opened lazily here or in `open_signal`, so `import dienr`, `build-design`
    and `fit` never pay that cost.
    """
    from figwig import BigWigReader

    return BigWigReader(str(path))


def _is_figwig_reader(
    reader: BigWigReader | FigWigReader | _FigWigTrackReader,
) -> TypeGuard[FigWigReader]:
    return not isinstance(reader, _FigWigTrackReader) and hasattr(reader, "tracks")


def _is_bigwig_reader(
    reader: BigWigReader | FigWigReader | _FigWigTrackReader,
) -> TypeGuard[BigWigReader]:
    return not isinstance(reader, _FigWigTrackReader) and not hasattr(reader, "tracks")


def _resolve_figwig_track(
    reader: FigWigReader,
    track: str | int | None,
    strand: str | None = None,
) -> _FigWigTrackReader:
    """Resolve one track inside a `FigWigReader` by name, index, or strand."""
    tracks = reader.tracks
    n_tracks = len(tracks)
    if n_tracks == 0:
        raise ValueError(f"{reader.path}: figwig file contains no tracks")

    idx: int
    if track is not None:
        if isinstance(track, bool):
            raise ValueError(f"{reader.path}: track must be a name or integer index, got {track!r}")
        if isinstance(track, int):
            if track < 0 or track >= n_tracks:
                raise ValueError(
                    f"{reader.path}: track index {track} out of range for {n_tracks} track(s)"
                )
            idx = track
        else:
            matches = [i for i, t in enumerate(tracks) if t["name"] == track]
            if not matches:
                preview = [t["name"] for t in tracks[:10]]
                suffix = f" (and {n_tracks - 10} more)" if n_tracks > 10 else ""
                raise ValueError(
                    f"{reader.path}: track {track!r} not found; available: {preview}{suffix}"
                )
            idx = matches[0]
    elif n_tracks == 1:
        idx = 0
    else:
        strand_matches = (
            [i for i, t in enumerate(tracks) if t.get("strand") == strand]
            if strand is not None
            else []
        )
        if len(strand_matches) == 1:
            idx = strand_matches[0]
        else:
            preview = [t["name"] for t in tracks[:10]]
            suffix = f" (and {n_tracks - 10} more)" if n_tracks > 10 else ""
            raise ValueError(
                f"{reader.path}: figwig file has {n_tracks} tracks ({preview}{suffix}); "
                "specify `track` (or track_plus/track_minus) to select one"
            )

    rec = tracks[idx]
    stat = reader.stats[idx]
    lo = float(stat["min"])
    hi = float(stat["max"])
    is_single_sign = (lo >= 0.0) or (hi <= 0.0)
    is_negative = (hi <= 0.0) and (lo < 0.0)
    is_float = str(rec["dtype"]).startswith("float")
    return _FigWigTrackReader(
        reader=reader,
        track_index=idx,
        track_name=str(rec["name"]),
        is_single_sign=is_single_sign,
        is_negative=is_negative,
        is_float=is_float,
    )


def open_signal(
    signal: SignalFile | str | Path,
    *,
    track: str | int | None = None,
    strand: str | None = None,
    _fw_cache: dict[Path, FigWigReader] | None = None,
) -> BigWigReader | _FigWigTrackReader:
    """Open a BigWig (`.bw`) or figwig (`.fw`) signal track lazily.

    Format is detected by the figwig magic header (`figwig.is_figwig`), not by
    file extension. For `.fw` files holding multiple tracks, pass `track` (on
    `SignalFile.track` or as a keyword); a 2-track file whose tracks carry
    ``strand`` attributes (such as `figwig bam2fw` output) resolves uniquely by
    strand when `track` is omitted.
    """
    from figwig import BigWigReader, FigWigReader, is_figwig

    if isinstance(signal, SignalFile):
        path = Path(signal.path)
        track = signal.track if track is None else track
        strand = signal.strand if strand is None else strand
    else:
        path = Path(signal)

    if is_figwig(path):
        key = path.resolve()
        if _fw_cache is not None and key in _fw_cache:
            fw = _fw_cache[key]
        else:
            fw = FigWigReader(str(path))
            if _fw_cache is not None:
                _fw_cache[key] = fw
        return _resolve_figwig_track(fw, track, strand)

    if track is not None:
        raise ValueError(
            f"{path}: track={track!r} is only valid for figwig (.fw) files, not BigWigs"
        )
    return BigWigReader(str(path))


Summary = Literal["sum", "mean", "min", "max", "std"]

#: How values in a signal file should be interpreted, per plan section 8.
ValueKind = Literal["raw", "spike_in_scaled", "library_normalized", "other_transformed"]

#: Every permitted `ValueKind`, for validating untyped external input.
VALUE_KINDS: tuple[str, ...] = (
    "raw",
    "spike_in_scaled",
    "library_normalized",
    "other_transformed",
)

#: Likelihoods that require count-equivalent input. The single definition:
#: `fit` and `SignalFile.require_count_equivalent` both go through
#: `require_count_equivalent`. There used to be two copies, and this one lacked
#: ``"quasi_poisson"``, so the public check let a per-base mean through for it.
COUNT_LIKELIHOODS = frozenset({"poisson", "quasi_poisson"})

#: Per-bin summaries that preserve counts. ``mean`` divides by the number of
#: covered bases, so it is a density and cannot be fed to a count likelihood.
_COUNT_SUMMARIES = frozenset({"sum"})


@dataclass(frozen=True)
class SignalFile:
    """One stranded BigWig (`.bw`) or figwig (`.fw`) track plus its metadata.

    Attributes:
        path: Path to the BigWig or figwig file.
        strand: Which strand's signal this track holds.
        value_kind: Whether values are raw counts or have been transformed.
            Recorded rather than guessed; `require_count_equivalent` enforces it.
        track: Track name or integer index inside a `.fw` file. Leave None for
            BigWigs, single-track `.fw` files, or 2-track `.fw` files whose
            tracks carry unique ``strand`` attributes.
    """

    path: str | Path
    strand: Literal["+", "-"]
    value_kind: ValueKind = "raw"
    track: str | int | None = None

    def __post_init__(self) -> None:
        # External input (a samples CSV) is untyped, and a typo here would
        # silently defeat the count-equivalence check below rather than
        # failing, so validate rather than trusting the annotation.
        if self.value_kind not in VALUE_KINDS:
            raise ValueError(
                f"{self.path}: value_kind {self.value_kind!r} is not one of {list(VALUE_KINDS)}"
            )
        if self.strand not in ("+", "-"):
            raise ValueError(f"{self.path}: strand must be '+' or '-', got {self.strand!r}")
        if isinstance(self.track, bool):
            raise ValueError(
                f"{self.path}: track must be a name, integer index, or None, got {self.track!r}"
            )

    def require_count_equivalent(self, likelihood: str, summary: str = "sum") -> None:
        """Raise if `likelihood` needs counts but the input is not count-like.

        Two distinct ways the input can fail to be a count: the file itself was
        transformed, or the per-bin summary divided by bin width.
        """
        require_count_equivalent(
            likelihood, summary=summary, value_kinds=(self.value_kind,), source=str(self.path)
        )


def require_count_equivalent(
    likelihood: str,
    *,
    summary: str,
    value_kinds: Iterable[str],
    source: str,
) -> None:
    """Raise if `likelihood` needs counts and the input described is not counts.

    Args:
        likelihood: Likelihood name; anything outside `COUNT_LIKELIHOODS` passes.
        summary: Per-bin summary the signal was aggregated with.
        value_kinds: `ValueKind` of every signal file involved.
        source: What to name in the error -- a path or a sample.

    Raises:
        ValueError: If any file is transformed, or the summary is a density.
    """
    if likelihood not in COUNT_LIKELIHOODS:
        return
    transformed = sorted(set(value_kinds) - {"raw"})
    if transformed:
        raise ValueError(
            f"{source}: likelihood {likelihood!r} requires count-equivalent, "
            f"untransformed counts, but value_kind is {transformed}. Use an "
            "untransformed BigWig or select a non-count likelihood explicitly."
        )
    if summary not in _COUNT_SUMMARIES:
        raise ValueError(
            f"{source}: likelihood {likelihood!r} requires a count-preserving summary, "
            f"but summary is {summary!r}, which is a per-base density. Re-count with "
            f"one of {sorted(_COUNT_SUMMARIES)}."
        )


@dataclass
class SampleCounts:
    """Per-bin signal for one sample, aligned to a `Design`.

    Attributes:
        sample_id: Identifier for the sample.
        values: Per-locus bin vectors, indexed by ``locus_id``. Masked bins are
            already zeroed.
        locus_status: Per-locus status assigned during extraction. Only
            `FitStatus.MISSING_CONTIG` and `FitStatus.ALL_ZERO` originate here;
            everything else is decided by the solver.
        totals_all_bins: Per-locus signal summed over *all* bins, before
            masking zeroed any of them. Kept because `values` is masked in
            place, so the unmasked total is otherwise unrecoverable, and
            reporting only the masked total would understate observed coverage
            at loci where masking removed a lot.
        design_digest: Digest of the `Design` these counts were built against.
        provenance: Free-form record of inputs and reader settings.
        exposure: Optional known scaling factor for the sample, such as a
            spike-in or library size. Never applied silently; solvers take it
            explicitly.
    """

    sample_id: str
    values: list[np.ndarray]
    locus_status: list[FitStatus]
    design_digest: str
    totals_all_bins: list[float] = field(default_factory=list)
    provenance: dict = field(default_factory=dict)
    exposure: float = 1.0

    def total_signal(self) -> float:
        """Sum of all unmasked signal across loci."""
        return float(sum(v.sum() for v in self.values))


def read_binned(
    path: str | Path,
    contig: str,
    start: int,
    end: int,
    n_bins: int,
    *,
    summary: Summary = "sum",
    reader: BigWigReader | FigWigReader | _FigWigTrackReader | None = None,
    track: str | int | None = None,
) -> np.ndarray:
    """Read `n_bins` exact, non-negative binned summaries from a BigWig or `.fw` track.

    The single single-window read path for the whole package. Every
    normalization a caller needs is applied *here*, at the I/O boundary, rather
    than by each caller; the module docstring gives the binning semantics.

    - **Magnitude.** Minus-strand tracks are conventionally written with
      negative values so a browser draws them below the axis; the signal is the
      magnitude. Strand is carried as data on `SignalFile`, never inferred from
      the sign, so a signed value has no meaning downstream and is only a way
      to get a wrong answer.
    - **Length.** The result always has exactly `n_bins` values, aligned to the
      design geometry, including for a window clipped at or past a contig end
      (bases past the end are uncovered).

    Args:
        path: BigWig or `.fw` path. Ignored when `reader` is supplied.
        contig: Contig name, which must appear in the file header.
        start: 0-based inclusive window start.
        end: Half-open window end.
        n_bins: Number of bins spanning the window.
        summary: Per-bin statistic. ``"sum"`` is the count-preserving choice
            and the default *here*, since this is the raw aggregation
            primitive. Note `count_sample` defaults to ``"mean"`` instead,
            because that is what the reference implementation uses; the two
            defaults differ deliberately and each is documented where it sits.
        reader: An open reader (`BigWigReader`, `FigWigReader`, or the handle
            from `open_signal`) to reuse across calls.
        track: Track name or index inside a `.fw` file.

    Returns:
        A non-negative float64 array of exactly `n_bins` values, with
        uncovered positions and positions past a contig end counted as zero.

    Raises:
        KeyError: If `contig` is absent from the file header. Checked up front
            against `chrom_sizes` so callers always see `KeyError` (figwig
            raises `ValueError` by default) and `FitStatus.MISSING_CONTIG` is
            never conflated with `FitStatus.ALL_ZERO` (plan section 10).
        ValueError: If the window is empty, `n_bins` is not positive, or
            `track` is passed for a BigWig.
    """
    width = end - start
    if width <= 0 or n_bins <= 0:
        raise ValueError(f"empty window {contig}:{start}-{end} or n_bins={n_bins}")

    handle: BigWigReader | _FigWigTrackReader
    if reader is None:
        handle = open_signal(path, track=track)
    elif isinstance(reader, _FigWigTrackReader):
        handle = _resolve_figwig_track(reader.reader, track) if track is not None else reader
    elif _is_figwig_reader(reader):
        handle = _resolve_figwig_track(reader, track)
    else:
        assert _is_bigwig_reader(reader)
        if track is not None:
            raise ValueError(
                f"{path}: track={track!r} is only valid for figwig (.fw) files, not BigWigs"
            )
        handle = reader

    if contig not in handle.chrom_sizes:
        raise KeyError(contig)

    if isinstance(handle, _FigWigTrackReader):
        if width % n_bins == 0 and handle.is_single_sign:
            bin_w = width // n_bins
            if summary == "sum":
                arr = handle.reader.read(
                    [contig],
                    [start],
                    width,
                    tracks=handle.track_index,
                    bins=bin_w,
                    nan="skip",
                    dtype=np.float64,
                    n_jobs=1,
                )[0]
                assert isinstance(arr, np.ndarray)
                if handle.is_negative:
                    np.abs(arr, out=arr)
                return arr
            if summary == "mean" and not handle.is_float:
                arr = handle.reader.read(
                    [contig],
                    [start],
                    width,
                    tracks=handle.track_index,
                    bins=bin_w,
                    nan="skip",
                    dtype=np.float64,
                    n_jobs=1,
                )[0]
                assert isinstance(arr, np.ndarray)
                if handle.is_negative:
                    np.abs(arr, out=arr)
                clen = handle.chrom_sizes[contig]
                bin_starts = start + np.arange(n_bins, dtype=np.int64) * bin_w
                n_in = np.clip(clen - bin_starts, 0, bin_w)
                return np.divide(arr, n_in, out=np.zeros(n_bins, dtype=np.float64), where=n_in > 0)
        per_base = handle.reader.read(
            [contig],
            [start],
            width,
            tracks=handle.track_index,
            dtype=np.float64,
            n_jobs=1,
        )[0]
        assert isinstance(per_base, np.ndarray)
        np.abs(per_base, out=per_base)
        return _summarize_bins(per_base, n_bins, summary, has_nan=True)

    # BigWig path: for `sum`, uncovered bases, OOB bases and NaN intervals all
    # contribute 0, so reading with 0.0 skips the NaN scan and copyto pass.
    need_nan = summary != "sum"
    fill = np.nan if need_nan else 0.0
    per_base = handle.read(
        [contig],
        [start],
        width,
        n_jobs=1,  # one window per call: threads cannot help and cost startup
        missing=fill,  # uncovered must stay distinguishable from a 0 interval unless summing
        oob=fill,  # past the contig end is uncovered (0 for sum)
    )[0]
    assert isinstance(per_base, np.ndarray)
    # Magnitude per base, before summarizing: after it, a conventionally
    # negative minus-strand file had `min` and `max` swapped.
    np.abs(per_base, out=per_base)
    return _summarize_bins(per_base, n_bins, summary, has_nan=need_nan)


def _summarize_bins(
    per_base: np.ndarray, n_bins: int, summary: Summary, *, has_nan: bool = True
) -> np.ndarray:
    """Summarize per-base values (``NaN`` = uncovered) into `n_bins` bins.

    `per_base` is figwig's float32 output and is overwritten: uncovered bases
    are zeroed in place, and every reduction accumulates in float64 without
    materializing a float64 copy of the window. On the dense benchmark the
    copies were as expensive as decompressing the BigWig.
    """
    width = per_base.size
    if width % n_bins == 0:
        # The common case -- every design window is a whole number of bins --
        # is a reshape, with no index arithmetic to get wrong.
        return _summarize_rows(per_base.reshape(n_bins, width // n_bins), summary, has_nan=has_nan)

    edges = (np.arange(n_bins + 1, dtype=np.int64) * width) // n_bins
    lengths = np.diff(edges)
    nonempty = lengths > 0
    starts = edges[:-1][nonempty]

    def reduce_bins(ufunc: np.ufunc, array: np.ndarray, empty: float) -> np.ndarray:
        out = np.full(n_bins, empty)
        out[nonempty] = ufunc.reduceat(array, starts)
        return out

    if not has_nan and summary == "sum":
        return reduce_bins(np.add, per_base.astype(np.float64), 0.0)

    uncovered = np.isnan(per_base)
    per_base[uncovered] = 0.0
    n = lengths - reduce_bins(np.add, uncovered.astype(np.int64), 0)
    sums = reduce_bins(np.add, per_base.astype(np.float64), 0.0)
    if summary == "sum":
        return sums
    mean = np.divide(sums, n, out=np.zeros(n_bins), where=n > 0)
    if summary == "mean":
        return mean
    if summary in ("min", "max"):
        fill = np.inf if summary == "min" else -np.inf
        ufunc = np.minimum if summary == "min" else np.maximum
        out = reduce_bins(ufunc, np.where(uncovered, fill, per_base.astype(np.float64)), fill)
        return np.where(n > 0, out, 0.0)
    deviations = per_base - np.repeat(mean, lengths)
    deviations[uncovered] = 0.0
    squares = reduce_bins(np.add, np.square(deviations), 0.0)
    return np.sqrt(np.divide(squares, n - 1, out=np.zeros(n_bins), where=n > 1))


def _summarize_rows(
    rows: np.ndarray, summary: Summary, *, take_abs: bool = False, has_nan: bool = True
) -> np.ndarray:
    """Summarize each row of a 2-D per-base array (``NaN`` = uncovered).

    One row is one bin. Used both for a single whole-bin window and for every
    bin of a batched tile read at once. `rows` is overwritten.
    """
    if take_abs:
        np.abs(rows, out=rows)
    if not has_nan and summary == "sum":
        return rows.sum(axis=1, dtype=np.float64)
    n_rows, width = rows.shape
    uncovered = np.isnan(rows)
    np.copyto(rows, 0.0, where=uncovered)  # unlike rows[mask] = 0, releases the GIL
    sums = rows.sum(axis=1, dtype=np.float64)
    if summary == "sum":
        return sums
    n = width - uncovered.sum(axis=1)
    mean = np.divide(sums, n, out=np.zeros(n_rows), where=n > 0)
    if summary == "mean":
        return mean
    if summary in ("min", "max"):
        fill = np.inf if summary == "min" else -np.inf
        reduce = np.min if summary == "min" else np.max
        masked = np.where(uncovered, fill, rows)
        return np.where(n > 0, reduce(masked, axis=1).astype(np.float64), 0.0)
    deviations = rows - mean[:, None]
    deviations[uncovered] = 0.0
    squares = np.square(deviations).sum(axis=1)
    return np.sqrt(np.divide(squares, n - 1, out=np.zeros(n_rows), where=n > 1))


#: Bins per tile in `read_loci_binned`. A tile is the unit figwig reads; it is a
#: whole number of bins so no bin straddles two tiles. 16 bins (4 kb at the
#: default 250 bp) wastes at most one tile per locus and gives a thread pool
#: thousands of equal windows to share.
TILE_BINS = 16

#: Upper bound on one figwig call's per-base output. Loci are read in chunks
#: under this cap, so memory stays flat however much of the genome the design
#: spans (a whole genome read per base is gigabytes). A locus larger than the
#: cap is read alone.
MAX_CHUNK_BYTES = 64 * 2**20


def _read_loci_binned_figwig_multi(
    fw_reader: FigWigReader,
    track_readers: Sequence[_FigWigTrackReader],
    windows: list[tuple[str, int, int]],
    bin_size: int,
    *,
    summary: Summary = "sum",
    n_jobs: int = 8,
) -> list[list[np.ndarray]]:
    """Read many whole-bin windows across multiple tracks of one `.fw` file at once.

    In a position-order `.fw` file, tracks in the same group share compressed
    tile chunks; reading all cohort tracks in one `FigWigReader.read(...,
    tracks=..., bins=bin_size)` call decompresses each chunk once and bins
    inside the compiled decoder without materializing per-base arrays.
    """
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be at least 1, got {n_jobs}")
    n_tracks = len(track_readers)
    if n_tracks == 0 or not windows:
        return [[np.empty(0)] * len(windows) for _ in range(n_tracks)]

    tile = TILE_BINS * bin_size
    track_indices = [tr.track_index for tr in track_readers]
    all_single_sign = all(tr.is_single_sign for tr in track_readers)
    all_int = all(not tr.is_float for tr in track_readers)
    use_bins_fast = (summary == "sum" and all_single_sign) or (
        summary == "mean" and all_single_sign and all_int
    )

    out: list[list[np.ndarray]] = [[np.empty(0)] * len(windows) for _ in range(n_tracks)]
    order = sorted(range(len(windows)), key=lambda i: (windows[i][0], windows[i][1]))

    if use_bins_fast:
        # Each tile produces `n_tracks * TILE_BINS` float64 sums (250x smaller
        # than per-base), so chunks can hold far more tiles per call.
        max_tiles = max(1, MAX_CHUNK_BYTES // (8 * n_tracks * TILE_BINS))
        chrom_sizes = dict(fw_reader.chrom_sizes)
        chunk: list[int] = []
        n_tiles = 0

        def flush_bins() -> None:
            tiles_per = [-(-windows[i][2] // TILE_BINS) for i in chunk]
            contigs = np.repeat([windows[i][0] for i in chunk], tiles_per)
            starts = np.concatenate(
                [
                    windows[i][1] + tile * np.arange(k, dtype=np.int64)
                    for i, k in zip(chunk, tiles_per, strict=True)
                ]
            )
            binned = fw_reader.read(
                contigs,
                starts,
                tile,
                tracks=track_indices,
                bins=bin_size,
                nan="skip",
                dtype=np.float64,
                n_jobs=n_jobs,
            )
            assert isinstance(binned, np.ndarray)
            # Shape: (total_tiles, n_tracks, TILE_BINS)
            for t_pos, tr in enumerate(track_readers):
                if tr.is_negative:
                    np.abs(binned[:, t_pos, :], out=binned[:, t_pos, :])
            first = 0
            for i, k in zip(chunk, tiles_per, strict=True):
                contig, win_start, nb = windows[i]
                if summary == "mean":
                    clen = chrom_sizes[contig]
                    if win_start + nb * bin_size <= clen:
                        denom: float | np.ndarray = float(bin_size)
                    else:
                        b_starts = win_start + np.arange(nb, dtype=np.int64) * bin_size
                        denom = np.clip(clen - b_starts, 0, bin_size).astype(np.float64)
                for t_pos in range(n_tracks):
                    vec = binned[first : first + k, t_pos, :].reshape(-1)[:nb].copy()
                    if summary == "mean":
                        if isinstance(denom, float):
                            vec /= denom
                        else:
                            np.divide(vec, denom, out=vec, where=denom > 0)
                            vec[denom == 0] = 0.0
                    out[t_pos][i] = vec
                first += k

        for i in order:
            k = -(-windows[i][2] // TILE_BINS)
            if chunk and n_tiles + k > max_tiles:
                flush_bins()
                chunk, n_tiles = [], 0
            chunk.append(i)
            n_tiles += k
        if chunk:
            flush_bins()
        return out

    # General per-base path: float mean/min/max/std or mixed-sign tracks.
    max_tiles = max(1, MAX_CHUNK_BYTES // (8 * n_tracks * tile))
    pool = ThreadPoolExecutor(n_jobs) if n_jobs > 1 else None
    chunk_g: list[int] = []
    n_tiles_g = 0

    def flush_per_base() -> None:
        tiles_per = [-(-windows[i][2] // TILE_BINS) for i in chunk_g]
        contigs = np.repeat([windows[i][0] for i in chunk_g], tiles_per)
        starts = np.concatenate(
            [
                windows[i][1] + tile * np.arange(k, dtype=np.int64)
                for i, k in zip(chunk_g, tiles_per, strict=True)
            ]
        )
        per_base = fw_reader.read(
            contigs,
            starts,
            tile,
            tracks=track_indices,
            dtype=np.float64,
            n_jobs=n_jobs,
        )
        assert isinstance(per_base, np.ndarray)
        # Shape: (total_tiles, n_tracks, tile)
        for t_pos in range(n_tracks):
            rows = np.ascontiguousarray(per_base[:, t_pos, :]).reshape(-1, bin_size)
            blocks = np.array_split(rows, min(n_jobs, len(rows)))
            if pool is None:
                parts = [
                    _summarize_rows(block, summary, take_abs=True, has_nan=True) for block in blocks
                ]
            else:
                parts = list(
                    pool.map(
                        lambda block: _summarize_rows(block, summary, take_abs=True, has_nan=True),
                        blocks,
                    )
                )
            binned = np.concatenate(parts)
            first = 0
            for i, k in zip(chunk_g, tiles_per, strict=True):
                out[t_pos][i] = binned[first : first + windows[i][2]].copy()
                first += k * TILE_BINS

    try:
        for i in order:
            k = -(-windows[i][2] // TILE_BINS)
            if chunk_g and n_tiles_g + k > max_tiles:
                flush_per_base()
                chunk_g, n_tiles_g = [], 0
            chunk_g.append(i)
            n_tiles_g += k
        if chunk_g:
            flush_per_base()
    finally:
        if pool is not None:
            pool.shutdown()
    return out


def read_loci_binned(
    reader: BigWigReader | FigWigReader | _FigWigTrackReader,
    windows: list[tuple[str, int, int]],
    bin_size: int,
    *,
    summary: Summary = "sum",
    n_jobs: int = 8,
    track: str | int | None = None,
) -> list[np.ndarray]:
    """Read many whole-bin windows at once, as `read_binned` would one by one.

    figwig is fast when given many equal-width windows in one multithreaded
    call, and no faster than one call per window otherwise -- one call per
    locus left its thread pool idle and was slower than the previous reader.
    Each window ``(contig, start, n_bins)`` is cut into tiles of
    ``TILE_BINS * bin_size`` bases; tiles are read in calls capped at
    `MAX_CHUNK_BYTES`, every bin of a chunk is summarized in one vectorized
    pass, and each window takes its contiguous run of bins.

    The result is identical to ``read_binned(..., start, start + n_bins *
    bin_size, n_bins)`` for each window, which a test asserts for every
    summary. Tile bases past a window's end are read and discarded; bases past
    a contig end are uncovered, exactly as in `read_binned`.

    Args:
        reader: Open `BigWigReader`, `FigWigReader`, or `open_signal` handle;
            every window's contig must be in its header.
        windows: ``(contig, start, n_bins)`` per window, in any order.
        bin_size: Bin width in bases.
        summary: Per-bin statistic, as in `read_binned`.
        n_jobs: Threads per call, for figwig's read and for binning.
        track: Track name or index when `reader` is a `FigWigReader`.

    Raises:
        ValueError: If `n_jobs` is below 1, or if `track` is given for a
            `BigWigReader`.

    Returns:
        One non-negative float64 array of `n_bins` values per window, in input
        order.
    """
    if n_jobs < 1:
        raise ValueError(f"n_jobs must be at least 1, got {n_jobs}")
    if isinstance(reader, _FigWigTrackReader):
        tr = _resolve_figwig_track(reader.reader, track) if track is not None else reader
        return _read_loci_binned_figwig_multi(
            tr.reader, [tr], windows, bin_size, summary=summary, n_jobs=n_jobs
        )[0]
    if _is_figwig_reader(reader):
        tr = _resolve_figwig_track(reader, track)
        return _read_loci_binned_figwig_multi(
            tr.reader, [tr], windows, bin_size, summary=summary, n_jobs=n_jobs
        )[0]
    assert _is_bigwig_reader(reader)
    if track is not None:
        raise ValueError(f"track={track!r} is only valid for figwig (.fw) files, not BigWigs")

    tile = TILE_BINS * bin_size
    max_tiles = max(1, MAX_CHUNK_BYTES // (4 * tile))
    out: list[np.ndarray] = [np.empty(0)] * len(windows)
    # Genomic order keeps each chunk's tiles close together in the file.
    order = sorted(range(len(windows)), key=lambda i: (windows[i][0], windows[i][1]))

    chunk: list[int] = []
    n_tiles = 0
    pool = ThreadPoolExecutor(n_jobs) if n_jobs > 1 else None

    need_nan = summary != "sum"
    fill = np.nan if need_nan else 0.0

    def flush() -> None:
        tiles_per = [-(-windows[i][2] // TILE_BINS) for i in chunk]
        contigs = np.repeat([windows[i][0] for i in chunk], tiles_per)
        starts = np.concatenate(
            [
                windows[i][1] + tile * np.arange(k, dtype=np.int64)
                for i, k in zip(chunk, tiles_per, strict=True)
            ]
        )
        per_base = reader.read(contigs, starts, tile, n_jobs=n_jobs, missing=fill, oob=fill)
        assert isinstance(per_base, np.ndarray)
        rows = per_base.reshape(-1, bin_size)
        # Binning a chunk costs about as much as reading it, single-threaded;
        # NumPy releases the GIL in these reductions, so split the rows across
        # the same number of threads figwig used (including per-base abs).
        blocks = np.array_split(rows, min(n_jobs, len(rows)))
        if pool is None:
            parts = [
                _summarize_rows(block, summary, take_abs=True, has_nan=need_nan) for block in blocks
            ]
        else:
            parts = list(
                pool.map(
                    lambda block: _summarize_rows(block, summary, take_abs=True, has_nan=need_nan),
                    blocks,
                )
            )
        binned = np.concatenate(parts)
        first = 0
        for i, k in zip(chunk, tiles_per, strict=True):
            out[i] = binned[first : first + windows[i][2]].copy()
            first += k * TILE_BINS

    try:
        for i in order:
            k = -(-windows[i][2] // TILE_BINS)
            if chunk and n_tiles + k > max_tiles:
                flush()
                chunk, n_tiles = [], 0
            chunk.append(i)
            n_tiles += k
        if chunk:
            flush()
    finally:
        if pool is not None:
            pool.shutdown()
    return out


def declared_contigs(path: str | Path) -> dict[str, int]:
    """Contig names and lengths declared in a BigWig or figwig header.

    The header is the only way to tell a contig that is absent from the file
    (`FitStatus.MISSING_CONTIG`) from one that is present but carries no signal
    in the window of interest (`FitStatus.ALL_ZERO`). Inferring the contig list
    from observed data conflates the two, which section 10 of the plan forbids.
    """
    from figwig import BigWigReader, FigWigReader, is_figwig

    if is_figwig(path):
        return dict(FigWigReader(str(path)).chrom_sizes)
    return dict(BigWigReader(str(path)).chrom_sizes)


def _signal_provenance_entry(
    item: SignalFile,
    reader: BigWigReader | _FigWigTrackReader,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "path": str(item.path),
        "strand": item.strand,
        "value_kind": item.value_kind,
    }
    if isinstance(reader, _FigWigTrackReader):
        entry["track"] = reader.track_name
        entry["format"] = "figwig"
    return entry


def count_samples(
    design: Design,
    samples: Sequence[
        tuple[str, SignalFile | tuple[SignalFile, ...]]
        | tuple[str, SignalFile | tuple[SignalFile, ...], float]
    ],
    *,
    summary: Summary = "mean",
    n_jobs: int = 8,
) -> list[SampleCounts]:
    """Aggregate stranded BigWig or `.fw` signal for one or more samples.

    Samples whose tracks live in the same `.fw` file are read together in one
    multi-track `FigWigReader.read` call per strand so each compressed tile
    chunk is decoded once across the cohort (4-8x faster than reading tracks
    individually or from separate BigWigs).

    Args:
        design: Geometry to align to.
        samples: Sequence of ``(sample_id, signal)`` or
            ``(sample_id, signal, exposure)`` tuples.
        summary: Per-bin statistic (see `count_sample`).
        n_jobs: Threads for batched reads and binning.

    Returns:
        One `SampleCounts` per input sample, in input order.
    """
    if not samples:
        return []

    needed = set(design.loci["strand"].unique().to_list())
    fw_cache: dict[Path, FigWigReader] = {}
    parsed: list[tuple[str, tuple[SignalFile, ...], dict[str, SignalFile], float]] = []
    sample_readers: list[dict[str, BigWigReader | _FigWigTrackReader]] = []

    for spec in samples:
        if len(spec) == 2:
            sample_id, signal = spec
            exposure = 1.0
        elif len(spec) == 3:
            sample_id, signal, exposure = spec
        else:
            raise ValueError(f"sample spec must have 2 or 3 elements, got {len(spec)}")
        files = (signal,) if isinstance(signal, SignalFile) else tuple(signal)
        by_strand: dict[str, SignalFile] = {}
        for item in files:
            if item.strand in by_strand:
                raise ValueError(f"two signal files given for strand {item.strand!r}")
            by_strand[item.strand] = item
        missing = needed - set(by_strand)
        if missing:
            raise ValueError(
                f"design contains loci on strand(s) {sorted(missing)} with no signal file"
            )
        readers = {s: open_signal(f, _fw_cache=fw_cache) for s, f in by_strand.items()}
        parsed.append((sample_id, files, by_strand, float(exposure)))
        sample_readers.append(readers)

    n_samples = len(parsed)
    n_loci = design.n_loci
    bin_size = design.config.bin_size

    # Pre-extract locus coordinates once across all samples.
    loci_rows = list(design.loci.iter_rows(named=True))
    locus_meta = [
        (
            int(row["locus_id"]),
            str(row["strand"]),
            str(row["contig"]),
            design.window_start(int(row["locus_id"])),
            design.bin_count(int(row["locus_id"])),
        )
        for row in loci_rows
    ]

    all_values: list[list[np.ndarray]] = [
        [np.empty(0) for _ in range(n_loci)] for _ in range(n_samples)
    ]
    all_statuses: list[list[FitStatus]] = [[FitStatus.OK] * n_loci for _ in range(n_samples)]
    all_totals: list[list[float]] = [[float("nan")] * n_loci for _ in range(n_samples)]
    all_raws: list[dict[int, np.ndarray]] = [{} for _ in range(n_samples)]

    # Group `.fw` tracks by (resolved_fw_path, strand) so every sample sharing a
    # cohort `.fw` file reads all its tracks on that strand in ONE call.
    fw_groups: dict[tuple[Path, str], list[tuple[int, _FigWigTrackReader]]] = {}
    bw_jobs: list[tuple[int, str, SignalFile, BigWigReader]] = []

    for s_idx, (_, _, by_strand, _) in enumerate(parsed):
        for strand, item in by_strand.items():
            rdr = sample_readers[s_idx][strand]
            if isinstance(rdr, _FigWigTrackReader):
                key = (Path(item.path).resolve(), strand)
                fw_groups.setdefault(key, []).append((s_idx, rdr))
            else:
                bw_jobs.append((s_idx, strand, item, rdr))

    # 1. Batched `.fw` groups (all tracks sharing a file + strand read once).
    for (_, strand), members in fw_groups.items():
        fw_reader = members[0][1].reader
        headers = dict(fw_reader.chrom_sizes)
        batched_items: list[tuple[int, tuple[str, int, int]]] = []
        overrun_items: list[tuple[int, str, int, int, int]] = []
        for locus_id, l_strand, contig, win_start, nb in locus_meta:
            if l_strand != strand:
                continue
            if contig not in headers:
                for s_idx, _ in members:
                    all_values[s_idx][locus_id] = np.full(nb, np.nan)
                    all_statuses[s_idx][locus_id] = FitStatus.MISSING_CONTIG
                continue
            win_end = win_start + nb * bin_size
            if win_end <= headers[contig]:
                batched_items.append((locus_id, (contig, win_start, nb)))
            else:
                overrun_items.append((locus_id, contig, win_start, win_end, nb))

        if batched_items:
            windows = [w for _, w in batched_items]
            track_readers = [tr for _, tr in members]
            multi_res = _read_loci_binned_figwig_multi(
                fw_reader, track_readers, windows, bin_size, summary=summary, n_jobs=n_jobs
            )
            for (s_idx, _), track_res in zip(members, multi_res, strict=True):
                all_raws[s_idx].update(
                    zip((lid for lid, _ in batched_items), track_res, strict=True)
                )

        for locus_id, contig, win_start, win_end, nb in overrun_items:
            for s_idx, tr in members:
                all_raws[s_idx][locus_id] = read_binned(
                    tr.path,
                    contig,
                    win_start,
                    win_end,
                    nb,
                    summary=summary,
                    reader=tr,
                )

    # 2. BigWig jobs (one batched read per file).
    for s_idx, strand, item, bw_reader in bw_jobs:
        headers = dict(bw_reader.chrom_sizes)
        batched_bw: list[tuple[int, tuple[str, int, int]]] = []
        for locus_id, l_strand, contig, win_start, nb in locus_meta:
            if l_strand != strand:
                continue
            if contig not in headers:
                all_values[s_idx][locus_id] = np.full(nb, np.nan)
                all_statuses[s_idx][locus_id] = FitStatus.MISSING_CONTIG
                continue
            win_end = win_start + nb * bin_size
            if win_end <= headers[contig]:
                batched_bw.append((locus_id, (contig, win_start, nb)))
                continue
            all_raws[s_idx][locus_id] = read_binned(
                item.path,
                contig,
                win_start,
                win_end,
                nb,
                summary=summary,
                reader=bw_reader,
            )
        if batched_bw:
            results = read_loci_binned(
                bw_reader,
                [window for _, window in batched_bw],
                bin_size,
                summary=summary,
                n_jobs=n_jobs,
            )
            all_raws[s_idx].update(zip((lid for lid, _ in batched_bw), results, strict=True))

    # 3. Mask and package each sample's counts.
    outputs: list[SampleCounts] = []
    for s_idx, (sample_id, files, _, exposure) in enumerate(parsed):
        raws = all_raws[s_idx]
        values = all_values[s_idx]
        statuses = all_statuses[s_idx]
        totals = all_totals[s_idx]
        for locus_id, raw in raws.items():
            totals[locus_id] = float(raw.sum())
            raw[design.mask(locus_id)] = 0.0
            values[locus_id] = raw
            if not raw.any():
                statuses[locus_id] = FitStatus.ALL_ZERO

        readers = sample_readers[s_idx]
        has_fw = any(isinstance(r, _FigWigTrackReader) for r in readers.values())
        if has_fw:
            fw_missing = sorted(
                {
                    str(r.reader.attributes.get("missing", "0.0"))
                    for r in readers.values()
                    if isinstance(r, _FigWigTrackReader)
                }
            )
            missing_setting = fw_missing[0] if len(fw_missing) == 1 else ",".join(fw_missing)
            oob_setting = "0.0" if summary == "sum" else "nan"
        else:
            missing_setting = "0.0" if summary == "sum" else "nan"
            oob_setting = "0.0" if summary == "sum" else "nan"

        outputs.append(
            SampleCounts(
                sample_id=sample_id,
                values=values,
                locus_status=statuses,
                design_digest=design.digest,
                totals_all_bins=totals,
                provenance={
                    "signal_files": [_signal_provenance_entry(f, readers[f.strand]) for f in files],
                    "summary": summary,
                    "reader": "figwig",
                    "tile_bases": TILE_BINS * bin_size,
                    "reader_settings": {
                        "missing": missing_setting,
                        "oob": oob_setting,
                        "uncovered": "excluded from every summary; empty bin = 0",
                    },
                },
                exposure=exposure,
            )
        )
    return outputs


def count_sample(
    design: Design,
    sample_id: str,
    signal: SignalFile | tuple[SignalFile, ...],
    *,
    summary: Summary = "mean",
    exposure: float = 1.0,
    n_jobs: int = 8,
) -> SampleCounts:
    """Aggregate stranded BigWig or `.fw` signal into `design`'s bins.

    Each locus is read from the track matching its strand. Masked bins are
    zeroed so that model and data agree, as the objective requires. When
    counting many samples that share a multi-track `.fw` file, prefer
    `count_samples` so each tile chunk is decoded once across the cohort.

    Args:
        design: Geometry to align to.
        sample_id: Identifier for this sample.
        signal: One `SignalFile` per strand. A single file is accepted only when
            every locus lies on its strand.
        summary: Per-bin statistic. Defaults to ``"mean"`` because that is what
            the reference implementation uses -- ``add_data`` hardcodes
            ``summary_operation <- "mean"`` -- so its abundances are in units of
            mean per-base polymerase density, not counts. Verified against R:
            our ``"sum"`` was exactly ``bin_size`` times its values. A count
            likelihood needs ``"sum"`` instead, and must not be combined with
            ``"mean"``.
        exposure: Known sample scaling factor, recorded but not applied here.
        n_jobs: Threads for the batched reads (`read_loci_binned`).

    Returns:
        A `SampleCounts` aligned to `design`.

    Raises:
        ValueError: If a required strand has no signal file, or if two files
            claim the same strand.
    """
    return count_samples(
        design,
        [(sample_id, signal, exposure)],
        summary=summary,
        n_jobs=n_jobs,
    )[0]
