# AGENTS.md

This file provides guidance to coding agents working in this repository.

## What this repository is

`dienr` — "Deconvolution of Isoform Expression from Nascent RNAs" — is a **greenfield Python reimplementation** of the R/Bioconductor package [DENR](https://github.com/CshlSiepelLab/DENR) (Zhao & Dukler, *Bioinformatics* 2021). The method deconvolves nascent RNA sequencing signal (PRO-seq, GRO-seq, etc., processed so each read is a single 3'-end count) into abundances of annotated pre-RNA isoform models.

**Current state:** the legacy pipeline is implemented end to end in `src/dienr/` with R parity established (see *Implementation status*). Two important resources live outside the package:

- `notes/denr-python-implementation-plan.md` — the design document (tracked). **Read the relevant section before changing behavior**; it is the binding spec for architecture, schemas, phases, and policy, and its decision gates (§17) and validation record (§18) record *why* things are the way they are.
- `_reference/DENR/` — an **untracked** clone of the R reference implementation, pinned at commit `09d6cde` (`master`, 2025-04-18), plus `nascentRNASim`. Behavioral reference for parity and fixture generation; a nested git repo — never commit into it or stage it. **It may be absent from a given checkout** — tests that need its `extdata` skip cleanly (see *How the suite is structured*), while the committed parity goldens still run.

## Scope (plan §18.27)

**`dienr` replicates DENR, with its bugs fixed. The defaults are the only recommendation.** Poisson/quasi-Poisson, `--log-offset`, the run-on tail, shape-profile reweighting, and penalties are kept, tested, and documented, but labelled *experimental* — none improved isoform calls enough against K562 long reads (§18.20–18.26). Method-improvement work is paused by maintainer decision; do not start new method experiments or change recommendations without being asked. In scope: correctness, bug fixes, input checks, speed, packaging.

## Commands & packaging

**Packaging:** `dienr` is released on PyPI; user docs install with `uv tool install dienr` / `uv add dienr`. From-source setup, tests, parity regeneration, and experiment conventions live in `CONTRIBUTING.md` — keep developer instructions there, not in `docs/` or `README.md`. `CITATION.cff` cites `dienr` and the DENR paper (doi:10.1093/bioinformatics/btab582); bump its `version` alongside `pyproject.toml` (`tests/test_version.py` enforces agreement).

**Documentation layout:** `docs/` is the user guide (getting started, input data, concepts, likelihoods, run-on tails, shape profiles, outputs, differences from DENR) — current recommendations only. `notes/` holds the plan: binding spec plus append-only validation record; `notes/README.md` gives its conventions (pre-registered rules, visible corrections, recorded seeds). **Never split or renumber the plan** — its section numbers are cited from code, tests, scripts, commits, and PRs. When a recommendation changes, update `docs/` *and* add a plan subsection. `CHANGELOG.md` records user-visible changes per release (add to `[Unreleased]` with any output-changing fix); `ROADMAP.md` summarizes planned / deferred / not-planned work from the plan and must not contradict §18.27's scope.

Dependencies are managed with **uv**. The package lives in `src/dienr/`, tests in `tests/`.

```bash
uv sync --group dev              # create/refresh .venv from uv.lock
uv run pytest -q                 # full suite
uv run pytest tests/test_design.py::test_bins_are_anchored_at_locus_start   # one test
uv run ruff check . && uv run ruff format .
uv run mypy                      # config in pyproject.toml; files list is set there
```

Core dependencies are NumPy/SciPy, Polars, `figwig` (all BigWig and `.fw` I/O), `numba` (lazy-imported for `figwig` and `solvers/_native`), `pydantic`, and `threadpoolctl` — deliberately no genomics interval/annotation library. The only extra is `compat` (`polars[rtcompat]`), for pre-AVX2 CPUs (e.g., cbsubscb02–12): Polars' default runtime dies there with `Illegal instruction`, and once installed Polars prefers the compat runtime everywhere. The `bam`, `intervals` (polars-bio), and `ml` (torch/anndata) extras were removed as unused; pandas is not a dependency. Python ≥ 3.11 (suite verified on 3.11–3.14; 3.10 is EOL, Polars 2 needs 3.11, and `StrEnum` is 3.11+; mypy targets 3.12 for NumPy's stubs); `figwig` is pinned `>=0.4.0,<0.5` (pre-1.0, all BigWig I/O) and `polars` `<3`.

Tests that need the R reference's synthetic BigWigs skip cleanly when `_reference/` is absent (see `tests/conftest.py`).

The R reference package can be exercised for fixture generation and parity checks (`R` and `Rscript` may be on PATH, though the Bioconductor dependency stack is not always installed locally — check before assuming):

`scripts/probe_r_shape_profile.R` regenerates every number in plan §18 (the shape-profile defects) against the reference; `SHAPE_PROBE_TRIALS` raises the `apply_shape_profile` fuzz, which dominates its runtime.

```bash
# From _reference/DENR/
Rscript -e 'devtools::test()'                                   # full testthat suite
Rscript -e 'devtools::test(filter = "model_fitting")'           # one test file (tests/testthat/test-<filter>.R)
Rscript -e 'devtools::load_all(); ...'                          # interactive use of the reference API
```

Reference test fixtures live in `_reference/DENR/inst/extdata/`: synthetic stranded BigWigs plus matching `.txdb` annotations (single-strand, double-strand, multichrom, transcript-filter, UPR cases). `tests/testthat/setup-model_fitting.R` shows the canonical end-to-end R invocation.

## Reference pipeline (what is being reimplemented)

The R package's flow and the reference source files to consult for each stage:

1. **Annotation → loci → design matrices** (`R/transcript_models_build_helpers.R`, `R/transcript_quantifier-class.R`). Transcripts are grouped into strand-specific connected components (`group_transcripts`), binned at `bin_size` (default 250 bp), converted to a per-locus matrix of fractional bin overlap (`create_transcript_models`), TSS/PAS-adjacent bins masked (`create_model_masks`, typically ±1 kb), and indistinguishable transcripts collapsed to shared models (`reduce_transcript_models`). The result is the S4 `transcript_quantifier` ("tq") object: per-locus `models` matrices, `masks`, `counts`, `model_abundance`, and a `transcript_model_key` mapping transcript → locus group → model column.
2. **Signal extraction** (`R/data_handling.R`). `add_data`/`summarize_bigwig` aggregate stranded BigWigs into per-bin count vectors.
3. **Optional shape profile** (`R/transcript_shape_profile-class.R`). A loess fit of relative polymerase density vs. rescaled gene-body position, applied to reweight model matrices away from the uniform-density assumption.
4. **Optional inactive-TSS filtering** (`R/tss_predictor.R`, `R/upstream_density_ratio.R`). A bundled Keras CNN predicts inactive TSSs; two heuristics (upstream polymerase ratio ≥ log2(5), and a goodness-of-fit rescue at all-inactive loci) can override the classifier. Inactive models are pinned to ~zero via optimizer upper bounds.
5. **Fitting** (`R/model_fitting.R:110`). Per locus, `stats::optim(method = "L-BFGS-B")` minimizes sum-of-squares between observed and `models %*% abundance`, under either `transform = "identity"` or the default `transform = "log"` (`log(value + 1e-3)`). Only `opt_result$par` is retained.
6. **Reporting** (`R/abundance_tables.R`, `R/model_fit_statistics.R`). `transcript_abundance` repeats a shared model's abundance across every transcript mapped to it.

## Implementation status

The legacy path is complete end to end: `annotation` (GTF/GFF → pre-RNA spans) → `loci` → `design` (bins, masks, model reduction) → `counts` (BigWig aggregation) → `solvers/legacy` → `pipeline.fit` → `results` (versioned Parquet + manifest), with `cli` exposing `build-design` / `count` / `fit` / `shape-profile` / `runon-tail` / `validate`.

`shape.py` implements empirical shape profiles (plan §18; **experimental, not recommended for reweighting**): `fit_shape_profile` measures relative polymerase density from isolated, expressed genes and `apply_shape_profile` reweights a `Design`'s model columns by it, making `M` non-binary.

`runon.py` implements run-on tails (plan §18.10–18.15, §18.25–18.26; **experimental, not recommended for isoform calls**): `fit_runon_tail` estimates one shared read-through tail past the PAS from isolated single-isoform genes and `apply_runon_tail` rebuilds each locus over an extended window (`extend=True` by default) to add it past each transcript's pre-mask span (`Design.runon_digest`; CLI `dienr runon-tail` and `build-design --runon-tail`). It improves held-out signal fit (Poisson deviance) on simulated and real data, but lowered dominant-isoform accuracy against K562 long reads.

Two solvers exist: `solvers/legacy` (default, the only one with R parity) and `solvers/poisson`, which also serves `likelihood="quasi_poisson"` (same fit, standard errors scaled by a pooled dispersion via `solvers/inference`). Plus `solvers/penalties` (ridge/lasso/elastic net; **unvalidated — Gate C was never run and there is no λ selection**) and the shared `solvers/_glm` exposure machinery. Selected via `fit(likelihood=...)` or `dienr fit --likelihood`. **The negative-binomial solver was removed** (Gate D; see *Design decisions*).

**BAM input is deliberately unsupported** (plan §20): chemistry-specific conversion belongs upstream; `docs/input-data.md` has guidance, and `dienr count` runs `strand.check_strand_orientation` on every sample, refusing a swapped plus/minus pair (§18.16). **Contig renaming** lives in `contigs.py`: `--contig-map FILE|PRESET` on `build-design`/`runon-tail`/`shape-profile`, applied to the annotation (new digest), recorded as `Design.contig_map` and in the manifest; never merges contigs; presets cover primary human chromosomes only; ChromosomeMappings files load as-is (empty target = no equivalent). `count` refuses when *no* locus contig is in the BigWigs, suggesting a preset. **Not yet written:** TSS-evidence mapping, normalization factor computation, the multi-sample group penalty, and ML adapters beyond `FitResult.to_numpy`.

**R parity is established: 12/12 comparable scenarios verified** against DENR 1.0.0 at commit `09d6cde`. Locus membership, bin boundaries, mask indices, the reduced design matrix, equivalence classes, binned signal, predicted signal, objective values, and full-rank abundances all agree. Coverage is printed on every run, so a regression to zero cannot pass unnoticed.

## Performance status

Measured against R DENR 1.0.0 on identical whole-genome K562 PRO-seq data (Ensembl GRCh37.87 protein-coding: 81,579 tx → 18,967 loci, 68,575 models, same Xeon E5-2620 v4 node, plan §14.8):

| workload | R DENR 1.0.0 | `dienr 0.1.0` | `dienr 0.2.0` | `dienr 0.3.0` | `0.3.0` vs R / `0.2.0` |
|---|---:|---:|---:|---:|---|
| 1s total (`parse` + `design` + `count` + `fit`, 4/8 thr) | 234.5 s | 18.6 s | 19.2 s | **8.5 s** (`.bw`) / **7.1 s** (`.fw`) | **28× / 33× vs R**; 2.3–2.7× vs `0.2.0` |
| 1s `fit` legacy `log` (1 / 4 / 8 jobs) | 74.1 s (1 job) | 19.0 / 7.2 / 5.5 s | 19.4 / 6.5 / 4.4 s | **1.44 / 1.10 / 1.00 s** | **51–74× vs R**; 4.4–13.4× vs `0.2.0` |
| 1s peak RSS (cold process, `.bw`) | 3,731 MB | — | — | **1,343 MB** | **2.8× less RAM vs R** |
| 4s `count` + `fit` legacy (4 fit / 8 count) | ~561 s (est.) | 44.8 s | 41.9 s | **12.5 s** (`.bw`) / **5.8 s** (`.fw`) | **~97× vs R**; **7.3× vs `0.2.0`** |
| 4s `count` + `fit` `quasi_poisson` (4 fit / 8 count) | — | 50.9 s | 40.4 s | **9.4 s** (`.bw`) / **5.1 s** (`.fw`) | **8.0× vs `0.2.0`** (**10.1× vs `0.1.0`**) |

Original §14.2 synthetic benchmarks (macOS arm64, 3 samples, `n_jobs=1`, `0.1.0` vs R DENR): dense **14.9×** (301 vs 2417 MB, 8.0× RAM), sparse **14.5×** (249 vs 2265 MB, 9.1× RAM); re-timed on Xeon in §14.8 (`0.3.0` vs R DENR: dense 6.85 vs 58.8 s, sparse 4.69 vs 44.7 s incl. ~2.3 s cold Lustre import, sparse `fit` 14.8×, `design` 33–37×). Both 3× wall-time and 2× memory targets are met. RSS is measured externally (`/usr/bin/time -v` on Linux, `-l` on macOS) since R's `gc()` reports heap cells, not RSS.

**Genome scale (plan §14.4–14.7):** a whole-genome protein-coding run is ~30 s on one node.
- `fit` caps BLAS at one thread by default (`blas_threads`, `--blas-threads`; multithreaded BLAS made fitting 1.26–1.46× slower on tiny matrices).
- `build_design` slices loci from one stable sort and vectorizes masks — 2.3× faster, bit-identical (5.49 → 2.35 s protein-coding).
- Cold imports from a Lustre `.venv` cost ~24 s per fresh process — **figwig is imported lazily** (`counts.open_bigwig`; never import figwig at module top), cutting cold `import dienr.cli` from 15.9 → 1.8 s (§14.5).
- **`fit(n_jobs=)` / `--jobs`** fits loci in worker processes, with identical output for any N (7.7 → 2.9 s legacy at 8, flat past 4), so CLI defaults to 4 (affinity-capped), library defaults to 1. `_start_context` forks if every other Python thread is a pool worker (figwig's idle shared pool), else `forkserver` — `forkserver`/`spawn` re-import an unguarded `__main__` and crash.
- **Per-locus work after the fit runs on the same workers (§14.6)**: dispersion terms and conditioning come back with each fit, standard errors run as a second pass on the same pool (`pipeline._Workers`), and `assess` runs once per locus, not per sample (1.3–1.5× faster at 4–8 jobs, bit-identical). Do not add serial per-locus work to `_fit`; return it from `_fit_task`.
- **Re-timed on K562 (§14.7):** quasi-Poisson is 1.24× / 1.47× faster than 0.1.0 at 4 / 8 jobs, while one job was 6% (legacy) / 11% (quasi-Poisson) slower due to 0.2.0 correctness-fix bookkeeping (~19k loci turns tens of µs into a second). Already recovered: `_glm.nan_to_zero` (never call `np.nan_to_num` per locus), one `abundance_unit`, one `mu` per Poisson locus (`poisson.fit_locus_with_mean`), and separate post-fit conditioning pass at `n_jobs=1` (interleaving SVD with each fit made identical work ~5% slower due to cache locality — when time moves and call counts do not, look at order).
- **Benchmark only on dedicated/Slurm nodes, comparing on one node** — node-to-node differences of ~4× have been observed across every stage.

**Historical performance traps** (recorded in §14.2):

1. `Design.mask()` once filtered the `bins` DataFrame instead of indexing a cached list. Called once per locus per sample from both `count_sample` and `collect_results`, it cost 5.57 s of a 5.92 s fitting stage and made sparse fitting slower than R. `Design` now caches `masks` and `bin_lengths` as lists; **any new per-locus accessor must index, never scan.**
2. Profiling a component instead of a stage sent an earlier fix at the wrong target. The `scipy.optimize.minimize` overhead was real (the lean `solvers/_lbfgsb` driver is 2.8× faster per call and bit-identical) but moved end-to-end sparse time by only 12%. Always profile the full stage first.

**Native compiled batch solver (`solvers/_native.py`):** While JIT-compiling *only* the inner objective closure inside Python L-BFGS-B was previously declined (§14.1, §14.3), moving the entire multi-locus optimization loop, O(n_bins) row-run compression, conditioning (`assess_batch`), and Fisher standard errors (`standard_errors_batch`) into `@njit(parallel=True, cache=True)` with Bertsekas two-metric Projected Newton removes Python callbacks, process-pool pickling, and GIL contention — delivering **5.7–14.0×** faster end-to-end fitting at 10k loci (0 worse objectives vs SciPy L-BFGS-B, 12/12 R parity). `_native` is **imported lazily** from `pipeline.py` (never on `import dienr` or small runs); `fit(..., backend="auto")` / `--solver-backend` engages it at ≥2,000 multi-model tasks, and any stalled, invalid, or `k > 64` locus falls back to `_lbfgsb`.

## How the suite is structured

970 tests (~95% line / 93% branch+line coverage combined, measuring `_native.py` under `NUMBA_DISABLE_JIT=1` since `coverage.py` cannot trace compiled `@njit` bodies). In a checkout without `_reference/`, **37 skip**: the 10 `absent_contig` tests (R cannot produce a golden for that scenario) plus every test reading the R package's `extdata` BigWigs. With `_reference/` present, 960 pass and only the 10 `absent_contig` tests skip. New tests should generate their own inputs (`tests/fixtures/scenarios.py`, `tests/fixtures/bigwig.write_intervals`) so they always run. Run `uv run pytest -q --cov=dienr --cov-report=term-missing` for the breakdown.

The test layers, roughly in order of value:

1. **Cross-implementation parity (106 tests).** Eight comparison dimensions × 13 scenarios against frozen R DENR goldens. An independent implementation as oracle is the strongest evidence available here.
2. **Meta-tests that parity checks can fail (19).** `test_parity_harness.py` corrupts goldens deliberately (shifts bins by one, transposes the matrix, blanks masks, splits equivalence classes) and asserts each comparison catches it.
3. **Fast-path ≡ reference-path equivalence.** The lean L-BFGS-B driver is bit-identical to `scipy.optimize.minimize`; each fused closure equals its readable `objective`/`gradient` pair; single-model fast paths match the general optimizer; parallel fitting matches serial fitting; batched BigWig reads match single-window reads. This makes aggressive optimization safe without risking parity.
4. **Analytic gradients vs finite differences**, across likelihood × penalty combinations.
5. **Known-truth recovery**, plus "error must fall as depth rises".
6. **Every `FitStatus` reached deliberately**, asserting NaN-not-zero (§10 encoded as tests).
7. **Findings pinned as regressions.** Every bug and surprise in the log has a test: `ALL_ZERO` short-circuit, mask anchoring order, uncached `mask()`, pinning collapse, ridge scaling law, `legacy_log`'s low-count misspecification, exposure-scaled dispersion, etc.
8. **Derived rather than magic constants** — e.g., shrinkage ≈ `2λa/n_bins` is asserted against its analytical prediction.

**Known gaps (deliberate):** no property-based testing (all example-based); no mutation testing; no real biological data in the unit test suite (all fixtures are synthetic or from `_reference/DENR/inst/extdata`); parity goldens were generated with newer Bioconductor than the original paper's container.

## Empirical findings (plan §17–§18)

### Likelihoods & penalties (Gate B)

`scripts/validate_likelihoods.py` compares objectives on prespecified regimes with contiguous held-out blocks and paired per-fold scoring (plan §17, Gate B):

- **`transform="log"` (the reference's default) is misspecified when zeros are common.** At mean 0.5 counts/bin its held-out deviance is ~3.1 vs ~1.2 for everything else: a `y = 0` bin contributes `[log(1e-3) − log(μ + 1e-3)]² ≈ 38` at `μ = 0.5`, so empty bins dominate and pull the fit toward zero.
- **Poisson's edge over `legacy_identity` requires a graded design.** Their estimating equations differ only by weight `1/μ_b`, so when `μ` is constant on a model's support they are identical (measured difference `0.000e+00` for a single 0/1 column). Rounding `M` to 0/1 destroys the variance advantage. On a graded design (kurtosis-driven `Var(MSE)/Var(Poisson) = ΣM³ΣM/(ΣM²)²`), Poisson can reduce SE by ~50% (measured 1.516× vs 1.526× predicted on a 14.3×-range reshaped design; 1.000× on binary).
- **Never ship a fixed penalty weight.** Relative shrinkage scales as **`2λa/n_bins`** (verified within 25%), so a fixed `λ` is negligible at low abundance and catastrophic at high abundance (`λ ∝ 1/a` cancels it). `--lambda2` intentionally has no nonzero default.

### Shape profiles, run-on tails, and K562 validation (§18)

Validation ran on both the DENR authors' simulator (`nascentRNASim`, MIT, in `_reference/`) and real K562 PRO-seq (GSE96869, 2 replicates) scored against held-out PRO-seq deviance and ENCODE PacBio long reads (ENCSR983KDL, ~3,000–3,460 decisive loci). All extensions remain **experimental** per §18.27 (defaults are the only recommendation):

- **Shape profiles (§18.6–18.8, §18.13–18.14, §18.28–18.29):** Not worth applying to designs. Five-seed paired simulation showed dominant-isoform accuracy and magnitude are a wash; the only consistent effect is ~9% fewer models collapsing to zero. On K562 PRO-seq, applying a shared profile worsened held-out Poisson deviance by +16%. At single-model loci a shared profile is pure loss (uniform `M ≡ 1` gives an unbiased mean estimate regardless of true shape, whereas a shared profile weights hardest at the pausing peak where cross-gene variance is highest). Primary defensible use: fit and inspect `profile.table()` as a measurement (pausing index, 5′:3′ ratio) without applying it. If applied, use `poisson`, not least squares, and avoid heavy TSS masking (which removes up to 89% of the grading; report `shape.applied_dynamic_range(design)`).
- **Reference R shape-profile defects (§18):** Reproduced against DENR 1.0.0 (`09d6cde`): (1) `grep("+", names)` is a regex matching every string, so `bigwig_minus` is never read; (2) `min_percent_transcribed=0.8` counts nonzero *bases* and fails outright on sparse 3'-end count data (including the authors' own simulator); (3) missing `abs()` on negative minus-strand BigWigs inverts minus genes, creating an artifactual symmetric "U shape"; (4) two hard crashes in `rescale_fixed_width_position` and `model_agreement` on named `GRanges`; (5) `span=0.4` over-smooths the pausing peak (`ShapeConfig.span` defaults to `0.05` with `min_bandwidth` floored at two head bins); (6) default `min_transcript_length=8e3` is below `head+tail=15e3` (`ShapeConfig.min_length` defaults to `head_bases + tail_bases`). All are fixed in `shape.py`, using per-gene mean normalization (dropping silent genes) and `Design.model_spans` (pre-mask spans).
- **Run-on tails (§18.10–18.15, §18.17–18.18, §18.24–18.26):** On K562 PRO-seq, a shared 15 kb tail lowers held-out Poisson deviance by ~5.4% (real tail peaks ~1.4× body density at ~1.25 kb and retains ~0.15× at 15 kb; 27% of its mass lies past nascentRNASim's 6 kb cutoff). Neither a per-locus tail scale nor a depth gate improved it (§18.17). However, against K562 long reads, run-on tails hurt dominant-isoform accuracy in every configuration tried — even after fixing locus-window clipping via `apply_runon_tail(extend=True)` (§18.25–18.26). Never combine `--runon-tail` with `likelihood="legacy"`, and always apply run-on before a shape profile (`apply_runon_tail` rebuilds loci from `Design.transcripts` and refuses a reshaped design).
- **Masking & `--log-offset` (§18.18–18.24):** Built-in defaults mask nothing (matching DENR's `transcript_quantifier` defaults, which beat the paper's ±4-bin PAS mask by +2–5 points on K562 long reads). In exploratory/held-out K562 sweeps, `fit --log-offset 1` (nearly linear on the `mean` scale, ~equivalent to `--transform identity`) gained +3.4–4.3 dominant-isoform points over `1e-3` (0.740 → 0.779 held-out, p = 1e-5), while Poisson+TSS-mask scored lower on dominant calls despite better held-out deviance (fit quality ≠ ranking). Defaults remain DENR's for R parity and because evidence is from one cell line.
- **Audit & harness invariants (§18.11, §18.28–18.29):**
  - `_glm.moment_initialization` must be scale-invariant (`sum(y on support) / sum(scale * M)`), pinned by `test_fit_is_invariant_to_column_scale`.
  - Harness scoring must be order-independent (`scipy.stats.rankdata` for ties; dominant call correct if top estimate is *a* truly dominant model) and check locus drop counts per arm (coarser equivalence classes in one arm silently shrink the common scored set).
  - Scripts reading `model_abundance` must keep every converged status (`ok`, `rank_deficient`, `ill_conditioned`) and handle `NaN` abundances for unsupported models (five un-rerun legacy scripts still filter `== "ok"`, listed in §18.29).
  - Always stratify diagnostics by a variable independent of the comparator's outcome to avoid selection artifacts.

## R parity workflow

Golden values are frozen R output committed under `tests/fixtures/parity/`. Inputs are **generated locally** from `tests/fixtures/scenarios.py` and never copied from the R package because its `LICENSE.md` (MIT) and `DESCRIPTION` (GPL ≥2) disagree about redistribution.

```bash
uv run python -m tests.fixtures.generate --output build/parity-inputs
# Inside the DENR container (the frozen reference environment):
singularity exec denr_latest.sif Rscript scripts/export_r_golden.R \
    --inputs build/parity-inputs --output tests/fixtures/parity \
    --commit 09d6cde5ef7ad1a6eb140c6e25dbae91e2a9a819
```

Local R installations usually lack GenomicRanges, GenomicFeatures, rtracklayer, and AnnotationDbi — hence the container. See `tests/fixtures/parity/README.md`.

`tests/test_parity_harness.py` exercises the comparison machinery against a golden generated from `dienr`'s own output to prove the checks can fail; `test_synthetic_goldens_are_never_committed` ensures synthetic goldens are never committed as parity fixtures.

## Design decisions already made (from the plan)

These are deliberate departures from the R package; do not "restore" the R behavior without discussion.

- **Reimplementation, not a translation.** Compatibility with the *published method* is required; legacy output conventions and silent-failure behavior are not.
- **Identifiability is a first-class output.** Unique pre-RNA models, not annotation transcripts, are the primary estimands. Exactly duplicate design columns are collapsed before fitting, with a many-to-one transcript→model map preserved and `equivalence_class_size` reported. Never split an equivalence class's abundance across its transcripts in primary output.
- **Failures never become zeros.** Every sample × locus fit returns an explicit status (`ok`, `all_zero`, `insufficient_bins`, `rank_deficient`, `ill_conditioned`, `nonconverged`, `numerical_error`, …). Invalid loci get `NaN` plus a reason. Solver convergence info, iteration count, gradient norm, and objective are retained.
- **Coordinates:** 0-based half-open internally and in BED-like output; GTF/GFF converted exactly once at the parser boundary; strand must be `+`/`-`; contig renaming explicit and recorded, never guessed. Use `Design.window_start(lid)` (never `loci["start"]`) for window coordinates because `apply_runon_tail(extend=True)` extends minus-strand windows at the front.
- **Separation of stages:** `build-design` / `count` / `fit` are distinct CLI commands so annotation geometry is computed once and reused across samples and cohorts. Any change to annotation, bin size, masking, TSS evidence, run-on tail, or shape profile must yield a new design digest.
- **Multi-sample by construction:** one reusable `Design` against many `SampleCounts`; the R object holds one sample at a time.
- **Fitting and normalization are separate operations.** `abundance_raw` always survives. Never call a trimmed mean of fitted abundances "TMM".
- **Likelihoods, staged:** legacy identity/log least-squares parity first, then nonnegative Poisson (+ quasi-Poisson errors), then ridge/lasso/elastic-net penalties. NB2 was evaluated against Gate D and removed (cannot change point estimates on binary designs, not outlier-robust, non-convex at zero-count bins, and quasi-Poisson matched its SEs within 1–4% with one scalar). Count likelihoods require count-equivalent input — reject normalized/smoothed BigWigs and `mean` summaries via the single check `counts.COUNT_LIKELIHOODS` / `counts.require_count_equivalent`.
- **Tabular layer is Polars, not pandas.** DataFrames live at the boundaries (annotation parsing, result writing); fitting operates on NumPy/SciPy arrays. Polars writes Parquet outputs directly with `write_parquet(metadata=...)`. Pandas is not used anywhere.
- **`read_binned` is the single BigWig read path, normalizing sign and length at the I/O boundary.** Minus-strand BigWigs are conventionally negative; strand is carried on `SignalFile` and never inferred from sign. Never add a second reader without these normalizations.
- **All BigWig access goes through `figwig`** (replaced `pybigtools`; plan §7). figwig reads exact per-base float32 with no zoom-level path; binning happens in NumPy. **Read with `missing=np.nan, oob=np.nan`** so uncovered bases stay distinct from zero-valued intervals (`mean`/`min`/`max`/`std` are over *covered* bases only; a zero interval counts as covered; empty bin → 0; `std` is ddof=1, 0 below two bases; bin `i` = `[start+⌊i·w/n⌋, start+⌊(i+1)·w/n⌋)`). `read_binned` checks `chrom_sizes` up front and raises `KeyError` on absent contigs (figwig 0.4+ raises `ValueError` by default via `absent='raise'`). Reuse one `BigWigReader` per file so the data index is parsed once.
- **figwig is only fast when batched — never read loci one call at a time in a hot path.** `count_sample` uses `read_loci_binned`: loci cut into `TILE_BINS=16`-bin tiles, read in calls capped at `MAX_CHUNK_BYTES=64 MiB`, binned in a vectorized pass split across `n_jobs` threads. Contig-overrunning windows use `read_binned` at full window width (`oob=nan`). `dienr count --threads N` (default 8, ≥1) sets `n_jobs`. `read_binned` stays the single-window entry point (`shape.py`).
- **Three `pybigtools` binning bugs were deliberately not reproduced** (bin straddling contig end returning 0; float-edge covered-base denominator; one-pass `std` precision error).
- **No genomics interval library in core.** Locus grouping is a sort + cumulative-max sweep in Polars; GTF parsing is `scan_csv` + `str.extract`; masking is bin-index arithmetic.
- **Single-model loci take a fast path.** Legacy identity has a closed form; legacy log uses a fast single-model solver; Poisson (`poisson._fit_single_model`) uses the exact closed-form MLE `a = Σy / Σ(s·m)` when unpenalized, background-free, and away from `MU_FLOOR`. Keep equivalence tests passing for any fast-path changes.
- **The μ floor (`_glm.MU_FLOOR`)** cannot move an interior optimum but bounds an infinite boundary gradient; consequently, an L1 penalty cannot drive a model to exact zero without `Exposure(background=...)`.
- **`inactive` models must be excluded from the support test** (`usable_bins` takes `pinned`) so bins reached only by pinned models do not drive `μ → 0` against nonzero counts.
- **Use `likelihood="quasi_poisson"` for overdispersed counts.** Same abundances as `"poisson"`, standard errors scaled by `sqrt(φ)` with φ pooled across all loci and samples. `abundance_standard_error` is `NaN` at the nonnegativity boundary or when the information matrix is singular; legacy reports null. `DispersionEstimate.is_overdispersed()` requires `z` standard errors of headroom (`sqrt(2/df)`), not bare `> 1`.
- **Masking has two mutually exclusive forms:** `mask_tss`/`mask_pas` (bases along transcription direction, preferred) and `mask_start_bins`/`mask_end_bins` (bin counts, for R parity). The mask is necessarily a union over every transcript in a locus (reported via `Design.masked_fraction`, `heavily_masked_loci`, and `locus_qc.masked_bin_fraction`).
- **`locus_qc.total_observed` is fit-bin signal, not total coverage.** Masked bins are zeroed in place; use `total_observed_all_bins` (`SampleCounts.totals_all_bins`) for pre-mask coverage.
- **DENR's "counts" are mean per-base coverage, not counts.** `count_sample` defaults to `summary="mean"` for R parity (`"sum"` is `bin_size`× larger); count likelihoods require `"sum"` and `require_count_equivalent` refuses `"mean"`.
- **Unknown contigs do not abort a run.** `count_sample` records `missing_contig` per affected locus and continues (unlike R's `assert_chromosome_exists`). `dienr count` still refuses if *zero* loci match any contig (override with `--allow-contig-mismatch`).
- **Fixture BigWigs go through `tests/fixtures/bigwig.write_intervals`**, writing sorted, non-overlapping intervals with `missing=nan` so explicit `0.0` intervals stay stored and all declared contigs remain in the header.
- **`Design.model_spans` holds pre-mask occupied spans per model** (because masking destroys them), indexed by `locus_id` (never scanned).
- **Non-goals for v1:** Gviz plotting, TxDb download/caching, the legacy TSS CNN, de novo transcript discovery.

Target module layout, phase breakdown, output schemas (`model_abundance.parquet`, `transcript_model_map.parquet`, `locus_qc.parquet`, `normalization_factors.parquet`), and decision gates are specified in `notes/denr-python-implementation-plan.md` — follow it rather than re-deriving.

## Licensing caveat

`dienr` is MIT (© 2026 Adam Youlin He). The R reference has **conflicting** metadata: `_reference/DENR/LICENSE.md` says MIT, while `_reference/DENR/DESCRIPTION` says GPL (≥2). Until upstream resolves this, implement from the paper, the README methodology section, and observed fixture behavior — never copy or line-by-line adapt R source into this repository.
