# Changelog

All notable changes to PoolParty will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Sequence names can now be composed rather than only read off the DAG.
  `set_name_sep` chooses what separates an operation's prefix from its index,
  the default being `_` as before. `Pool.labeled(prefix=, index=, order=)` sets
  the three naming controls on a pool's operation after it is built, so no
  factory signature changes: `index=False` leaves the prefix alone with no
  index, which suits a stack, whose index is the number of the child it drew
  from, and `order` places the element in the name, lower first, with elements
  of equal order staying in DAG order, sources first, as they are now. `sep`
  overrides `name_sep` for one operation.

### Changed
- The short-k linguistic-complexity score now remains within its documented
  0--1 range for IUPAC codes and gaps, validates that `k_range` is nonempty and
  positive, and documents its exact averaging rule.
- The existing whole-sequence triplet-repetition calculation is now described
  as DUST-style rather than as the complete NCBI DustMasker algorithm. Its
  numeric behavior is unchanged.
- **BREAKING:** ORF operations now share one documented frame-offset
  convention. `mutagenize_orf` and `stylize_orf` previously placed
  the first complete codon `(4 - |frame|) % 3` bases into the region, while
  `translate` used `|frame| - 1`. The two agree only at `|frame| == 1`; for
  `|frame|` of 2 or 3 they were exactly swapped, so one `OrfRegion.frame`
  selected different codons depending on which operation read it.

  The frame-offset change itself covers unambiguous sequences and consistently
  resolved named regions. IUPAC handling and interval-coordinate consistency
  are separate concerns addressed below.

  All operations now follow `translate`'s convention, which matches the
  `OrfRegion` docstring and standard six-frame usage: **the first complete
  codon begins at base `|frame|` of the region**, counted from the 5' end for
  positive frames and from the 3' end for negative frames.

  Consequences at `|frame|` of 2 or 3:

  - For `mutagenize_orf`, old `±2` codon geometry is now obtained with `±3`
    and vice versa. `stylize_orf` codon boundaries undergo the same swap, but
    its complete rendered output is *not* equivalent under that swap, because
    orphan styling and codon-style numbering also change (below).
  - The number of complete mutable codons changes only when the region length
    is congruent to 1 modulo 3. Depending on mutation mode, eligible
    positions, and `num_states`, this may change the enumerated state count or
    variant count. For other lengths the count may be unchanged even though
    different nucleotides are mutated.
  - Most visibly, `mutagenize_orf(mutation_type="nonsense")` previously failed
    to introduce a premature stop into the protein produced by `translate()` at
    `|frame|` of 2 or 3, because the stop was written one nucleotide away from
    where `translate` reads. On the sequences tested this was every variant; an
    off-grid substitution could in principle create an in-frame stop by
    coincidence.

  Libraries designed at `frame=±1` are unaffected.

- **BREAKING:** `stylize_orf` no longer styles orphan bases — the frame offset
  at the start of the reading direction, and any trailing remainder shorter
  than a complete codon. This applies at **every** frame, including `±1`,
  where a trailing partial codon was previously styled.
- `stylize_orf` codon numbering: a leading partial group no longer consumes
  `style_codons[0]`, so `style_codons[i]` now indexes the same codon as
  `mutagenize_orf`'s `codon_positions=i`.
- **BREAKING:** `replace_region` now defaults to `sync=True` and
  `keep_tags=True` (previously both `False`). Code relying on the old
  Cartesian-product or tag-stripping behavior must pass `sync=False`
  and/or `keep_tags=False` explicitly.
- Vectorized `get_barcodes` internals with NumPy for significantly
  faster barcode generation at scale.

### Added
- `mutagenize` gains `allowed_mut_chars`, an alternative to `allowed_chars` that
  names the bases a mutation may write at each position rather than the bases the
  position may hold. The parent base need not appear in it, so one string can serve
  several different parent sequences, which `allowed_chars` cannot do: it requires
  each parent base to be among the bases allowed at its position. The two arguments
  are mutually exclusive.

  In `mode='sequential'`, `allowed_mut_chars` must exclude the base the parent
  already carries at every position, because the enumeration is built from the
  string alone before any parent sequence is read. A parent base that appears in
  the string raises a `ValueError` at generation time. In `mode='random'` such a
  base is simply dropped from that position's targets.

- `'0'` in `allowed_chars` or `allowed_mut_chars` marks a position that may not be
  mutated. It was already possible to express this in `allowed_chars` by listing
  the position's own base, but only when every parent carries the same base there.

- `from_vcf`: read a VCF and a reference FASTA and create reference and alternate
  windows around variants. By default, it emits one reference window per distinct
  usable site and one window per usable alternate. Design cards carry the VCF
  coordinates, both alleles, `variant_type`, the `ID` and `FILTER` columns, the
  window bounds, and any requested `INFO` fields.

  `REF` is checked against the FASTA case-insensitively; the call fails when more
  than 20% of comparable records disagree. Input that cannot be turned into a
  window is rejected and counted on
  `pool.operation.skipped` -- by record for record-level reasons, by alternate
  allele for ALT-level ones. Reads plain and gzipped VCFs with the standard
  library; BCF and indexed access are not supported.
- `insertion_scan_orf`, supporting coding-boundary splices and whole-codon
  overwrites across all six reading frames, including coding-oriented insert
  pools and ORF-specific design cards for inserted codons and amino acids.
  Overwrite cards also report the replaced WT codons and amino acids.
- `deletion_scan_orf`, a whole-codon deletion scan that supports all six
  reading frames, preserves orphan bases, and reports the deleted WT codons
  and amino acids in coding orientation.
- `pp.stats(pool)` and `pool.stats()` summarise the library a pool produces:
  how many sequences are unique and how many are duplicates, the minimum, mean
  and maximum pairwise Hamming distance, the range of GC content, the mean and
  maximum DUST repetitiveness, and how often sequences carry a long homopolymer
  run or a restriction site. Report only -- the pool is left exactly as it was, including
  the cursor that decides which sequence `generate_library` returns next. The
  result is a `dict` that prints as a formatted report.
  A pool records how to build a library rather than the library itself, so
  `stats` has to generate before it can measure. A design with a fixed size is
  measured in full up to `Operation.max_num_sequential_states`; above that, and
  for a design containing a random operation without `num_states` (which has no
  total number of sequences at all), pass `num_seqs=`.
- `pp.longest_homopolymer`, alongside the existing thresholded
  `has_homopolymer`.
- `Pool.filter_length()` for sequence-generic filtering with inclusive minimum
  and/or maximum length bounds.
- Optional `cards=` support on all ready-made filter methods. The existing
  `passed` card records the Boolean decision; measured properties remain the
  responsibility of `score()`.
- `orf_ops/_frame.py`, holding the single `frame_offset()` and `resolve_frame()`
  used by the three frame-aware operations (`translate`, `mutagenize_orf`,
  `stylize_orf`). `resolve_frame` was previously defined once per operation
  module; `annotate_orf` and `reverse_translate` use neither helper.
- `tests/test_orf_frame_consistency.py`: hand-derived codon anchors and
  cross-operation agreement tests over all six frames, plus orphan-base and
  end-to-end nonsense tests.
- DMS (protein GB1) and MPRA (regulatory grammar) tutorial pages.

### Fixed
- Random `mutagenize_orf` over a full gapped sequence now resolves eligible
  positions against its realized molecular codons. Previously, gap-inflated
  initialization geometry could select a nonexistent codon, producing an
  `IndexError`. Fixed mutation counts that do not fit the realized geometry now
  raise a clear `ValueError`.
- Sequential `mutagenize_orf` now rejects full-sequence or named-region runtime
  geometry when it changes the eligible codon positions inferred at
  initialization. Previously, clipped enumeration could return an apparently
  valid prefix from an inconsistent cache before a later state failed.
- Named regions passed to `mutagenize_orf` now retain their exact boundaries
  when their content starts or ends with gaps. Missing, duplicate, or malformed
  runtime regions now raise instead of silently broadening mutation to the
  entire sequence.
- `mutagenize_orf(region=[start, stop])` now uses the package-wide half-open
  nontag coordinate convention. Annotation tags do not count toward interval
  positions, while gaps do count when selecting the span and are excluded only
  afterward when forming codons. Previously the interval numbers were treated
  as molecular coordinates, so gaps could cause bases after `stop` to be
  mutated.
- ORF styling now counts IUPAC ambiguity codes as molecular bases while still
  excluding gaps. Translation rejects ambiguity only in complete translated
  codons, and codon mutagenesis rejects it only when selecting a codon to
  mutate.
- Complete-codon counts are clamped at zero when a region is shorter than its
  frame offset, so ORF operations no longer report negative sequence lengths
  or codon counts.
- Multiple deletion and replacement scans with different edit lengths can now
  coexist in one Party without colliding on internal region names.
- `to_df` and `to_file` no longer re-emit sequences when `num_cycles` is used on
  a pool containing a filter. A filter replaces rejected sequences with
  `NullSeq` rather than removing them, so one cycle yields fewer rows than
  `num_states`; the export path used to make up the shortfall by traversing the
  states again, silently returning duplicates. `num_cycles` now counts states
  traversed, so a cycle returns exactly the sequences that survive it.
  `num_seqs` is unaffected and still samples until the requested count is met.
- `to_file` now says when a FASTA export drops filtered-out sequences. FASTA
  cannot represent a record with no sequence, so those rows were omitted even
  with `discard_null_seqs=False`, and the returned count silently differed from
  CSV, TSV and JSONL. One warning per call, naming how many were omitted.
- `calc_dust` now cites Morgulis et al. (2006), which describes the DUST score
  it computes, rather than the SIMPLE algorithm of Hancock and Armstrong (1994).
- `mutagenize_orf` now honors `codon_positions` for named regions in
  random mode. Previously, explicit lists and slices were silently replaced
  with all available codons. Restrictions are now resolved against runtime
  region geometry.
- Copying or deep-copying a `mutagenize_orf` pool now preserves its
  `codon_positions` restriction. Previously, copies reverted to all codons for
  every region form and mutation mode.
- `stylize_orf(style_frames=...)` took the style group from an unshifted index
  and the position-within-codon from a shifted one, so at `|frame|` of 2 or 3 a
  single codon could straddle two style groups. Both are now derived from the
  same index.
- Fixed CSV/TSV export writing `\r\n` line endings on Windows.

### Removed
- `StylizeOrfOp.region_frame`. The attribute held an internal grid shift that no
  longer exists; codon geometry now comes from `frame_offset()`. `StylizeOrfOp`
  is exported at package level, so this is a public attribute removal.
- Stale scalar helpers `_check_gc_content` and `_check_homopolymer`
  from `get_barcodes` (replaced by vectorized batch equivalents).

## [0.1.1] - 2026-04-06

### Fixed
- Added `typing_extensions` to dependencies.
- Bumped statetracker dependency to v0.1.1.

## [0.1.0] - 2026-04-03

Initial release. See [Liu, Cordero, and Kinney (2026)](https://doi.org/XXXX) for a full description.

### Added
- Declarative, DAG-based library design with lazy sequence generation
- Three operation modes: sequential (exhaustive enumeration), random (stochastic sampling), and fixed (deterministic)
- 50+ composable operations across four functional categories:
  - **Source**: create pools from sequences, IUPAC codes, motifs, k-mers, and constrained barcodes
  - **Transformation**: nucleotide and codon-level mutagenesis, shuffling, recombination, and positional scanning (deletion, insertion, replacement)
  - **Composition**: concatenation (join) and pool merging (stack)
  - **State**: select, reorder, filter, replicate, synchronize, and score sequences
- Region tagging with XML-style syntax for targeting operations to specific sequence regions
- Design cards for structured sequence provenance tracking
- Sequence naming via configurable prefix system
- Composable sequence styling with ANSI escape codes
- Export to DataFrame, CSV, and FASTA
- DAG visualization with `print_dag`
