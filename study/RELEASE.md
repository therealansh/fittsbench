# Public-copy preparation — November 9, 2026

This folder was assembled independently from the working project. No original
source, observation, model response, or Git history was edited. A full private
workspace archive and per-file SHA-256 inventory were created before export.
That backup is outside this repository and must not be published with it.

## Export transformations

- The hidden benchmark worktree is now the ordinary `benchmark/` directory.
- Two name-like participant labels were consistently replaced with pseudonyms
  P-000001 and P-000002 in filenames, session exports, derived tables, and
  provenance. Their original-to-public mapping is not distributed. Trial values,
  measured times, geometry, misses, practice, and interruptions were retained.
  Session timestamps and device geometry remain available for audit, so the
  package is pseudonymized rather than certified anonymous.
- The lexical order of participant labels was retained for seeded resampling.
- Frozen requests and model run JSON files retain their original bytes. Some
  historical absolute image-path strings remain in those records because they
  are part of hashed run and cell IDs. The offline audit resolves these strings
  to local assets; it never reads from the old workstation.
- Campaign manifests use repository-relative paths and hashes for the exported
  files. `original_hashes` preserves historical digests; `external_hashes`
  identifies the separately obtainable TouchML database. The export manifest
  also records source-file digests and changed-file descriptions.
- Runnable campaign code locates `benchmark/` relative to the repository.
  Campaign preparation uses the current Python interpreter. Optional TouchML
  analysis is explicitly skipped when the database is absent.
- Reproduction works in an isolated copy, denies network connections, verifies
  release integrity, checks 915 completed cells, and compares numerical CSVs.

Historical nested metadata may still contain source-era digest values. These
are historical evidence, not current integrity checks. `SHA256SUMS` and the
exported campaign `hashes` are the checks for this release. Scientific claims
should refer to the final campaign, not earlier README completion statements.

## Exclusions

The public package omits virtual environments, Git/worktree metadata, caches,
editor settings, process locks/PIDs, terminal logs, temporary files, slide-render
scratch work, duplicate generated ZIPs, superseded presentation/report binaries,
marketing-video assets, and the unlicensed TouchML raw archive/database. Source
code, experimental run failures, rate-limit JSONL records, spending ledgers,
source snapshots, frozen data and analysis results are retained as research
provenance. Historical background runners are archived launch scripts, not the
supported reproduction entry point; some use macOS notifications.

## Rights and consent

No license was invented for the project, datasets, or published reports.
MacKenzie table values, PDD indices, and TouchML outputs retain their attribution
in `benchmark/data/README.md`. The original collector consent mentions anonymous
tap timing and position data for a course project, not unrestricted public data
release. Confirm the scope of participant consent and third-party redistribution
rights before making this repository public. The package itself remains local.

## Reproducibility scope

Numerical reproduction is from archived model responses, not new API inference.
Bootstrap seed 518 and frozen splits are retained. CSV numerical comparisons use
rtol=1e-10 and atol=1e-8. Plot/PDF metadata and generated absolute output paths can
vary. The optional TouchML analysis requires its official checksum-matching raw
database. Installing the dependency lock in a newly downloaded environment and
compiling the paper are separate from the tested offline computation.
