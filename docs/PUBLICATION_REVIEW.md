# Publication review

This page documents the publication review of `50s-zerotohero/neuron-basis`. Preparation was completed while the repository was private. **The repository is now public, following the owner's explicit request.** The visibility change did not involve additional model experiments or interventions.

## Included

- Source code and CPU tests for experiments, scoring, interventions, lenses, and the local UI.
- An English shared agent guide for UI startup and CPU/GPU/browser checks, referenced by `AGENTS.md`, `CLAUDE.md`, and README. GPU/browser commands are documented procedures and were not executed for this documentation change.
- A portable model-experiment entry point that verifies the lightweight distribution, plus model-free reaggregation of saved results.
- Inputs for 16 athletes, 64 baseline records, 544 intervention records, candidate lists, tables, and figures.
- 88 interpretation cards containing automated descriptions, readouts, and observations, with activation-context excerpts removed.
- Small tables documenting the original 100-person cohort and supplemental samples.
- English repository documentation and article translation, the Japanese PDF, three article illustrations, reproduction instructions, and differences between the historical and portable runners. The outdated Japanese article source is retained locally and excluded from Git.
- The owner's chosen MIT license for original code, with separate third-party attribution and terms.

## Excluded

Model weights, full-layer tensors, complete external catalog tables, the J-Lens binary, large frozen archives, raw API response caches, individual UI runs, previews containing personal absolute paths, and font files.

These originals have not been deleted; they remain in the local research workspace.

## Validation

`python scripts/summarize_published_results.py` reaggregates the saved JSON records: 28/32 correct without intervention, 21/22/18/12 correct after ablating the top 1/5/20/100 candidates, and 28/32 for each random control set, across 544 intervention conditions. Scientific conditions, athlete order, and matched pairs are unchanged. The portable entry point verifies lightweight distribution hashes in place of the large historical archives.

The following checks were completed using a separate directory containing only the files intended for distribution, without local model weights, tensors, or frozen archives. The existing locked Python environment was reused; installing all dependencies from scratch was not tested.

- Hash verification and reaggregation succeeded using the Python standard library.
- All 133 CPU tests passed. Input validation without model loading also passed.
- Figures were regenerated from saved results.
- File sizes and types, known credential patterns, personal absolute paths, and local Markdown links were checked.
- SHA256 verification matched all 14,573 files in the frozen research snapshot and all 14,480 protected original data/result files.

`pytest.ini` limits test discovery to `tests/`, avoiding historical test copies inside frozen archives. Local API tests stalled inside the sandbox, so completion of all 133 tests was verified in the normal execution environment.

No additional model experiments or interventions were performed. The full GPU workflow has not been rerun through the portable entry point. The English documentation changes do not alter scientific inputs, recorded scores, or experiment code.

Translation checks confirmed unchanged data in all six result tables, unchanged commands in all 12 README/reproduction-guide Bash blocks, and retention of the article's 13 external research links. Distribution hashes, saved-result reaggregation, and frozen-original hashes were verified again. The export helper now leaves curated English documents untouched when rebuilding the data bundle.

For the shared agent guide, all 133 CPU tests passed again using the existing environment; portable input validation and saved-result reaggregation also succeeded without model loading. The guide's 14 Bash blocks passed syntax checks, referenced test files exist, and all three entry points link to it. GPU and Playwright integration checks were reviewed from source only and were not executed.

## Language scope

README, reproduction instructions, data documentation, results, and the article preview are in English. The Japanese PDF and illustration labels are retained. The outdated Japanese Zenn draft is kept only in the local workspace. English captions explain the figures. Archived records and multilingual token readouts remain verbatim. The local UI still uses Japanese labels, which are quoted in its English guide.

[File inventory, sizes, and SHA256 hashes](publication-file-list.csv) / [File-check record](publication-checks.json) / [Reproduction guide](REPRODUCIBILITY.md) / [Results](RESULTS.md)
