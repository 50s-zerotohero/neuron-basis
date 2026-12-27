# Reproduction guide

## 1. Reaggregate without a GPU or model

```bash
python scripts/summarize_published_results.py
```

Using only the standard library, the script verifies hashes in `published/manifest.json` and reads 64 baseline records and 544 intervention JSON records. It checks neuron coordinates, baseline-score correspondence, identity shams, restoration, per-person E1/E2 averages, and differences from three random control sets. Reaggregated group means and medians must match the distributed results. Outputs go to `results/reproductions/saved-summary/`.

This reuses recorded correctness judgments. It does not rescore answers with a modified scorer, reextract candidates from tensors, or fetch new Neuron Lens data. Inspect generated text in the [544-condition CSV](../published/exploratory-v5/intervention-conditions.csv) and corresponding JSON records.

## 2. Recorded environment and CPU checks

Use Linux/WSL, Python 3.12, and `uv.lock`. The original experiment used an RTX 5090, bfloat16, eager attention, and disabled TF32. See the [original environment record](../published/exploratory-v5/environment.json).

```bash
uv sync --locked
uv run python -m pytest -q
uv run python -m experiments.reproduce_exploratory_intervention --check
uv run python scripts/summarize_published_results.py --plot
```

`--check` verifies distribution hashes, the 16-person sample, and 32 selection-reference answers without loading a model. CPU tests use small synthetic models and saved data. `--plot` generates descriptive mean curves from the aggregates.

## 3. Prepare external dependencies for an intentional GPU run

The steps in this section download external files. The later `--run-model` command performs new model computation. External weights and complete catalog tables are not bundled in Git.

### Qwen3-4B

Revision: `1cfa9a7208912126459214e8b04321603b3df60c`.

```bash
uv run hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
```

### J-Lens

Neuronpedia fit revision: `725c0b375bb3b5a8b3a2883744c59ab34bd7145a`.

```bash
uv run python scripts/download_jlens.py
```

Expected file: `data/jlens/qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt`.

Protocol SHA256: `9c94a43ac2db2debbab36acb74480f49a3ac411fb3d7fa8e5461377028e74606`.

The model ID and dimensions match, but the exact model weight revision used to fit the lens is unknown. See [provenance](../data/JLENS.md).

### Neuron Lens

Revision: `cb7aed652361fe603240f12de6110302879263d0`.

```bash
uv run python scripts/prefetch_catalog.py
```

The script caches labels, reads, and acts under `data/neuron_lens/`. Sources and SHA256 hashes are recorded and checked during mapping. See [sources and terms](../data/README.md).

## 4. Run a new model experiment

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model
```

The default output is `results/reproductions/exploratory-v5/`. Athletes, order, sports, popularity strata, four prompt templates, k values, and randomization settings are fixed. Activations and residuals are captured at every prompt position across all 36 layers, requiring several GB of output and sufficient GPU memory.

1. `evaluation`: Record unedited E1/E2 baselines. Do not replace athletes with incorrect answers.
2. `extract`: Compute signed activation × gradient for the M2 objective using S1/S2 only. Check replication of reference generations and scores.
3. `mapping`: Compare the top three candidates and three neurons from the first random control set with Neuron Lens and J-Lens.
4. `intervene`: Ablate the top 1/5/20/100 candidates at the final name-token position, apply three layer-matched random controls and identity shams, and verify restoration after every condition.

Run selected stages:

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model --stages evaluation extract
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model --stages mapping intervene
```

A stage refuses to run if its prerequisites are incomplete. Saved files and signatures are checked on resumption. If code or inputs change, choose a new directory with `--output results/reproductions/another-run`. Overwriting distributed data is not allowed.

Reaggregate a new run:

```bash
uv run python scripts/summarize_published_results.py \
  --input results/reproductions/exploratory-v5 \
  --output results/reproductions/new-run-summary --plot
```

## 5. Differences from the historical runner and validation scope

The original `exploratory_intervention.py` depends on large frozen historical archives. The portable `ReproductionPilot` replaces initialization and the protected-artifact verification target with the lightweight distribution. It inherits the historical methods for loading the model, scoring, gradient extraction, ranking, mapping, intervention, and restoration. Only reference paths were redirected; scientific conditions and athletes are unchanged. New output signatures distinguish portable runs from the original run.

Publication preparation verified saved-result reaggregation, CPU tests, and model-free input checks. The full GPU workflow has not been run through the portable entry point. If hardware or library differences exceed the tolerances, execution stops rather than silently relaxing the criteria.

Source code for the earlier 10-person pilots, roster collection, and archiving is retained, but not all historical inputs, source responses, or tensors are distributed. In a fresh clone, use the saved-result aggregation and portable model entry point documented here.

## 6. Article PDF

The [existing Japanese PDF](../exports/neuron-basis-recall.pdf) is included. `scripts/export_zenn_neuron_pdf.py` is an article-specific helper. In addition to the base environment, it requires BeautifulSoup, fontTools, MarkdownIt, PyYAML, Pillow, PyMuPDF, and Playwright's Chromium. Its current font configuration assumes Windows Meiryo fonts accessible from WSL. Font files are not distributed.

PDF export is unnecessary for model experiments or saved-result aggregation. The [English article](ARTICLE.md) is provided as Markdown; the original Japanese PDF and illustration labels are retained.

The outdated Japanese Markdown source is retained only in the local workspace and excluded from Git. Regenerating the Japanese PDF with the helper requires that local source; a fresh clone includes the PDF but not its archived Markdown input.
