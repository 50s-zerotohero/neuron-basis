# neuron-basis

An exploratory study of MLP neurons involved in recalling an athlete's sport with Qwen3-4B, together with a local analysis UI. Candidates were ranked by their estimated contribution to a contrastive score between sports on S1/S2 prompts. Interventions were evaluated on held-out E1/E2 prompts, and candidates were compared with Neuron Lens and J-Lens readouts.

**Publication preparation: this repository remains private for review.** Original code is licensed under [MIT](LICENSE). Third-party material retains the terms listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Start here

- [English article](docs/ARTICLE.md) / [Original Japanese Zenn draft](articles/neuron-basis-recall.md) / [Japanese PDF](exports/neuron-basis-recall.pdf)
- [Results, counterexamples, and limitations](docs/RESULTS.md)
- [Reproduction guide](docs/REPRODUCIBILITY.md) / [Distributed data and omissions](docs/DATA.md)
- [Publication review](docs/PUBLICATION_REVIEW.md) / [File inventory](docs/publication-file-list.csv)

The repository documentation is in English. The Japanese draft, PDF, and original illustration labels are retained. English captions explain the illustrations. Saved experimental records and generated token strings are preserved verbatim; the local UI currently uses Japanese labels.

## Results at a glance

The final sample contains eight low-popularity and eight high-popularity athletes: eight matched pairs across basketball and baseball. The original target of 20 athletes per group across five sports was not reached. These are exploratory results from a small sample selected for correct screening answers. Athletes who answered incorrectly during evaluation were retained.

| Condition | Correct E1/E2 answers |
|---|---:|
| No intervention | 28/32 |
| Zero the top 1 candidate | 21/32 |
| Top 5 | 22/32 |
| Top 20 | 18/32 |
| Top 100 | 12/32 |
| Layer- and count-matched random controls | 28/32 for every k and all three sets |

Ablating a small number of selected units changed some answers, and some candidate interpretations were consistent with sport-related contributions. Dependence on the same unit differed between athletes. The relationship between popularity and localization, person-specific knowledge storage, and generalization to other tasks remain unresolved.

![Excess effects and differences across eight matched pairs](published/exploratory-v5/figures/primary-effects.png)

## Verify saved results without a model

Python 3.12's standard library is sufficient to verify the distributed SHA256 hashes and reaggregate 64 baseline records and 544 intervention conditions. No network access, GPU, or model is needed.

```bash
git clone https://github.com/50s-zerotohero/neuron-basis.git
cd neuron-basis
python scripts/summarize_published_results.py
```

Outputs are written to `results/reproductions/saved-summary/`. This reuses the recorded scores; it does not reevaluate the model or recompute candidates from tensors.

## Environment and CPU tests

Use Linux/WSL, Python 3.12, and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --locked
uv run python -m pytest -q
uv run python -m experiments.reproduce_exploratory_intervention --check
uv run python scripts/summarize_published_results.py --plot
```

The tests and `--check` do not load model weights. `--plot` regenerates curves from saved results.

## Running a new GPU experiment

Prepare the pinned Qwen3-4B weights, J-Lens fit, and Neuron Lens catalog, then explicitly pass `--run-model`. First read the [download instructions, stages, output paths, and validation scope](docs/REPRODUCIBILITY.md).

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model
```

No additional model experiments were run during publication preparation. Input checks, CPU tests, and saved-result reaggregation were verified. The complete GPU workflow has not been rerun through the portable entry point.

## Repository layout

| Location | Contents |
|---|---|
| `neuron_basis/` | Activations, gradients, interventions, lenses, scoring, and local API |
| `experiments/` | Historical experiment code and portable reproduction entry point |
| `published/inputs/` | Fixed 16-person sample, protocol, and 32 selection-reference records |
| `published/exploratory-v5/` | Baselines, all intervention records, candidates, tables, figures, and lightweight interpretation cards |
| `published/history/` | Small tables documenting the original 100-person cohort and supplemental screening |
| `web/` | Local analysis UI |
| `tests/` | CPU checks using small synthetic models and saved data |

Model weights, the J-Lens binary, complete catalog tables, full-layer tensors, raw API collection caches, large frozen archives, and individual UI runs are excluded from Git. Their originals remain local.

## Local UI

Prepare Qwen3-4B weights locally, then start the server. The model loads when an analysis is requested.

```bash
uv run python -m uvicorn neuron_basis.api:app --host 127.0.0.1 --port 8765
```

Open <http://localhost:8765> to compare inputs, inspect neurons, and apply interventions. See the [detailed local lab guide](docs/local-lab-guide.md). The guide includes the Japanese button labels used by the UI.
