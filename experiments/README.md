# Experiment entry points

Use [the reproduction guide](../docs/REPRODUCIBILITY.md) for the lightweight distribution.

- `python scripts/summarize_published_results.py`: reaggregate saved results; standard library, no model.
- `python -m experiments.reproduce_exploratory_intervention --check`: validate distributed inputs; no model loading.
- `python -m experiments.reproduce_exploratory_intervention --run-model`: explicitly start a NEW GPU experiment using the historical scientific methods with archive-independent initialization.

`exploratory_intervention.py`, `factual_recall_pilot.py`, `review_factual_recall_pilot.py`, and `cohort100_baseline.py` are the historical implementations reused by the new entry point. Earlier collection and pilot runners are retained as source history, but their full cached inputs and tensor archives are not included in this small distribution.

No additional model experiments were run in publication preparation. See [measured results and limitations](../docs/RESULTS.md).
