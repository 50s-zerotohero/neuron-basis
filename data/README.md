# Neuron Lens cache

The app downloads projected Qwen3-4B tables from
`stdlogits/neuron-lens-qwen3`, pinned to revision
`cb7aed652361fe603240f12de6110302879263d0`.

The earlier revision `6ec008d415a6922323cd124e3c82fb618cd8b377` is no longer
available upstream (the revision API returns 404). Complete layer downloads from
that revision remain usable offline. A card uses all three tables from one
revision, prefers a complete current cache, and otherwise reuses a complete
older cache. Uncached layers download the current pinned revision. The card,
source URL and provenance report the revision actually used; older files are
never copied into the newer revision's directory.

Run `.venv/bin/python scripts/prefetch_catalog.py` to project and cache all 36
layers at the current pinned revision. It uses four parallel layer workers and
can resume: complete tables are read from the layer cache on a later run. On
completion it writes `manifest.json` with every layer, table size and SHA-256.

Only selected columns of the viewed layer's `labels`, `reads`, and `acts` tables are
fetched over HTTP ranges. They are stored in `data/neuron_lens/<revision>/`, with
per-file provenance and checksums, then reused offline. The detailed `acts` table
includes short firing contexts. Entire raw tables and weights are not downloaded.

Attribution: [Neuron Lens](https://neuron-lens.com), by a9lim and treetown with Claude.
Dataset: https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3
License: CC BY 4.0. Quoted firing contexts retain the source corpora's terms; see the
dataset card. Descriptions are automated hypotheses, not causal ground truth.
R-lens / S-lens readouts are labeled separately from J-lens. Exact catalog weight
revision is not supplied by the selected tables; model ID/shape matching alone does
not establish exact weight identity.
