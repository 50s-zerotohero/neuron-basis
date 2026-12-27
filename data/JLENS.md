# Local J-lens

The model-specific lens is stored under the ignored `data/jlens/` directory:

`qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt`

Download it and its fit config with:

```bash
.venv/bin/python scripts/download_jlens.py
```

Source: [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens/tree/725c0b375bb3b5a8b3a2883744c59ab34bd7145a/qwen3-4b/jlens/Salesforce-wikitext),
pinned revision `725c0b375bb3b5a8b3a2883744c59ab34bd7145a`. The fit config credits
Anthropic's Jacobian lens method (Apache-2.0) and Neuronpedia's fitting pipeline.
The lens contains 35 float16 2560×2560 matrices (L0–L34), averaged over 479
WikiText contexts. L35 is the identity/readout at the final block.

The fit config does not identify the exact model weight revision, and describes
its software environment as backfilled. The app records the current model revision
and checks model ID/shape, layer coverage, finite matrices, and final-layer output
agreement. `jlens-provenance.json` records the file checksum and reference commit
when numerical verification is run. No fitting or model training is performed.

Reference implementation:
[anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e).
This app implements residual transport and final norm/head readout with the same
conventions. Neuron directions are read with cosine similarity against token rows
of `(unembedding * final-norm gain) @ J_l`, treating + and − separately.

Only the needed layer matrices are transferred to GPU. Token-direction norms are
computed in vocabulary chunks and cached. Fixed output directions have no calibrated
probability; residual lens-softmax is a diagnostic distribution rather than the
model's actual output probability at intermediate layers. External R/S-lens catalog
data remains a separate source.
