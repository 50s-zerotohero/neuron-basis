# Article illustrations

- Figure 1, `residual-workspace-v2.png`: edited from the right side of the supplied earlier diagram using an image-editing tool. This is a conceptual illustration of a shared working note. Feature labels, update order, and removal of the style/format box are not measurements from this experiment. Early/middle/late-layer labels were replaced with examples of updates.
- Figure 2, `swiglu-jlens-v2.png`: edited from the left-side MLP diagram. This architectural schematic explains that one down-projection column is one neuron's fixed output vector and that J-Lens is an analysis tool.
- Figure 3, `fixed-output-direction.png` / `.svg`: an existing conceptual illustration separating a fixed output vector w from context-dependent activation a(x).
- `original-reference.png`: the supplied earlier diagram retained as an unmodified reference. It is not embedded in the article.

The earlier `layers-and-features.png` / `.svg` diagrams remain in the local workspace but are not part of the current article or the lightweight Git distribution.

These are project illustrations, not reproduced paper figures. The two-dimensional arrows, coefficients, feature names, and update order are explanatory examples, not measured activations or a recovered circuit. Details such as normalization are omitted.

The original Japanese image labels are retained. The [English article](../../docs/ARTICLE.md) supplies English captions and explanations.

## Structural and conceptual references

- [Neuron Basis research](https://alignment.anthropic.com/2026/neuron-basis-theory/)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

Figures 1 and 2 were edited using the built-in `image_gen.imagegen` tool, with `original-reference.png` as the reference. Full final prompts are retained in `image-edit-prompts-v2.json`. Reference provenance and file SHA256 hashes are in the [publication provenance record](../../published/figure-provenance.json). No new activation measurements or intervention experiments were performed to prepare these images.

The source for Figure 3 and the older diagrams is `scripts/draw_zenn_neuron_diagrams.py`. It uses Matplotlib and a specified Japanese font to generate PNG and SVG files. Font binaries are not bundled.

The original Japanese Zenn Markdown is `articles/neuron-basis-recall.md`. In a Zenn-linked repository, place `articles/` and `images/` under the same root. When using the web editor, upload the PNGs and replace the image URLs.
