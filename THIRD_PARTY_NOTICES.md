# Third-party sources and notices

## Original project code

The original project code is distributed under the [MIT License](LICENSE), selected by the repository owner. Third-party reference material retains its own terms below and is not relicensed under MIT.

## Neuron Lens

- Attribution: **Neuron Lens — a9lim and treetown, with Claude**.
- Source: [stdlogits/neuron-lens-qwen3](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3/tree/cb7aed652361fe603240f12de6110302879263d0).
- Revision: `cb7aed652361fe603240f12de6110302879263d0`.
- License stated by the dataset: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Publication cards omit `evidence.acts` activation-context excerpts and add a note and source hash. Automated descriptions and readouts are retained; Japanese prose summarizes them. No endorsement by the original authors is implied.
- Complete catalog tables and source-corpus excerpts are not bundled. See [data/README.md](data/README.md).

## Jacobian Lens

- Fit: [neuronpedia/jacobian-lens](https://huggingface.co/neuronpedia/jacobian-lens/tree/725c0b375bb3b5a8b3a2883744c59ab34bd7145a/qwen3-4b/jlens/Salesforce-wikitext).
- Reference: [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens/tree/581d398613e5602a5af361e1c34d3a92ea82ba8e).
- The reference/fit provenance credits Apache-2.0. The binary fit is not bundled.
- Readout conventions and limits are documented in [data/JLENS.md](data/JLENS.md). The exact reference model weight revision is unknown.

## Other dependencies and illustrations

Qwen weights and third-party library source are not redistributed here. Obtain them from the publishers and follow their terms. Dependency versions are recorded in `uv.lock`.

Article diagrams are project illustrations, not copies of paper figures. A supplied previous diagram was edited with the built-in image generation tool; prompts and reference image are retained under `images/neuron-basis-recall/`. No external font binaries are distributed.
