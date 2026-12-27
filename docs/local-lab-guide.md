# neuron-basis

Mechanistic interpretability research environment for WSL/Linux with an NVIDIA GPU.

The completed 16-person athlete-to-sport intervention study is documented in the
[English results report](RESULTS.md), including Neuron Lens mapping, conclusions,
and limitations. Small historical tables document earlier sampling and screening.
The full local archive is excluded from the lightweight distribution. See
[the data guide](DATA.md).

The UI currently uses Japanese labels. This English guide quotes the actual
button names so they can be matched to the interface.

For agent-oriented startup and test procedures, use the
[shared Codex / Claude Code guide](AGENT_GUIDE.md). It distinguishes model-free
checks from live GPU/browser tests and documents their state prerequisites.

## Setup

Install [uv](https://docs.astral.sh/uv/), then run:

```bash
uv sync --locked
source .venv/bin/activate
```

The lock file records the resolved dependencies. To run JupyterLab:

```bash
uv run jupyter lab
```

PyTorch, Transformers, NNsight, TransformerLens, SAELens and Captum are included alongside data analysis and notebook tools. Model weights are downloaded separately when needed. GPU access requires an NVIDIA driver and may require running outside a restricted sandbox.

TransformerLens 4 uses `TransformerBridge`; older examples using `HookedTransformer` require migration.

## Local experiment UI

Run from this repository in a GPU-enabled WSL terminal. For a background app
that remains running when an editor/tool command ends, use the user systemd
service (idempotent; requires the WSL user systemd manager):

```bash
uv sync --locked
scripts/start_app.sh
```

Check status/logs or stop it with:

```bash
systemctl --user status neuron-basis-lab.service
journalctl --user -u neuron-basis-lab.service -n 50
systemctl --user stop neuron-basis-lab.service
```

The launcher creates a transient service, not a boot-time installation. For
foreground debugging, stop the service first, then run:

```bash
.venv/bin/python -m uvicorn neuron_basis.api:app --host 127.0.0.1 --port 8765
```

Open <http://localhost:8765>. The model is loaded lazily on the first analysis.
`Qwen/Qwen3-4B` weights must already be in the Hugging Face cache. If necessary,
download them with `.venv/bin/hf download Qwen/Qwen3-4B` first. No model training is
required. The app runs locally against the RTX 5090; it has not been deployed to a
hosted service. A restricted Codex sandbox may need an approved GPU/network launch.

The initial prompt is `The capital of Japan is`, with target continuation ` Tokyo`
(including the leading space). Click **解析する**, select a token, then select a
neuron from the ranked table. You can rank by supporting/suppressing attribution,
absolute attribution, or absolute activation, filter by layer, or enter `24:100`
to inspect an arbitrary neuron.

- Activation is the signed SwiGLU intermediate value, immediately before
  `down_proj`.
- Estimated contribution is `activation × gradient` of the target continuation's
  summed log probability. It is a local first-order estimate, not an exact causal
  effect. Only prompt positions are displayed/ranked.
- Ablation sets the selected activation to zero. Scaling multiplies it by the
  chosen factor (0.5 suppresses, 2 amplifies, negative values flip its sign).
- Steering adds the normalized **positive output column** at a chosen block's
  output, with signed strength measured as a percentage of that position's local
  residual L2 norm. This is independent of the selected Neuron Lens pole. The
  original neuron remains active. API requests may combine up to 32 neurons from
  one layer; their output columns are summed before normalization.
- Interventions edit the selected prompt token or all prompt tokens, not the
  teacher-forced continuation positions. Each experiment starts from the baseline;
  interventions do not accumulate. Hooks are removed even on errors, and each
  successful intervention verifies an unedited forward against the baseline.
- The results table compares **measured** and estimated changes in log probability;
  next-token candidates are shown separately. The backend supports multi-token
  target strings via teacher forcing and reports their full conditional probability.

Neuron Lens details are downloaded on demand for the viewed layer, then cached
locally. `.venv/bin/python scripts/prefetch_catalog.py` downloads and locally
stores the catalog evidence for all 36 layers at one pinned revision; it can
resume after an interruption. The data has provenance/checksums; see
[data/README.md](../data/README.md) for attribution and limits.
Its R-lens / S-lens readouts are external reference evidence, separate from the
local pre-fitted J-Lens described below. Automated descriptions and exact causal
effects may differ.

The selected neuron's external catalog is available in both single-input and
two-input comparison views. In the comparison, the detail card below the graph
shows A/B activation and contribution, J-Lens output directions, then the shared
Neuron Lens firing description, R/S-lens readouts and firing examples. Switch
**+ 方向 / − 方向** to inspect the matching activation sign. Catalog retrieval
is independent of J-Lens; failed retrievals offer **カタログを再取得**.

Analysis and intervention JSON files are saved under `results/ui/<analysis_id>/`.
Use **結果を JSON 保存** to export the active analysis, per-position top candidates,
and all its interventions. Activation tensors are held in RAM, not exported in full.
After restarting the server, click **解析する** again; saved JSON files remain on disk.
GPU requests are serialized in one process. Use a single Uvicorn worker.

## Verification

```bash
.venv/bin/python -m pytest -q
# Requires the local server and GPU:
.venv/bin/python scripts/smoke_gpu.py
# Optional browser verification:
.venv/bin/python -m playwright install chromium
.venv/bin/python scripts/check_ui.py
```

The smoke test covers ablation, suppression, amplification, steering with both
signs, injection at a different layer, no-op controls, hook restoration and catalog
availability. It saves `results/ui/smoke-verification.json`. The browser check saves
desktop/mobile screenshots and verifies interaction, layout and page errors.

## Neuron overview and estimated paths

The **全体像と推定経路** panel adds two linked views:

- A 36-layer × input-token overview aggregating all 9,728 MLP neurons in each cell.
  Switch between activation RMS and summed absolute target attribution. Clicking a
  cell filters the original neuron table by layer and token position.
- A global importance-based influence graph. It searches the selected layers
  (all 36 by default) without fixed per-layer quotas. Choose high/medium/low/tiny
  score ranges, or a 0–100% minimum fraction of the selected-range maximum.
  A separate 1–128 rendering cap limits drawing; eligible and omitted counts are
  reported. Empty layers can be collapsed or displayed. A node is a layer,
  neuron and token-position combination. Click it for details and intervention.


Node size and opacity represent importance by default; activation-based size is
also available. Color represents signed target
attribution. Edges are dashed **estimates**, not direct anatomical connections:

```text
neuron edge u → v = a_u * (∂a_v / ∂a_u) * (∂log P(target) / ∂a_v)
input edge p → v  = <embedding_p, ∂a_v / ∂embedding_p> * (∂log P(target) / ∂a_v)
output edge v    = a_v * ∂log P(target) / ∂a_v
```

These derivatives include the omitted intervening computations. The candidate
layers may be sampled, and the graph does not show all routes or reconstruct a full
circuit. Overlapping edges must not be added as a decomposition of the output.
Each destination initially shows its two strongest absolute edges; selection also
reveals incident edges. The focus checkbox highlights ancestors and descendants
within this displayed partial graph. Hover for numeric edge/node details.

**選択ノードを無効化して比較** zeros the selected neuron at the selected token and
recomputes activations, target gradients, and the same candidate edges. Baseline and
edited results share node identities/layout. Switch **介入前 / 無効化後 / 差分**;
the ablated node has an orange cross. In difference view, colors show attribution
and edge-score changes, sizes show edited activation, and output shows probability
change in percentage points. Edge widths use a shared before/after reference scale.
The ordinary ablation control also performs a graph comparison when a graph is
available; the all-input-positions option is supported there. Other intervention
modes still compare output predictions and clear the local graph comparison view.
The original ranking/detail values remain explicitly baseline values.

For joint ablation in the single-input UI, enable **複数選択** and click graph
nodes or neuron-table rows. Ctrl/⌘+click also toggles a node without replacing
the selection; normal clicks in single-selection mode replace it. Selections
are exact `(layer, neuron, input position)` tuples and can span layers/positions.
Selected graph nodes have blue rings, and chips list every target with individual
remove buttons. **図の全ノードを選択** and **選択だけ解除** are also available; up to
128 tuples can be selected. Keyboard Enter/Space activate graph nodes and Ctrl/⌘
modifiers are preserved. Inspecting another position in multi-selection mode
retains the selected set. The detail card follows the focused neuron separately.

**選択したNノードをまとめて無効化** clamps all selected tuples to zero in the
same forward pass, recomputes the graph, and checks restoration in an unedited
forward. It does not take a Cartesian product of selected neurons and positions.
Hidden selections remain listed and are added to the baseline graph before the
joint experiment; the graph cap grows to the selection count when necessary.
Before/after/delta views share that baseline node set. A shared-history row and
JSON export record every exact target, the measured joint effect and the original
prediction restoration. The estimated delta is a baseline first-order sum; the
measured joint effect need not equal the sum of isolated interventions.

**選択だけ解除** removes the selection and focused detail, while preserving the
experiment result. **通常時に戻す** clears the selection, ablation markers, graph
comparison and prediction comparison together. It verifies the original model's
prediction, keeps experiment history, and preserves the restored view on reload.
The model itself is restored after every intervention; this button resets the
displayed result. While joint ablation is running, elapsed time is shown and the
button becomes **完了後に通常時へ戻す**. This queues a return to the original view
when computation finishes; it does not interrupt the GPU computation. The queued
experiment is still recorded in history. `POST /api/interventions/reset` takes
`analysis_id` and returns the verified original prediction and reset timestamp.

The detail-panel ablation button also uses the whole selected set. Multi-node
ablation always uses the positions shown in the chips, so the scope selector is
disabled. Scaling/steering remain single-selection operations. The legacy
`/api/graph/ablate` endpoint still works; `/api/graph/ablate-nodes` takes
`analysis_id`, `graph_id`, and `nodes: [{layer, neuron, position}, ...]`.

Verify joint ablation against the running app with:

```bash
.venv/bin/python scripts/verify_multi_ablation_gpu.py
.venv/bin/python scripts/check_multi_selection_ui.py
.venv/bin/python scripts/check_ablation_reset_ui.py
```

Graph building currently supports up to 32 input tokens. The graph and comparison
are saved in `results/ui/<analysis_id>/graph-*.json` and
`graph-comparison-*.json`, and the latest graph comparison is included in JSON
export. Graph caches are held by the active server; restart and reanalyze to use
saved input again. Each successful comparison verifies the restored prediction.

Additional verification:

```bash
.venv/bin/python -m pytest -q tests/test_graph.py
.venv/bin/python scripts/check_graph_gpu.py
.venv/bin/python scripts/check_graph_ui.py
```

The numerical test compares an estimated neuron-to-neuron edge with finite
perturbations in a tiny model. GPU verification checks causal token ordering, a
zeroed node, fixed comparison identities, agreement with ordinary ablation,
restoration and explicit node pinning. Browser checks cover graph selection,
ablation, all three views, focus, narrow screens and the stale-input guard.

The UI uses a compact workbench layout: input controls, metrics and token selection
are condensed above the graph. Larger importance-selected sets can be scrolled within the graph, and many-layer
views scroll horizontally. Neurons are
vertically packed within each layer for legibility; `#` labels identify their
actual prompt token position. The graph zoom control remains available.

Importance is the absolute activation-times-gradient score for the chosen target.
The high/medium/low/tiny bands are >=25%, 10–25%, 2–10% and <2% of the selected-range
maximum. These are relative display heuristics, not verified causal-importance
classes. Nonzero candidates above the threshold are selected globally; no layer
is forced to contribute a node. Manual pins consume a rendering slot even if
below threshold. Importance settings, statistics and the reference scale are
stored in graph JSON. The baseline reference is retained for ablation comparisons.

J-Lens and baseline two-input comparison
are implemented as described below. The external R/S-lens catalog remains a
separate reference. Paired ablation is a later step.

## J-lens: output directions and residual stream

The app uses a pinned, pre-fitted Qwen3-4B J-lens (about 459 MB), stored in
`data/jlens/`. No fitting is needed; use `scripts/download_jlens.py` if the file is
missing. Source, provenance and compatibility limits are in [data/JLENS.md](../data/JLENS.md).

After analysis, select any neuron. The **J-Lens · ニューロンの出力方向** card shows
its + and − output directions with the top 20 cosine-aligned vocabulary tokens.
This readout is independent of the input's activation magnitude. It is not a token
probability. The existing Neuron Lens R/S-lens catalog is displayed separately.

Hover over a graph neuron or focus it with the keyboard to preview its +/− Top5
J-Lens tokens beside the node. Click the node to keep the preview open; Escape,
the close button or a click outside dismisses it. Hovering leaves the selected
neuron and intervention settings unchanged. The preview shares cached readouts
with the detailed card.

Click **残差を読み出す** to decode all 36 block outputs at every prompt position.
The table shows the highest-ranked token at each layer/position; color indicates
the evaluation continuation's first-token rank. Select a cell to inspect its top
20 tokens, lens-softmax scores, target rank and residual RMS. All values are from
the baseline prompt; they are not an ablation-after view. Final layer L35 has no
Jacobian transport, and its output is checked against the ordinary prediction.

Residuals are stored in CPU RAM with the current analysis. Readout results are
saved as `jlens-*.json` inside `results/ui/<analysis_id>/` and included in JSON export.
The model is shared with the existing experiment engine; weights are not reloaded
for the lens. A few layer matrices and token-direction norm vectors are cached.

Numerical and browser verification:

```bash
# Clone the published reference and check out the exact revision first:
git clone https://github.com/anthropics/jacobian-lens.git /tmp/neuron-basis-jlens-reference
git -C /tmp/neuron-basis-jlens-reference checkout 581d398613e5602a5af361e1c34d3a92ea82ba8e
.venv/bin/python scripts/verify_jlens_gpu.py --reference-path /tmp/neuron-basis-jlens-reference
# Against the running local app:
.venv/bin/python scripts/check_jlens_ui.py
```

The reference check compares residual logits and top tokens at L0/L8/L17/L34,
checks L35 identity, and independently checks signed direction cosines at L8/L35.
It saves `results/ui/jlens-verification.json` and `data/jlens-provenance.json`.

## Comparing two inputs

Choose **2入力比較** at the top. Defaults are `The capital of Japan is` and
`The capital of France is`, evaluating ` Tokyo` for A and ` Paris` for B.
Press **2文を比較**. The two prediction cards also show each input's own top next
token, independently of the chosen evaluation continuation.

- **並べて / A / B / 差分 B − A** changes the overview, graph and residual grid.
  Graphs share node identities, positions and scales; scrolling follows between A/B.
  **各入力で重要な線** selects each input's own top two incoming edges per
  destination. The summary reports shared selections and A-only/B-only selections.
  These are selection differences, not claims of zero influence in the other input.
  **A/B共通の線集合** draws the union on both sides for a fixed edge comparison.
  This is a restricted graph over shared candidate nodes. With only one or two
  candidate sources in a preceding layer, the strongest selected endpoints can
  coincide even when their numerical influences differ. Shared selections do not
  establish that the complete circuits for both inputs are identical.
  Color and numeric labels can use Activation or target attribution. Circle size
  can follow that value or independently use Activation/attribution. Edges and
  the output box always refer to the specified evaluation continuation.
- Candidates are the union of each input's relative-threshold candidates, ranked
  by `max(abs(scoreA)/maxA, abs(scoreB)/maxB)` and truncated by one shared rendering
  cap. There is no per-layer quota. The toolbar immediately above the graph has
  importance presets, 6/12/36-layer choices, individual layer checkboxes,
  selection metric, a 0–100% threshold and a 1–128 node rendering cap. Changed
  conditions are marked **未適用**; **経路を再計算** applies them to both inputs,
  reusing their retained analyses. With no layers selected, calculation is
  disabled. Edited input text/targets must be applied using **2文を比較** first.
- **選抜モード → 表示数優先（自動）** makes the cap a target count. The
  selected metric is ranked by the same A/B-normalized importance above. The
  highest-scoring nonzero nodes are selected up to the target (1–128 per graph),
  with the effective cutoff taken from the last selected node. Thus increasing
  the count adds less-important nodes instead of being blocked by a manual
  threshold. Apply using **経路を再計算**; the UI displays the computed score
  ratio and actual/target counts. The preset and cutoff slider are read-only in
  this mode. Switching back to **スコア比優先（手動）** restores the previous
  manual cutoff. Threshold-first remains the API default for compatibility.
  Ties use layer, aligned position, then neuron number to keep the count exact
  and the selection stable. If there are too few nonzero candidates in the
  chosen layers/paired positions, the UI reports the shortfall and does not pad
  with zero-score or unmatched nodes. Exported selection metadata includes
  `selection_mode`, the manual `min_importance`, `effective_min_importance`,
  available/displayed counts, shortfall and cutoff-tie handling.
- **拡大** (60–160%), **円の大きさ**, **選択ノードの経路を強調**, and hiding
  empty layers update both graphs immediately, without a comparison API call.
  Choose a node in the graph to enable route highlighting. The same display
  settings remain active across A/B/delta views; both sides share geometry and
  scales. These controls are separate from candidate selection and its metric.
- The neuron table searches all 350,208 neurons at the selected aligned position,
  independently of graph limits. Choose activation/attribution differences or
  magnitude, then select a row to see A/B values and shared J-Lens ±Top5. Graph
  hover/focus also previews ±Top5 without changing the selected neuron.
- The 36-layer residual table shows A/B vocabulary top tokens. Delta shows
  transitions and the cosine distance of actual residual vectors. Cell details
  compare exact lens-softmax values on the union of each side's top10 and watched
  tokens (targets and final top predictions), with B−A percentage points and
  full-vocabulary Jensen–Shannon divergence in nats. Missing positions are null,
  never zero-valued observations. Identical residual vectors have distance zero.

The default **それぞれの続きを評価** uses A→Tokyo / B→Paris; an explicit warning
explains that attribution differences include a change of objective.
**同じ続きを評価** uses a shared continuation such as Tokyo so attribution and
edge differences refer to the same objective.
Neurons' fixed output directions are shared between inputs, while activations,
attributions and residual states can differ.

Token-ID sequence matching preserves common subsequences and pairs replacements
in order. Extra tokens stay unmatched. Substitution pairing is positional and
does not establish semantic equivalence; duplicate tokens can create ambiguous
alignments. Only paired positions enter the common neuron graph. Input edges
from unmatched tokens can appear on one side, and their deltas remain absent.

The engine holds at most six analyses on CPU and two comparison records, sharing
one GPU model. Creating a pair preserves the active single-input analysis.
Inputs are limited to 32 prompt tokens each for path estimation. This compares
two baseline inputs; A/B ablation experiments remain separate future work.
Comparison JSON and inspected residual cells are saved under
`results/comparisons/<comparison_id>/`; **JSON保存** exports both. Raw activations
stay in memory and are not restored after a server restart.

Validation against the running app:

```bash
.venv/bin/python scripts/verify_compare_gpu.py
.venv/bin/python scripts/check_compare_ui.py
.venv/bin/python scripts/check_compare_settings_ui.py
.venv/bin/python scripts/check_compare_count_ui.py
```

The GPU check covers Japan/France final predictions, common-prefix activation
agreement, shared candidates, identical-input zero differences, unequal-length
null gaps, separate objectives and preservation of the single-input baseline.
The browser check covers views, selection, graph-local Top5, shared coordinates,
synchronized scrolling, residual cells, stale-form notice and mobile layout.
The settings check additionally verifies pending/applied conditions, individual
layers, empty-layer validation, preserved analysis IDs after a graph rebuild,
immediate display changes with no recalculation, and the mobile layer picker.
The count-mode browser check measures actual GPU graphs at 8/32/50 nodes,
checks nested selections and decreasing cutoffs, verifies manual-mode recovery,
and checks JSON export, reload and mobile layout.
