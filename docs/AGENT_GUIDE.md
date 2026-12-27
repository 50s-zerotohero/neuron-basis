# Agent guide: local UI and testing

This is the shared project guide for Codex and Claude Code. Start from the repository root and use your existing terminal tools. Both agents use the same project commands; no agent-specific command wrapper is required.

For UI controls and interpretation details, see the [local lab guide](local-lab-guide.md). For the fixed athlete-to-sport study and its separate reproduction runner, see the [reproduction guide](REPRODUCIBILITY.md).

## 1. Choose the scope before running commands

| Work | Server needed | Real model computation | What it checks |
|---|---|---|---|
| CPU tests under `tests/` | No separate server | No | Scoring, synthetic-model interventions, data logic, and in-process API/static-asset tests |
| Saved-result aggregation and input checks | No | No | Distributed hashes, reference inputs, and recorded results |
| Starting Uvicorn | Starts the server | No model load at startup | Makes the local app available; loading is deferred until analysis |
| GPU API scripts | Yes | Yes | Actual model inference, gradients, and, for intervention tests, activation edits |
| Playwright UI scripts | Yes | Yes, or live state prepared by model computation | Browser interactions, readouts, comparisons, and sometimes interventions |

For documentation-only or publication-preparation work, use model-free checks. A request to document GPU/browser procedures does not authorize executing them. Run live GPU or browser checks only when the user's task authorizes that scope; do not ask again if it is already authorized. The GPU/browser commands below are instructions for a future authorized run.

Do not change repository visibility without an explicit request. Keep `published/`, historical `data/factual_recall/` and `results/factual_recall/`, and frozen archives unchanged. Use separate output directories for new research runs. Do not add model weights, tensors, catalog caches, or generated UI results to Git.

## 2. Prepare the environment

Use Linux/WSL, Python 3.12, and the existing `uv.lock`:

```bash
uv sync --locked --group dev
```

The explicit dev group includes Playwright. Dependency installation can require network access, but it does not run the model. Do not update the lock file merely to make setup succeed.

For a later live run, a working NVIDIA/CUDA environment and cached `Qwen/Qwen3-4B` weights are required. The original research hardware was an RTX 5090. The UI loads weights from the Hugging Face cache with `local_files_only=True`; it does not download missing weights automatically.

The UI does not explicitly pin a model revision in its loader. The fixed research revision is `1cfa9a7208912126459214e8b04321603b3df60c`. If comparing against recorded numeric expectations, confirm the actual loaded revision, not just the model ID. See the [pinned download and lens instructions](REPRODUCIBILITY.md).

J-Lens tests additionally require the fit binary. Catalog assertions require cached Neuron Lens tables or permitted access to retrieve them. These files are excluded from Git. A missing fit, cache, or model is an unmet prerequisite, not a successful test.

## 3. Run model-free checks

```bash
uv run python -m pytest -q
uv run python -m experiments.reproduce_exploratory_intervention --check
uv run python scripts/summarize_published_results.py
```

- `pytest.ini` limits discovery to `tests/`, excluding historical copies inside archives. These tests do not load real model weights.
- `--check` verifies the portable inputs, hashes, 16 athletes, and 32 selection-reference answers. It does not run the GPU experiment.
- Saved-result aggregation uses the standard library and writes to `results/reproductions/saved-summary/`. Expected counts are 28/32 at baseline and 21/22/18/12 after top-1/5/20/100 ablation, across 544 recorded intervention conditions. These are reaggregated records, not new model results.

For a focused static-page/API check without real model execution:

```bash
uv run python -m pytest -q tests/test_web.py
```

The previous publication-preparation run passed all 133 CPU tests. Some restricted sandboxes stalled in FastAPI/AnyIO `TestClient` startup. If that recurs, inspect where execution is waiting and use the environment's normal permission mechanism if needed. Do not disable tests, weaken assertions, or interpret a sandbox restriction as an application failure.

## 4. Start, inspect, and stop the UI

Run one server process with one worker. GPU requests share an in-memory engine and are serialized.

### Foreground server

In a terminal that will remain open:

```bash
uv run python -m uvicorn neuron_basis.api:app --host 127.0.0.1 --port 8765
```

Open <http://localhost:8765>. Use a second terminal for tests. Stop a foreground server you started with Ctrl+C.

Starting the process does not load weights. Clicking **解析する** ("Analyze"), submitting a comparison, or running the live scripts triggers model work. The UI labels are currently Japanese.

### Persistent local server

If WSL has a working user systemd manager:

```bash
bash scripts/start_app.sh
```

The launcher creates a transient `neuron-basis-lab.service` and is idempotent. It does not install a boot-time service. It prints the comparison-view URL, <http://localhost:8765/?mode=compare>.

Inspect the service:

```bash
systemctl --user status neuron-basis-lab.service
systemctl --user show neuron-basis-lab.service -p WorkingDirectory -p ExecStart
journalctl --user -u neuron-basis-lab.service -n 50 --no-pager
```

If it already exists, confirm it points to the intended checkout. Do not run a second foreground server on the same port. Stop the service when it is part of your current task:

```bash
systemctl --user stop neuron-basis-lab.service
```

Use foreground launch when user systemd is unavailable. Do not terminate unrelated services or processes.

### Inspect readiness without requesting analysis

```bash
curl --fail --silent --show-error http://127.0.0.1:8765/api/status
```

On a fresh server, `loaded: false` is normal; `cuda: true` indicates CUDA availability. This endpoint does not load the model. Read `analysis_id` and `loaded` to distinguish server readiness from an already completed analysis.

Restarting the server clears live model/analysis state. Saved JSON does not automatically restore the in-memory analysis. Avoid `--reload` during state-dependent verification. Existing scripts use port 8765.

## 5. Run GPU API checks — only within authorized live-test scope

Start the server first. Run checks sequentially: they share the same current analysis and graph. Ensure the model, catalog, and any required lens data are available.

Basic intervention smoke test:

```bash
uv run python scripts/smoke_gpu.py
```

This creates the default Japan → Tokyo analysis, exercises ablation, suppression, amplification, positive/negative steering and a different injection layer, checks no-op controls and hook restoration, and checks catalog availability. It writes `results/ui/smoke-verification.json`.

Optional checks, selected for the changed feature:

| Script | Prerequisites and coverage | Main record |
|---|---|---|
| `scripts/check_graph_gpu.py` | Creates an analysis; checks graph ordering, zeroed activation, stable node identities, agreement with ordinary ablation, restoration, and pinning | `results/ui/graph-gpu-verification.json` |
| `scripts/verify_compare_gpu.py` | Needs J-Lens; creates Japan/France comparisons; checks identical inputs, alignment gaps, separate targets, final-layer checks, and preservation of single-input state | `results/ui/compare-gpu-verification.json` |
| `scripts/verify_multi_ablation_gpu.py` | Needs an existing default five-token Japan analysis and a built graph; checks exact multi-node edits, repeated effects, invalid selections, and restoration | `results/ui/multi-ablation-gpu-verification.json` |

These scripts run actual forward/gradient calculations and may perform interventions. They are not substitutes for the model-free CPU tests.

Some historical scripts, including `check_graph_gpu.py`, `check_graph_settings.py`, and `verify_jlens_gpu.py`, read optional input overrides from `/tmp/neuron-graph-current.json` or `/tmp/neuron-lab-current.json`. Inspect existing overrides before using fixture-specific assertions; do not overwrite someone else's saved state. Several checks hard-code demo tokens, neuron IDs, or probabilities, so an arbitrary prompt or weight revision is not interchangeable with the expected demo.

Direct J-Lens reference comparison is a separate optional GPU check:

```bash
uv run python scripts/verify_jlens_gpu.py --reference-path /tmp/neuron-basis-jlens-reference
```

It also needs an existing checkout of the reference implementation at the exact `REFERENCE_COMMIT` recorded in `neuron_basis/jlens.py`. This script loads its own model and writes lens provenance as well as a result record. Do not invoke it just to check whether the server is alive.

## 6. Run browser checks — these are live integration checks

Install Chromium in advance, if absent:

```bash
uv run python -m playwright install chromium
```

Installation can download browser files and is separate from running a model. Browser scripts below connect to the real server; they do not mock the model. Several also perform interventions.

For the basic single-input flow, prepare the server-side analysis before launching the browser check:

```bash
uv run python scripts/smoke_gpu.py
uv run python scripts/check_ui.py
```

If the smoke test has already passed in the same server session and the default analysis is still current, do not repeat it solely for setup. `check_ui.py` waits for an existing analysis instead of clicking Analyze on a fresh server. It exercises ranking, scaling, steering, stale-input protection, page-error checks, and mobile overflow. Outputs include `results/ui/browser-verification.json`, `desktop.png`, and `mobile.png`.

For two-input comparison, prepare the expected demo pair:

```bash
uv run python scripts/verify_compare_gpu.py
uv run python scripts/check_compare_ui.py
```

This requires J-Lens. The browser script expects the Japan/Tokyo and France/Paris demo from the first command. Output is `results/ui/compare-browser-verification.json` plus screenshots.

Additional browser checks:

| Feature | Script | State and dependency notes |
|---|---|---|
| Graph selection and before/after/delta views | `scripts/check_graph_ui.py` | Existing default analysis/graph; hard-coded node and probability expectations; performs ablation |
| Exact multi-node selection | `scripts/check_multi_selection_ui.py` | Existing default graph containing the expected demo nodes; performs multiple ablations |
| Return to baseline and reload | `scripts/check_ablation_reset_ui.py` | Existing analysis/graph; tests intervention, selection clearing, reset, and queued reset |
| Neuron directions and residual grid | `scripts/check_jlens_ui.py` | Requires J-Lens; starts the default analysis if none exists; expects five prompt tokens and recorded readouts |
| Graph-local lens previews | `scripts/check_graph_jlens_ui.py` | Requires J-Lens; starts analysis if needed; checks readouts, selection, and preview layout |
| Comparison settings | `scripts/check_compare_settings_ui.py` | Existing default comparison; performs graph rebuilds |
| Count-based comparison selection | `scripts/check_compare_count_ui.py` | Existing default comparison; checks counts, cutoff readouts, export/reload, and layout |

Read a script's state assumptions before running it. A successful backend setup does not necessarily produce every graph configuration expected by an optional browser script. Use the [feature-specific verification sections](local-lab-guide.md) and inspect the required node set. Do not treat this table as a guaranteed order for running every historical script, and do not relax hard-coded expectations to manufacture a pass.

These commands were reviewed from source for this guide. GPU and browser execution was not performed for this documentation task.

## 7. Diagnose and report results

| Symptom | First check |
|---|---|
| Connection refused | Confirm the server is running on 127.0.0.1:8765 and inspect its logs |
| CUDA unavailable | Check the host/WSL driver and execution permissions; CPU unit tests remain separate |
| Missing weights or fit | Confirm local prerequisites from the reproduction guide; do not silently substitute another model |
| Browser waits for ranking/graph forever | Check whether the current server has an in-memory analysis and whether the script initializes one |
| Missing comparison state | Prepare the documented demo pair in the same server session |
| Unexpected token IDs, neuron IDs, or probabilities | Compare loaded revision, prompt, leading target space, graph settings, and optional temporary overrides |
| Missing Chromium | Install the Playwright browser for the same environment running the script |
| Catalog error | Inspect the pinned cache/provenance and whether network retrieval is permitted |
| Port already in use | Inspect the existing service/checkout; do not start duplicate workers |

Report exact commands, exit status, relevant output paths, and any unmet prerequisites. Separate CPU, GPU, and browser results. A CPU pass is not evidence of a GPU or browser pass. Mark unexecuted checks as not run, and describe any source-only review as such. Restore state only within the test scope and stop services you started when appropriate.

For documentation changes, also run:

```bash
uv run python scripts/check_publication.py
```

This checks the explicit distribution list, file types/sizes, known credential patterns, personal absolute paths, and local Markdown links, then refreshes `docs/publication-file-list.csv` and `docs/publication-checks.json`. Include those metadata changes in a documentation commit when needed.

Preserve the current repository visibility unless explicitly instructed otherwise, and stage only files belonging to the requested change. Historical local files may be untracked intentionally.
