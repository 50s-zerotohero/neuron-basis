# Instructions for coding agents

Read the [shared agent guide](docs/AGENT_GUIDE.md) before starting the UI or choosing tests. It is the common procedure for Codex and Claude Code, covering setup, CPU checks, server lifecycle, GPU API checks, browser prerequisites, and reporting.

- Run commands from the repository root and use the existing `uv.lock`.
- For documentation or publication preparation, use model-free checks. Documenting a GPU/browser procedure does not authorize executing it. Follow the user's current scope; existing authorization for live testing does not need to be requested again.
- Preserve fixed research inputs and results. Keep new outputs separate, and do not stage weights, tensors, caches, or UI output files.
- Keep repository documentation in English. Retain original Japanese source artifacts and quoted UI labels unless their translation is requested.
- Preserve the current repository visibility unless the user explicitly authorizes a change.
- Report which checks actually ran. Distinguish CPU, GPU, and browser passes from source review and skipped checks.
