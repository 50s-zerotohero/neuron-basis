#!/usr/bin/env bash
# Keep the local server outside an editor/tool command's process lifetime.
set -euo pipefail

app_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
app_unit=neuron-basis-lab.service

if ! systemctl --user is-active --quiet "$app_unit"; then
    load_state="$(systemctl --user show "$app_unit" --property=LoadState --value)"
    if [[ "$load_state" == not-found ]]; then
        systemd-run --user --unit="$app_unit" \
            --description="Neuron Basis local GPU app" --service-type=exec \
            --property="WorkingDirectory=$app_root" \
            --property=Restart=on-failure --property=RestartSec=3s \
            --setenv=PYTHONUNBUFFERED=1 \
            "$app_root/.venv/bin/python" -m uvicorn neuron_basis.api:app \
            --host 127.0.0.1 --port 8765 --no-access-log
    else
        systemctl --user reset-failed "$app_unit"
        systemctl --user start "$app_unit"
    fi
fi

printf '%s\n' 'http://localhost:8765/?mode=compare'
