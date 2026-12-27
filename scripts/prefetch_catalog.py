"""Prefetch every Qwen3-4B Neuron Lens MLP catalog layer."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuron_basis.catalog import get_neuron, REVISION


def prefetch(layer):
    result=get_neuron(layer,0,revision=REVISION)
    if result['errors']:
        raise RuntimeError(f'L{layer}: {result["errors"]}')
    missing=[kind for kind in ('labels','reads','acts') if len(result['evidence'].get(kind,[]))!=2]
    if missing:
        raise RuntimeError(f'L{layer}: expected both neuron directions in {missing}')
    return layer


started=time.monotonic();done=[];failures=[]
print(f'Neuron Lens Qwen3-4B: all 36 layers · pinned {REVISION} · four layer workers',flush=True)
with ThreadPoolExecutor(max_workers=4) as pool:
    futures={pool.submit(prefetch,layer):layer for layer in range(36)}
    for future in as_completed(futures):
        layer=futures[future]
        try:
            future.result();done.append(layer)
            print(f'cached L{layer:02d} · {len(done)}/36 · {time.monotonic()-started:.1f}s',flush=True)
        except Exception as error:
            failures.append((layer,str(error)))
            print(f'FAILED L{layer:02d}: {error}',flush=True)
if failures:
    raise RuntimeError(f'{len(failures)} layers failed; rerun to resume from cached files: {failures}')
from neuron_basis.catalog import CACHE
root=CACHE/REVISION
manifest={'model':'Qwen/Qwen3-4B','repository':'stdlogits/neuron-lens-qwen3',
          'revision':REVISION,'layers':list(range(36)),
          'retrieved_at':datetime.now(timezone.utc).isoformat(),'tables':{}}
for kind in ('labels','reads','acts'):
    manifest['tables'][kind]=[
        {'layer':layer,'size_bytes':(root/kind/f'L{layer:02d}.parquet').stat().st_size,
         'sha256':hashlib.sha256((root/kind/f'L{layer:02d}.parquet').read_bytes()).hexdigest()}
        for layer in range(36)]
(root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
print(f'COMPLETE: all {len(done)} layers · {time.monotonic()-started:.1f}s',flush=True)
