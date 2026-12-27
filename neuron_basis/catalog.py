"""Pinned, projected Neuron Lens tables, plus optional live MCP evidence."""
from pathlib import Path
import hashlib
import json
import threading
from datetime import datetime, timezone

import httpx
from huggingface_hub import HfFileSystem
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT/'data/neuron_lens'
REPO = 'stdlogits/neuron-lens-qwen3'
REVISION = 'cb7aed652361fe603240f12de6110302879263d0'
LEGACY_REVISION = '6ec008d415a6922323cd124e3c82fb618cd8b377'
KINDS = ('labels','reads','acts')
LOCK = threading.Lock()
LAYER_LOCKS = {}


def revision_for_layer(layer):
    # Keep complete, reproducible older downloads usable offline. Never relabel
    # cached tables as a newer revision or combine revisions within one card.
    for revision in (REVISION,LEGACY_REVISION):
        if all((CACHE/revision/kind/f'L{layer:02d}.parquet').exists() for kind in KINDS):
            return revision
    return REVISION


def table(kind, layer, revision=REVISION):
    path = CACHE/revision/kind/f'L{layer:02d}.parquet'
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        fs = HfFileSystem()
        with fs.open(f'datasets/{REPO}@{revision}/qwen3-4b/mlp_neurons/{kind}/L{layer:02d}.parquet', 'rb', block_size=262144) as f:
            source = pq.ParquetFile(f)
            columns = {
                'reads':['layer','neuron','pole','write_R_str','write_S_str','read_R_str','read_S_str'],
                'labels':['layer','neuron','pole','fires','fires_conf','writes','writes_conf','labelled_on'],
                'acts':['layer','neuron','pole','act_top','rate','contexts','peak_tokens','next_tokens']
            }[kind]
            available = set(source.schema_arrow.names)
            result = source.read(columns=[c for c in columns if c in available], use_threads=False)
        tmp = path.with_suffix('.tmp')
        pq.write_table(result, tmp)
        tmp.replace(path)
        provenance = dict(repository=REPO, revision=revision, model='Qwen/Qwen3-4B',
                          source_path=f'qwen3-4b/mlp_neurons/{kind}/{path.name}',
                          retrieved_at=datetime.now(timezone.utc).isoformat(), columns=result.column_names,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(), license='CC BY 4.0')
        path.with_suffix('.provenance.json').write_text(json.dumps(provenance,indent=2))
    return pq.read_table(path, use_threads=False)


def get_neuron(layer, neuron, revision=None):
    if not 0 <= layer < 36 or not 0 <= neuron < 9728:
        raise ValueError('カタログの範囲外です。')
    if revision is None:
        revision=revision_for_layer(layer)
    if revision not in (REVISION,LEGACY_REVISION):
        raise ValueError('未登録のNeuron Lensデータ版です。')
    with LOCK:
        layer_lock=LAYER_LOCKS.setdefault((revision,layer),threading.Lock())
    with layer_lock:
        evidence, errors = {}, []
        for kind in KINDS:
            try:
                t = table(kind, layer, revision)
                evidence[kind] = t.filter(pc.equal(t['neuron'],neuron)).to_pylist()
                if kind == 'acts':
                    for row in evidence[kind]:
                        if isinstance(row.get('contexts'), str):
                            row['contexts'] = row['contexts'].split(' ‖ ')
            except Exception as exc:
                errors.append(f'{kind}: {type(exc).__name__}: {exc}')
        result = dict(model='qwen3-4b', layer=layer, neuron=neuron,
                      url=f'https://neuron-lens.com/qwen3-4b/L{layer}/mlp{neuron}',
                      dataset=f'https://huggingface.co/datasets/{REPO}/tree/{revision}',
                      revision=revision, license='CC BY 4.0',
                      attribution='Neuron Lens — a9lim and treetown, with Claude',
                      lens='R-lens / S-lens (external reference, not J-lens)',
                      model_revision_status='Catalog model ID/shape match; exact weight revision not supplied by these tables.',
                      evidence=evidence, errors=errors)
        if evidence:
            dest=CACHE/revision/'cards'/f'L{layer:02d}-{neuron}.json'
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(json.dumps(result,ensure_ascii=False,indent=2))
        return result
