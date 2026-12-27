"""GPU integration: influence graph, causal ordering, ablation, stable comparison."""
from pathlib import Path
import json
import httpx

with httpx.Client(base_url='http://127.0.0.1:8765',timeout=240) as c:
    current=json.loads(Path('/tmp/neuron-graph-current.json').read_text()) if Path('/tmp/neuron-graph-current.json').exists() else dict(prompt='The capital of Japan is',target=' Tokyo')
    response=c.post('/api/analyze',json={k:current[k] for k in ['prompt','target']});response.raise_for_status(); a=response.json()
    r=c.post('/api/graph',json={'analysis_id':a['id']});r.raise_for_status(); graph=r.json()
    nodes=graph['baseline']['nodes'];lookup={n['id']:n for n in nodes}
    print('graph',graph['id'],'nodes',len(nodes),'edges',len(graph['baseline']['edges']),'seconds',graph['elapsed_seconds'],flush=True)
    for edge in graph['baseline']['edges']:
        if edge['kind']=='neuron':
            assert lookup[edge['source']]['layer']<lookup[edge['target']]['layer']
            assert lookup[edge['source']]['position']<=lookup[edge['target']]['position']
    n=max(nodes,key=lambda x:x['contribution'])
    r=c.post('/api/graph/ablate',json=dict(analysis_id=a['id'],graph_id=graph['id'],layer=n['layer'],neuron=n['neuron'],positions=[n['position']]))
    r.raise_for_status(); comparison=r.json()['comparison']
    after=comparison['after'];edited=next(x for x in after['nodes'] if x['id']==n['id'])
    assert edited['activation']==0 and edited['contribution']==0
    assert [x['id'] for x in nodes]==[x['id'] for x in after['nodes']]
    assert comparison['intervention']['hook_restored']
    # The ordinary ablation endpoint must agree with graph ablation.
    r=c.post('/api/intervene',json=dict(analysis_id=a['id'],layer=n['layer'],neurons=[n['neuron']],positions=[n['position']],mode='ablate',strength=0));r.raise_for_status()
    assert abs(r.json()['after']['log_probability']-after['prediction']['log_probability'])<1e-5
    latest=c.get('/api/graph',params={'analysis_id':a['id']}).json()
    assert latest['comparison'] is None
    # An explicitly pinned neuron is added, not silently omitted.
    r=c.post('/api/graph',json=dict(analysis_id=a['id'],layer=8,neuron=1,position=0));r.raise_for_status();pinned=r.json()
    assert any(x['id']=='L8:n1:p0' for x in pinned['baseline']['nodes'])
    assert c.get('/api/graph',params={'analysis_id':a['id']}).json()['graph']['id']==pinned['id']
    record=dict(analysis_id=a['id'],graph_id=graph['id'],candidate=n,comparison=comparison,pinned_graph=pinned['id'])
    Path('results/ui/graph-gpu-verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    print('before',graph['baseline']['prediction']['probability'],'after',after['prediction']['probability'],flush=True)
    print('PASS: graph, node identities, zero activation, causal ordering, ordinary ablation agreement, restoration, pinning',flush=True)
