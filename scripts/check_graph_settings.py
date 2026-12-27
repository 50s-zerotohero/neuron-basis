"""Verify global importance thresholds, variable counts and measured ablation."""
import json
from pathlib import Path
import httpx
with httpx.Client(base_url='http://127.0.0.1:8765',timeout=240) as c:
    f=Path('/tmp/neuron-lab-current.json');old=json.loads(f.read_text()) if f.exists() else dict(prompt='The capital of Japan is',target=' Tokyo')
    r=c.post('/api/analyze',json={k:old[k] for k in ['prompt','target']});r.raise_for_status();a=r.json()
    samples=[]
    for threshold in [.25,.1,.02]:
        r=c.post('/api/graph',json=dict(analysis_id=a['id'],layers=list(range(36)),min_importance=threshold,max_nodes=128));r.raise_for_status();g=r.json()
        stats=g['selection_stats'];nodes=g['baseline']['nodes']
        assert len(nodes)==min(stats['eligible_count'],128)
        assert all(n['importance_ratio']+1e-7>=threshold for n in nodes)
        assert len({n['layer'] for n in nodes})<36
        samples.append(dict(threshold=threshold,displayed=len(nodes),eligible=stats['eligible_count'],layers={str(l):sum(n['layer']==l for n in nodes) for l in sorted({n['layer'] for n in nodes})}))
        print(samples[-1],flush=True)
    assert samples[0]['eligible']<samples[1]['eligible']<samples[2]['eligible']
    r=c.post('/api/graph',json=dict(analysis_id=a['id'],min_importance=0,max_nodes=1));r.raise_for_status();assert len(r.json()['baseline']['nodes'])==1
    r=c.post('/api/graph',json=dict(analysis_id=a['id'],min_importance=.25,max_nodes=1,layer=8,neuron=1,position=0));r.raise_for_status();assert r.json()['baseline']['nodes'][0]['id']=='L8:n1:p0'
    r=c.post('/api/graph',json=dict(analysis_id=a['id'],min_importance=.1,max_nodes=64));r.raise_for_status();g=r.json()
    n=next(n for n in g['baseline']['nodes'] if n['layer']==35 and n['neuron']==5526 and n['position']==4)
    r=c.post('/api/graph/ablate',json=dict(analysis_id=a['id'],graph_id=g['id'],layer=35,neuron=5526,positions=[4]));r.raise_for_status();after=r.json()['comparison']
    edited=next(x for x in after['after']['nodes'] if x['id']==n['id'])
    assert edited['activation']==0 and edited['importance_band']=='tiny'
    assert after['intervention']['hook_restored']
    Path('results/ui/importance-gpu.json').write_text(json.dumps(dict(samples=samples,probability_after=after['after']['prediction']['probability']),indent=2))
    print('PASS: variable global importance selection, caps, pinning, ablation and restoration',flush=True)
