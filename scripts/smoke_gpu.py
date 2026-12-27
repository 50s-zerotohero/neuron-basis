"""Exercise the live GPU API, including all intervention modes and no-op controls."""
import json
from pathlib import Path
import httpx

base='http://127.0.0.1:8765'
with httpx.Client(base_url=base,timeout=180) as client:
    r=client.post('/api/analyze',json={'prompt':'The capital of Japan is','target':' Tokyo'})
    r.raise_for_status(); a=r.json()
    pos=len(a['tokens'])-1
    r=client.get('/api/ranking',params={'analysis_id':a['id'],'position':pos})
    r.raise_for_status(); candidates=r.json(); n=candidates[0]
    tests=[]
    for mode,strength,destination in [('scale',1,None),('steer',0,None),('ablate',0,None),('scale',.5,None),('scale',2,None),('steer',1,None),('steer',-1,None),('steer',1,17)]:
        r=client.post('/api/intervene',json=dict(analysis_id=a['id'],layer=n['layer'],neurons=[n['neuron']],mode=mode,strength=strength,positions=[pos],destination=destination))
        r.raise_for_status(); x=r.json(); tests.append(x)
        assert x['hook_restored']
        if (mode=='scale' and strength==1) or (mode=='steer' and strength==0):
            assert abs(x['delta_log_probability'])<1e-6,x
        print(mode,strength,destination,'delta',x['delta_log_probability'],flush=True)
    r=client.get('/api/catalog',params={'layer':n['layer'],'neuron':n['neuron']})
    r.raise_for_status(); catalog=r.json()
    assert not catalog['errors'],catalog['errors']
    assert len(catalog['evidence']['labels'])==2
    record=dict(analysis=a,candidate=n,tests=tests,catalog=catalog)
    Path('results/ui/smoke-verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
    print('PASS: GPU interventions, restoration, no-op controls, Neuron Lens data',flush=True)
