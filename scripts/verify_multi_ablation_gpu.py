"""Verify exact joint ablation across layers/positions against the running app."""
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request,urlopen

BASE='http://127.0.0.1:8765'
def api(path,body=None):
    data=None if body is None else json.dumps(body).encode()
    with urlopen(Request(BASE+path,data=data,headers={'Content-Type':'application/json'}),timeout=600) as r:return json.load(r)

a=api('/api/analysis');assert a
latest=api('/api/graph?analysis_id='+a['id'])
settings=latest['graph']['settings']
targets=[dict(layer=8,neuron=5808,position=1),dict(layer=8,neuron=5867,position=3),dict(layer=35,neuron=5526,position=4)]
result=api('/api/graph/ablate-nodes',dict(analysis_id=a['id'],graph_id=latest['graph']['id'],nodes=targets))
record=result['comparison']['intervention'];graph=result['graph'];after=result['comparison']['after']
assert record['scope']=='exact_nodes' and record['node_count']==3 and record['source_layer'] is None
assert record['nodes']==sorted(targets,key=lambda n:(n['layer'],n['position'],n['neuron']))
assert record['hook_restored'] and abs(record['restored_log_probability']-a['baseline']['log_probability'])<.02
ids=[n['id'] for n in graph['baseline']['nodes']]
assert [n['id'] for n in after['nodes']]==ids
clamped=[]
for target in targets:
    node=next(n for n in after['nodes'] if all(n[k]==v for k,v in target.items()))
    assert node['activation']==0 and node['contribution']==0
    clamped.append(node['id'])
again=api('/api/graph/ablate-nodes',dict(analysis_id=a['id'],graph_id=graph['id'],nodes=targets))
assert abs(again['comparison']['intervention']['after']['log_probability']-record['after']['log_probability'])<.02
saved=api('/api/export/'+a['id'])
assert any(r.get('nodes')==record['nodes'] for r in saved['interventions'])
for invalid,expected_status in [([],422),([targets[0],targets[0]],400),([{**targets[0],'position':a['tokens'][-1]['index']+1}],400)]:
    try:api('/api/graph/ablate-nodes',dict(analysis_id=a['id'],graph_id=graph['id'],nodes=invalid))
    except HTTPError as exc:assert exc.code==expected_status
    else:raise AssertionError('invalid exact-node selection was accepted')
api('/api/graph',dict(analysis_id=a['id'],**settings))
verification=dict(analysis_id=a['id'],targets=targets,zeroed=clamped,same_layout=True,
    repeated_joint_effect=True,hooks_restored=True,baseline_probability=a['baseline']['probability'],
    joint_probability=record['after']['probability'],delta_log_probability=record['delta_log_probability'],
    validation=True,export=True)
Path('results/ui/multi-ablation-gpu-verification.json').write_text(json.dumps(verification,ensure_ascii=False,indent=2))
print(json.dumps(verification,ensure_ascii=False),flush=True)
