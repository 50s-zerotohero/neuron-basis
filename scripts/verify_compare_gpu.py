"""Functional GPU validation via the local app; restores the requested demo pair."""
import json
from pathlib import Path
from urllib.request import Request,urlopen

BASE='http://127.0.0.1:8765'
def api(path,body=None):
    data=None if body is None else json.dumps(body).encode()
    with urlopen(Request(BASE+path,data=data,headers={'Content-Type':'application/json'}),timeout=600) as response:
        return json.load(response)

def pair(**kwargs):
    return api('/api/compare',dict(prompt_a='The capital of Japan is',prompt_b='The capital of France is',target_a=' Tokyo',target_b=' Paris',max_nodes=32,**kwargs))

original=api('/api/analyze',dict(prompt='The capital of Japan is',target=' Tokyo'))
demo=pair()
assert api('/api/analysis')['id']==original['id']
assert not demo['same_target']
assert demo['a']['target']==' Tokyo' and demo['b']['target']==' Paris'
assert [n['id'] for n in demo['graph']['a']['nodes']]==[n['id'] for n in demo['graph']['b']['nodes']]
assert demo['a']['baseline']['top_tokens'][0]['text']==' Tokyo'
assert demo['b']['baseline']['top_tokens'][0]['text']==' Paris'
assert all(demo['final_layer_checks'][s]['passed'] for s in ('a','b'))
for l,n in [(8,5808),(14,240),(27,2334),(35,5526)]:
    detail=api(f"/api/compare/neuron?comparison_id={demo['id']}&layer={l}&neuron={n}&column=4")
    assert all(r['a']['activation']==r['b']['activation'] for r in detail['series'][:3])
final=api(f"/api/compare/cell?comparison_id={demo['id']}&layer=35&column=4")
for s in ('a','b'):
    value=next(t for t in final['watched'][s] if t['id']==demo[s]['target_tokens'][0]['id'])['probability']
    assert abs(value-demo[s]['baseline']['first_token_probability'])<2e-5
assert final['js_divergence']>0
print('PASS: Japan/France, common-prefix activations, shared nodes, both final-layer probabilities, preserved single-input state',flush=True)

same=api('/api/compare',dict(prompt_a='The capital of Japan is',prompt_b='The capital of Japan is',target_a=' Tokyo',target_b=' Tokyo',max_nodes=8))
assert same['graph']['a']['nodes']==same['graph']['b']['nodes']
assert same['graph']['a']['edges']==same['graph']['b']['edges']
cell=api(f"/api/compare/cell?comparison_id={same['id']}&layer=17&column=4")
assert abs(cell['js_divergence'])<1e-7
assert all(abs(t['delta'])<1e-7 for t in cell['tokens'])
assert max(c['distance'] or 0 for row in same['residuals'] for c in row)<1e-6
print('PASS: identical inputs have identical graph, zero vocabulary delta and zero JS',flush=True)

uneven=api('/api/compare',dict(prompt_a='The capital of Japan is',prompt_b='The famous capital of France is',target_a=' Tokyo',target_b=' Tokyo',max_nodes=8))
gap=next(c for c in uneven['alignment'] if c['a'] is None or c['b'] is None)
for side in ('a','b'):
    # Canonical graph columns must still measure the actual source-token position.
    for node in uneven['graph'][side]['nodes']:
        actual=uneven['alignment'][node['position']][side]
        detail=api(f"/api/neuron?analysis_id={uneven[side]['id']}&layer={node['layer']}&neuron={node['neuron']}")
        assert node['source_position']==actual
        assert node['activation']==detail['activations'][actual]
assert all(row[gap['column']]['distance'] is None for row in uneven['residuals'])
missing=api(f"/api/compare/cell?comparison_id={uneven['id']}&layer=8&column={gap['column']}")
assert missing['js_divergence'] is None
absent='a' if gap['a'] is None else 'b'
assert missing[absent] is None and all(t[absent] is None and t['delta'] is None for t in missing['tokens'])
assert not api(f"/api/compare/ranking?comparison_id={uneven['id']}&column={gap['column']}")['rows']
print('PASS: unequal lengths preserve null gaps and never invent zero-valued differences',flush=True)

separate=api('/api/compare',dict(prompt_a='The capital of Japan is',prompt_b='The capital of France is',target_a=' Tokyo',target_b=' Paris',max_nodes=8))
assert not separate['same_target']
assert all(separate['final_layer_checks'][s]['passed'] for s in ('a','b'))
print('PASS: separate continuation objectives are explicitly distinguished',flush=True)

demo=pair()
assert api('/api/analysis')['id']==original['id']
restored=api('/api/graph',dict(analysis_id=original['id'],max_nodes=4,layers=[8,35]))
assert abs(restored['baseline']['prediction']['log_probability']-original['baseline']['log_probability'])<.02
final=api(f"/api/compare/cell?comparison_id={demo['id']}&layer=35&column=4")
record=dict(comparison_id=demo['id'],single_input_preserved=True,common_prefix_equal=True,
    identical_input_zero_difference=True,unequal_length_null_gaps=True,separate_objectives=True,
    graph_nodes=len(demo['graph']['a']['nodes']),final_watch=final['watched'],js_divergence=final['js_divergence'],
    final_layer_checks=demo['final_layer_checks'])
Path('results/ui/compare-gpu-verification.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
print('PASS: demo restored; original single-input graph prediction unchanged',flush=True)
