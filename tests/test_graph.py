from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from neuron_basis.engine import Engine, Analysis
from neuron_basis.graph import GraphService, candidate_nodes, node_id


@pytest.fixture
def tiny():
    torch.manual_seed(17)
    config=Qwen3Config(vocab_size=30,hidden_size=16,intermediate_size=24,num_hidden_layers=3,
                       num_attention_heads=2,num_key_value_heads=1,head_dim=8,attention_dropout=0)
    config._attn_implementation='eager'
    model=Qwen3ForCausalLM(config).eval().requires_grad_(False)
    e=Engine(); e.model=model; e.layers=model.model.layers
    e.tokenizer=SimpleNamespace(decode=lambda ids:str(ids[0]))
    a=Analysis('tiny','p','t',torch.tensor([[1,4,7]]),[3],3,None,None,{})
    return e,a,GraphService(e)


def test_edges_match_finite_difference_and_no_future_token_edges(tiny):
    e,a,g=tiny
    nodes=[dict(id=node_id(l,n,p),layer=l,neuron=n,position=p) for l,n,p in [(0,2,1),(2,3,2)]]
    before=g.measure(a,nodes)
    edge=next(x for x in before['edges'] if x['kind']=='neuron')
    eps=.01
    changed=g.measure(a,nodes,dict(layer=0,neurons=[2],positions=[1],factor=1+eps))
    finite=(changed['nodes'][1]['activation']-before['nodes'][1]['activation'])/eps
    assert edge['activation_effect']==pytest.approx(finite,abs=2e-6,rel=.06)
    assert edge['score']==pytest.approx(edge['activation_effect']*before['nodes'][1]['gradient'])
    assert all(not block.mlp.down_proj._forward_pre_hooks for block in e.layers)
    # Earlier destination must not receive a future-token source edge.
    reversed_positions=[{**nodes[0],'position':2,'id':node_id(0,2,2)},
                        {**nodes[1],'position':0,'id':node_id(2,3,0)}]
    result=g.measure(a,reversed_positions)
    assert not [x for x in result['edges'] if x['kind']=='neuron']


def test_ablation_captures_zero_and_keeps_node_identities(tiny):
    e,a,g=tiny
    nodes=[dict(id=node_id(l,n,p),layer=l,neuron=n,position=p) for l,n,p in [(0,2,1),(2,3,2)]]
    before=g.measure(a,nodes)
    # Comparison reuses the measured, annotated node definitions from baseline.
    after=g.measure(a,before['nodes'],dict(layer=0,neurons=[2],positions=[1]))
    assert after['nodes'][0]['activation']==0
    assert after['nodes'][0]['contribution']==0
    assert before['nodes'][0]['activation']!=0
    assert [n['id'] for n in after['nodes']]==[n['id'] for n in before['nodes']]
    again=g.measure(a,nodes)
    assert again['prediction']==before['prediction']
    assert again['nodes']==before['nodes']



def test_latest_view_and_invalidation_respect_intervention_order(tiny):
    e,a,g=tiny; e.analysis=a
    g.graphs={'first':dict(id='first',analysis_id=a.id),
              'second':dict(id='second',analysis_id=a.id)}
    g.active_graphs[a.id]='first'
    comparison=dict(analysis_id=a.id,intervention=dict(created_at=10))
    g.latest_comparisons['first']=comparison
    assert g.latest(a.id)['graph']['id']=='first'
    g.invalidate_comparisons(a.id,9)
    assert g.latest(a.id)['comparison']==comparison
    g.invalidate_comparisons(a.id,11)
    assert g.latest(a.id)['comparison'] is None


def importance_fixture():
    acts=torch.tensor([[[10.,1.,.1,0.]],[[6.,3.,.3,0.]],[[.001,0.,0.,0.]]])
    return SimpleNamespace(activations=acts,gradients=torch.ones_like(acts),prompt_length=1)


def test_global_importance_has_variable_counts_and_no_layer_quota():
    a=importance_fixture()
    nodes=candidate_nodes(a,min_importance=.25,max_nodes=64)
    assert len(nodes)==3
    assert sum(n['layer']==0 for n in nodes)==1
    assert sum(n['layer']==1 for n in nodes)==2
    assert not any(n['layer']==2 for n in nodes)
    assert len(candidate_nodes(a,min_importance=.1))==4
    assert len(candidate_nodes(a,min_importance=.02))==5
    assert len(candidate_nodes(a,min_importance=0))==7
    assert len(candidate_nodes(a,min_importance=0,max_nodes=1))==1


def test_pinning_and_zero_scores_respect_global_cap():
    a=importance_fixture()
    nodes=candidate_nodes(a,(2,0,0),min_importance=.25,max_nodes=2)
    assert len(nodes)==2
    assert any(n['id']=='L2:n0:p0' and n['pinned'] for n in nodes)
    a.gradients.zero_()
    assert candidate_nodes(a)==[]
    assert len(candidate_nodes(a,(2,0,0)))==1


def test_importance_statistics_and_bands():
    from neuron_basis.graph import select_importance_nodes, importance_band
    a=importance_fixture()
    nodes,stats=select_importance_nodes(a,min_importance=.1,max_nodes=2)
    assert len(nodes)==2
    assert stats['reference_max']==10
    assert stats['eligible_count']==4
    assert stats['truncated_count']==2
    assert stats['bands']==dict(high=3,medium=1,low=1,tiny=2)
    assert importance_band(.25)=='high'
    assert importance_band(.1)=='medium'
    assert importance_band(.02)=='low'
    assert importance_band(.001)=='tiny'


@pytest.mark.parametrize('kwargs',[
    dict(layers=[]),dict(layers=[36]),dict(layers=[-1]),
    dict(min_importance=-.1),dict(min_importance=1.1),dict(max_nodes=0),dict(max_nodes=129)
])
def test_invalid_display_settings_are_explicit_errors(kwargs):
    a=SimpleNamespace(activations=torch.ones(36,2,10),gradients=torch.ones(36,2,10),prompt_length=2)
    with pytest.raises(ValueError): candidate_nodes(a,**kwargs)


def test_exact_pair_edit_does_not_zero_cross_combinations():
    from neuron_basis.engine import edit_activation_pairs
    original=torch.arange(1.,13.).reshape(1,3,4)
    changed=edit_activation_pairs(original,[(0,1),(2,3)])
    assert changed[0,0,1]==0 and changed[0,2,3]==0
    assert changed[0,0,3]==original[0,0,3]
    assert changed[0,2,1]==original[0,2,1]
    assert int((changed!=original).sum())==2


def test_multilayer_joint_edit_is_exact_and_hooks_restore(tiny):
    e,a,g=tiny
    triples=[(0,2,1),(0,3,2),(2,5,2),(0,3,1),(0,2,2)]
    nodes=[dict(id=node_id(l,n,p),layer=l,neuron=n,position=p) for l,n,p in triples]
    before=g.measure(a,nodes)
    targets=[{k:n[k] for k in ('layer','neuron','position')} for n in nodes[:3]]
    after=g.measure(a,nodes,dict(nodes=targets))
    assert all(n['activation']==0 for n in after['nodes'][:3])
    assert [n['activation'] for n in after['nodes'][3:]]==[n['activation'] for n in before['nodes'][3:]]
    assert all(not block.mlp.down_proj._forward_pre_hooks for block in e.layers)
    again=g.measure(a,nodes)
    assert again['prediction']==before['prediction'] and again['nodes']==before['nodes']


def prime_tiny_analysis(e,a,tmp_path,monkeypatch):
    import neuron_basis.graph as graph_module
    from neuron_basis.engine import managed_hooks
    captured={}
    with torch.enable_grad(),managed_hooks() as hooks:
        for l,block in enumerate(e.layers):
            hooks.append(block.mlp.down_proj.register_forward_pre_hook(lambda m,args,l=l:captured.__setitem__(l,args[0])))
        embeds=e.model.get_input_embeddings()(a.ids).detach().requires_grad_(True)
        output=e.model(inputs_embeds=embeds,use_cache=False)
        grads=torch.autograd.grad(e.score(output.logits,a),[captured[l] for l in range(len(e.layers))])
        a.activations=torch.stack([captured[l].detach()[0] for l in range(len(e.layers))])
        a.gradients=torch.stack([v.detach()[0] for v in grads])
        a.summary={'baseline':e.prediction(output.logits.detach(),a)}
    e.analysis=a
    monkeypatch.setattr(graph_module,'ROOT',tmp_path)
    (tmp_path/'results/ui'/a.id).mkdir(parents=True)


def test_joint_ablation_records_exact_targets_and_preserves_layout(tiny,tmp_path,monkeypatch):
    e,a,g=tiny;prime_tiny_analysis(e,a,tmp_path,monkeypatch)
    pins=[(0,2,1),(0,3,2),(2,5,2)]
    graph=g.build(a.id,pinned=pins,layers=[0,2],min_importance=0,max_nodes=6)
    targets=[dict(layer=l,neuron=n,position=p) for l,n,p in pins]
    result=g.ablate_nodes(a.id,graph['id'],targets)
    record=result['comparison']['intervention'];after=result['comparison']['after']
    assert record['scope']=='exact_nodes' and record['node_count']==3
    assert record['source_layer'] is None and record['hook_restored']
    assert {tuple(n[k] for k in ('layer','neuron','position')) for n in record['nodes']}==set(pins)
    assert [n['id'] for n in after['nodes']]==[n['id'] for n in graph['baseline']['nodes']]
    assert all(n['activation']==0 for n in after['nodes'] if (n['layer'],n['neuron'],n['position']) in pins)
    estimate=-sum(float(a.activations[l,p,n]*a.gradients[l,p,n]) for l,n,p in pins)
    assert record['estimated_delta_log_probability']==pytest.approx(estimate)
    assert record['restored_log_probability']==pytest.approx(a.summary['baseline']['log_probability'])
    assert all(not block.mlp.down_proj._forward_pre_hooks for block in e.layers)


def test_restore_clears_display_but_keeps_graph_and_history(tiny,tmp_path,monkeypatch):
    from fastapi.testclient import TestClient
    from neuron_basis import api
    import neuron_basis.engine as engine_module
    e,a,g=tiny;prime_tiny_analysis(e,a,tmp_path,monkeypatch)
    monkeypatch.setattr(engine_module,'ROOT',tmp_path)
    monkeypatch.setattr(api,'ROOT',tmp_path)
    monkeypatch.setattr(api,'engine',e);monkeypatch.setattr(api,'graphs',g)
    graph=g.build(a.id,layers=[0,2],max_nodes=4)
    # All displayed nodes, including nodes from different layers, are ablated.
    targets=[{k:n[k] for k in ('layer','neuron','position')} for n in graph['baseline']['nodes']]
    result=g.ablate_nodes(a.id,graph['id'],targets)
    assert all(n['activation']==0 for n in result['comparison']['after']['nodes'])
    original=graph['baseline']['nodes'].copy()
    with TestClient(api.app) as client:
        response=client.post('/api/interventions/reset',json=dict(analysis_id=a.id))
        assert response.status_code==200
        reset=response.json()
        assert reset['hook_restored']
        assert reset['prediction']['log_probability']==pytest.approx(a.summary['baseline']['log_probability'])
        latest=client.get('/api/graph',params=dict(analysis_id=a.id)).json()
        assert latest['comparison'] is None and latest['graph']['id']==graph['id']
        assert latest['graph']['baseline']['nodes']==original
        saved=client.get('/api/export/'+a.id).json()
        assert saved['intervention_reset_at']==reset['reset_at']
        assert [r['id'] for r in saved['interventions']]==[result['comparison']['id']]
        assert saved['interventions'][0]['created_at']<reset['reset_at']
        assert client.post('/api/interventions/reset',json=dict(analysis_id='missing')).status_code==400
    assert all(not block.mlp.down_proj._forward_pre_hooks for block in e.layers)
    again=g.ablate_nodes(a.id,graph['id'],targets)
    assert again['comparison']['intervention']['created_at']>a.intervention_reset_at
    assert again['comparison']['after']['prediction']==result['comparison']['after']['prediction']


def test_restore_does_not_clear_result_if_baseline_verification_fails(tiny,tmp_path,monkeypatch):
    import neuron_basis.engine as engine_module
    e,a,g=tiny;prime_tiny_analysis(e,a,tmp_path,monkeypatch)
    monkeypatch.setattr(engine_module,'ROOT',tmp_path)
    graph=g.build(a.id,layers=[0],max_nodes=1)
    nodes=[{k:n[k] for k in ('layer','neuron','position')} for n in graph['baseline']['nodes']]
    comparison=g.ablate_nodes(a.id,graph['id'],nodes)['comparison']
    monkeypatch.setattr(e,'prediction',lambda *_:dict(log_probability=a.summary['baseline']['log_probability']-1))
    with pytest.raises(RuntimeError,match='通常時の予測'):
        e.reset_interventions(a.id)
    assert a.intervention_reset_at==0
    assert g.latest(a.id)['comparison']==comparison
    assert not (tmp_path/'results/ui'/a.id/'view-state.json').exists()


def test_missing_joint_targets_are_pinned_with_budget_expansion(tiny,tmp_path,monkeypatch):
    e,a,g=tiny;prime_tiny_analysis(e,a,tmp_path,monkeypatch)
    graph=g.build(a.id,layers=[0],max_nodes=1)
    targets=[dict(layer=0,neuron=2,position=1),dict(layer=2,neuron=3,position=2)]
    result=g.ablate_nodes(a.id,graph['id'],targets)
    assert result['graph']['settings']['layers']==[0,2]
    assert result['graph']['settings']['max_nodes']==2
    assert len(result['graph']['baseline']['nodes'])==2
    assert all(n['pinned'] for n in result['graph']['baseline']['nodes'])
    assert all(n['activation']==0 for n in result['comparison']['after']['nodes'])


def test_exact_target_validation_rejects_empty_duplicate_and_out_of_bounds():
    from neuron_basis.graph import validate_node_targets
    from neuron_basis.api import GraphBatchAblationRequest
    from pydantic import ValidationError
    a=SimpleNamespace(activations=torch.zeros(2,3,4),prompt_length=3)
    valid=dict(layer=1,neuron=2,position=2)
    for bad in [[],[valid,valid],[{**valid,'layer':2}],[{**valid,'position':3}],[{**valid,'neuron':4}]]:
        with pytest.raises(ValueError):validate_node_targets(a,bad)
    assert len(validate_node_targets(a,[valid,{**valid,'position':1}]))==2
    with pytest.raises(ValidationError):GraphBatchAblationRequest(analysis_id='a',graph_id='g',nodes=[])
    with pytest.raises(ValidationError):GraphBatchAblationRequest(analysis_id='a',graph_id='g',nodes=[valid]*129)
