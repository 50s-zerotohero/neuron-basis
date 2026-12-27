from types import SimpleNamespace

import pytest
import torch

from neuron_basis.compare import align_tokens,select_pair_nodes,residual_distance,CompareService
from neuron_basis.engine import Engine


def tokens(ids):return [dict(index=i,id=t,text=str(t)) for i,t in enumerate(ids)]


def test_default_comparison_evaluates_tokyo_and_paris():
    from neuron_basis.api import CompareRequest
    request=CompareRequest()
    assert request.target_a==' Tokyo'
    assert request.target_b==' Paris'


def test_alignment_pairs_substitutions_and_preserves_missing_positions():
    aligned=align_tokens(tokens([1,2,3,4,5]),tokens([1,2,8,9,10,5]))
    assert [(c['a'],c['b']) for c in aligned]==[(0,0),(1,1),(2,2),(3,3),(None,4),(4,5)]
    assert aligned[2]['kind']=='replace'
    assert aligned[4]['kind']=='unmatched'
    assert [c['a'] for c in aligned if c['a'] is not None]==list(range(5))
    assert [c['b'] for c in aligned if c['b'] is not None]==list(range(6))


def test_pair_selection_unites_relative_candidates_with_shared_cap():
    def a(values):
        x=torch.tensor(values,dtype=torch.float32)[:,None,:]
        return SimpleNamespace(activations=x,gradients=torch.ones_like(x))
    left=a([[100.,30.,0.],[0.,0.,0.]])
    right=a([[0.,0.,1.],[.5,0.,0.]])
    alignment=[dict(column=0,a=0,b=0)]
    nodes,stats=select_pair_nodes(left,right,alignment,min_importance=.25,max_nodes=4)
    assert {(n['layer'],n['neuron']) for n in nodes}=={(0,0),(0,1),(0,2),(1,0)}
    assert stats['references']==dict(a=100.,b=1.)
    assert stats['eligible_count']==4
    capped,stats=select_pair_nodes(left,right,alignment,min_importance=.25,max_nodes=2)
    assert {(n['layer'],n['neuron']) for n in capped}=={(0,0),(0,2)}
    assert stats['truncated_count']==2


def test_unmatched_positions_excluded_from_graph_not_zero_filled():
    a=SimpleNamespace(activations=torch.tensor([[[1.,2.],[99.,99.]]]),gradients=torch.ones(1,2,2))
    b=SimpleNamespace(activations=torch.tensor([[[3.,4.]]]),gradients=torch.ones(1,1,2))
    alignment=[dict(column=0,a=0,b=0),dict(column=1,a=1,b=None)]
    nodes,stats=select_pair_nodes(a,b,alignment,min_importance=0)
    assert all(n['a_position']==n['b_position']==0 for n in nodes)
    assert stats['unmatched_columns']==1
    assert stats['references']==dict(a=2.,b=4.)


def test_residual_distance_identity_and_zero_vectors():
    x=torch.tensor([1.,2.,3.])
    assert residual_distance(x,x)==0
    assert residual_distance(x,-x)==pytest.approx(2)
    assert residual_distance(x,torch.zeros_like(x)) is None


def test_bounded_analysis_store_retains_active_single_input():
    e=Engine();active=SimpleNamespace(id='single');e.analysis=active;e.retain(active)
    for i in range(10):e.retain(SimpleNamespace(id=str(i)))
    assert len(e.analyses)==6
    assert e.require('single') is active
    assert e.require('9').id=='9'
    with pytest.raises(ValueError):e.require('0')


def test_ranking_keeps_unmatched_absent_and_does_not_depend_on_graph_cap():
    a=SimpleNamespace(activations=torch.tensor([[[1.,-2.,3.]]]),gradients=torch.ones(1,1,3))
    b=SimpleNamespace(activations=torch.tensor([[[1.,-5.,4.]]]),gradients=torch.ones(1,1,3))
    service=CompareService(Engine(),None,None)
    service.require=lambda _: (dict(alignment=[dict(a=0,b=0),dict(a=0,b=None)]),a,b)
    ranked=service.ranking('x',0)
    assert ranked['rows'][0]['neuron']==1
    assert ranked['rows'][0]['delta']['activation']==-3
    assert service.ranking('x',1)['rows']==[]
    unmatched=service.ranking('x',1,'activation')['rows'][0]
    assert unmatched['b'] is None and unmatched['delta'] is None


def test_count_mode_fills_budget_and_grows_by_importance_ignoring_manual_cutoff():
    def analysis(values):
        x=torch.tensor(values,dtype=torch.float32)[:,None,:]
        return SimpleNamespace(activations=x,gradients=torch.ones_like(x))
    a=analysis([[100.,30.,0.],[0.,0.,0.]])
    b=analysis([[0.,0.,1.],[.5,0.,0.]])
    alignment=[dict(column=0,a=0,b=0)]
    previous=set()
    for count,cutoff in [(1,1.),(2,1.),(3,.5),(4,.3)]:
        nodes,stats=select_pair_nodes(a,b,alignment,min_importance=.99,max_nodes=count,selection_mode='count')
        ids={n['id'] for n in nodes}
        assert len(nodes)==count and previous<=ids
        assert stats['effective_min_importance']==pytest.approx(cutoff)
        assert stats['min_importance']==.99  # Retained only for returning to manual mode.
        assert stats['available_count']==4 and stats['shortfall_count']==0
        previous=ids


def test_count_mode_resolves_ties_deterministically_without_exceeding_budget():
    a=SimpleNamespace(activations=torch.ones(1,2,4),gradients=torch.ones(1,2,4))
    alignment=[dict(column=p,a=p,b=p) for p in range(2)]
    first,stats=select_pair_nodes(a,a,alignment,max_nodes=3,selection_mode='count')
    second,_=select_pair_nodes(a,a,alignment,max_nodes=3,selection_mode='count')
    assert first==second
    assert [(n['position'],n['neuron']) for n in first]==[(0,0),(0,1),(0,2)]
    assert stats['effective_min_importance']==1
    assert stats['cutoff_tie_count']==8 and stats['cutoff_tie_omitted_count']==5


def test_count_mode_reports_shortfall_and_never_pads_with_zeros():
    x=torch.tensor([[[4.,0.,2.,0.]]])
    a=SimpleNamespace(activations=x,gradients=torch.ones_like(x))
    alignment=[dict(column=0,a=0,b=0)]
    nodes,stats=select_pair_nodes(a,a,alignment,max_nodes=8,selection_mode='count')
    assert [n['neuron'] for n in nodes]==[0,2]
    assert stats['shortfall_count']==6 and stats['available_count']==2
    x.zero_()
    nodes,stats=select_pair_nodes(a,a,alignment,max_nodes=8,selection_mode='count')
    assert nodes==[] and stats['effective_min_importance'] is None
    assert stats['shortfall_count']==8


def test_count_mode_restricts_layers_and_excludes_unmatched_positions():
    a=SimpleNamespace(activations=torch.tensor([[[1.,2.],[99.,99.]],[[4.,8.],[90.,90.]]]),gradients=torch.ones(2,2,2))
    b=SimpleNamespace(activations=torch.tensor([[[3.,4.]],[[5.,6.]]]),gradients=torch.ones(2,1,2))
    alignment=[dict(column=0,a=0,b=0),dict(column=1,a=1,b=None)]
    nodes,stats=select_pair_nodes(a,b,alignment,layers=[1],max_nodes=8,selection_mode='count')
    assert len(nodes)==2 and all(n['layer']==1 and n['position']==0 for n in nodes)
    assert stats['shortfall_count']==6


def test_invalid_selection_mode_is_rejected():
    from neuron_basis.api import CompareRequest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):CompareRequest(selection_mode='unknown')
    a=SimpleNamespace(activations=torch.ones(1,1,1),gradients=torch.ones(1,1,1))
    with pytest.raises(ValueError):select_pair_nodes(a,a,[dict(column=0,a=0,b=0)],selection_mode='unknown')
