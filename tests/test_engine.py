from contextlib import contextmanager
from types import SimpleNamespace
import pytest
import torch
from neuron_basis.engine import Engine, Analysis, edit_activation, managed_hooks
from neuron_basis.api import InterventionRequest
from pydantic import ValidationError


def test_component_ablation_equals_down_projection_column():
    torch.manual_seed(3)
    projection = torch.nn.Linear(7, 5, bias=False)
    hidden = torch.randn(1, 4, 7)
    for factor in [0, .5, 2, -1]:
        changed = edit_activation(hidden, [2], [1,3], factor)
        difference = projection(changed)-projection(hidden)
        expected = torch.zeros_like(difference)
        expected[:,[1,3]] = (factor-1)*hidden[:,[1,3],2:3]*projection.weight[:,2]
        torch.testing.assert_close(difference,expected)
        torch.testing.assert_close(changed[:,[0,2]],hidden[:,[0,2]])


def test_hooks_removed_on_failure():
    layer = torch.nn.Linear(2,2)
    with pytest.raises(RuntimeError):
        with managed_hooks() as hooks:
            hooks.append(layer.register_forward_pre_hook(lambda m,a: None))
            raise RuntimeError('interrupted forward')
    assert not layer._forward_pre_hooks


def test_multitoken_score_and_gradient_metric():
    engine = Engine()
    a = SimpleNamespace(prompt_length=2,target_ids=[1,3])
    logits = torch.randn(1,3,5,requires_grad=True)
    score = engine.score(logits,a)
    expected = logits[0,1].log_softmax(-1)[1]+logits[0,2].log_softmax(-1)[3]
    torch.testing.assert_close(score,expected)
    score.backward()
    assert logits.grad[0,0].abs().sum()==0
    assert logits.grad[0,1:].abs().sum()>0


def test_ranking_sign_and_position_not_absolute_activation():
    e=Engine();e.layers=[None,None]
    acts=torch.tensor([[[2.,-5.],[1.,1.]],[[1.,3.],[1.,1.]]])
    grads=torch.tensor([[[.1,.4],[0.,0.]],[[3.,-.1],[0.,0.]]])
    e.analysis=Analysis('test','p','t',None,[0],2,acts,grads,{})
    assert e.ranking('test',0,order='support')[0]['layer']==1
    assert e.ranking('test',0,order='suppress')[0]['neuron']==1
    assert e.ranking('test',0,order='activation')[0]['activation']==-5
    assert all(r['contribution']==0 for r in e.ranking('test',1))
    with pytest.raises(ValueError): e.require('old')


def test_request_rejects_nan_and_invalid_layers():
    kwargs=dict(analysis_id='a',layer=0,neurons=[1],mode='steer',positions=[0])
    with pytest.raises(ValidationError): InterventionRequest(**kwargs,strength=float('nan'))
    with pytest.raises(ValidationError): InterventionRequest(**{**kwargs,'layer':36})
