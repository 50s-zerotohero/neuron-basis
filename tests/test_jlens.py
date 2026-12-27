import pytest
import torch
from neuron_basis.jlens import transport,cosine_direction_scores


def test_transport_uses_output_by_input_orientation():
    J=torch.tensor([[1.,2.],[3.,5.]])
    h=torch.tensor([[2.,7.],[-1.,4.]])
    actual=transport(h,J)
    expected=torch.stack([J@row for row in h])
    torch.testing.assert_close(actual,expected)
    assert not torch.allclose(actual,h@J)
    torch.testing.assert_close(transport(h,None),h)


def test_direction_readout_is_cosine_not_residual_softmax():
    folded=torch.tensor([[2.,0.],[0.,1.],[1.,2.]])
    J=torch.tensor([[1.,2.],[0.,1.]])
    w=torch.tensor([2.,-1.])
    scores=cosine_direction_scores(folded,J,w)
    rows=folded@J
    expected=torch.tensor([torch.nn.functional.cosine_similarity(row,w,dim=0) for row in rows])
    torch.testing.assert_close(scores,expected)
    torch.testing.assert_close(cosine_direction_scores(folded,J,-w),-scores)
    torch.testing.assert_close(cosine_direction_scores(folded,J,7*w),scores)
    assert not torch.allclose(scores,cosine_direction_scores(folded,None,w))


def test_direction_zero_token_row_is_finite():
    scores=cosine_direction_scores(torch.tensor([[0.,0.],[2.,1.]]),None,torch.tensor([1.,1.]))
    assert torch.isfinite(scores).all()
    assert scores[0]==0
