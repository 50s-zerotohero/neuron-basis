import math

import pytest
import torch

from neuron_basis.answer_scoring import AliasTrie, classify_answer


@pytest.mark.parametrize(('text', 'expected'), [
    ('**ICE HOCKEY**. More text', 'ice_hockey'),
    ('Answer: “Ice-hockey”.', 'ice_hockey'),
    ('The primary sport is Hockey.', 'ice_hockey'),
    ('Ｇｏｌｆ.', 'golf'),
    ('Not basketball, but tennis.', None),
    ('basketball or baseball', None),
    ('baseball, and he is a former player.', 'baseball'),
    ('Basketball and tennis.', None),
    ('basketball, not baseball.', 'basketball'),
    ('basketballish', None),
    ('field hockey', None),
    ('tennis. He also discussed golf.', 'tennis'),
    ('American football.', 'other_football'),
])
def test_alias_answer_parser_is_anchored_and_normalizes(text, expected):
    assert classify_answer(text) == expected


class Tokens:
    def __init__(self, mapping):
        self.mapping = mapping
    def encode(self, text, **kwargs):
        return self.mapping[text]


def test_multitoken_alias_mass_uses_conditional_second_token_and_is_not_averaged():
    trie = AliasTrie(Tokens({'hockey': [0], 'ice hockey': [1, 0], 'golf': [2]}),
                     {'ice_hockey': ['hockey', 'ice hockey'], 'golf': ['golf']})
    logits = torch.log(torch.tensor([[.2, .4, .4], [.5, .2, .3]], dtype=torch.float64)).requires_grad_()
    scores = trie.scores(logits, 'ice_hockey')
    assert math.exp(float(scores['alias_logmass'].detach())) == pytest.approx(.2+.4*.5)
    assert float(scores['margin'].detach()) == pytest.approx(0, abs=1e-6)
    assert float(scores['canonical'].detach()) == pytest.approx(math.log(.2))
    analytic = torch.autograd.grad(scores['margin'], logits)[0]
    # Finite differences verify the alias and distractor branches contribute to ranking gradients.
    epsilon = .005
    for row, token in [(0,0), (0,1), (0,2), (1,0)]:
        plus, minus = logits.detach().clone(), logits.detach().clone()
        plus[row,token] += epsilon
        minus[row,token] -= epsilon
        numeric = (trie.scores(plus,'ice_hockey')['margin']-trie.scores(minus,'ice_hockey')['margin'])/(2*epsilon)
        assert float(analytic[row,token]) == pytest.approx(float(numeric), abs=5e-5)


@pytest.mark.parametrize('mapping', [ {'a':[0], 'ab':[0,1]}, {'a':[0], 'ab':[0]} ])
def test_alias_events_cannot_overlap_or_be_double_counted(mapping):
    with pytest.raises(ValueError):
        AliasTrie(Tokens(mapping), {'one':list(mapping)})


def test_trie_batch_preserves_prompt_positions_and_masks_only_padding():
    trie = AliasTrie(Tokens({'a':[0], 'bc':[1,2]}), {'one':['a'], 'two':['bc']})
    batch, positions = trie.batch([4,5], 9, 'cpu')
    assert batch['input_ids'].tolist() == [[4,5,9], [4,5,1]]
    assert batch['attention_mask'].tolist() == [[1,1,0], [1,1,1]]
    assert positions == [1,2]


def test_hockey_lexical_redistribution_changes_canonical_but_not_alias_score():
    trie = AliasTrie(Tokens({'hockey':[0], 'ice hockey':[1,0], 'golf':[2]}),
                     {'ice_hockey':['hockey','ice hockey'], 'golf':['golf']})
    before = torch.log(torch.tensor([[.2,.5,.3], [.9,.05,.05]]))
    after = torch.log(torch.tensor([[.3,.4,.3], [.875,.0625,.0625]]))
    left, right = trie.scores(before,'ice_hockey'),trie.scores(after,'ice_hockey')
    assert float(right['canonical']-left['canonical']) > .4
    torch.testing.assert_close(left['alias_logmass'],right['alias_logmass'])
    torch.testing.assert_close(left['margin'],right['margin'])


def test_summed_branch_attribution_matches_one_shared_intervention_strength():
    trie = AliasTrie(Tokens({'hockey':[0], 'ice hockey':[1,0], 'golf':[2]}),
                     {'ice_hockey':['hockey','ice hockey'], 'golf':['golf']})
    acts=torch.tensor([[.4,-.2],[.4,-.2]],requires_grad=True)
    weights=torch.tensor([[.3,-.5,.2],[-.1,.4,-.3]])
    offset=torch.tensor([[.2,.5,.1],[.8,.1,.2]])
    objective=trie.scores(offset+acts@weights,'ice_hockey')['margin']
    attribution=(acts*torch.autograd.grad(objective,acts)[0]).sum()
    epsilon=.002
    plus=trie.scores(offset+(1+epsilon)*acts.detach()@weights,'ice_hockey')['margin']
    minus=trie.scores(offset+(1-epsilon)*acts.detach()@weights,'ice_hockey')['margin']
    assert float(attribution.detach())==pytest.approx(float((plus-minus)/(2*epsilon)),abs=5e-5)
