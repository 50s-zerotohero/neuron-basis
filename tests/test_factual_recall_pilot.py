from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from experiments.factual_recall_pilot import (
    DATA, PROTOCOL, Pilot, answer_sport, edited_neurons, random_matched_order,
    rank_candidates, read_json, subject_positions,
)


@pytest.mark.parametrize(('text', 'expected'), [
    (' Basketball. He played for Chicago.', 'basketball'),
    ('**ice hockey**\nOther text', 'ice_hockey'),
    ('hockey.', 'ice_hockey'),
    ('The sport is tennis.', 'tennis'),
    ('Not basketball, but golf.', None),
    ('He later discussed baseball.', None),
    ('basketballish', None),
    ('baseball. Not basketball.', 'baseball'),
])
def test_score_answer_prefix_not_mentions(text, expected):
    assert answer_sport(text) == expected


def test_subject_offset_includes_leading_space_token_and_rejects_ambiguity():
    prompt = 'Fact: Michael Jordan plays'
    tokenizer = lambda *args, **kwargs: {'offset_mapping': [(0, 4), (4, 5), (5, 13), (13, 20), (20, 26)]}
    assert subject_positions(tokenizer, prompt, 'Michael Jordan') == [2, 3]
    with pytest.raises(ValueError):
        subject_positions(tokenizer, 'Michael Jordan and Michael Jordan', 'Michael Jordan')
    with pytest.raises(ValueError):
        subject_positions(tokenizer, prompt, 'Missing Person')


def test_signed_selection_average_and_deterministic_ties():
    first = torch.tensor([[2., -5., 1.], [3., 0., 0.]])
    second = torch.tensor([[2., 9., 1.], [1., 0., 0.]])
    candidates = rank_candidates([first, second], 3)
    assert [(r['layer'], r['neuron']) for r in candidates] == [(0, 0), (0, 1), (1, 0)]
    assert all(r['selection_score'] == 2 for r in candidates)
    with pytest.raises(ValueError):
        rank_candidates([first, second], 6)


def test_each_random_prefix_matches_layer_counts_and_is_disjoint():
    ranked = [dict(layer=l, neuron=n) for l, n in [(0, 0), (1, 1), (0, 2), (2, 3), (1, 2)]]
    control = random_matched_order(ranked, 12, 7)
    assert control == random_matched_order(ranked, 12, 7)
    selected = {(n['layer'], n['neuron']) for n in ranked}
    random_set = {(n['layer'], n['neuron']) for n in control}
    assert not selected & random_set
    assert len(random_set) == len(control)
    for k in range(1, len(ranked)+1):
        assert Counter(n['layer'] for n in ranked[:k]) == Counter(n['layer'] for n in control[:k])


class TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = torch.nn.Module()
        self.mlp.down_proj = torch.nn.Linear(5, 5, bias=False)

    def forward(self, x):
        return x+self.mlp.down_proj(x.tanh())


@pytest.mark.parametrize('mode', ['zero', 'resample', 'self'])
def test_multilayer_intervention_matches_manual_forward_and_restores(mode):
    torch.manual_seed(91)
    engine = SimpleNamespace(layers=torch.nn.ModuleList([TinyBlock(), TinyBlock()]))
    inputs, other = torch.randn(1, 4, 5), torch.randn(1, 4, 5)
    def capture(x):
        acts = []
        for layer in engine.layers:
            acts.append(x.tanh()[0].clone())
            x = layer(x)
        return x, torch.stack(acts)
    clean, activations = capture(inputs)
    _, donor_activations = capture(other)
    state = SimpleNamespace(prompt_length=3, subject_position=1, activations=activations)
    donor = SimpleNamespace(subject_position=2, activations=donor_activations)
    nodes = [dict(layer=0, neuron=1), dict(layer=1, neuron=3)]
    manual = inputs.clone()
    for index, layer in enumerate(engine.layers):
        intermediate = manual.tanh()
        neuron = nodes[index]['neuron']
        value = donor_activations[index, 2, neuron] if mode == 'resample' else activations[index, 1, neuron] if mode == 'self' else 0
        intermediate[:, 1, neuron] = value
        manual = manual+layer.mlp.down_proj(intermediate)
    with edited_neurons(engine, state, nodes, mode, donor):
        actual, _ = capture(inputs)
        incremental, _ = capture(inputs[:, :1])
    torch.testing.assert_close(actual, manual)
    torch.testing.assert_close(actual[:, [0, 2, 3]], clean[:, [0, 2, 3]])
    restored, _ = capture(inputs)
    torch.testing.assert_close(restored, clean)
    unedited_incremental, _ = capture(inputs[:, :1])
    torch.testing.assert_close(incremental, unedited_incremental)
    assert all(not layer.mlp.down_proj._forward_pre_hooks for layer in engine.layers)
    if mode == 'self':
        torch.testing.assert_close(actual, clean)


def test_intervention_failure_removes_hooks_and_cannot_edit_target_position():
    engine = SimpleNamespace(layers=[TinyBlock()])
    state = SimpleNamespace(prompt_length=2, subject_position=1, activations=torch.ones(1, 3, 5))
    with pytest.raises(RuntimeError):
        with edited_neurons(engine, state, [dict(layer=0, neuron=1)], 'zero'):
            raise RuntimeError('model forward failed')
    assert not engine.layers[0].mlp.down_proj._forward_pre_hooks
    state.subject_position = 2
    with pytest.raises(ValueError):
        with edited_neurons(engine, state, [dict(layer=0, neuron=1)], 'zero'):
            pass


def test_pilot_inventory_and_split():
    dataset, protocol = read_json(DATA), read_json(PROTOCOL)
    assert len({p['id'] for p in dataset['people']}) == 10
    assert set(Counter(p['sport'] for p in dataset['people']).values()) == {2}
    assert all(answer_sport(p['target']) == p['sport'] for p in dataset['people'])
    assert Counter(t['split'] for t in protocol['templates']) == {'selection': 2, 'evaluation': 2}
    assert all(p['source_url'].startswith('https://') for p in dataset['people'])


def test_stage_lock_prevents_concurrent_execution_and_preserves_completed_stages(tmp_path):
    first = Pilot(DATA, PROTOCOL, tmp_path)
    second = Pilot(DATA, PROTOCOL, tmp_path)
    first.begin('baseline')
    with pytest.raises(RuntimeError, match='already running'):
        second.begin('mapping')
    first.finish('baseline')
    second.begin('mapping')
    second.finish('mapping')
    stages = read_json(tmp_path/'manifest.json')['stages']
    assert stages['baseline']['status'] == stages['mapping']['status'] == 'complete'
    assert all((tmp_path/r['runner_snapshot']).exists() for r in stages.values())
