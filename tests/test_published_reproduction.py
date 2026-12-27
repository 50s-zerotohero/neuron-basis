from pathlib import Path

import pytest

from experiments.reproduce_exploratory_intervention import ReproductionPilot
from scripts.summarize_published_results import ROOT,aggregate,read


def test_distributed_raw_conditions_reproduce_reported_results():
    summary,people,pairs=aggregate()
    assert summary['intervention_conditions']==544
    assert summary['baseline_evaluation_correct']==28
    assert [r['selected_correct'] for r in summary['answer_effects']]==[21,22,18,12]
    assert all(r['random_correct']==[28,28,28] for r in summary['answer_effects'])
    assert len(people)==64 and len(pairs)==32
    assert not summary['model_loaded']


def test_portable_model_entry_point_cannot_overwrite_distributed_results():
    with pytest.raises(ValueError,match='results/reproductions'):
        ReproductionPilot(ROOT/'published/exploratory-v5')


def test_portable_inputs_preserve_people_order_pairs_and_scientific_protocol():
    original=read(ROOT/'published/exploratory-v5/dataset.json')
    portable=read(ROOT/'published/inputs/dataset.json')
    assert original['pairs']==portable['pairs']
    for a,b in zip(original['people'],portable['people']):
        assert {k:v for k,v in a.items() if k!='selection_references'}=={
            k:v for k,v in b.items() if k!='selection_references'}
    assert read(ROOT/'published/exploratory-v5/protocol.json')==read(ROOT/'published/inputs/protocol.json')
