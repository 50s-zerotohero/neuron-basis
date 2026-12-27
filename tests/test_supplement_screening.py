import pytest

from neuron_basis.supplement_screening import balanced_proposal, summarize_person, order_key


def person(i,q='Q1',sport='basketball',passed=True):
    return dict(qid=f'Q{i}',person_id=f'Q{i}',name=f'P{i}',sport=sport,fame_stratum=q,
                final_draw_key=order_key(f'Q{i}','final',sport,q),passed=passed)


def test_pass_requires_both_correct_not_merely_identical():
    p=person(1)
    records=[dict(person_id='Q1',template_id=f'select_{i}',split='selection',generated_label='tennis',
        correct=False,generation='tennis',scores={'alias_logmass':-2,'alias_probability':.1}) for i in [1,2]]
    assert not summarize_person(p,records)['passed']
    records[0].update(generated_label='basketball',correct=True)
    assert not summarize_person(p,records)['passed']
    records[1].update(generated_label='basketball',correct=True)
    assert summarize_person(p,records)['passed']


def test_heldout_or_missing_answers_cannot_screen():
    with pytest.raises(ValueError):summarize_person(person(1),[])


def test_sport_balance_cannot_be_replaced_by_overall_totals():
    people=[person(i,'Q1') for i in range(25)]+[person(i+25,'Q4') for i in range(25)]
    selected,cells,f=balanced_proposal(people)
    assert f['unbalanced_twenty_each_available']
    assert not f['sport_balanced_twenty_each_available']
    assert f['balanced_per_group']==4 and not f['meets_operational_minimum']
    assert len(selected)==8


def test_no_low_passers_means_no_balanced_proposal():
    selected,cells,f=balanced_proposal([person(i,'Q4') for i in range(30)])
    assert not selected and f['balanced_per_group']==0


def test_final_draw_order_does_not_depend_on_input_order():
    people=[person(i,'Q1') for i in range(7)]+[person(i+7,'Q4') for i in range(7)]
    a=balanced_proposal(people)[0];b=balanced_proposal(list(reversed(people)))[0]
    assert [r['qid'] for r in a]==[r['qid'] for r in b]
