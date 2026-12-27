import pytest

from neuron_basis.cohort_baseline_stats import person_summary, summarize_group, adequacy


def records(labels,sport='basketball',pid='Q1'):
    return [dict(person_id=pid,name=pid,sport=sport,fame_stratum='Q1',fame_log1p=1,
        template_id=f't{i}',split='selection' if i<2 else 'evaluation',
        generated_label=label,correct=label==sport,generation=str(label),
        scores={'alias_probability':.5}) for i,label in enumerate(labels)]


def test_consistent_wrong_is_stable_but_not_known():
    p=person_summary(records(['tennis']*4))
    assert p['all_label_agreement'] and p['evaluation_stable_wrong']
    assert p['known_state']=='not_correct_on_selection' and not p['all_four_correct']


def test_unclassified_does_not_count_as_label_agreement():
    p=person_summary(records([None]*4))
    assert not p['all_label_agreement'] and not p['evaluation_label_agreement']
    assert p['evaluation_both_unclassified'] and p['unclassified_inputs']==4


def test_known_cohort_uses_selection_only():
    p=person_summary(records(['basketball','basketball','tennis','tennis']))
    assert p['known_state']=='stable_known' and p['evaluation_correct']==0


def test_group_counts_people_and_preserves_split():
    a=person_summary(records(['basketball']*4))
    b=person_summary(records(['basketball',None,'basketball','tennis'],pid='Q2'))
    g=summarize_group([a,b])
    assert g['people']==2 and g['evaluation_responses']==4
    assert g['evaluation_correct']==3 and g['evaluation_accuracy']==.75
    assert g['stable_known']==1 and g['selection_unstable']==1
    assert not adequacy([a,b])['sufficient_by_operational_rule']


def test_missing_template_rejected():
    with pytest.raises(ValueError):person_summary(records(['basketball']*4)[:3])
