import pytest

from neuron_basis.expansion_screening import source_balanced_proposal


def people(count, offset=0, sport='tennis', q='Q1', source='new_source_cohort_2'):
    return [dict(qid=f'Q{i+offset}', name=f'P{i+offset}', sport=sport, fame_stratum=q,
                 source_cohort=source, passed=True, final_draw_key=f'{i:04}') for i in range(count)]


def test_new_low_cannot_borrow_old_high_control():
    old = people(10, 100, q='Q4', source='original_735')
    new = people(4)
    selected, cells, f = source_balanced_proposal(old, new, [])
    assert not selected and f['matched_per_group'] == 0
    assert f['source_ignored_pairs_sensitivity_only'] == 4


def test_old_pairs_are_retained_exactly_and_new_pairs_fill_remaining_slot():
    low = people(3, 100, sport='basketball', source='original_735')
    high = people(5, 200, sport='basketball', q='Q4', source='original_735')
    fixed = low + list(reversed(high[2:5]))
    new = people(2, 0, sport='basketball') + people(2, 10, sport='basketball', q='Q4')
    selected, _, f = source_balanced_proposal(low+high, new, fixed)
    assert f['retained_pairs'] == 3 and f['added_pairs'] == 1 and f['matched_per_group'] == 4
    assert {p['qid'] for p in selected if p['proposal_source'] == 'retained_frozen_v2'} == {p['qid'] for p in fixed}


def test_overall_twenty_each_cannot_replace_five_sport_balance():
    new = people(20) + people(20, 100, q='Q4')
    _, _, f = source_balanced_proposal([], new, [])
    assert f['unbalanced_twenty_each_available']
    assert f['matched_per_group'] == 4 and not f['sport_and_source_matched_twenty_each_available']


def test_wrong_fixed_old_selection_or_duplicates_are_rejected():
    low = people(1, 100, source='original_735')
    high = people(1, 200, q='Q4', source='original_735')
    with pytest.raises(ValueError):
        source_balanced_proposal(low+high, [], [])
    with pytest.raises(ValueError):
        source_balanced_proposal([], people(1)+people(1), [])
