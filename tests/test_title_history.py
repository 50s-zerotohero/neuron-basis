import math
import pytest

from neuron_basis.title_history import (
    START, END, matching_moves, reconstruct, aggregate_days, classify,
)

CUTOFF = '2026-12-26T12:00:00Z'


def move(source, target, at, logid=1, pageid=123, **extra):
    return dict(logid=logid, logpage=pageid, pageid=999, ns=0,
                title=source, timestamp=at,
                params=dict(target_ns=0, target_title=target), **extra)


def test_move_after_window_uses_old_title_including_leap_day():
    moves = [move('Old', 'New', '2025-04-02T13:32:10Z')]
    days = reconstruct('Old', 'Old', 'New', moves, CUTOFF)
    assert len(days) == 1096
    assert days['2024022900'] == ['Old']
    assert {tuple(t) for t in days.values()} == {('Old',)}


def test_logpage_identifies_article_instead_of_current_redirect_id():
    actual = move('Old', 'New', '2025-04-02T13:32:10Z')
    other = move('Old', 'Other', '2024-01-01T00:00:00Z', logid=2, pageid=999)
    assert matching_moves([actual, other, actual], 123) == [actual]
    assert matching_moves([actual], 999) == []


def test_cycles_and_multiple_moves_on_same_day_do_not_duplicate_counts():
    moves = [move('A', 'B', '2023-06-01T10:00:00Z', 1),
             move('B', 'A', '2023-06-01T11:00:00Z', 2),
             move('A', 'C', '2024-01-03T10:00:00Z', 3)]
    days = reconstruct('A', 'C', 'C', moves, CUTOFF)
    assert days['2023060100'] == ['A', 'B']
    assert days['2023060200'] == ['A']
    assert days['2024010300'] == ['A', 'C']
    series = {t: {d: {'A': 1, 'B': 2, 'C': 3}[t] for d in days} for t in 'ABC'}
    high, low = aggregate_days(days, series)
    assert high['annual_views'] == {'2022': 365, '2023': 367, '2024': 1095}
    assert low['annual_views'] == {'2022': 365, '2023': 365, '2024': 1092}


@pytest.mark.parametrize('start,end,current,moves', [
    ('A', 'A', 'C', [move('B', 'C', '2025-03-01T00:00:00Z')]),
    ('A', 'B', 'A', []),
    ('A', 'A', 'B', []),
    ('', 'A', 'A', []),
])
def test_discontinuous_or_contradictory_history_is_not_silently_accepted(start, end, current, moves):
    with pytest.raises(ValueError):
        reconstruct(start, end, current, moves, CUTOFF)


def test_missing_required_day_is_not_zero_and_true_zero_is_valid():
    days = reconstruct('A', 'A', 'A', [], CUTOFF)
    series = {'A': {d: 0 for d in days}}
    assert aggregate_days(days, series)[0]['median_daily_views'] == 0
    del series['A']['2024022900']
    with pytest.raises(KeyError):
        aggregate_days(days, series)


def test_boundary_ties_stay_in_lower_class_and_middle_classes_are_retained():
    assert [classify(x, [1., 2., 3.]) for x in [0., 1., 1.1, 2., 2.1, 3., 3.1]] == [
        'Q1', 'Q1', 'Q2', 'Q2', 'Q3', 'Q3', 'Q4']
    with pytest.raises(ValueError):
        classify(math.nan, [1., 2., 3.])


def test_cross_namespace_move_cannot_establish_same_article_history():
    event = move('A', 'Talk:A', '2023-01-01T00:00:00Z')
    event['params']['target_ns'] = 1
    with pytest.raises(ValueError):
        matching_moves([event], 123)


def test_unresolved_upper_bound_does_not_assign_one_person_to_both_groups():
    from experiments.report_supplement_title_audit import optimistic_balanced
    assert optimistic_balanced(0, 0, 1) == 0
    assert optimistic_balanced(0, 0, 2) == 1
    assert optimistic_balanced(3, 5, 1) == 4
    assert optimistic_balanced(0, 100, 100) == 4
