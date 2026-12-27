"""Source-cohort-preserving allocation after the fixed 102-person screening."""
from __future__ import annotations

from .supplement_screening import SPORTS


def source_balanced_proposal(old_people, new_people, fixed_old_selected):
    all_ids = [p['qid'] for p in old_people + new_people]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError('Duplicate identities across source cohorts')
    if any(p['source_cohort'] != 'original_735' for p in old_people):
        raise ValueError('Old cohort mismatch')
    if any(p['source_cohort'] != 'new_source_cohort_2' for p in new_people):
        raise ValueError('New cohort mismatch')
    old_map = {p['qid']:p for p in old_people}
    fixed_ids = [p['qid'] for p in fixed_old_selected]
    if len(set(fixed_ids)) != len(fixed_ids):
        raise ValueError('Duplicate fixed participant')
    if any(qid not in old_map or not old_map[qid]['passed'] for qid in fixed_ids):
        raise ValueError('Fixed proposal contains a non-passer')
    selected = []
    cells = []
    for sport in SPORTS:
        old = {q:[p for p in old_people if p['sport'] == sport and p['fame_stratum'] == q and p['passed']]
               for q in ('Q1', 'Q4')}
        new = {q:sorted((p for p in new_people if p['sport'] == sport and p['fame_stratum'] == q and p['passed']),
                       key=lambda p:p['final_draw_key']) for q in ('Q1', 'Q4')}
        n_old = min(4, len(old['Q1']), len(old['Q4']))
        for q in ('Q1', 'Q4'):
            fixed = [p for p in fixed_old_selected if p['sport'] == sport and p['fame_stratum'] == q]
            if len(fixed) != n_old:
                raise ValueError('Fixed proposal count differs from original allocation')
            if any(old_map[p['qid']]['fame_stratum'] != q or old_map[p['qid']]['sport'] != sport for p in fixed):
                raise ValueError('Fixed participant metadata differs')
            selected.extend(dict(old_map[p['qid']], proposal_source='retained_frozen_v2', proposal_status='awaiting_user_review') for p in fixed)
        n_new = min(4-n_old, len(new['Q1']), len(new['Q4']))
        for q in ('Q1', 'Q4'):
            selected.extend(dict(p, proposal_source='new_source_cohort_2', proposal_status='awaiting_user_review') for p in new[q][:n_new])
        cells.append(dict(sport=sport, old_q1_passed=len(old['Q1']), old_q4_passed=len(old['Q4']),
            new_q1_passed=len(new['Q1']), new_q4_passed=len(new['Q4']), retained_pairs=n_old,
            added_pairs=n_new, matched_pairs=n_old+n_new,
            source_ignored_pairs_sensitivity_only=min(4, len(old['Q1'])+len(new['Q1']), len(old['Q4'])+len(new['Q4']))))
    totals = {q:sum(p['passed'] and p['fame_stratum'] == q for p in old_people+new_people) for q in ('Q1', 'Q4')}
    pairs = sum(c['matched_pairs'] for c in cells)
    sports = sum(c['matched_pairs'] > 0 for c in cells)
    feasibility = dict(overall_q1_passed=totals['Q1'], overall_q4_passed=totals['Q4'],
        unbalanced_twenty_each_available=totals['Q1'] >= 20 and totals['Q4'] >= 20,
        matched_per_group=pairs, paired_sports=sports, sport_and_source_matched_twenty_each_available=pairs == 20,
        retained_pairs=sum(c['retained_pairs'] for c in cells), added_pairs=sum(c['added_pairs'] for c in cells),
        source_ignored_pairs_sensitivity_only=sum(c['source_ignored_pairs_sensitivity_only'] for c in cells),
        meets_operational_minimum=pairs >= 10 and sports >= 3, is_power_guarantee=False)
    assert len(selected) == 2*pairs
    return selected, cells, feasibility
