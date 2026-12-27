"""Frozen participant screening and sport-balanced sampling; no model calls."""
from __future__ import annotations

from collections import Counter
import hashlib

SPORTS=('basketball','baseball','tennis','golf','ice_hockey')
SEED=20261226


def order_key(qid,stage,sport='',stratum='',seed=SEED):
    return hashlib.sha256(f'{seed}|supplement-{stage}|{sport}|{stratum}|{qid}'.encode()).hexdigest()


def screening_roster(pool,original,boundaries):
    excluded={p['qid'] for p in original}
    cuts={r['sport']:r['fame_log1p_cutpoints'] for r in boundaries}
    result=[]
    for r in pool:
        if r['qid'] in excluded or r['fame_stratum'] not in ('Q1','Q4'):continue
        sport=r['sport'];q=r['fame_stratum'];f=float(r['fame_log1p'])
        if not (f<=cuts[sport][0] if q=='Q1' else f>cuts[sport][2]):
            raise ValueError('Frozen stratum and fame threshold disagree')
        result.append(dict(person_id=r['qid'],qid=r['qid'],name=r['name'],sport=sport,
            fame_stratum=q,fame_log1p=f,median_daily_views=float(r['median_daily_views']),
            wikipedia_source_url=r['wikipedia_source_url'],official_source_url=r['official_source_url'],
            source_status=r['official_status'],screen_order_key=order_key(r['qid'],'screen'),
            final_draw_key=order_key(r['qid'],'final',sport,q)))
    if len({r['qid'] for r in result})!=len(result):raise ValueError('Duplicate identity')
    if Counter(r['fame_stratum'] for r in result)!=dict(Q1=160,Q4=160):
        raise ValueError('Expected exactly 160 unmeasured people in each frozen stratum')
    return sorted(result,key=lambda r:r['screen_order_key'])


def summarize_person(person,records):
    if len(records)!=2 or {r['template_id'] for r in records}!={'select_1','select_2'}:
        raise ValueError('Exactly the two screening templates are required')
    if any(r['person_id']!=person['qid'] or r['split']!='selection' for r in records):
        raise ValueError('Mixed identity or held-out response used in screening')
    correct=sum(r['correct'] for r in records)
    if any(r['correct']!=(r['generated_label']==person['sport']) for r in records):
        raise ValueError('Correctness and sport disagree')
    return dict(person,correct_count=correct,passed=correct==2,
        unclassified_count=sum(r['generated_label'] is None for r in records),
        mean_alias_logmass=sum(r['scores']['alias_logmass'] for r in records)/2,
        mean_alias_probability=sum(r['scores']['alias_probability'] for r in records)/2,
        responses=[dict(template_id=r['template_id'],generation=r['generation'],
                        generated_label=r['generated_label'],correct=r['correct']) for r in records])


def balanced_proposal(people):
    selected=[];cells=[]
    for sport in SPORTS:
        groups={q:sorted((p for p in people if p['sport']==sport and p['fame_stratum']==q and p['passed']),
                         key=lambda p:p['final_draw_key']) for q in ('Q1','Q4')}
        n=min(4,len(groups['Q1']),len(groups['Q4']))
        cells.append(dict(sport=sport,q1_passed=len(groups['Q1']),q4_passed=len(groups['Q4']),
                          balanced_per_group=n,balanced_pairs=n))
        for q in ('Q1','Q4'):
            selected.extend(dict(p,proposal_status='awaiting_user_review',proposal_within_cell_rank=i+1)
                            for i,p in enumerate(groups[q][:n]))
    low=sum(p['passed'] and p['fame_stratum']=='Q1' for p in people)
    high=sum(p['passed'] and p['fame_stratum']=='Q4' for p in people)
    n=sum(c['balanced_per_group'] for c in cells);sports=sum(c['balanced_per_group']>0 for c in cells)
    return selected,cells,dict(q1_passed=low,q4_passed=high,
        unbalanced_twenty_each_available=low>=20 and high>=20,
        sport_balanced_twenty_each_available=n==20,
        balanced_per_group=n,paired_sports=sports,
        meets_operational_minimum=n>=10 and sports>=3,is_power_guarantee=False)
