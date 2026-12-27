"""Deterministic, model-independent popularity stratification."""
from __future__ import annotations

import bisect
import calendar
import hashlib
import math
import statistics


def atp_peak_evidence_eligible(evidence):
    # ATP computer rankings began in August 1973. Earlier editorial/world or
    # domestic rankings are not interchangeable with an ATP ranking.
    year=evidence.get('peak_achieved_year')
    rank=evidence.get('peak_singles_rank')
    text=evidence.get('peak_field','').casefold()
    non_atp=('usta','tingay','myers','tilden','ithf','potter','usplta','literary digest',"world's top")
    return (isinstance(year,int) and 1973<=year<=2020 and isinstance(rank,int)
            and 1<=rank<=200 and not any(x in text for x in non_atp))


def summarize_months(items):
    expected={f'{y}{m:02}0100' for y in (2022,2023,2024) for m in range(1,13)}
    timestamps=[x['timestamp'] for x in items]
    if len(timestamps)!=36 or set(timestamps)!=expected:
        raise ValueError('Require exactly 36 unique months, 2022-2024')
    for x in items:
        if type(x['views']) is not int or x['views']<0:
            raise ValueError('Views must be nonnegative integers')
        if x.get('agent')!='user' or x.get('access')!='all-access':
            raise ValueError('Wrong traffic scope')
        if x.get('project') not in ('en.wikipedia','en.wikipedia.org'):
            raise ValueError('Wrong project')
    totals={str(y):sum(x['views'] for x in items if x['timestamp'].startswith(str(y)))
            for y in (2022,2023,2024)}
    means={y:v/(366 if calendar.isleap(int(y)) else 365) for y,v in totals.items()}
    median=statistics.median(means.values())
    return {'annual_views':totals,'annual_daily_means':means,
            'median_daily_views':median,'fame_log1p':math.log1p(median),
            'total_views':sum(totals.values())}


def quantile(values,p):
    ordered=sorted(values)
    if not ordered: raise ValueError('Empty values')
    pos=(len(ordered)-1)*p
    lo=math.floor(pos);hi=math.ceil(pos)
    return ordered[lo]+(ordered[hi]-ordered[lo])*(pos-lo)


def stratify(rows, *, sport, seed=20261226, per_stratum=5):
    if len({r['qid'] for r in rows})!=len(rows):
        raise ValueError('Duplicate identities')
    if len(rows)<80: raise ValueError('Fewer than 80 eligible source candidates')
    if any(not math.isfinite(r['fame_log1p']) for r in rows):
        raise ValueError('Nonfinite fame')
    values=[r['fame_log1p'] for r in rows]
    boundaries=[quantile(values,p) for p in (.25,.5,.75)]
    ranked=[]
    for row in rows:
        v=row['fame_log1p']
        q=bisect.bisect_left(boundaries,v)+1
        rank=1+sum(x<v for x in values)+(sum(x==v for x in values)-1)/2
        key=hashlib.sha256(f'{seed}|sample|{sport}|Q{q}|{row["qid"]}'.encode()).hexdigest()
        ranked.append(dict(row,sport=sport,fame_stratum=f'Q{q}',
            fame_rank_low_to_high=rank,candidate_pool_n=len(rows),sampling_key=key))
    selected=[];reserves=[]
    for q in range(1,5):
        members=sorted((r for r in ranked if r['fame_stratum']==f'Q{q}'),key=lambda r:r['sampling_key'])
        if len(members)<per_stratum: raise ValueError(f'Too few members in Q{q}; do not split ties')
        for index,row in enumerate(members):
            row['within_stratum_draw_order']=index+1
        selected.extend(members[:per_stratum]);reserves.extend(members[per_stratum:])
    return selected,reserves,{'sport':sport,'eligible_pool_n':len(rows),'quantile_type':'linear/type7',
        'fame_log1p_cutpoints':boundaries,'ties':'same F stays in same stratum; boundary equals goes to lower stratum',
        'strata':{f'Q{q}':sum(r['fame_stratum']==f'Q{q}' for r in ranked) for q in range(1,5)}}
