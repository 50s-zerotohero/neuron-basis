"""Offline audit of cohort arithmetic, identities, sources and reproducibility."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from neuron_basis.cohort_sampling import atp_peak_evidence_eligible, stratify, summarize_months

DATA=ROOT/'data/factual_recall/cohort100'
REPORT=ROOT/'results/factual_recall/cohort100-roster'


def load(path):return json.loads(path.read_text())


def csvrows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def normalize(s):return ''.join(c for c in unicodedata.normalize('NFKD',s.casefold()) if c.isalnum())


def validate():
    obj=load(DATA/'cohort100-candidates.json');people=obj['people']
    assert obj['status']=='awaiting_user_roster_review'
    assert obj['model_experiment_run'] is False
    assert len(people)==100 and len({r['qid'] for r in people})==100
    assert Counter(r['sport'] for r in people)=={s:20 for s in ['basketball','baseball','tennis','golf','ice_hockey']}
    assert Counter(r['fame_stratum'] for r in people)=={f'Q{q}':25 for q in range(1,5)}
    assert all(n==5 for n in Counter((r['sport'],r['fame_stratum']) for r in people).values())
    pilot=load(ROOT/'data/factual_recall/pilot10.json')['people']
    prior={normalize(p[k].replace('_',' ')) for p in pilot for k in ('name','wikipedia_title')}
    assert all(normalize(r[k]) not in prior for r in people for k in ('name','wikipedia_title'))
    excluded_multisport={r['qid'] for r in load(DATA/'multisport-review.json')['reviews'] if r['exclude']}
    assert not excluded_multisport.intersection(r['qid'] for r in people)
    pools=csvrows(DATA/'eligible-pool.csv');exclusions=csvrows(DATA/'exclusions.csv')
    assert len(pools)+len(exclusions)==1000
    assert len({r['qid'] for r in pools})==len(pools)
    replay=[]
    for sport in ['basketball','baseball','tennis','golf','ice_hockey']:
        rows=[dict(r,fame_log1p=float(r['fame_log1p'])) for r in pools if r['sport']==sport]
        chosen,_,_=stratify(rows,sport=sport)
        replay.extend(r['qid'] for r in chosen)
    assert replay==[r['qid'] for r in people]
    for r in pools:
        j=load(DATA/f'raw/pageviews/{r["qid"]}.json')['body']
        computed=summarize_months(j['items'])
        assert abs(computed['fame_log1p']-float(r['fame_log1p']))<1e-12
    for r in people:
        j=load(DATA/f'raw/pageviews/{r["qid"]}.json')['body']
        computed=summarize_months(j['items'])
        assert computed['annual_views']==r['annual_views']
        assert computed['total_views']==r['total_views']
        assert r['bare_name_identity_matches'] is True and r['bare_name_entity']==r['qid']
        assert r['official_eligible'] is True
        if r['sport']=='tennis':assert atp_peak_evidence_eligible(r['evidence'])
        h=load(DATA/f'raw/selected-history/{r["qid"]}.json')['body']
        assert 'error' not in h and not h.get('warnings')
        page=h['query']['pages'][0]
        assert page['pageid']==r['pageid']
        assert page['revisions'][0]['timestamp']<'2022-01-01T00:00:00Z'
        assert not {'lecontinue','rdcontinue'}.intersection(h.get('continue',{}))
        assert all(r[k].startswith('https://') for k in ['wikipedia_source_url','official_source_url','pageviews_url'])
    flat=csvrows(REPORT/'candidates100.csv')
    assert [r['qid'] for r in flat]==[r['qid'] for r in people]
    for a,b in zip(flat,people):
        assert all(int(a[f'views_{y}'])==b['annual_views'][str(y)] for y in [2022,2023,2024])
    for path in [REPORT/'roster.md',REPORT/'history-audit.md',DATA/'README.md']:
        text=path.read_text()
        for target in re.findall(r'\]\(([^)]+)\)',text):
            if not target.startswith(('https://','http://','#')):
                assert (path.parent/target.split('#')[0]).resolve().exists(),(path,target)
    result={'people':100,'distinct_people':100,'eligible_pool':len(pools),'excluded_from_provisional_pool':len(exclusions),
        'every_sport_stratum_has_five':True,'pilot_overlap':0,'replay_order_exact':True,
        'all_pool_months_validated':len(pools)*36,'selected_history_complete':100,
        'annual_totals_recomputed':True,'historical_non_atp_peaks_excluded':True,
        'local_report_links_valid':True,'model_experiment_run':False}
    (REPORT/'validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))


def manifest():
    paths=list(DATA.rglob('*'))+list(REPORT.rglob('*'))
    paths += [ROOT/x for x in ['scripts/collect_cohort100_sources.py','scripts/verify_cohort100_sources.py',
        'scripts/build_cohort100_roster.py','scripts/validate_cohort100_roster.py',
        'neuron_basis/cohort_sampling.py','tests/test_cohort_sampling.py']]
    result={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(set(paths)) if p.is_file() and p!=DATA/'manifest.json'}
    (DATA/'manifest.json').write_text(json.dumps({'algorithm':'SHA-256','root':'project root','files':result},indent=2)+'\n')
    print('manifest files',len(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--write-manifest',action='store_true');a=parser.parse_args()
    validate()
    if a.write_manifest:manifest()
