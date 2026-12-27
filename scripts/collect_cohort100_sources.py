"""Collect public source frames; never load a language model.

All requests are cached with URL, retrieval time and SHA-256 for offline audit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import time
from urllib.parse import unquote, quote
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/factual_recall/cohort100'
PROPERTIES = {'basketball': 'P3647', 'baseball': 'P3541', 'tennis': 'P536',
              'golf': 'P2811', 'ice_hockey': 'P3522'}
SPORTS = list(PROPERTIES)
UA = 'Codex/0.164.0 (https://github.com/openai/codex) NeuronBasisResearch/0.1'
SESSION = requests.Session()
SESSION.headers['User-Agent'] = UA


def cached_get(url, params=None, *, tag, timeout=100):
    identity = requests.Request('GET', url, params=params).prepare().url
    path = OUT / 'raw' / tag
    if path.exists():
        return json.loads(path.read_text())['body']
    for attempt in range(6):
        response = SESSION.get(url, params=params, timeout=timeout)
        if response.status_code in (429, 502, 503, 504):
            retry = response.headers.get('Retry-After', '')
            delay = max(20 if response.status_code == 429 else 3,
                        int(retry) if retry.isdigit() else min(30, 3*2**attempt))
            print('retry',response.status_code,tag,'after',delay,'seconds',flush=True)
            time.sleep(min(60,delay))
            continue
        response.raise_for_status()
        body = response.json()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {'url': identity, 'retrieved_at': datetime.now(timezone.utc).isoformat(),
                  'sha256': hashlib.sha256(response.content).hexdigest(),
                  'response_bytes': len(response.content), 'body': body}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2)+'\n')
        time.sleep(0.6)
        return body
    raise RuntimeError(f'HTTP request exhausted: {identity}')


def frames():
    for sport, prop in PROPERTIES.items():
        if sport not in SPORTS: continue
        query = f'''SELECT DISTINCT ?p ?id ?article ?label ?birth ?start WHERE {{
 ?p wdt:{prop} ?id; wdt:P21 wd:Q6581097; rdfs:label ?label.
 FILTER(LANG(?label)="en")
 ?article schema:about ?p; schema:isPartOf <https://en.wikipedia.org/>.
 OPTIONAL {{ ?p wdt:P569 ?birth }}
 OPTIONAL {{ ?p wdt:P2031 ?start }}
}}'''
        (OUT/'queries').mkdir(parents=True, exist_ok=True)
        (OUT/'queries'/f'{sport}.sparql').write_text(query+'\n')
        body = cached_get('https://query.wikidata.org/sparql',
                          {'query': query, 'format': 'json'}, tag=f'frames/{sport}.json')
        rows = [{k:v['value'] for k,v in r.items()} for r in body['results']['bindings']]
        (OUT/f'frame-{sport}.json').write_text(json.dumps(rows, ensure_ascii=False, indent=2)+'\n')
        print(sport, len(rows), flush=True)


def rank_key(sport, qid):
    return hashlib.sha256(f'20261226|prefame|{sport}|{qid}'.encode()).hexdigest()


def field_map(text):
    match = re.search(r'{{\s*infobox\b', text, re.I)
    if not match:
        return {}
    depth, end = 0, match.start()
    for token in re.finditer(r'{{|}}', text[match.start():]):
        depth += 1 if token.group() == '{{' else -1
        if depth == 0:
            end = match.start()+token.end()
            break
    box = text[match.start():end]
    return {k.strip().lower().replace(' ', '_'):v.strip()
            for k,v in re.findall(r'^\|\s*([^=\n]+?)\s*=([^\n]*)', box, re.M)}


def clean(value):
    value = re.sub(r'<ref\b.*', '', value, flags=re.I)
    value = re.sub(r'\[\[([^\]|]+)\|([^\]]+)\]\]', r'\2', value)
    value = re.sub(r'\[\[([^\]]+)\]\]', r'\1', value)
    return re.sub(r"'{2,}", '', value).strip()


def year(value):
    m = re.search(r'\b(18\d{2}|19\d{2}|20\d{2})\b', value)
    return int(m[1]) if m else None


def prequalify(sport, row, page):
    if 'missing' in page or 'revisions' not in page:
        return None, 'missing_article'
    if page.get('pageprops', {}).get('wikibase_item') != row['qid']:
        return None, 'article_entity_mismatch'
    text = page['revisions'][0]['slots']['main']['content']
    f = field_map(text)
    ev = {}
    if sport == 'basketball':
        start = year(f.get('career_start',''))
        if start is None or start > 2020 or not re.search(r'\bNBA\b|National Basketball Association',text[:18000]):
            return None, 'nba_pre2021_career_evidence_missing'
        ev = {'career_start':start, 'draft_year':clean(f.get('draft_year','')),
              'rule':'NBA authority ID plus pre-2021 basketball career; official appearance verification follows'}
    elif sport == 'baseball':
        league = clean(f.get('debutleague', f.get('debut_league','')))
        start = year(f.get('debutyear',f.get('debut_year','')))
        if start is None or start > 2020 or 'MLB' not in league:
            return None, 'mlb_pre2021_debut_missing'
        ev = {'mlb_debut_year':start, 'debut_league':league}
    elif sport == 'ice_hockey':
        start = year(f.get('career_start',''))
        if start is None or start > 2020 or not re.search(r'\bNHL\b|National Hockey League',text[:18000]):
            return None, 'nhl_pre2021_career_evidence_missing'
        ev = {'career_start':start, 'draft_year':clean(f.get('draft_year','')),
              'rule':'NHL authority ID and pre-2021 hockey career; official NHL appearance verification follows'}
    elif sport == 'tennis':
        high = clean(f.get('highest_singles_ranking',f.get('highestsinglesranking','')))
        m = re.search(r'(?:No\.?\s*|#\s*)(\d+)', high, re.I)
        achieved = year(high)
        if not m or int(m[1]) > 200 or achieved is None or achieved > 2020:
            return None, 'pre2021_top200_peak_not_verified'
        start = year(f.get('turned_pro',f.get('turnedpro','')))
        ev = {'peak_singles_rank':int(m[1]), 'peak_achieved_year':achieved,
              'peak_field':high, 'turned_pro':start}
    else:
        start = year(f.get('year_pro',f.get('yearpro',f.get('turned_pro',''))))
        tours = clean(f.get('tour','')+'; '+f.get('ex_tour',''))
        if start is None or start > 2020 or not re.search(r'\[\[PGA Tour(?:\||\]\])',f.get('tour','')+' '+f.get('ex_tour','')):
            return None, 'pre2021_pro_and_pga_membership_not_verified'
        ev = {'turned_pro':start,'tours':tours,
              'rule':'PGA Tour membership and professional before 2021; official career verification follows'}
    # Exclude explicit multiple-professional-sport infoboxes before using popularity.
    count = len(re.findall(r'{{\s*Infobox\s+(?:NFL|baseball|basketball|ice hockey|tennis|golfer)',text,re.I))
    if count > 1:
        return None, 'multiple_sport_infoboxes_review_required'
    result = dict(row, wikipedia_title=page['title'], pageid=page['pageid'],
                  wikipedia_revision=page['revisions'][0]['revid'],
                  evidence=ev, career_start_year=start,
                  career_end=clean(f.get('career_end', f.get('retired',''))),
                  birth_field=clean(f.get('birth_date','')),
                  nationality_field=clean(f.get('nationality',f.get('country',''))))
    result['name'] = re.sub(r'\s*\([^)]*\)\s*$', '', page['title'])
    result['wikipedia_source_url'] = f"https://en.wikipedia.org/w/index.php?oldid={result['wikipedia_revision']}"
    return result, None


def wiki_batch(rows, sport, batch):
    if len(rows)>20 and not (OUT/'raw'/f'wiki/{sport}-{batch:03}.json').exists():
        pages=[]
        for part,offset in enumerate(range(0,len(rows),20)):
            chunk=rows[offset:offset+20]
            body=cached_get('https://en.wikipedia.org/w/api.php',
                {'action':'query','format':'json','formatversion':2,'redirects':1,
                 'titles':'|'.join(r['title'] for r in chunk),'prop':'revisions|pageprops',
                 'rvprop':'ids|timestamp|content','rvslots':'main'},
                tag=f'wiki/chunks/{sport}-{batch:03}-{part}.json')
            if 'error' in body: raise ValueError(body['error'])
            pages.extend(body['query']['pages'])
        return {'query':{'pages':pages}}
    return cached_get('https://en.wikipedia.org/w/api.php',
        {'action':'query','format':'json','formatversion':2,'redirects':1,
         'titles':'|'.join(r['title'] for r in rows), 'prop':'revisions|pageprops',
         'rvprop':'ids|timestamp|content','rvslots':'main'},
        tag=f'wiki/{sport}-{batch:03}.json')


def preframe():
    excluded_names = {p['wikipedia_title'].replace('_',' ') for p in
                      json.loads((ROOT/'data/factual_recall/pilot10.json').read_text())['people']}
    for sport in SPORTS:
        rows = json.loads((OUT/f'frame-{sport}.json').read_text())
        grouped = {}
        for row in rows:
            qid = row['p'].rsplit('/',1)[-1]
            if qid not in grouped:
                grouped[qid] = dict(row, qid=qid,
                    title=unquote(row['article'].split('/wiki/',1)[-1]).replace('_',' '))
        order = sorted(grouped.values(),key=lambda r:rank_key(sport,r['qid']))
        order = [r for r in order if r['title'] not in excluded_names]
        qualified, excluded = [], []
        for batch, offset in enumerate(range(0,len(order),40)):
            subset = order[offset:offset+40]
            body = wiki_batch(subset,sport,batch)
            if 'error' in body:
                raise ValueError(body['error'])
            pages = {p.get('pageprops',{}).get('wikibase_item'):p
                     for p in body['query']['pages']}
            for row in subset:
                value, reason = prequalify(sport,row,pages.get(row['qid'],{}))
                if value is None:
                    excluded.append(dict(qid=row['qid'],name=row['title'],reason=reason))
                else:
                    qualified.append(value)
                if len(qualified)==200:
                    break
            print(sport,'scanned',offset+len(subset),'qualified',len(qualified),flush=True)
            if len(qualified)==200:
                break
        (OUT/f'prefame-{sport}.json').write_text(json.dumps(qualified,ensure_ascii=False,indent=2)+'\n')
        (OUT/f'pre-exclusions-{sport}.json').write_text(json.dumps(excluded,ensure_ascii=False,indent=2)+'\n')


def popularity():
    for sport in SPORTS:
        people = json.loads((OUT/f'prefame-{sport}.json').read_text())
        values=[]
        for i,row in enumerate(people):
            title=row['wikipedia_title'].replace(' ','_')
            url='https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user/'+quote(title,safe='')+'/monthly/2022010100/2024123100'
            try:
                body=cached_get(url,tag=f'pageviews/{row["qid"]}.json',timeout=40)
                items=body['items']
                expected={f'{y}{m:02}0100' for y in [2022,2023,2024] for m in range(1,13)}
                actual=[x['timestamp'] for x in items]
                if len(actual)!=36 or set(actual)!=expected:
                    raise ValueError(f'months:{len(actual)}')
                annual={str(y):sum(x['views'] for x in items if x['timestamp'].startswith(str(y))) for y in [2022,2023,2024]}
                mean={y:annual[y]/(366 if y=='2024' else 365) for y in annual}
                import math
                value=dict(row,annual_views=annual,annual_daily_means=mean,
                    median_daily_views=statistics.median(mean.values()),
                    fame_log1p=math.log1p(statistics.median(mean.values())),
                    total_views=sum(annual.values()),pageviews_url=url,
                    popularity_status='complete_36_months')
            except Exception as e:
                value=dict(row,popularity_status='missing',popularity_error=str(e))
            values.append(value)
            if (i+1)%20==0:
                print(sport,'pageviews',i+1,'/',len(people),flush=True)
        (OUT/f'popularity-{sport}.json').write_text(json.dumps(values,ensure_ascii=False,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['frames','preframe','popularity'], required=True)
    parser.add_argument('--sports', nargs='+', choices=list(PROPERTIES))
    args = parser.parse_args()
    if args.sports: SPORTS=args.sports
    globals()[args.stage]()
