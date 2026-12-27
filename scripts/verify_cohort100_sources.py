"""Verify official sport records and article identity, without model inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neuron_basis.cohort_sampling import atp_peak_evidence_eligible

from collect_cohort100_sources import OUT, PROPERTIES, SESSION, cached_get, field_map, clean


def nba_fallback(rows):
    query='SELECT DISTINCT ?p ?bbref WHERE { ?p wdt:P3647 ?nba; wdt:P2685 ?bbref. }'
    data=cached_get('https://query.wikidata.org/sparql',{'query':query,'format':'json'},tag='official/nba-bbref-map.json')
    refs={x['p']['value'].rsplit('/',1)[-1]:x['bbref']['value'] for x in data['results']['bindings']}
    pages={}
    for file in (OUT/'raw/wiki').glob('basketball-*.json'):
        for p in json.loads(file.read_text())['body']['query']['pages']:
            pages[p.get('pageprops',{}).get('wikibase_item')]=p
    for row in rows:
        if row['official_eligible']:continue
        p=pages.get(row['qid'],{})
        text=p.get('revisions',[{}])[0].get('slots',{}).get('main',{}).get('content','')
        f=field_map(text)
        league=clean(f.get('stats_league',f.get('stat_league','')))
        stat=clean(f.get('stat_value1',f.get('stat1value','')))
        bbref=refs.get(row['qid'])
        # Both independent authority identifiers and documented team histories,
        # or explicit NBA career totals, are required when NBA blocks retrieval.
        teams=[]
        for k,v in f.items():
            if re.fullmatch('team[0-9]+',k):
                years=clean(f.get(k.replace('team','years'),''))
                teams.append((clean(v),years))
        nba_teams=['Atlanta Hawks','Boston Celtics','Brooklyn Nets','New Jersey Nets',
          'Charlotte Hornets','Chicago Bulls','Cleveland Cavaliers','Dallas Mavericks',
          'Denver Nuggets','Detroit Pistons','Golden State Warriors','Philadelphia Warriors',
          'San Francisco Warriors','Houston Rockets','San Diego Rockets','Indiana Pacers',
          'Los Angeles Clippers','San Diego Clippers','Buffalo Braves','Los Angeles Lakers',
          'Minneapolis Lakers','Memphis Grizzlies','Vancouver Grizzlies','Miami Heat',
          'Milwaukee Bucks','Minnesota Timberwolves','New Orleans Pelicans','New Orleans Hornets',
          'New Orleans/Oklahoma City Hornets','New York Knicks','Oklahoma City Thunder',
          'Orlando Magic','Philadelphia 76ers','Syracuse Nationals','Phoenix Suns',
          'Portland Trail Blazers','Sacramento Kings','Kansas City Kings','Cincinnati Royals',
          'San Antonio Spurs','Toronto Raptors','Utah Jazz','New Orleans Jazz','Washington Wizards',
          'Washington Bullets','Baltimore Bullets','Seattle SuperSonics','Charlotte Bobcats',
          'St. Louis Hawks','Milwaukee Hawks','Rochester Royals','Kansas City–Omaha Kings']
        histories=[(name,yrs) for name,yrs in teams if name.lstrip('→ ') in nba_teams
                   and (m:=re.search(r'\b(19\d{2}|20\d{2})\b',yrs)) and int(m[1])<=2019]
        good=('NBA' in league and bool(re.search(r'\d',stat))) or (bool(bbref) and bool(histories))
        row['official_eligible']=good
        row['official_status']='wikipedia_nba_career_corroborated_official_page_403' if good else 'nba_career_qualification_unresolved'
        row['official_evidence'].update(wikipedia_nba_stats_league=league,wikipedia_career_stat=stat,
            nba_team_history_before_2020=histories,basketball_reference_id=bbref,
            official_direct_access='HTTP 403; not treated as negative playing evidence')
        if bbref:row['additional_stats_source_url']=f'https://www.basketball-reference.com/players/{bbref[0]}/{bbref}.html'
    return rows


def official_page(url, qid, sport):
    path=OUT/'raw/official'/f'{sport}-{qid}.json'
    if path.exists(): return json.loads(path.read_text())
    for attempt in range(4):
        r=SESSION.get(url,timeout=35)
        if r.status_code in (429,502,503,504):
            delay=r.headers.get('Retry-After','')
            time.sleep(min(60,max(5,int(delay) if delay.isdigit() else 5*2**attempt)))
            continue
        break
    record={'url':url,'final_url':r.url,'http_status':r.status_code,
            'retrieved_at':datetime.now(timezone.utc).isoformat(),
            'response_sha256':hashlib.sha256(r.content).hexdigest()}
    if r.status_code==200:
        m=re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',r.text)
        if m:
            props=json.loads(m[1]).get('props',{}).get('pageProps',{})
            # Keep only relevant public athlete records, not request metadata.
            if sport=='basketball':
                record['data']=props.get('player',{}).get('info',{})
            elif sport=='golf':
                record['profile']=props.get('playerProfile',{})
                record['data']=[q['state']['data'] for q in props.get('dehydratedState',{}).get('queries',[])
                                if 'playerProfileCareer' in str(q.get('queryKey',''))]
        else: record['parse_error']='no_next_data'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    time.sleep(0.3)
    return record


def verify_row(sport,row):
    pid=row['id'];qid=row['qid']
    slug=re.sub(r'[^a-z0-9]+','-',row['name'].lower()).strip('-')
    if sport=='basketball':
        url=f'https://www.nba.com/player/{pid}/{slug}'
        obj=official_page(url,qid,sport);d=obj.get('data',{})
        seasons=[int(s[1:]) for s in d.get('SEASONS',[]) if len(s)==5 and s.startswith('2')]
        first=min(seasons) if seasons else None
        good=d.get('NBA_FLAG')=='Y' and d.get('GAMES_PLAYED_FLAG')=='Y' and first is not None and first<=2019
        evidence={'official_name':d.get('DISPLAY_FIRST_LAST'),'first_regular_season_start':first,
                  'NBA_FLAG':d.get('NBA_FLAG'),'GAMES_PLAYED_FLAG':d.get('GAMES_PLAYED_FLAG'),
                  'official_birthdate':d.get('BIRTHDATE'),'official_country':d.get('COUNTRY')}
        status='official_regular_season_verified' if good else 'official_pre2021_appearance_not_verified'
    elif sport=='baseball':
        url=f'https://www.mlb.com/player/{pid}'
        api=f'https://statsapi.mlb.com/api/v1/people/{pid}'
        d=cached_get(api,tag=f'official/mlb-api-{qid}.json').get('people',[{}])[0]
        debut=d.get('mlbDebutDate','')
        good=bool(debut) and debut<='2020-12-31'
        evidence={'official_name':d.get('fullName'),'mlb_debut_date':debut,
                  'official_birthdate':d.get('birthDate'),'official_country':d.get('birthCountry'),
                  'api_url':api}
        status='official_mlb_debut_verified' if good else 'official_pre2021_appearance_not_verified'
    elif sport=='ice_hockey':
        url=f'https://www.nhl.com/player/{pid}'
        api=f'https://api-web.nhle.com/v1/player/{pid}/landing'
        d=cached_get(api,tag=f'official/nhl-api-{qid}.json')
        seasons=[x for x in d.get('seasonTotals',[]) if x.get('leagueAbbrev')=='NHL'
                 and x.get('gameTypeId')==2 and x.get('gamesPlayed',0)>0]
        first=min([x['season'] for x in seasons],default=None)
        good=first is not None and first<=20192020
        evidence={'official_name':d.get('firstName',{}).get('default','')+' '+d.get('lastName',{}).get('default',''),
                  'first_regular_season':first,'career_regular_season_games':d.get('careerTotals',{}).get('regularSeason',{}).get('gamesPlayed'),
                  'official_birthdate':d.get('birthDate'),'official_country':d.get('birthCountry'),
                  'api_url':api}
        status='official_nhl_regular_season_verified' if good else 'official_pre2021_appearance_not_verified'
    elif sport=='golf':
        url=f'https://www.pgatour.com/player/{pid}/{slug}/career?tourCode=R'
        obj=official_page(url,qid,sport)
        tours=[t for x in obj.get('data',[]) for t in x.get('career',[]) if t.get('tourCode')=='R']
        fields={}
        dated_events=[]
        for tour in tours:
            for c in tour.get('careerData',[]):
                for stat in c.get('stats',[]):
                    for entry in stat.get('data',[]):
                        fields[(stat.get('title'),entry.get('label'))]=entry.get('data')
                        if stat.get('title')=='Snapshot':
                            for value in [entry.get('label',''),entry.get('data','')]:
                                dated_events.extend(int(y) for y in re.findall(r'\b(?:19|20)\d{2}\b',str(value)))
                if c.get('title') in ('PGA Tour Wins','Playoff Record'):
                    for entry in c.get('rows',[]):
                        dated_events.extend(int(y) for y in re.findall(r'\b(?:19|20)\d{2}\b',entry.get('label','')))
        starts=fields.get(('Starts','Events'),'0').replace(',','')
        joined=fields.get(('Joined Tour','Tour Card'),'')
        earliest_event=min(dated_events,default=None)
        dated=(joined.isdigit() and int(joined)<=2020) or (earliest_event is not None and earliest_event<=2020)
        good=starts.isdigit() and int(starts)>0 and dated
        evidence={'official_name':obj.get('profile',{}).get('firstName','')+' '+obj.get('profile',{}).get('lastName',''),
                  'pga_tour_starts':starts,'pga_tour_joined_year':joined,
                  'earliest_dated_official_career_evidence':earliest_event,
                  'official_country':obj.get('profile',{}).get('country'),
                  'official_birthdate':obj.get('profile',{}).get('born')}
        status='official_pga_career_verified' if good else 'official_pre2021_pga_record_not_verified'
    else:
        # ATP blocks automated profile retrieval. Keep that explicit; do not
        # replace a 403 with a fabricated official observation.
        url=f'https://www.atptour.com/en/players/-/{pid.lower()}/overview'
        good=atp_peak_evidence_eligible(row['evidence'])
        evidence=dict(row['evidence'],official_id_property='P536',
                      ranking_evidence_source=row['wikipedia_source_url'],
                      official_profile_access='automated_profile_access_403_in_probe; not individually fetched')
        status='wikipedia_rank_verified_official_atp_id_linked' if good else 'historical_or_non_atp_peak_not_qualified'
    return dict(row,official_source_url=url,official_evidence=evidence,
                official_status=status,official_eligible=good)


def official(sports):
    for sport in sports:
        rows=json.loads((OUT/f'prefame-{sport}.json').read_text())
        result=[]
        for i,row in enumerate(rows):
            try: value=verify_row(sport,row)
            except Exception as e:
                value=dict(row,official_eligible=False,official_status='retrieval_error',official_error=str(e))
            result.append(value)
            if (i+1)%20==0: print(sport,'official',i+1,'/',len(rows),flush=True)
        if sport=='basketball':result=nba_fallback(result)
        (OUT/f'official-{sport}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')


def article_audit(sports):
    for sport in sports:
        rows=json.loads((OUT/f'prefame-{sport}.json').read_text())
        result=[]
        for batch,offset in enumerate(range(0,len(rows),40)):
            chunk=rows[offset:offset+40]
            body=cached_get('https://en.wikipedia.org/w/api.php',
                {'action':'query','format':'json','formatversion':2,'redirects':1,
                 'titles':'|'.join(r['name'] for r in chunk),'prop':'pageprops'},
                tag=f'article-identity/{sport}-{batch}.json')
            if 'error' in body:raise ValueError(body['error'])
            pages={p['title']:p for p in body.get('query',{}).get('pages',[])}
            redirects={x['from']:x['to'] for x in body.get('query',{}).get('redirects',[])}
            for row in chunk:
                name=redirects.get(row['name'],row['name'])
                p=pages.get(name,{})
                qid=p.get('pageprops',{}).get('wikibase_item')
                result.append(dict(qid=row['qid'],name=row['name'],bare_name_entity=qid,
                    bare_name_identity_matches=qid==row['qid']))
        (OUT/f'article-audit-{sport}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
        print(sport,'article identity/creation',len(result),flush=True)


def selected_history(sports):
    roster=json.loads((OUT/'cohort100-candidates.json').read_text())['people']
    for i,row in enumerate(roster):
        if row['sport'] not in sports:continue
        body=cached_get('https://en.wikipedia.org/w/api.php',
            {'action':'query','format':'json','formatversion':2,
             'titles':row['wikipedia_title'],'prop':'revisions|redirects',
             'rvprop':'ids|timestamp','rvdir':'newer','rvlimit':1,'rdlimit':'max',
             'list':'logevents','letype':'move','letitle':row['wikipedia_title'],
             'leprop':'ids|title|timestamp|details','lelimit':'max',
             'lestart':'2026-12-27T00:00:00Z','leend':'2022-01-01T00:00:00Z'},
            tag=f'selected-history/{row["qid"]}.json')
        if 'error' in body:raise ValueError(body['error'])
        if (i+1)%10==0:print('selected article history',i+1,'/',len(roster),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['official','article_audit','selected_history'],required=True)
    p.add_argument('--sports',nargs='+',choices=list(PROPERTIES),default=list(PROPERTIES))
    a=p.parse_args();globals()[a.stage](a.sports)
