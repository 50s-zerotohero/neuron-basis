#!/usr/bin/env python3
"""Approved metadata stage only: existing 249 + 100 new IDs in each of 4 sports.

Never loads models or screening answers. Original files and frozen release are
read-only inputs; all HTTP evidence and derived metadata use a separate version.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import gzip
import json
from pathlib import Path
import re
import sys
import time
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import audit_supplement_titles as audit
from scripts.freeze_supplement_title_audit import verify as verify_frozen

OUT = ROOT / 'data/factual_recall/supplement-expansion-metadata-v3'
OLD = ROOT / 'data/factual_recall/cohort100'
SPORTS = ('basketball', 'tennis', 'golf', 'ice_hockey')


class HttpFailure(ValueError):
    def __init__(self, envelope, ref):
        super().__init__(f'HTTP {envelope["status_code"]}: {envelope["url"]}')
        self.envelope = envelope
        self.ref = ref


class EvidenceClient(audit.Client):
    """Shared rate-limited JSON/HTML client; separate cache, no provider bypass."""
    def get(self, url, **params):
        import requests
        identity = json.dumps([url, params], sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(identity.encode()).hexdigest()
        path = OUT / 'http' / f'{key}.json.gz'
        if path.exists():
            with gzip.open(path, 'rt') as f:
                envelope = json.load(f)
            if envelope['status_code'] != 200:
                raise HttpFailure(envelope, key)
            if 'error' in envelope['body']:
                raise ValueError(envelope['body']['error'])
            return envelope['body'], key
        if self.offline:
            raise ValueError(f'Uncached request in offline mode: {key}')
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
            self.local.session.headers.update({'User-Agent': audit.UA})
        for attempt in range(8):
            with self.lock:
                scheduled = max(time.monotonic(), self.next_request)
                self.next_request = scheduled + .65
            time.sleep(max(0, scheduled-time.monotonic()))
            try:
                response = self.local.session.get(url, params=params, timeout=60)
            except requests.RequestException:
                if attempt == 7:
                    raise
                time.sleep(min(30, 2**attempt))
                continue
            try:
                body = response.json()
            except ValueError:
                body = {'html': response.text}
            envelope = dict(url=response.url, retrieved_at=audit.now(), status_code=response.status_code,
                response_sha256=hashlib.sha256(response.content).hexdigest(), body=body,
                retry_after=response.headers.get('Retry-After'))
            path.parent.mkdir(parents=True, exist_ok=True)
            dest = path if response.status_code in (200, 403, 404) else path.with_name(f'{key}.attempt{attempt}.{time.time_ns()}.json.gz')
            with gzip.open(dest, 'wt') as f:
                json.dump(envelope, f, ensure_ascii=False)
            if response.status_code in (429, 500, 502, 503, 504):
                from email.utils import parsedate_to_datetime
                retry = response.headers.get('Retry-After', '')
                try:
                    delay = float(retry)
                except ValueError:
                    try:
                        delay = max(0, parsedate_to_datetime(retry).timestamp()-time.time())
                    except (ValueError, TypeError):
                        delay = min(120, 5*2**attempt)
                with self.lock:
                    self.next_request = max(self.next_request, time.monotonic()+delay)
                continue
            if response.status_code != 200:
                raise HttpFailure(envelope, key)
            if isinstance(body, dict) and 'error' in body:
                raise ValueError(body['error'])
            return body, key
        raise ValueError(f'Retries exhausted: {url}')


def read(path):
    return json.loads(path.read_text())


def order_key(sport, qid, stage='source-confirm', stratum=''):
    return hashlib.sha256(f'20261226|supplement-expansion-v3|{stage}|{sport}|{stratum}|{qid}'.encode()).hexdigest()


def initialize():
    receipt = verify_frozen()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        protocol = read(OUT / 'protocol.json')
        assert audit.sha(OUT / 'existing249.json') == protocol['existing_roster_sha256']
        assert audit.sha(OUT / 'new400.json') == protocol['new_roster_sha256']
        return protocol
    with (OLD / 'eligible-pool.csv').open(encoding='utf-8-sig', newline='') as f:
        pool = list(csv.DictReader(f))
    original = read(OLD / 'cohort100-candidates.json')['people']
    supplement = read(ROOT / 'data/factual_recall/supplement-screening-v1/dataset.json')['people']
    measured = {p['qid'] for p in original + supplement}
    existing = [dict(p, source_cohort='original_735') for p in pool
                if p['sport'] in SPORTS and p['qid'] not in measured]
    assert len(existing) == 249
    assert Counter(p['sport'] for p in existing) == dict(basketball=64, tennis=69, golf=65, ice_hockey=51)
    pilot = read(ROOT / 'data/factual_recall/pilot10.json')['people']
    pilot_titles = {p['wikipedia_title'].replace('_', ' ').casefold() for p in pilot}
    pilot_names = {p['name'].casefold() for p in pilot}
    reviewed = set()
    for sport in ('basketball', 'baseball', 'tennis', 'golf', 'ice_hockey'):
        for filename in (f'prefame-{sport}.json', f'pre-exclusions-{sport}.json'):
            reviewed.update(p['qid'] for p in read(OLD / filename))
    new = []
    already = reviewed | measured | {p['qid'] for p in pool}
    frame_hashes = {}
    for sport in SPORTS:
        path = OLD / f'frame-{sport}.json'
        frame_hashes[str(path.relative_to(ROOT))] = audit.sha(path)
        grouped = {}
        for p in read(path):
            qid = p['p'].rsplit('/', 1)[-1]
            title = unquote(p['article'].split('/wiki/', 1)[-1]).replace('_', ' ')
            if qid in already or title.casefold() in pilot_titles or p['label'].casefold() in pilot_names:
                continue
            grouped.setdefault(qid, dict(p, qid=qid, title=title, sport=sport,
                source_cohort='new_source_cohort_2', source_order_key=order_key(sport, qid)))
        chosen = sorted(grouped.values(), key=lambda p: p['source_order_key'])[:100]
        assert len(chosen) == 100
        new.extend(chosen)
        already.update(p['qid'] for p in chosen)
    assert len(new) == 400 and len({p['qid'] for p in new}) == 400
    assert not {p['qid'] for p in existing} & {p['qid'] for p in new}
    audit.save(OUT / 'existing249.json', dict(people=sorted(existing, key=lambda p: order_key(p['sport'], p['qid'], 'existing-audit'))))
    audit.save(OUT / 'new400.json', dict(people=new))
    cuts = read(OLD / 'sampling-summary.json')
    protocol = dict(version=3, status='metadata_collection_authorized_only', frozen_release=receipt['release_id'],
        audit_cutoff_utc=audit.now(), window_start=audit.START, window_end_exclusive=audit.END,
        active_sports=SPORTS, existing_people=249, new_source_attempts_per_sport=100,
        new_source_attempts=400, order_recipe='SHA256(20261226|supplement-expansion-v3|stage|sport|stratum|QID)',
        new_source_stage='source-confirm', fame_thresholds=cuts,
        title_audit_method='Same historical anchors, page-ID-matched move chain, daily move sensitivity, and frozen cutpoints as v2',
        official_policy='Existing source qualification criteria; NBA/ATP access limitations disclosed, no fabricated official observation',
        cap_means='100 attempted QIDs per sport, including exclusions and unresolved; never refill after results',
        model_screening_authorized=False, heldout_authorized=False, interventions_authorized=False,
        model_calls=0, frame_hashes=frame_hashes,
        existing_roster_sha256=audit.sha(OUT / 'existing249.json'), new_roster_sha256=audit.sha(OUT / 'new400.json'))
    audit.save(OUT / 'protocol.json', protocol)
    return protocol


def title_stage(client, protocol, rows):
    ids = [int(r['pageid']) for r in rows]
    print(f'{audit.now()} Title metadata: {len(rows)} people', flush=True)
    roots = audit.metadata(client, ids)
    nodes = dict(roots)
    for depth in range(20):
        pending = sorted({r['pageid'] for p in nodes.values() for r in p.get('redirects', [])} - nodes.keys())
        if not pending:
            break
        nodes.update(audit.metadata(client, pending))
    else:
        raise ValueError('Redirect depth exceeded')
    stage = 'existing249' if rows and rows[0]['source_cohort'] == 'original_735' else 'new-qualified'
    audit.save(OUT / f'redirect-metadata-{stage}.json', dict(nodes=nodes, root_ids=ids, assembled_at=audit.now()))
    cuts = {p['sport']: p['fame_log1p_cutpoints'] for p in protocol['fame_thresholds']}
    counts = Counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {}
        for row in rows:
            person = dict(qid=row['qid'], name=row['name'], sport=row['sport'],
                fame_stratum=row['fame_stratum'], fame_log1p=float(row['fame_log1p']),
                median_daily_views=float(row['median_daily_views']))
            futures[executor.submit(audit.audit_person, client, person, row, roots.get(int(row['pageid'])),
                                    nodes, protocol, cuts[row['sport']])] = row
        for i, future in enumerate(as_completed(futures), 1):
            result = future.result()
            counts[result['audit_status']] += 1
            print(f'{audit.now()} {stage} {i}/{len(rows)} {result["name"]}: '
                  f'{result["audit_status"]} {result["original_fame_stratum"]}->{result.get("revised_fame_stratum")} '
                  f'{result.get("error", "")}', flush=True)
            audit.save(OUT / f'progress-{stage}.json', dict(completed=i, total=len(rows), counts=counts, updated_at=audit.now()))
    audit.complete_unresolved_evidence(client, protocol)
    print(f'{audit.now()} {stage} done: {dict(counts)}', flush=True)


def resolve_bare_name(body, name):
    redirects = {p['from']: p['to'] for key in ('normalized', 'converted', 'redirects')
                 for p in body.get('query', {}).get(key, [])}
    seen = set()
    while name in redirects and name not in seen:
        seen.add(name)
        name = redirects[name]
    if name in seen:
        return None
    pages = {p['title']: p for p in body.get('query', {}).get('pages', [])}
    return pages.get(name, {}).get('pageprops', {}).get('wikibase_item')


def multisport_contexts(text, sport):
    # These are review flags, not a claim of professional multi-sport status.
    patterns = dict(basketball=r'baseball|American football|\bNFL\b|minor league|ice hockey|professional tennis|professional golf',
        tennis=r'professional (?:football|baseball|basketball|golf|ice hockey)|(?:played|signed).{0,35}(?:minor league|\bNFL\b|\bMLB\b|\bNBA\b|\bNHL\b)',
        golf=r'professional (?:football|baseball|basketball|tennis|ice hockey)|(?:played|signed).{0,35}(?:minor league|\bNFL\b|\bMLB\b|\bNBA\b|\bNHL\b)',
        ice_hockey=r'professional (?:football|baseball|basketball|tennis|golf)|minor league baseball|\bNFL\b|\bMLB\b|\bNBA\b')
    hits = []
    for match in re.finditer(patterns[sport], text, re.I):
        excerpt = re.sub(r'\s+', ' ', text[max(0, match.start()-150):match.end()+220])
        if excerpt not in hits:
            hits.append(excerpt)
    return hits[:15]


def apply_multisport_review(person, review):
    """Resolve only the review flag; preserve every other qualification failure."""
    reasons = [r for r in (person.get('source_reason') or '').split(';') if r]
    if not review or 'multisport_context_review_pending' not in reasons:
        return dict(person)
    reasons.remove('multisport_context_review_pending')
    if review['exclude']:
        reasons.append('documented_professional_multisport')
    return dict(person, multisport_review=review,
        multisport_review_status='reviewed_excluded' if review['exclude'] else 'reviewed_no_other_professional_sport_evidence',
        source_eligible=not reasons, source_status='not_qualified' if reasons else 'qualified',
        source_reason=';'.join(reasons) or None)


def source_stage(client, protocol):
    import collect_cohort100_sources as original_collector
    import verify_cohort100_sources as original_verifier
    original_verifier.OUT = OUT
    nba_map_path = OLD / 'raw/official/nba-bbref-map.json'
    nba_map = read(nba_map_path)
    audit.save(OUT / 'inherited/nba-bbref-map.json', dict(
        inherited_from=str(nba_map_path.relative_to(ROOT)), inherited_sha256=audit.sha(nba_map_path), **nba_map))
    attempted = read(OUT / 'new400.json')['people']
    pages = {}
    page_refs = {}
    for sport in SPORTS:
        subset = [p for p in attempted if p['sport'] == sport]
        for offset in range(0, len(subset), 20):
            chunk = subset[offset:offset+20]
            body, ref = client.query(titles='|'.join(p['title'] for p in chunk), redirects=1,
                prop='info|pageprops|revisions', rvprop='ids|timestamp|content', rvslots='main')
            page_refs.update({p['qid']:ref for p in chunk})
            audit.save(OUT / 'raw/wiki' / f'{sport}-{offset:03}.json', dict(http_ref=ref, body=body))
            for page in body['query']['pages']:
                qid = page.get('pageprops', {}).get('wikibase_item')
                if qid:
                    pages[qid] = page
                    page_refs[qid] = ref
        print(f'{audit.now()} Source article retrieval {sport}: {len(subset)} attempted', flush=True)

    def compat_cached(url, params=None, *, tag, **ignored):
        if tag == 'official/nba-bbref-map.json':
            return nba_map['body']
        return client.get(url, **(params or {}))[0]

    def official_page(url, qid, sport):
        try:
            body, ref = client.get(url)
            status = 200
        except HttpFailure as exc:
            body, ref, status = exc.envelope['body'], exc.ref, exc.envelope['status_code']
        obj = dict(url=url, http_status=status, http_ref=ref)
        if status == 200:
            match = re.search(r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>', body.get('html', ''), re.S)
            if match:
                props = json.loads(match[1]).get('props', {}).get('pageProps', {})
                obj['profile'] = props.get('playerProfile', {})
                obj['data'] = [q['state']['data'] for q in props.get('dehydratedState', {}).get('queries', [])
                               if 'playerProfileCareer' in str(q.get('queryKey', ''))]
            else:
                obj['parse_error'] = 'no_next_data'
        audit.save(OUT / 'official-pages' / f'{qid}.json', obj)
        return obj

    original_verifier.cached_get = compat_cached
    original_verifier.official_page = official_page
    provisional = []
    output = []
    for p in attempted:
        page = pages.get(p['qid'], {})
        value, reason = original_collector.prequalify(p['sport'], p, page)
        base = dict(p, source_status='not_qualified', source_eligible=False,
                    source_article_http_ref=page_refs.get(p['qid']), source_reason=reason)
        if value is None:
            output.append(base)
        else:
            provisional.append(dict(base, **value))
    # A name is fixed from its article before any model call; resolve all aliases.
    identities = {}
    for offset in range(0, len(provisional), 20):
        chunk = provisional[offset:offset+20]
        body, ref = client.query(titles='|'.join(p['name'] for p in chunk), redirects=1, prop='pageprops')
        for p in chunk:
            identities[p['qid']] = dict(bare_name_entity=resolve_bare_name(body, p['name']), http_ref=ref)

    def qualify(p):
        path = OUT / 'source-people' / f'{p["qid"]}.json'
        if path.exists():
            return read(path)
        row = dict(p)
        try:
            ident = identities[p['qid']]
            row['identity'] = ident
            row['bare_name_identity_matches'] = ident['bare_name_entity'] == p['qid']
            if p['sport'] == 'basketball':
                row.update(official_eligible=False, official_evidence={},
                    official_source_url=f'https://www.nba.com/player/{p["id"]}',
                    official_status='nba_prior_access_restricted_not_individually_refetched')
                row = original_verifier.nba_fallback([row])[0]
                row['official_status'] = ('wikipedia_nba_career_corroborated_prior_access_restricted'
                    if row['official_eligible'] else 'nba_career_qualification_unresolved')
                row['official_evidence']['official_direct_access'] = 'Prior audit observed HTTP 403; this person was not individually fetched'
            else:
                row = original_verifier.verify_row(p['sport'], row)
            text = pages[p['qid']]['revisions'][0]['slots']['main']['content']
            row['multisport_contexts'] = multisport_contexts(text, p['sport'])
            row['multisport_review_status'] = 'needs_review' if row['multisport_contexts'] else 'not_flagged'
            reasons = []
            if not row['bare_name_identity_matches']:
                reasons.append('bare_name_ambiguous_or_wrong_entity')
            if not row['official_eligible']:
                reasons.append('sport_date_qualification_unresolved')
            if row['multisport_contexts']:
                reasons.append('multisport_context_review_pending')
            row.update(source_eligible=not reasons, source_status='qualified' if not reasons else 'not_qualified',
                       source_reason=';'.join(reasons) or None)
        except Exception as exc:
            row.update(source_eligible=False, source_status='unresolved', source_reason=f'{type(exc).__name__}: {exc}')
        audit.save(path, row)
        return row

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(qualify, p) for p in provisional]
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            output.append(row)
            print(f'{audit.now()} Source {i}/{len(provisional)} {row["name"]}: {row["source_status"]} {row["source_reason"]}', flush=True)
    assert len(output) == 400 and len({p['qid'] for p in output}) == 400
    order = {p['qid']:i for i,p in enumerate(attempted)}
    output.sort(key=lambda p:order[p['qid']])
    audit.save(OUT / 'source-confirmation400.json', dict(people=output))
    print(f'{audit.now()} Source 400 complete: {dict(Counter(p["source_status"] for p in output))}', flush=True)


def prepare_new_titles(client, protocol):
    from neuron_basis.cohort_sampling import summarize_months
    from neuron_basis.title_history import classify
    confirmed = read(OUT / 'source-confirmation400.json')['people']
    reviews = read(OUT / 'multisport-review.json') if (OUT / 'multisport-review.json').exists() else {'reviews':[]}
    review_map = {p['qid']:p for p in reviews['reviews']}
    cuts = {p['sport']:p['fame_log1p_cutpoints'] for p in protocol['fame_thresholds']}
    ready = []
    print(f'{audit.now()} Preparing current-title reference series after source and context review', flush=True)
    for p in confirmed:
        p = apply_multisport_review(p, review_map.get(p['qid']))
        if not p['source_eligible']:
            continue
        try:
            items, ref = audit.pageviews(client, p['wikipedia_title'])
            stats = summarize_months(items)
            row = dict(p, **stats, original_title_series_http_ref=ref,
                       fame_stratum=classify(stats['fame_log1p'], cuts[p['sport']]))
            row['annual_views'] = json.dumps(stats['annual_views'])
            ready.append(row)
            if len(ready) % 10 == 0:
                print(f'{audit.now()} Current-title series ready: {len(ready)}', flush=True)
        except Exception as exc:
            audit.save(OUT / 'new-title-prerequisite-errors' / f'{p["qid"]}.json', dict(
                qid=p['qid'], name=p['name'], sport=p['sport'], error=str(exc)))
            print(f'{audit.now()} Current-title prerequisite unresolved {p["name"]}: {exc}', flush=True)
    audit.save(OUT / 'new-qualified.json', dict(people=ready))
    return ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['existing', 'new-sources', 'new-titles'])
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    protocol = initialize()
    # Reuse proven audit functions with an explicitly different output root.
    # The frozen v2 collector main() and freeze() functions are never called.
    audit.OUT = OUT
    client = EvidenceClient(offline=args.offline)
    if args.stage == 'existing':
        title_stage(client, protocol, read(OUT / 'existing249.json')['people'])
    elif args.stage == 'new-sources':
        source_stage(client, protocol)
    else:
        title_stage(client, protocol, prepare_new_titles(client, protocol))


if __name__ == '__main__':
    main()
