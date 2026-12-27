#!/usr/bin/env python3
"""Uniform 320-person title audit. Public APIs only; never loads model answers.

Run from the repository root with .venv/bin/python. All HTTP responses, including
failed attempts, are archived separately from the original cohort artifacts.
Restart uses the new audit cache; --offline performs no network requests.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import csv
import gzip
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from neuron_basis.cohort_sampling import summarize_months
from neuron_basis.title_history import START, END, norm, matching_moves, reconstruct, aggregate_days, classify

OUT = ROOT / 'data/factual_recall/supplement-title-audit-v2'
UA = 'Codex/0.164.0 (https://github.com/openai/codex) NeuronBasisResearch/0.1'
WIKI = 'https://en.wikipedia.org/w/api.php'
WD = 'https://www.wikidata.org/w/api.php'
PV = 'https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia.org/all-access/user'


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


class Client:
    def __init__(self, offline=False):
        self.offline = offline
        self.lock = threading.Lock()
        self.next_request = 0.0
        self.local = threading.local()

    def get(self, url, **params):
        import requests
        identity = json.dumps([url, params], sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(identity.encode()).hexdigest()
        path = OUT / 'http' / f'{key}.json.gz'
        if path.exists():
            with gzip.open(path, 'rt') as f:
                cached = json.load(f)
            if cached['status_code'] != 200:
                raise ValueError(f'HTTP {cached["status_code"]}: {url}')
            return cached['body'], key
        if self.offline:
            raise ValueError(f'Uncached request in offline mode: {key}')
        if not hasattr(self.local, 'session'):
            self.local.session = requests.Session()
            self.local.session.headers.update({'User-Agent': UA})
        for attempt in range(8):
            with self.lock:
                scheduled = max(time.monotonic(), self.next_request)
                self.next_request = scheduled + .65
            time.sleep(max(0, scheduled - time.monotonic()))
            try:
                response = self.local.session.get(url, params=params, timeout=90)
            except requests.RequestException:
                if attempt == 7:
                    raise
                time.sleep(min(30, 2 ** attempt))
                continue
            try:
                body = response.json()
            except ValueError:
                body = {'non_json_excerpt': response.text[:1000]}
            envelope = dict(url=response.url, retrieved_at=now(), status_code=response.status_code,
                            response_sha256=hashlib.sha256(response.content).hexdigest(), body=body,
                            retry_after=response.headers.get('Retry-After'))
            path.parent.mkdir(parents=True, exist_ok=True)
            attempt_path = path if response.status_code == 200 or response.status_code == 404 else path.with_name(f'{key}.attempt{attempt}.{time.time_ns()}.json.gz')
            with gzip.open(attempt_path, 'wt') as f:
                json.dump(envelope, f, ensure_ascii=False)
            if response.status_code in (429, 500, 502, 503, 504):
                retry = response.headers.get('Retry-After', '')
                try:
                    delay = float(retry)
                except ValueError:
                    from email.utils import parsedate_to_datetime
                    try:
                        delay = max(0, parsedate_to_datetime(retry).timestamp() - time.time())
                    except (ValueError, TypeError):
                        delay = min(120, 5 * 2 ** attempt)
                with self.lock:
                    self.next_request = max(self.next_request, time.monotonic() + delay)
                continue
            if response.status_code != 200:
                raise ValueError(f'HTTP {response.status_code}: {response.url}')
            if 'error' in body:
                raise ValueError(f'API error {body["error"]}')
            return body, key
        raise ValueError(f'Retries exhausted: {url}')

    def query(self, url=WIKI, **params):
        return self.get(url, action='query', format='json', formatversion=2, **params)


def metadata(client, ids):
    pages = {}
    for offset in range(0, len(ids), 20):
        batch = ids[offset:offset+20]
        continuation = {}
        while True:
            body, key = client.query(pageids='|'.join(map(str, batch)), prop='info|pageprops|redirects',
                                     rdlimit='max', rdprop='pageid|title|fragment', rdnamespace=0,
                                     **continuation)
            for p in body['query']['pages']:
                pid = p.get('pageid', p.get('title'))
                if pid not in pages:
                    pages[pid] = dict(p, redirects=[], http_refs=[])
                pages[pid]['redirects'].extend(p.get('redirects', []))
                pages[pid]['http_refs'].append(key)
            if 'continue' not in body:
                break
            continuation = body['continue']
    return pages


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    protocol = OUT / 'protocol.json'
    source = ROOT / 'data/factual_recall/supplement-screening-v1/dataset.json'
    if not protocol.exists():
        save(protocol, dict(version=2, status='uniform_audit_approved_no_model_execution', people=320,
            source_dataset=str(source.relative_to(ROOT)), source_dataset_sha256=sha(source),
            audit_cutoff_utc=now(), window_start=START, window_end_exclusive=END,
            historical_sitelink_anchors=[START, END],
            uniform_procedure=[
                'Verify current page ID and Wikidata identity; enumerate available incoming redirect chains with pagination',
                'Retrieve Wikidata revisions at both window boundaries for historical enwiki titles',
                'Recursively follow public move logs from both anchors and current title, accepting only original logpage ID',
                'Validate the complete discovered chronological chain against both anchors and current title',
                'Refetch original-title monthly counts and collect historical canonical-title counts for 2022-2024'],
            primary_views='Canonical title on each UTC day; move-day sum of unique same-article canonical titles, without duplicate date/title',
            move_day_sensitivity='Minimum of same-day title counts; ambiguous if lower and primary stratum differ',
            redirect_policy='Inventory current incoming redirects; never indiscriminately sum their past counts',
            classification='Frozen original 735-person sport-specific numeric cutpoints; never requartile this selected 320',
            unresolved='Missing or contradictory identity/history/counts are unresolved; never impute zero',
            model_outcomes='Reuse 640 saved answers unchanged; no model execution or interventions',
            concurrency=3, minimum_request_interval_seconds=.65, retry_after_respected=True))
    preserve = OUT / 'preserved-original.json'
    if not preserve.exists():
        hashes = json.loads((ROOT / 'data/factual_recall/supplement-screening-v1/preserved-original.json').read_text())
        for folder in ('data/factual_recall/supplement-screening-v1', 'results/factual_recall/supplement-screening-v1'):
            for p in (ROOT / folder).rglob('*'):
                if p.is_file():
                    hashes[str(p.relative_to(ROOT))] = sha(p)
        for p in (ROOT / 'data/factual_recall/cohort100').rglob('*'):
            if p.is_file():
                hashes[str(p.relative_to(ROOT))] = sha(p)
        save(preserve, hashes)
    return json.loads(protocol.read_text())


def historical_anchor(client, qid, at):
    body, ref = client.query(WD, titles=qid, prop='revisions', rvprop='ids|timestamp|content',
                             rvslots='main', rvstart=at, rvdir='older', rvlimit=1)
    pages = body.get('query', {}).get('pages', [])
    if len(pages) != 1 or not pages[0].get('revisions'):
        raise ValueError(f'Missing Wikidata revision at {at}')
    rev = pages[0]['revisions'][0]
    entity = json.loads(rev['slots']['main']['content'])
    if entity.get('id') != qid:
        raise ValueError('Historical Wikidata identity mismatch')
    title = entity.get('sitelinks', {}).get('enwiki', {}).get('title')
    if not title:
        raise ValueError(f'Missing historical enwiki sitelink at {at}')
    return dict(at=at, title=norm(title), revid=rev['revid'], timestamp=rev['timestamp'], http_ref=ref)


def pageviews(client, title, granularity='monthly', first='2022010100', last='2024123100'):
    body, ref = client.get(f'{PV}/{quote(title.replace(" ", "_"), safe="")}/{granularity}/{first}/{last}')
    if 'items' not in body:
        raise ValueError('Missing pageview items')
    return body['items'], ref


def audit_person(client, person, rich, page, redirect_nodes, protocol, cuts):
    qid = person['qid']
    path = OUT / 'people' / f'{qid}.json'
    if path.exists():
        return json.loads(path.read_text())
    row = dict(qid=qid, name=person['name'], sport=person['sport'],
               original_fame_stratum=person['fame_stratum'], original_title=rich['wikipedia_title'],
               original_pageid=int(rich['pageid']), original_median_daily_views=person['median_daily_views'],
               original_fame_log1p=person['fame_log1p'], original_annual_views=json.loads(rich['annual_views']),
               audit_status='unresolved', http_refs=[], moves=[], anchors=[])
    try:
        if not page or page.get('missing') or page.get('redirect'):
            raise ValueError('Original page ID missing or currently redirect')
        if page.get('pageprops', {}).get('wikibase_item') != qid:
            raise ValueError('Current page ID/Wikidata identity mismatch')
        row['current_title'] = page['title']
        row['current_lastrevid'] = page['lastrevid']
        row['http_refs'].extend(page['http_refs'])
        # All present redirect chains are audited, but not treated as proof of
        # historical identity and not blindly added to historical traffic.
        incoming = []
        stack = [page]
        seen_ids = {page['pageid']}
        while stack:
            node = stack.pop()
            for redir in node.get('redirects', []):
                rid = redir['pageid']
                incoming.append(dict(redir, target_pageid=node['pageid']))
                if rid not in seen_ids:
                    seen_ids.add(rid)
                    if rid not in redirect_nodes:
                        raise ValueError('Incomplete redirect-chain metadata')
                    stack.append(redirect_nodes[rid])
        row['incoming_redirects'] = incoming
        row['redirect_count'] = len({r['pageid'] for r in incoming})
        for at in (START, END):
            anchor = historical_anchor(client, qid, at)
            row['anchors'].append(anchor)
            row['http_refs'].append(anchor['http_ref'])
        pending = {norm(page['title']), *(a['title'] for a in row['anchors'])}
        queried = set()
        all_moves = []
        foreign = []
        while pending - queried:
            title = sorted(pending - queried)[0]
            queried.add(title)
            continuation = {}
            while True:
                body, ref = client.query(list='logevents', letype='move', letitle=title,
                    leprop='ids|title|timestamp|details', lelimit='max',
                    lestart=protocol['audit_cutoff_utc'], leend=START, **continuation)
                row['http_refs'].append(ref)
                events = body['query']['logevents']
                foreign.extend(e for e in events if int(e.get('logpage', 0)) != int(rich['pageid']))
                accepted = matching_moves(events, rich['pageid'])
                all_moves.extend(accepted)
                for event in accepted:
                    pending.update((norm(event['title']), norm(event['params']['target_title'])))
                if 'continue' not in body:
                    break
                continuation = body['continue']
        moves = matching_moves(all_moves, rich['pageid'])
        row.update(moves=moves, move_log_titles_queried=sorted(queried),
                   foreign_move_logs=foreign, move_log_discovery_complete=True)
        days = reconstruct(row['anchors'][0]['title'], row['anchors'][1]['title'],
                           page['title'], moves, protocol['audit_cutoff_utc'])
        row['historical_titles'] = sorted({t for titles in days.values() for t in titles})
        row['move_days_in_window'] = [d for d, titles in days.items() if len(titles) > 1]
        items, ref = pageviews(client, rich['wikipedia_title'])
        row['http_refs'].append(ref)
        row['original_title_refetched'] = summarize_months(items)
        if not row['move_days_in_window']:
            title = days['2022010100'][0]
            items, ref = pageviews(client, title)
            row['http_refs'].append(ref)
            corrected = lower = summarize_months(items)
        else:
            series = {}
            for title in row['historical_titles']:
                required = sorted(d for d, titles in days.items() if title in titles)
                items, ref = pageviews(client, title, 'daily', required[0], required[-1])
                row['http_refs'].append(ref)
                values = {}
                for item in items:
                    if item.get('agent') != 'user' or item.get('access') != 'all-access' or item.get('project') not in ('en.wikipedia', 'en.wikipedia.org'):
                        raise ValueError('Incorrect daily pageview scope')
                    if item['timestamp'] in values:
                        raise ValueError('Duplicate daily count')
                    values[item['timestamp']] = item['views']
                if not set(required) <= set(values):
                    raise ValueError('Missing required daily pageviews')
                series[title] = values
            corrected, lower = aggregate_days(days, series)
        row['corrected'] = corrected
        row['move_day_lower'] = lower
        high_q = classify(corrected['fame_log1p'], cuts)
        low_q = classify(lower['fame_log1p'], cuts)
        row['primary_stratum'] = high_q
        row['lower_stratum'] = low_q
        row['revised_fame_stratum'] = high_q if low_q == high_q else None
        row['audit_status'] = 'resolved' if low_q == high_q else 'move_day_class_ambiguous'
        row['original_title_counts_changed'] = row['original_annual_views'] != row['original_title_refetched']['annual_views']
        row['historical_title_differs'] = row['historical_titles'] != [norm(rich['wikipedia_title'])]
    except Exception as exc:
        row['error'] = f'{type(exc).__name__}: {exc}'
    row['completed_at'] = now()
    row['http_refs'] = sorted(set(row['http_refs']))
    save(path, row)
    return row


def complete_unresolved_evidence(client, protocol):
    """Apply the same evidence-completion rule to every unresolved record.

    This records independent checks even when an early anchor is absent; it
    never fills a missing title or changes a participant's fame classification.
    """
    for path in sorted((OUT / 'people').glob('*.json')):
        row = json.loads(path.read_text())
        if row['audit_status'] == 'resolved' or row.get('unresolved_evidence_complete'):
            continue
        save(OUT / 'initial-unresolved' / path.name, row)
        evidence = {}
        anchors = []
        for at in (START, END):
            try:
                anchor = historical_anchor(client, row['qid'], at)
                anchors.append(anchor)
                row['http_refs'].append(anchor['http_ref'])
            except Exception as exc:
                evidence[f'anchor_error_{at}'] = str(exc)
        row['anchors'] = anchors
        for label, params in (
            ('first_article_revision', dict(rvdir='newer')),
            ('article_revision_at_window_start', dict(rvdir='older', rvstart=START)),
        ):
            try:
                body, ref = client.query(pageids=row['original_pageid'], prop='revisions',
                                         rvprop='ids|timestamp', rvlimit=1, **params)
                row['http_refs'].append(ref)
                evidence[label] = body['query']['pages'][0].get('revisions', [])
            except Exception as exc:
                evidence[label + '_error'] = str(exc)
        pending = {row['original_title'], *(a['title'] for a in anchors)}
        if row.get('current_title'):
            pending.add(row['current_title'])
        queried = set()
        events = []
        foreign = []
        try:
            while pending - queried:
                title = sorted(pending - queried)[0]
                queried.add(title)
                continuation = {}
                while True:
                    body, ref = client.query(list='logevents', letype='move', letitle=title,
                        leprop='ids|title|timestamp|details', lelimit='max',
                        lestart=protocol['audit_cutoff_utc'], leend=START, **continuation)
                    row['http_refs'].append(ref)
                    found = body['query']['logevents']
                    foreign.extend(e for e in found if int(e.get('logpage', 0)) != row['original_pageid'])
                    accepted = matching_moves(found, row['original_pageid'])
                    events.extend(accepted)
                    for event in accepted:
                        pending.update((norm(event['title']), norm(event['params']['target_title'])))
                    if 'continue' not in body:
                        break
                    continuation = body['continue']
            row['moves'] = matching_moves(events, row['original_pageid'])
            row['foreign_move_logs'] = foreign
            row['move_log_titles_queried'] = sorted(queried)
            row['move_log_discovery_complete'] = True
        except Exception as exc:
            evidence['move_log_error'] = str(exc)
        try:
            items, ref = pageviews(client, row['original_title'])
            row['http_refs'].append(ref)
            row['original_title_refetched'] = summarize_months(items)
            row['original_title_counts_changed'] = row['original_annual_views'] != row['original_title_refetched']['annual_views']
        except Exception as exc:
            evidence['original_title_pageviews_error'] = str(exc)
        row['unresolved_evidence'] = evidence
        row['unresolved_evidence_complete'] = True
        row['http_refs'] = sorted(set(row['http_refs']))
        row['completed_at'] = now()
        save(path, row)
        print(f'{now()} Unresolved evidence completed: {row["name"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--complete-unresolved-evidence', action='store_true',
                        help='Collect remaining independent checks for every unresolved person; never reclassifies')
    args = parser.parse_args()
    if (ROOT / 'data/factual_recall/frozen/supplement-title-audit-v2/release.json').exists():
        raise SystemExit('Audit v2 is frozen. Verify with scripts/freeze_supplement_title_audit.py --verify; use a new version for further collection.')
    protocol = freeze()
    client = Client(args.offline)
    if args.complete_unresolved_evidence:
        save(OUT / 'evidence-completion-rule.json', dict(
            applies_to='Every unresolved participant without reading model outcomes',
            checks=['Both historical anchors independently', 'First article revision and existence at window start',
                    'Available title-seeded move chains', 'Original-title pageviews'],
            classification_changes=False, reason='An absent start anchor must not prevent collection of independent evidence'))
        complete_unresolved_evidence(client, protocol)
        return
    people = json.loads((ROOT / 'data/factual_recall/supplement-screening-v1/dataset.json').read_text())['people']
    with (ROOT / 'data/factual_recall/cohort100/eligible-pool.csv').open(encoding='utf-8-sig', newline='') as f:
        pool = {r['qid']: r for r in csv.DictReader(f)}
    cuts = {r['sport']: r['fame_log1p_cutpoints'] for r in json.loads((ROOT / 'data/factual_recall/cohort100/sampling-summary.json').read_text())}
    ids = [int(pool[p['qid']]['pageid']) for p in people]
    print(f'{now()} Collecting root metadata for {len(ids)} IDs', flush=True)
    roots = metadata(client, ids)
    nodes = dict(roots)
    depth = 0
    while True:
        pending = sorted({r['pageid'] for p in nodes.values() for r in p.get('redirects', [])} - nodes.keys())
        if not pending:
            break
        depth += 1
        if depth > 20:
            raise ValueError('Redirect chain depth exceeds safety limit')
        print(f'{now()} Redirect chain depth {depth}: {len(pending)} IDs', flush=True)
        nodes.update(metadata(client, pending))
    save(OUT / 'redirect-metadata.json', dict(root_ids=ids, nodes=nodes,
                                            assembled_at=now(), offline_replay=args.offline))
    print(f'{now()} Metadata done: {len(nodes)} nodes. Starting uniform audit.', flush=True)
    from collections import Counter
    counts = Counter()
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(audit_person, client, p, pool[p['qid']], roots.get(int(pool[p['qid']]['pageid'])),
                                   nodes, protocol, cuts[p['sport']]): p for p in people}
        for i, future in enumerate(as_completed(futures), 1):
            row = future.result()
            counts[row['audit_status']] += 1
            print(f'{now()} {i}/320 {row["qid"]} {row["name"]}: {row["audit_status"]} '
                  f'{row.get("original_fame_stratum")}->{row.get("revised_fame_stratum")} {row.get("error", "")}', flush=True)
            save(OUT / 'progress.json', dict(completed=i, total=320, counts=counts, updated_at=now()))
    print(json.dumps(dict(counts), ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
