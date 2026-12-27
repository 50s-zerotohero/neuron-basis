"""Fetch a frozen, non-model-based popularity proxy; no model inference."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT/'data/factual_recall/pilot10.json')
    parser.add_argument('--output', type=Path, default=ROOT/'data/factual_recall/popularity-2024')
    args = parser.parse_args()
    dataset = json.loads(args.data.read_text())
    window = dataset['popularity_window']
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for person in dataset['people']:
        path = args.output/f"{person['id']}.json"
        url = ('https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/'
               f"{window['project']}/{window['access']}/{window['agent']}/"
               f"{quote(person['wikipedia_title'], safe='')}/{window['granularity']}/"
               f"{window['start']}/{window['end']}")
        if not path.exists():
            request = Request(url, headers={'User-Agent': 'NeuronBasisResearchPilot/0.1 (local reproducibility study)'})
            with urlopen(request, timeout=30) as response:
                raw = response.read()
            json.loads(raw)
            path.write_bytes(raw)
        raw = path.read_bytes()
        items = json.loads(raw)['items']
        if len(items) != 12 or len({x['timestamp'][:6] for x in items}) != 12:
            raise ValueError(f"Expected all 12 months for {person['id']}")
        if any(x['article'] != person['wikipedia_title'] for x in items):
            raise ValueError('API article mismatch')
        row = dict(person_id=person['id'], sport=person['sport'], url=url,
                   monthly_items=12, total_views=sum(x['views'] for x in items),
                   sha256=hashlib.sha256(raw).hexdigest(), raw_file=path.name)
        rows.append(row)
        print(f"{person['name']}: {row['total_views']:,}", flush=True)
    for row in rows:
        pair = [r for r in rows if r['sport'] == row['sport']]
        row['within_pilot_sport_pair'] = 'higher' if row['total_views'] == max(r['total_views'] for r in pair) else 'lower'
    manifest = dict(window=window, retrieved_or_verified_at=datetime.now(timezone.utc).isoformat(),
                    definition='2024 English Wikipedia user pageviews, monthly, all access; not pretraining counts or population popularity strata',
                    dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), rows=rows)
    (args.output/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
