"""Offline join of the uniform title audit with the unchanged 640 answers.

Usage: .venv/bin/python -m experiments.report_supplement_title_audit
No model loading, new scoring, network requests, or interventions.
"""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path

from neuron_basis.supplement_screening import SPORTS, balanced_proposal, order_key
from neuron_basis.title_history import START, END, classify, matching_moves, reconstruct, aggregate_days
from neuron_basis.cohort_sampling import summarize_months

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / 'data/factual_recall/supplement-title-audit-v2'
OLD = ROOT / 'results/factual_recall/supplement-screening-v1'
OUT = ROOT / 'results/factual_recall/supplement-title-audit-v2'
NAMES = {'basketball': 'バスケットボール', 'baseball': '野球', 'tennis': 'テニス',
         'golf': 'ゴルフ', 'ice_hockey': 'アイスホッケー'}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')


def csvwrite(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list))
                             else v for k, v in row.items()})


def optimistic_balanced(low, high, unknown):
    """Upper bound: even unresolved passers may only be assigned to one group."""
    return max(n for n in range(5) if max(0, n-low) + max(0, n-high) <= unknown)


def verify_resolved_audit(audit, protocol):
    """Recompute history and all counts from the dedicated HTTP cache, offline."""
    from scripts.audit_supplement_titles import Client, historical_anchor, pageviews
    client = Client(offline=True)
    for i, at in enumerate((START, END)):
        assert historical_anchor(client, audit['qid'], at) == audit['anchors'][i]
    events = []
    for ref in audit['http_refs']:
        with gzip.open(AUDIT / 'http' / f'{ref}.json.gz', 'rt') as f:
            envelope = json.load(f)
        assert envelope['status_code'] == 200
        events.extend(envelope['body'].get('query', {}).get('logevents', []))
    moves = matching_moves(events, audit['original_pageid'])
    assert moves == audit['moves']
    days = reconstruct(audit['anchors'][0]['title'], audit['anchors'][1]['title'],
                       audit['current_title'], moves, protocol['audit_cutoff_utc'])
    assert len(days) == 1096
    original, _ = pageviews(client, audit['original_title'])
    assert summarize_months(original) == audit['original_title_refetched']
    if not audit['move_days_in_window']:
        items, _ = pageviews(client, days['2022010100'][0])
        corrected = lower = summarize_months(items)
    else:
        series = {}
        for title in audit['historical_titles']:
            required = sorted(d for d, titles in days.items() if title in titles)
            items, _ = pageviews(client, title, 'daily', required[0], required[-1])
            series[title] = {item['timestamp']: item['views'] for item in items}
        corrected, lower = aggregate_days(days, series)
    assert corrected == audit['corrected']
    assert lower == audit['move_day_lower']


def plot(cells, transitions):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/neuron-basis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    x = np.arange(5)
    for ax, q in zip(axes[:2], ('q1', 'q4')):
        ax.bar(x-.18, [c[f'old_{q}_passed'] for c in cells], .36, label='Original labels')
        ax.bar(x+.18, [c[f'{q}_passed'] for c in cells], .36, label='Audited labels')
        ax.set(title=f'{q.upper()} 2/2 passers', ylabel='People', xticks=x,
               xticklabels=['Basketball', 'Baseball', 'Tennis', 'Golf', 'Ice hockey'])
        ax.tick_params(axis='x', rotation=30)
        ax.legend(fontsize=8)
    cols = ['Q1', 'Q2', 'Q3', 'Q4', 'unresolved']
    matrix = np.array([[transitions.get(f'{q}->{r}', 0) for r in cols] for q in ('Q1', 'Q4')])
    axes[2].imshow(matrix, cmap='Blues', aspect='auto')
    for i in range(2):
        for j in range(5):
            axes[2].text(j, i, str(matrix[i, j]), ha='center', va='center',
                         color='white' if matrix[i, j] > matrix.max()/2 else 'black')
    axes[2].set(title='All 320: original to audited labels', xlabel='Audited', ylabel='Original',
                xticks=range(5), xticklabels=cols, yticks=range(2), yticklabels=['Q1', 'Q4'])
    axes[2].tick_params(axis='x', rotation=30)
    fig.tight_layout()
    (OUT / 'figures').mkdir(exist_ok=True)
    fig.savefig(OUT / 'figures/title-audit-comparison.png', dpi=180)
    plt.close(fig)


def main():
    if (ROOT / 'data/factual_recall/frozen/supplement-title-audit-v2/release.json').exists():
        raise SystemExit('Audit v2 is frozen. Verify with scripts/freeze_supplement_title_audit.py --verify; generate further reports in a new version.')
    OUT.mkdir(parents=True, exist_ok=True)
    preserved = read(AUDIT / 'preserved-original.json')
    assert all(sha(ROOT / p) == h for p, h in preserved.items()), 'Original artifacts changed'
    protocol = read(AUDIT / 'protocol.json')
    source = ROOT / protocol['source_dataset']
    assert sha(source) == protocol['source_dataset_sha256']
    dataset = read(source)
    assert len(dataset['people']) == 320
    boundaries = read(ROOT / 'data/factual_recall/cohort100/sampling-summary.json')
    cuts = {r['sport']: r['fame_log1p_cutpoints'] for r in boundaries}
    original_100 = {p['qid'] for p in read(ROOT / 'data/factual_recall/cohort100/cohort100-candidates.json')['people']}
    assert not original_100 & {p['qid'] for p in dataset['people']}
    screening_manifest = read(OLD / 'manifest.json')
    assert screening_manifest['status'] == 'complete'
    scoring_protocol = read(OLD / 'protocol.json')
    assert sha(ROOT / scoring_protocol['scorer_path']) == scoring_protocol['scorer_sha256']
    people = []
    rows = []
    old_people = []
    record_paths = []
    for person in dataset['people']:
        qid = person['qid']
        audit = read(AUDIT / 'people' / f'{qid}.json')
        assert audit['qid'] == qid and audit['sport'] == person['sport']
        assert audit['original_fame_stratum'] == person['fame_stratum']
        records = []
        for template in ('select_1', 'select_2'):
            path = OLD / 'screening' / qid / f'{template}.json'
            assert sha(path) == screening_manifest['records'][f'{qid}/{template}']
            record = read(path)
            assert record['person_id'] == qid and record['split'] == 'selection'
            assert record['correct'] == (record['generated_label'] == person['sport'])
            assert not record['interventions_run'] and not record['candidate_extraction_run']
            records.append(record)
            record_paths.append(path)
        passed = all(r['correct'] for r in records)
        old_people.append(dict(person, passed=passed))
        revised_q = audit.get('revised_fame_stratum')
        if audit['audit_status'] == 'resolved':
            verify_resolved_audit(audit, protocol)
            assert revised_q == classify(audit['corrected']['fame_log1p'], cuts[person['sport']])
            assert revised_q == classify(audit['move_day_lower']['fame_log1p'], cuts[person['sport']])
        else:
            assert revised_q is None
        corrected = audit.get('corrected', {})
        revised = dict(person,
            original_fame_stratum=person['fame_stratum'],
            original_fame_log1p=person['fame_log1p'],
            original_median_daily_views=person['median_daily_views'],
            fame_stratum=revised_q, fame_log1p=corrected.get('fame_log1p'),
            median_daily_views=corrected.get('median_daily_views'),
            annual_views=corrected.get('annual_views'),
            current_title=audit.get('current_title'), historical_titles=audit.get('historical_titles', []),
            pageid=audit['original_pageid'], title_audit_status=audit['audit_status'],
            title_audit_path=str((AUDIT / 'people' / f'{qid}.json').relative_to(ROOT)),
            final_draw_key=order_key(qid, 'final', person['sport'], revised_q) if revised_q else None)
        people.append(dict(revised, passed=passed, correct_count=sum(r['correct'] for r in records)))
        rows.append(dict(qid=qid, name=person['name'], sport=person['sport'],
            original_fame_stratum=person['fame_stratum'], revised_fame_stratum=revised_q,
            audit_status=audit['audit_status'], correct_count=sum(r['correct'] for r in records), passed=passed,
            original_title=audit['original_title'], current_title=audit.get('current_title'),
            historical_titles=audit.get('historical_titles'),
            original_median_daily_views=person['median_daily_views'],
            revised_median_daily_views=corrected.get('median_daily_views'),
            original_fame_log1p=person['fame_log1p'], revised_fame_log1p=corrected.get('fame_log1p'),
            primary_stratum=audit.get('primary_stratum'), sensitivity_stratum=audit.get('lower_stratum'),
            lower_median_daily_views=audit.get('move_day_lower', {}).get('median_daily_views'),
            original_annual_views=audit['original_annual_views'], revised_annual_views=corrected.get('annual_views'),
            refetched_original_title_annual_views=audit.get('original_title_refetched', {}).get('annual_views'),
            original_title_counts_changed=audit.get('original_title_counts_changed'),
            historical_title_differs=audit.get('historical_title_differs'),
            pageid=audit['original_pageid'], redirect_count=audit.get('redirect_count'),
            historical_anchors=audit['anchors'], move_count=len(audit['moves']),
            move_days_in_window=audit.get('move_days_in_window'),
            foreign_move_log_count=len(audit.get('foreign_move_logs', [])),
            article_created_at=(audit.get('unresolved_evidence', {}).get('first_article_revision') or [{}])[0].get('timestamp'),
            error=audit.get('error'),
            select_1_generation=records[0]['generation'], select_2_generation=records[1]['generation'],
            title_audit_path=revised['title_audit_path']))
    assert len(record_paths) == 640 and len(set(record_paths)) == 640
    selected, cells, feasibility = balanced_proposal(people)
    _, old_cells, old_feasibility = balanced_proposal(old_people)
    assert old_feasibility == read(OLD / 'summary.json')['feasibility']
    for c, old in zip(cells, old_cells):
        assert c['sport'] == old['sport']
        group = [p for p in people if p['sport'] == c['sport']]
        orig = [p for p in old_people if p['sport'] == c['sport']]
        for q in ('Q1', 'Q4'):
            c[f'{q.lower()}_candidates'] = sum(p['fame_stratum'] == q for p in group)
            c[f'old_{q.lower()}_candidates'] = sum(p['fame_stratum'] == q for p in orig)
            c[f'old_{q.lower()}_passed'] = old[f'{q.lower()}_passed']
        c['old_balanced_per_group'] = old['balanced_per_group']
        c['unresolved_people'] = sum(p['fame_stratum'] is None for p in group)
        c['unresolved_passed'] = sum(p['fame_stratum'] is None and p['passed'] for p in group)
        c['optimistic_balanced_per_group'] = optimistic_balanced(c['q1_passed'], c['q4_passed'], c['unresolved_passed'])
    transitions = Counter(f'{r["original_fame_stratum"]}->{r["revised_fame_stratum"] or "unresolved"}' for r in rows)
    status = Counter(r['audit_status'] for r in rows)
    totals = []
    for q in ('Q1', 'Q2', 'Q3', 'Q4', None):
        group = [p for p in people if p['fame_stratum'] == q]
        totals.append(dict(fame_stratum=q or 'unresolved', candidates=len(group),
            passed=sum(p['passed'] for p in group),
            correct_0_of_2=sum(p['correct_count'] == 0 for p in group),
            correct_1_of_2=sum(p['correct_count'] == 1 for p in group),
            correct_2_of_2=sum(p['correct_count'] == 2 for p in group)))
    unresolved_passed = sum(p['fame_stratum'] is None and p['passed'] for p in people)
    feasibility['optimistic_balanced_per_group_if_all_unresolved_favorably_assigned'] = sum(c['optimistic_balanced_per_group'] for c in cells)
    feasibility['unresolved_passed'] = unresolved_passed
    feasibility['unbalanced_twenty_each_possible_even_with_unresolved'] = (
        max(0, 20-feasibility['q1_passed']) + max(0, 20-feasibility['q4_passed']) <= unresolved_passed)
    summary = dict(people=320, reused_answers=640, audit_status=status, transitions=transitions,
        changed_strata=sum(r['revised_fame_stratum'] is not None and r['original_fame_stratum'] != r['revised_fame_stratum'] for r in rows),
        historical_title_differs=sum(bool(r['historical_title_differs']) for r in rows),
        original_title_counts_changed=sum(bool(r['original_title_counts_changed']) for r in rows),
        people_with_moves=sum(r['move_count'] > 0 for r in rows),
        people_with_in_window_moves=sum(bool(r['move_days_in_window']) for r in rows),
        by_sport=cells, by_stratum=totals, original_feasibility=old_feasibility,
        revised_feasibility=feasibility, interventions_run=False, new_model_answers=0)
    checks = dict(uniform_procedure_for_all_320=True, audited_people=320, reused_answers=640,
        unique_answer_keys=640, original_artifacts_checked=len(preserved), original_artifacts_unchanged=True,
        frozen_cutpoints_unchanged=True, pass_fail_unchanged=True,
        scorer_unchanged=True, resolved_history_and_views_recomputed_from_http_cache=True,
        passers_preserved_across_all_strata=sum(p['passed'] for p in people),
        population_is_selected_320_not_new_quartile_estimation=True,
        unresolved_never_imputed_zero=True, original_100_overlap=0,
        new_model_answers=0, interventions_run=False, neuron_extraction_run=False)
    redirect_metadata = read(AUDIT / 'redirect-metadata.json')
    checks['root_page_ids'] = len(set(redirect_metadata['root_ids']))
    checks['current_redirect_page_ids'] = len(redirect_metadata['nodes']) - checks['root_page_ids']
    assert checks['root_page_ids'] == 320
    write(OUT / 'summary.json', summary)
    write(OUT / 'checks.json', checks)
    write(AUDIT / 'revised-dataset.json', dict(status='audited_metadata_only_awaiting_review', people=[
        {k: v for k, v in p.items() if k not in ('passed', 'correct_count')} for p in people],
        protocol_path=str((AUDIT / 'protocol.json').relative_to(ROOT)),
        source_dataset_path=protocol['source_dataset'], old_cutpoints=boundaries,
        selection_note='Existing extreme-stratum selected subset; not newly estimated population quartiles'))
    csvwrite(AUDIT / 'revised-candidates320.csv', [{k: v for k, v in p.items() if k not in ('passed', 'correct_count')} for p in people])
    csvwrite(OUT / 'people320-comparison.csv', rows)
    csvwrite(OUT / 'by-sport.csv', cells)
    csvwrite(OUT / 'by-stratum.csv', totals)
    csvwrite(OUT / 'changed-strata.csv', [r for r in rows if r['original_fame_stratum'] != r['revised_fame_stratum']], list(rows[0]))
    csvwrite(OUT / 'changed-view-counts.csv', [r for r in rows if r['revised_annual_views'] is not None
             and r['original_annual_views'] != r['revised_annual_views']], list(rows[0]))
    csvwrite(OUT / 'unresolved.csv', [r for r in rows if r['audit_status'] != 'resolved'], list(rows[0]))
    csvwrite(OUT / 'revised-q1-passers.csv', [r for r in rows if r['revised_fame_stratum'] == 'Q1' and r['passed']], list(rows[0]))
    csvwrite(OUT / 'revised-q4-passers.csv', [r for r in rows if r['revised_fame_stratum'] == 'Q4' and r['passed']], list(rows[0]))
    csvwrite(OUT / 'balanced-proposal.csv', selected)
    write(OUT / 'balanced-proposal.json', dict(status='for_review_only_no_experiment_authorized', people=selected, feasibility=feasibility))
    plot(cells, transitions)
    render_report(summary, rows, protocol, checks)
    sources = [ROOT / 'scripts/audit_supplement_titles.py', ROOT / 'neuron_basis/title_history.py',
               ROOT / 'neuron_basis/cohort_sampling.py', ROOT / 'neuron_basis/supplement_screening.py',
               Path(__file__), ROOT / 'tests/test_title_history.py']
    for p in sources:
        dest = OUT / 'code' / f'{p.stem}-{sha(p)}.py'
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(p.read_bytes())
    paths = [p for p in AUDIT.rglob('*') if p.is_file()]
    paths += [p for p in OUT.rglob('*') if p.is_file() and p.name != 'artifact-manifest.json']
    paths += sources
    write(OUT / 'artifact-manifest.json', {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def render_report(summary, rows, protocol, checks):
    old = summary['original_feasibility']
    new = summary['revised_feasibility']
    statuses = summary['audit_status']
    lines = ['# 補助標本320人の記事名・リダイレクト一律監査', '',
        f'全320人に同一の監査手順を適用した。解決済み{statuses.get("resolved", 0)}人、'
        f'未確定{320-statuses.get("resolved", 0)}人。保存済み640回答の採否をそのまま再集計し、元の100人・400回答と補助320人の旧データは保持した。'
        '新しいモデル回答・ニューロン抽出・介入は行っていない。', '',
        '[修正版320人CSV](../../../data/factual_recall/supplement-title-audit-v2/revised-candidates320.csv) ／ '
        '[旧新比較と回答](people320-comparison.csv) ／ [分類変更](changed-strata.csv) ／ [未確定](unresolved.csv) ／ '
        '[再現手順](../../../experiments/supplement-title-audit.md)', '',
        '## 通過者数と低20人＋高20人の見通し', '',
        '通過は従来どおり抽出用2書式の両方で正答（2/2）。知名度分類だけを修正し、回答表記を考慮した既存採点を変更していない。'
        '各セルは候補数／通過者数。', '',
        '|競技|旧Q1|修正Q1|旧Q4|修正Q4|競技を揃えた各群：旧→修正|未確定通過者|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c in summary['by_sport']:
        lines.append(f'|{NAMES[c["sport"]]}|{c["old_q1_candidates"]}/{c["old_q1_passed"]}|'
                     f'{c["q1_candidates"]}/{c["q1_passed"]}|{c["old_q4_candidates"]}/{c["old_q4_passed"]}|'
                     f'{c["q4_candidates"]}/{c["q4_passed"]}|{c["old_balanced_per_group"]}→{c["balanced_per_group"]}|{c["unresolved_passed"]}|')
    totals = {r['fame_stratum']: r for r in summary['by_stratum']}
    lines += [f'|計|160/{old["q1_passed"]}|{totals["Q1"]["candidates"]}/{new["q1_passed"]}|'
              f'160/{old["q4_passed"]}|{totals["Q4"]["candidates"]}/{new["q4_passed"]}|'
              f'{old["balanced_per_group"]}→{new["balanced_per_group"]}|{new["unresolved_passed"]}|', '',
        f'確定した分類での低群通過者は{new["q1_passed"]}人、高群通過者は{new["q4_passed"]}人。'
        + ('単純な人数では低20人＋高20人を確保できる。' if new['unbalanced_twenty_each_available'] else '単純な人数でも低20人＋高20人を確保できない。'), '',
        f'事前規則 n_s=min(4, Q1通過者数, Q4通過者数) では **低{new["balanced_per_group"]}人＋高{new["balanced_per_group"]}人**、'
        f'{new["paired_sports"]}競技。'
        + ('各群20人・5競技の目標を満たす。' if new['sport_balanced_twenty_each_available'] else '各群20人・5競技の目標を満たさない。'), '',
        ('最低運用条件の各群10人以上・対応する3競技以上は満たす。ただし検出力保証ではない。' if new['meets_operational_minimum'] else
         '最低運用条件の各群10人以上・対応する3競技以上も満たさない。'), '',
        (f'未確定の{320-statuses.get("resolved", 0)}人はいずれも2/2不通過であるため、知名度分類が確定しても今回の通過者数・確保可能人数は変わらない。'
         if new['unresolved_passed'] == 0 else
         f'未確定通過者{new["unresolved_passed"]}人を各人いずれか一方の群へ最大限有利に割り当てた上限でも、'
         f'競技を揃えた数は各群{new["optimistic_balanced_per_group_if_all_unresolved_favorably_assigned"]}人。'
         'これは未確定者を採用する提案ではなく、欠測で結論が反転し得るかを調べる上限である。'), '',
        '![修正前後の通過者と知名度分類](figures/title-audit-comparison.png)', '',
        '## 記事名と閲覧数の変更', '',
        f'現在の原題名と集計期間中の記事名が異なると確認できた人物は{summary["historical_title_differs"]}人。'
        f'2022年以降に同一ページIDの移動ログがある人物は{summary["people_with_moves"]}人、'
        f'うち2022〜2024年内に移動がある人物は{summary["people_with_in_window_moves"]}人。'
        f'確定した層の変更は{summary["changed_strata"]}人。'
        f'原題名の閲覧数を再取得して旧保存値と異なった人物は{summary["original_title_counts_changed"]}人。', '',
        '|旧分類|修正Q1|修正Q2|修正Q3|修正Q4|未確定|', '|---|---:|---:|---:|---:|---:|']
    for q in ('Q1', 'Q4'):
        lines.append('|' + q + '|' + '|'.join(str(summary['transitions'].get(f'{q}->{r}', 0)) for r in ('Q1', 'Q2', 'Q3', 'Q4', 'unresolved')) + '|')
    lines += ['', '層が変わらなくても閲覧数が変わった例を含め、[年別閲覧数の変更一覧](changed-view-counts.csv)に記録した。', '',
              '|人物|期間中の正規記事名|旧→修正の1日平均中央値|旧→修正の層|', '|---|---|---:|---|']
    for r in rows:
        if r['revised_annual_views'] is not None and r['original_annual_views'] != r['revised_annual_views']:
            lines.append(f'|{r["name"]}|{" / ".join(r["historical_titles"])}|'
                         f'{r["original_median_daily_views"]:.3f}→{r["revised_median_daily_views"]:.3f}|'
                         f'{r["original_fame_stratum"]}→{r["revised_fame_stratum"] or "未確定"}|')
    lines += ['', '分類が変わった人物と未確定者は全員以下に記載する。元の回答の通過・不通過で監査の有無や修正規則を変えていない。', '',
        '|人物|競技|旧→修正|旧→修正の1日平均中央値|2/2通過|理由・履歴|', '|---|---|---|---:|---|---|']
    for r in rows:
        if r['original_fame_stratum'] == r['revised_fame_stratum']:
            continue
        new_views = f'{r["revised_median_daily_views"]:.3f}' if r['revised_median_daily_views'] is not None else '未確定'
        reason = ('確認できる記事作成日 ' + r['article_created_at'][:10] + '、開始アンカーなし'
                  if r['article_created_at'] else r['error'] or ' → '.join(r['historical_titles'] or []))
        lines.append(f'|{r["name"]}|{NAMES[r["sport"]]}|{r["original_fame_stratum"]}→{r["revised_fame_stratum"] or "未確定"}|'
                     f'{r["original_median_daily_views"]:.3f}→{new_views}|{"はい" if r["passed"] else "いいえ"}|{reason.replace("|", "/")}|')
    if any(r['article_created_at'] for r in rows):
        lines += ['', '未確定者についても終了時点の記事名・移動ログ・原題名閲覧数・最古revisionを一律に補完した。'
                  '3人の公開履歴で確認できる記事作成日は2022年1月で、開始時点のrevisionがない。'
                  '原題名の月別系列は取得できたが、開始時点の記事名と同一条件の期間全体を確認する基準を満たさないため、知名度分類を推測で埋めていない。']
    lines += ['', '## 一律の監査手順', '',
        f'公開ログ照会の上限時刻は{protocol["audit_cutoff_utc"]}。取得元URL・取得時刻・応答ハッシュ・生JSONを新しい監査用キャッシュに保存した。', '',
        '1. 元名簿のページIDを起点に現在のページとWikidata IDを照合し、記事名前空間（ns=0）の現在の流入リダイレクトを全ページ継続取得する。二重リダイレクトもIDでたどる。',
        '2. 2022-01-01と2025-01-01以前の直近Wikidata revisionから英語版Wikipediaの記事名を独立に取得する。',
        '3. 両時点の記事名と現在名を起点に公開移動ログを再帰的にたどる。現存するリダイレクトのpageidではなく、移動された本文のlogpageが元のページIDと一致するログを採用する。他人物の移動ログは分けて保存する。',
        '4. 2022年開始時点から現在までの記事名の連続性と、期間終了時点・現在の記事名との整合を確認する。欠落や矛盾を推測で埋めない。',
        '5. English Wikipedia、all-access、user、2022〜2024年を固定。原題名の36か月も再取得し、移動による違いとAPI再取得値の違いを区別する。期間中に移動がなければ当時の正規記事名の36か月を使用する。',
        '6. 期間中の移動があれば1096日を当時の記事名で集計する。移動当日は同じ本文の記事名に限り重複しない日付×題名を合算する。同日の最小値を使った感度分析で層が変わる場合は未確定にする。',
        '7. 365・365・366日で年別1日平均を求め、その中央値のlog1pを元の735人で固定した競技別境界と比較する。境界一致は低い層。320人だけで四分位を再計算しない。', '',
        '## 解釈と限界', '',
        '- 修正したQ1/Q4は「旧735人で定めた数値境界に対して低い／高い」という分類である。735人全員を監査していないので、修正後母集団の四分位や全選手の知名度を表すとは主張しない。',
        '- 主指標は各日の正規記事名へのアクセスである。現在のリダイレクトには表記揺れ、旧姓、同名別人物だった履歴が混在し得るため、その全期間の閲覧数を無条件に足さない。正規名以外への継続的なアクセスは含まれず、人物への全アクセス総数ではない。',
        '- 公開の履歴と独立した2時点のsitelinkを突合した監査であり、削除・秘匿されたログや、両時点で同じ題名へ戻った未発見の中間移動が絶対に存在しないことは証明できない。',
        '- missingや404、記事ID不一致、履歴の不連続を0閲覧として扱わない。未確定者は320人の監査分母に残し、確定群の採用可能数から分離した。',
        '- 元のQ1/Q4から選んだ320人に限る再分類であり、未計測のQ2/Q3等から新しく低・高群に入る人を網羅していない。新たにQ2/Q3へ移った人も不合格扱いにせず結果を保存する。',
        '- 2/2正答者は回答を条件に選別された補助標本である。低知名度の母集団や知名度の因果効果へ一般化しない。評価用書式での独立確認も未実行。',
        '- 現段階ではニューロンの局在・分散についての証拠は増えていない。低群不足を分散表現の証拠としない。介入実験は未実行。', '',
        '## 再現性', '',
        f'旧データ{checks["original_artifacts_checked"]}ファイルと640回答のハッシュ一致を確認。元100人との重複は0。'
        f'全層を通じた2/2通過者の合計{checks["passers_preserved_across_all_strata"]}人は不変。'
        '修正版名簿・旧新比較CSV・API原文・取得コード・検証コードは別ディレクトリに保存した。', '',
        f'元の320ページIDと、現在の流入リダイレクト{checks["current_redirect_page_ids"]}ページIDを確認した。'
        '解決済み全員の履歴連鎖と閲覧数をAPIキャッシュからオフライン再計算し、保存した監査結果と一致した。', '',
        '[検証結果](checks.json) ／ [集計JSON](summary.json) ／ [成果物ハッシュ](artifact-manifest.json)', '',
        '参照： [MediaWiki移動ログAPI](https://www.mediawiki.org/wiki/API:Logevents)、'
        '[リダイレクトAPI](https://www.mediawiki.org/wiki/API:Redirects)、'
        '[履歴API](https://www.mediawiki.org/wiki/API:Revisions)、'
        '[Wikimedia pageview定義](https://doc.wikimedia.org/generated-data-platform/aqs/analytics-api/concepts/page-views.html)、'
        '[リダイレクトとpageviews](https://wikitech.wikimedia.org/wiki/Analytics/Data_Lake/Traffic/Pageviews/Redirects)。', '']
    (OUT / 'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
