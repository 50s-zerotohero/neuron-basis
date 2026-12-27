"""Offline candidate roster and feasibility ceilings; no new model answers."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path

from scripts import audit_supplement_titles as audit
from scripts.freeze_supplement_title_audit import verify as verify_frozen
from experiments.report_supplement_title_audit import verify_resolved_audit
import experiments.report_supplement_title_audit as original_report
from neuron_basis.title_history import classify
from scripts.collect_supplement_expansion_metadata import order_key, apply_multisport_review

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/factual_recall/supplement-expansion-metadata-v3'
OUT = ROOT / 'results/factual_recall/supplement-expansion-metadata-v3'
SPORTS = ('basketball', 'baseball', 'tennis', 'golf', 'ice_hockey')
NAMES = dict(basketball='バスケットボール', baseball='野球', tennis='テニス', golf='ゴルフ', ice_hockey='アイスホッケー')


def read(path):
    return json.loads(path.read_text())


def csvwrite(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (dict, list)) else row.get(k)
                             for k in fields})


def pair_ceiling(known_low, known_high, original_low_candidates, original_high_candidates,
                 new_low_candidates, new_high_candidates):
    """All unmeasured candidates pass: an upper bound, never a forecast."""
    return min(4, min(known_low + original_low_candidates, known_high + original_high_candidates)
               + min(new_low_candidates, new_high_candidates))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frozen = verify_frozen()
    audit.OUT = DATA
    original_report.AUDIT = DATA
    protocol = read(DATA / 'protocol.json')
    assert protocol['fame_thresholds'] == read(ROOT / 'data/factual_recall/cohort100/sampling-summary.json')
    cuts = {p['sport']:p['fame_log1p_cutpoints'] for p in protocol['fame_thresholds']}
    assert audit.sha(DATA / 'existing249.json') == protocol['existing_roster_sha256']
    assert audit.sha(DATA / 'new400.json') == protocol['new_roster_sha256']
    existing = read(DATA / 'existing249.json')['people']
    attempted = read(DATA / 'new400.json')['people']
    source = read(DATA / 'source-confirmation400.json')['people']
    assert len(existing) == 249 and len(source) == len(attempted) == 400
    assert {p['qid'] for p in source} == {p['qid'] for p in attempted}
    reviews = read(DATA / 'multisport-review.json') if (DATA / 'multisport-review.json').exists() else {'reviews':[]}
    review_map = {r['qid']:r for r in reviews['reviews']}
    rows = []
    verified = 0
    for person in existing + source:
        old = person['source_cohort'] == 'original_735'
        if not old:
            person = apply_multisport_review(person, review_map.get(person['qid']))
        row = dict(qid=person['qid'], name=person.get('name', person.get('label')),
            sport=person['sport'], source_cohort=person['source_cohort'],
            source_status='previously_qualified' if old else person['source_status'],
            source_eligible=True if old else person['source_eligible'],
            source_reason=None if old else person.get('source_reason'),
            official_status=person.get('official_status'),
            official_eligible=person.get('official_eligible'),
            official_source_url=person.get('official_source_url'),
            official_evidence=person.get('official_evidence'),
            wikipedia_source_url=person.get('wikipedia_source_url', person.get('article')),
            wikipedia_title=person.get('wikipedia_title', person.get('title')),
            old_fame_stratum=person.get('fame_stratum') if old else None,
            title_audit_status='not_attempted_source_not_qualified', revised_fame_stratum=None,
            median_daily_views=None, fame_log1p=None, annual_views=None,
            candidate_status='source_not_qualified', screening_status='not_run',
            passed=None, new_model_answers=0, interventions_run=False)
        if not old:
            row['bare_name_entity'] = person.get('identity', {}).get('bare_name_entity')
            row['bare_name_identity_matches'] = person.get('bare_name_identity_matches')
        if old and isinstance(row['official_evidence'], str):
            row['official_evidence'] = json.loads(row['official_evidence'])
        review = review_map.get(person['qid'])
        if review:
            row['multisport_review_reason'] = review['reason']
            row['multisport_review_source'] = review['source_url']
        audit_path = DATA / 'people' / f'{person["qid"]}.json'
        if row['source_eligible']:
            if audit_path.exists():
                a = read(audit_path)
                row.update(title_audit_status=a['audit_status'], revised_fame_stratum=a.get('revised_fame_stratum'),
                    title_audit_error=a.get('error'), historical_titles=a.get('historical_titles'),
                    current_title=a.get('current_title'), title_audit_path=str(audit_path.relative_to(ROOT)))
                if a['audit_status'] == 'resolved':
                    verify_resolved_audit(a, protocol)
                    assert a['revised_fame_stratum'] == classify(a['corrected']['fame_log1p'], cuts[person['sport']])
                    assert a['revised_fame_stratum'] == classify(a['move_day_lower']['fame_log1p'], cuts[person['sport']])
                    verified += 1
                    row.update(**{k:a['corrected'][k] for k in ('median_daily_views', 'fame_log1p', 'annual_views')})
                    row['candidate_status'] = 'eligible_q1_q4' if a['revised_fame_stratum'] in ('Q1', 'Q4') else 'middle_stratum'
                else:
                    row['candidate_status'] = 'unresolved_title'
            else:
                row.update(title_audit_status='unresolved_prerequisite', candidate_status='unresolved_title')
                error_path = DATA / 'new-title-prerequisite-errors' / f'{person["qid"]}.json'
                if error_path.exists():
                    row['title_audit_error'] = read(error_path)['error']
        rows.append(row)
    assert len(rows) == 649 and len({r['qid'] for r in rows}) == 649
    previous = read(ROOT / 'data/factual_recall/cohort100/cohort100-candidates.json')['people']
    previous += read(ROOT / 'data/factual_recall/supplement-screening-v1/dataset.json')['people']
    assert not {p['qid'] for p in previous} & {r['qid'] for r in rows}
    assert all(r['passed'] is None and r['screening_status'] == 'not_run' for r in rows)
    known = read(ROOT / 'results/factual_recall/supplement-title-audit-v2/summary.json')
    cells = []
    for sport in SPORTS:
        old = next(c for c in known['by_sport'] if c['sport'] == sport)
        cell = dict(sport=sport, known_q1_passed=old['q1_passed'], known_q4_passed=old['q4_passed'],
            confirmed_pairs=old['balanced_per_group'])
        group = [r for r in rows if r['sport'] == sport]
        for origin, prefix in [('original_735', 'original'), ('new_source_cohort_2', 'new_frame')]:
            subset = [r for r in group if r['source_cohort'] == origin]
            cell[f'{prefix}_attempted'] = len(subset)
            cell[f'{prefix}_source_qualified'] = sum(r['source_eligible'] for r in subset)
            cell[f'{prefix}_unresolved_title'] = sum(r['candidate_status'] == 'unresolved_title' for r in subset)
            for q in ('Q1', 'Q2', 'Q3', 'Q4'):
                cell[f'{prefix}_{q.lower()}_candidates'] = sum(r['revised_fame_stratum'] == q for r in subset)
        cell['optimistic_pairs_if_all_unmeasured_candidates_pass'] = pair_ceiling(
            old['q1_passed'], old['q4_passed'], cell['original_q1_candidates'], cell['original_q4_candidates'],
            cell['new_frame_q1_candidates'], cell['new_frame_q4_candidates'])
        cell['additional_pairs_required'] = 4-old['balanced_per_group']
        cell['verified_roster_allows_four_pairs'] = cell['optimistic_pairs_if_all_unmeasured_candidates_pass'] == 4
        cells.append(cell)
    candidates = [r for r in rows if r['candidate_status'] == 'eligible_q1_q4']
    all_fields = list(dict.fromkeys(k for r in rows for k in r))
    proposed = []
    for sport in ('basketball', 'tennis', 'golf', 'ice_hockey'):
        for q, cap in [('Q1', 40), ('Q4', 20)]:
            # Existing-cohort high controls already have frozen answers; new
            # high screening is for the new frame, never a rerun of old people.
            group = [r for r in candidates if r['sport'] == sport and r['revised_fame_stratum'] == q
                     and (q == 'Q1' or r['source_cohort'] == 'new_source_cohort_2')]
            group.sort(key=lambda r:(r['source_cohort'] != 'original_735', order_key(sport, r['qid'], 'screening', q)))
            for rank, r in enumerate(group[:cap], 1):
                proposed.append(dict(r, proposal_status='awaiting_user_confirmation_only',
                    proposed_cell_rank=rank, screening_order_key=order_key(sport, r['qid'], 'screening', q)))
    assert len(proposed) <= 240 and len({r['qid'] for r in proposed}) == len(proposed)
    summary = dict(status='metadata_complete_awaiting_roster_review', frozen_release=frozen['release_id'],
        existing_audited=249, new_source_attempted=400, all_people=649,
        title_status=Counter(r['title_audit_status'] for r in rows),
        source_status_new=Counter(r['source_status'] for r in rows if r['source_cohort'] == 'new_source_cohort_2'),
        candidate_counts=Counter(r['revised_fame_stratum'] for r in candidates), by_sport=cells,
        confirmed_pairs=sum(c['confirmed_pairs'] for c in cells),
        optimistic_pairs_if_all_unmeasured_candidates_pass=sum(c['optimistic_pairs_if_all_unmeasured_candidates_pass'] for c in cells),
        actual_twenty_pairs_secured=False,
        proposed_screening_people=len(proposed), proposed_selection_generations=2*len(proposed),
        proposed_screening_authorized=False,
        verified_roster_could_reach_twenty_pairs_if_all_pass=all(c['verified_roster_allows_four_pairs'] for c in cells),
        new_model_answers=0, interventions_run=False)
    csvwrite(OUT / 'all649.csv', rows)
    csvwrite(OUT / 'existing249-audit.csv', [r for r in rows if r['source_cohort'] == 'original_735'])
    csvwrite(OUT / 'new400-source-review.csv', [r for r in rows if r['source_cohort'] == 'new_source_cohort_2'])
    csvwrite(OUT / 'unresolved-titles.csv', [r for r in rows if r['candidate_status'] == 'unresolved_title'], all_fields)
    csvwrite(OUT / 'candidates-q1-q4.csv', candidates, all_fields)
    csvwrite(OUT / 'proposed-screening-roster.csv', proposed,
             all_fields + ['proposal_status', 'proposed_cell_rank', 'screening_order_key'])
    csvwrite(OUT / 'candidate-counts-by-sport.csv', cells)
    audit.save(DATA / 'candidate-roster.json', dict(status='awaiting_user_roster_review',
        source_protocol=str((DATA / 'protocol.json').relative_to(ROOT)), people=candidates,
        model_screening_authorized=False, interventions_authorized=False))
    audit.save(DATA / 'proposed-screening-roster.json', dict(status='awaiting_user_confirmation_only',
        people=proposed, selection_generations=2*len(proposed), model_screening_authorized=False,
        heldout_authorized=False, interventions_authorized=False))
    audit.save(OUT / 'summary.json', summary)
    audit.save(OUT / 'checks.json', dict(frozen_release_verified=True, input_rosters_unchanged=True,
        all649_unique=True, existing_model_participant_overlap_new_roster=0,
        independently_recomputed_resolved_title_audits=verified,
        fixed_thresholds_unchanged=True, raw_http_evidence_preserved=True,
        missing_never_imputed_zero=True, new_model_answers=0, interventions_run=False))
    report(summary, rows)
    plots(summary)
    roster_lines = ['# Q1/Q4の追加候補：出典・知名度監査済み、モデル未計測', '',
        'この名簿は候補プールであり、S1/S2の通過者一覧ではない。'
        '確認用の次バッチ案は[仮スクリーニング名簿](proposed-screening-roster.csv)を参照。'
        'NBA/ATPの公式リンクは、本文を直接取得したという意味ではない。', '',
        '|競技|層|人物とWikipedia出典|年別1日平均の中央値|競技の出典・確認経路|題名・閲覧数の証拠|',
        '|---|---|---|---:|---|---|']
    methods = dict(basketball='記事のNBA経歴・権威ID', tennis='記事のATP順位・公式ID',
                   golf='PGA公式キャリア', ice_hockey='NHL公式出場記録')
    for r in sorted(candidates, key=lambda r:(SPORTS.index(r['sport']), r['revised_fame_stratum'], r['median_daily_views'], r['qid'])):
        source = r['official_source_url']
        label = methods[r['sport']]
        roster_lines.append(f'|{NAMES[r["sport"]]}|{r["revised_fame_stratum"]}|'
            f'[{r["name"]}]({r["wikipedia_source_url"]})|{r["median_daily_views"]:.3f}|'
            f'[{label}]({source})|[監査記録](../../../{r["title_audit_path"]})|')
    (OUT / 'candidate-roster.md').write_text('\n'.join(roster_lines)+'\n')
    sources = [Path(__file__), ROOT / 'scripts/collect_supplement_expansion_metadata.py',
        ROOT / 'scripts/audit_supplement_titles.py', ROOT / 'scripts/collect_cohort100_sources.py',
        ROOT / 'scripts/verify_cohort100_sources.py', ROOT / 'scripts/freeze_supplement_title_audit.py',
        ROOT / 'neuron_basis/title_history.py', ROOT / 'neuron_basis/cohort_sampling.py',
        ROOT / 'experiments/report_supplement_title_audit.py', ROOT / 'tests/test_expansion_metadata.py']
    code_sources = {}
    for p in sources:
        dest = OUT / 'code' / f'{p.stem}-{audit.sha(p)}.py'
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(p.read_bytes())
        code_sources[str(p.relative_to(ROOT))] = dict(sha256=audit.sha(p), snapshot=str(dest.relative_to(ROOT)))
    audit.save(OUT / 'code-sources.json', code_sources)
    paths = [p for folder in (DATA, OUT) for p in folder.rglob('*') if p.is_file() and p.name != 'artifact-manifest.json']
    audit.save(OUT / 'artifact-manifest.json', {str(p.relative_to(ROOT)):audit.sha(p) for p in paths})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def report(summary, rows):
    lines = ['# 補助標本追加：249人の監査と新フレーム各100人の出典確認', '',
        '承認されたメタデータ段階を実施。固定版v2は保持し、追加のモデル回答・評価用書式・ニューロン抽出・介入は未実行。'
        '新しい人物のS1/S2通過者数は未計測であり、候補数と区別する。', '',
        '[Q1/Q4候補名簿](candidate-roster.md) ／ [候補CSV](candidates-q1-q4.csv) ／ [全649人](all649.csv) ／ '
        '[既存249人の監査](existing249-audit.csv) ／ [新400人の確認結果](new400-source-review.csv) ／ '
        '[機械可読名簿](../../../data/factual_recall/supplement-expansion-metadata-v3/candidate-roster.json)', '',
        f'次の入口スクリーニングに向けた[確認用の仮名簿](proposed-screening-roster.csv)は{summary["proposed_screening_people"]}人、'
        f'S1/S2合計{summary["proposed_selection_generations"]}生成相当。各競技の低40人・新枠高20人の上限を適用し、固定hash順で選んだ。'
        '実行は未承認・未実行であり、名簿確認前に回答を取得しない。既存の高群は再生成しない。', '',
        '## 低20人＋高20人の確保可能性', '',
        f'既にS1/S2両方に正答した人数は固定版の低10人・高86人のまま、競技を揃えた確定分は各群{summary["confirmed_pairs"]}人。'
        '新候補はすべて未計測であり、追加通過者を0人と判定した意味ではない。', '',
        '|競技|既存プールから追加Q1候補|同Q4候補|新フレームQ1候補|同Q4候補|確定ペア|全候補通過時の上限|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for c in summary['by_sport']:
        lines.append(f'|{NAMES[c["sport"]]}|{c["original_q1_candidates"]}|{c["original_q4_candidates"]}|'
                     f'{c["new_frame_q1_candidates"]}|{c["new_frame_q4_candidates"]}|{c["confirmed_pairs"]}|'
                     f'{c["optimistic_pairs_if_all_unmeasured_candidates_pass"]}|')
    lines += ['', f'確認済み候補が全員通過すると仮定した、競技・由来を揃えた上限は **各群{summary["optimistic_pairs_if_all_unmeasured_candidates_pass"]}人**。', '',
        ('候補名簿上は各群20人に到達し得るが、実際の確保はS1/S2未計測のため未確認。' if summary['verified_roster_could_reach_twenty_pairs_if_all_pass'] else
         '今回の確認範囲の確定候補だけでは、全員通過しても各群20人に届かない。追加モデル実験だけではこの人数不足を解消できない。'), '',
        '上限は競技・候補集団ごとに両群を同数にし、各競技最大4組で計算した。元735人からの追加低群には同じ集団の未使用の固定高群を利用できる。'
        '新フレームの低群には新フレーム内の高群が必要。群の人数だけを集計して既存高群を無条件に流用しない。'
        '不確定な出典や知名度を推測で埋めた上限は主集計に含めない。', '',
        '![追加候補数と、確定分・名簿上限の区別](figures/candidate-feasibility.png)', '',
        '## 249人の監査', '',
        '旧Q2/Q3から選んだ未計測249人に、v2と同じ時点アンカー・移動ログ・ページID・リダイレクト・閲覧数監査を適用した。'
        '元の競技別数値境界を維持し、追加プールから四分位を作り直していない。', '',
        '|競技|監査人数|修正Q1|修正Q2|修正Q3|修正Q4|知名度未確定|', '|---|---:|---:|---:|---:|---:|---:|']
    for c in summary['by_sport']:
        if c['sport'] == 'baseball':
            continue
        lines.append(f'|{NAMES[c["sport"]]}|{c["original_attempted"]}|{c["original_q1_candidates"]}|{c["original_q2_candidates"]}|'
                     f'{c["original_q3_candidates"]}|{c["original_q4_candidates"]}|{c["original_unresolved_title"]}|')
    lines += ['', '未確定1人はRick Meyer（テニス）。日別API応答に必要な10日付が含まれていないため、ゼロに置換せず、'
              '旧Q2から別の層へ推測で振り替えず、[未確定一覧](unresolved-titles.csv)に理由と証拠を保存した。']
    lines += ['', '## 新フレーム400人の出典確認', '',
        '事前のhash順で各競技100人を固定し、失格者や未確定者を別人へ入れ替えなかった。元の資格確認済み・除外済み人物、元100人・320人・予備10人を再投入していない。', '',
        '|競技|確認を試みた人数|資格・通常名確認済み|修正Q1|修正Q4|資格通過後の知名度未確定|', '|---|---:|---:|---:|---:|---:|']
    for c in summary['by_sport']:
        if c['sport'] == 'baseball':
            continue
        lines.append(f'|{NAMES[c["sport"]]}|{c["new_frame_attempted"]}|{c["new_frame_source_qualified"]}|'
                     f'{c["new_frame_q1_candidates"]}|{c["new_frame_q4_candidates"]}|{c["new_frame_unresolved_title"]}|')
    lines += [f'|計|400|{sum(c["new_frame_source_qualified"] for c in summary["by_sport"])}|'
              f'{sum(c["new_frame_q1_candidates"] for c in summary["by_sport"])}|'
              f'{sum(c["new_frame_q4_candidates"] for c in summary["by_sport"])}|'
              f'{sum(c["new_frame_unresolved_title"] for c in summary["by_sport"])}|', '',
        '他競技への言及22件を本文の文脈でレビューした。Nat CliftonとPrice Brookfieldは本人のプロ野球歴が確認できたため除外。'
        '同じ競技のminor league、家族、高校・大学、放送業、曖昧さ回避案内は、本人の別競技のプロ出場と混同しない。'
        '別の資格条件や通常名の本人同定で不通過となった人物を、文脈レビューで救済していない。'
        '[レビュー記録](../../../data/factual_recall/supplement-expansion-metadata-v3/multisport-review.json)を保存した。']
    fragile = [c for c in summary['by_sport'] if c['additional_pairs_required'] > 0
               and c['original_q1_candidates'] == 0
               and c['new_frame_q4_candidates'] <= c['additional_pairs_required']+1]
    if fragile:
        lines += ['', '候補数の余裕が小さい競技：' + '、'.join(
            f'{NAMES[c["sport"]]}は新枠高群{c["new_frame_q4_candidates"]}候補から最低{c["additional_pairs_required"]}人の通過が必要'
            for c in fragile) + '。名簿上の上限と、実際に集まる見込みを同一視しない。']
    lines += ['', 'NBAは記事のNBA統計・経歴と権威IDを照合する既存の補完規則を維持。公式本文の過去の取得403を明記し、新規各人を直接取得済みとはしない。'
        'ATPも記事の順位・達成年と公式IDの照合を維持し、1973年以前の世界順位等をATP順位に含めない。PGA/NHLは取得できた公式キャリア・年度別出場記録を保存した。'
        'HTTP403、記録不足、解析不能を「競技実績がない」と断定しない。採用基準を確認できないため候補から分けた。', '',
        '## 限界と次の判断', '',
        '- 低・高群は元735人で固定した数値閾値による分類。全選手の四分位ではない。指標は当時の正規記事名へのアクセスで、全リダイレクトの無条件合算ではない。',
        '- 公開移動ログとWikidataの独立した2時点の題名を照合するが、秘匿・削除された履歴を完全に監査したとはしない。欠測・矛盾は未確定として残す。',
        '- 候補者の知名度や資格の確認は、モデルがその人物を知っているという証拠ではない。正答者に限定する選別バイアスも将来の解析に残る。',
        '- 今回は各競技100人までの出典確認に限定し、500人への拡大やQ2への条件緩和はしていない。',
        '- 名簿と候補不足を確認後、追加出典確認またはモデルの入口スクリーニングの範囲を判断する。ユーザーの確認前にモデルを実行しない。', '',
        '[手順・再現方法](../../../experiments/supplement-expansion-metadata.md) ／ [検証](checks.json) ／ [集計JSON](summary.json)', '']
    (OUT / 'report.md').write_text('\n'.join(lines))


def plots(summary):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/neuron-basis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    cells = summary['by_sport']
    active = [c for c in cells if c['sport'] != 'baseball']
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(4)
    axes[0].bar(x-.18, [c['new_frame_q1_candidates'] for c in active], .36, label='Q1 candidates')
    axes[0].bar(x+.18, [c['new_frame_q4_candidates'] for c in active], .36, label='Q4 candidates')
    axes[0].set(title='New candidates: model answers not measured', ylabel='People',
                xticks=x, xticklabels=['Basketball', 'Tennis', 'Golf', 'Ice hockey'])
    x = np.arange(5)
    axes[1].bar(x-.18, [c['confirmed_pairs'] for c in cells], .36, label='Confirmed from frozen v2')
    axes[1].bar(x+.18, [c['optimistic_pairs_if_all_unmeasured_candidates_pass'] for c in cells], .36,
                label='Upper bound if all candidates pass')
    axes[1].set(title='Matched pairs: confirmed vs roster upper bound', ylabel='Pairs',
                xticks=x, xticklabels=['Basketball', 'Baseball', 'Tennis', 'Golf', 'Ice hockey'],
                yticks=range(5))
    for ax in axes:
        ax.legend(fontsize=8)
        ax.tick_params(axis='x', rotation=25)
    fig.tight_layout()
    (OUT / 'figures').mkdir(exist_ok=True)
    fig.savefig(OUT / 'figures/candidate-feasibility.png', dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()
