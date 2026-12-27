"""Offline grading and source-matched feasibility after 204 approved answers."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
import os
from pathlib import Path

from neuron_basis.answer_scoring import classify_answer
from neuron_basis.supplement_screening import SPORTS, summarize_person
from neuron_basis.expansion_screening import source_balanced_proposal
from .factual_recall_pilot import ROOT, digest, read_json, write_json
from scripts.freeze_supplement_title_audit import verify as verify_frozen
from neuron_basis.title_history import classify

OUT = ROOT / 'results/factual_recall/supplement-expansion-screening-v4'
OLD = ROOT / 'results/factual_recall/supplement-title-audit-v2'
NAMES = dict(basketball='バスケットボール', baseball='野球', tennis='テニス', golf='ゴルフ', ice_hockey='アイスホッケー')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def csvwrite(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (list, dict)) else row.get(k)
                             for k in fields})


def strict_bool(value):
    if value not in ('True', 'False'):
        raise ValueError('Invalid boolean in frozen CSV')
    return value == 'True'


def main():
    verify_frozen()
    manifest = read_json(OUT / 'manifest.json')
    assert manifest['status'] == 'complete' and len(manifest['records']) == 204
    config = read_json(OUT / 'protocol.json')
    data = read_json(OUT / 'dataset.json')
    source = ROOT / data['source_path']
    assert digest(source) == data['source_sha256']
    approved = read_json(source)['people']
    assert [(p['qid'], p['name'], p['sport'], p['fame_stratum']) for p in data['people']] == [
        (p['qid'], p['name'], p['sport'], p['revised_fame_stratum']) for p in approved]
    cuts = {p['sport']:p['fame_log1p_cutpoints'] for p in read_json(ROOT / 'data/factual_recall/cohort100/sampling-summary.json')}
    assert all(classify(p['fame_log1p'], cuts[p['sport']]) == p['fame_stratum'] for p in data['people'])
    assert digest(ROOT / config['roster_path']) == config['roster_sha256'] == digest(OUT / 'dataset.json')
    assert digest(ROOT / config['scorer_path']) == config['scorer_sha256']
    for path, expected in read_json(OUT / 'preserved-original.json').items():
        assert digest(ROOT / path) == expected, f'Original changed: {path}'
    calibration = read_json(OUT / 'selection-calibration.json')
    assert len(calibration) == 2 and manifest['calibration_selection_inputs_run'] == 2
    for c in calibration:
        assert c['split'] == 'selection' and c['generation_matches'] and c['token_ids_match']
        assert digest(ROOT / c['reference_path']) == c['reference_sha256']
        assert max(c['score_gaps'].values()) <= config['probe_absolute_tolerance']
    people = []
    answers = []
    for p in data['people']:
        records = []
        for template in config['templates']:
            path = OUT / 'screening' / p['qid'] / f'{template["id"]}.json'
            r = read_json(path)
            assert digest(path) == manifest['records'][p['qid'] + '/' + template['id']]
            assert r['signature'] == manifest['signature']
            assert r['template_id'] in ('select_1', 'select_2') and r['split'] == 'selection'
            assert r['prompt'] == template['text'].format(name=p['name'])
            assert r['name'] == p['name'] and r['sport'] == p['sport']
            assert r['fame_stratum'] == p['fame_stratum'] and r['source_cohort'] == p['source_cohort']
            assert classify_answer(r['generation']) == r['generated_label']
            assert r['correct'] == (r['generated_label'] == p['sport'])
            assert not r['interventions_run'] and not r['candidate_extraction_run']
            assert sum(math.exp(v) for v in r['scores']['label_logmasses'].values()) <= 1+1e-5
            records.append(r)
            answers.append(dict(qid=p['qid'], name=p['name'], sport=p['sport'], fame_stratum=p['fame_stratum'],
                source_cohort=p['source_cohort'], template_id=r['template_id'], prompt=r['prompt'],
                generation=r['generation'], generated_label=r['generated_label'], correct=r['correct'],
                alias_probability=r['scores']['alias_probability'], alias_logmass=r['scores']['alias_logmass'],
                margin=r['scores']['margin'], token_ids=r['generation_details']['token_ids'],
                hit_max_new_tokens=r['generation_details']['hit_max_new_tokens']))
        people.append(dict(summarize_person(p, records), screening_status='complete', new_model_answers=2,
            input_proposal_status=p.get('proposal_status'), proposal_status='screening_complete_awaiting_result_review'))
    assert len(people) == 102 and len({(r['qid'], r['template_id']) for r in answers}) == 204
    review = read_json(OUT / 'unclassified-review.json')
    assert {(r['qid'], r['template_id']) for r in review['answers']} == {
        (r['qid'], r['template_id']) for r in answers if r['generated_label'] is None}
    assert not review['grades_changed'] and all(not r['grade_changed'] for r in review['answers'])
    old_metadata = {p['qid']:p for p in read_json(ROOT / 'data/factual_recall/supplement-title-audit-v2/revised-dataset.json')['people']}
    old_people = []
    for p in read_csv(OLD / 'people320-comparison.csv'):
        old_people.append(dict(old_metadata[p['qid']], source_cohort='original_735', passed=strict_bool(p['passed']),
            correct_count=int(p['correct_count']), new_model_answers=0))
    fixed_selected = read_json(OLD / 'balanced-proposal.json')['people']
    selected, cells, feasibility = source_balanced_proposal(old_people, people, fixed_selected)
    chosen = {p['qid'] for p in selected}
    for p in people:
        p['selected_for_balanced_proposal'] = p['qid'] in chosen
    for c in cells:
        for q in ('Q1', 'Q4'):
            group = [p for p in people if p['sport'] == c['sport'] and p['fame_stratum'] == q]
            c[f'new_{q.lower()}_candidates'] = len(group)
    strata = []
    sport_strata = []
    for sport in (*SPORTS, None):
        for q in ('Q1', 'Q4'):
            group = [p for p in people if p['fame_stratum'] == q and (sport is None or p['sport'] == sport)]
            entry = dict(sport=sport or 'all', fame_stratum=q, candidates=len(group),
                passed=sum(p['passed'] for p in group), correct_0_of_2=sum(p['correct_count'] == 0 for p in group),
                correct_1_of_2=sum(p['correct_count'] == 1 for p in group), correct_2_of_2=sum(p['correct_count'] == 2 for p in group),
                correct_responses=sum(p['correct_count'] for p in group), responses=2*len(group),
                unclassified_responses=sum(p['unclassified_count'] for p in group))
            (strata if sport is None else sport_strata).append(entry)
    summary = dict(status='complete_awaiting_user_review', new_people=102, new_selection_answers=204,
        calibration_selection_inputs=2, calibration_excluded_from_cohort_counts=True,
        by_stratum=strata, by_sport_stratum=sport_strata, by_sport=cells,
        previous_matched_pairs=7, feasibility=feasibility, heldout_inputs_run=0,
        interventions_run=False, candidate_extraction_run=False)
    all_fields = list(dict.fromkeys(k for p in people for k in p))
    csvwrite(OUT / 'people102.csv', people, all_fields)
    csvwrite(OUT / 'answers204.csv', answers)
    csvwrite(OUT / 'passed-candidates.csv', [p for p in people if p['passed']], all_fields)
    csvwrite(OUT / 'not-passed-candidates.csv', [p for p in people if not p['passed']], all_fields)
    csvwrite(OUT / 'unclassified-answers.csv', [r for r in answers if r['generated_label'] is None], list(answers[0]))
    csvwrite(OUT / 'by-stratum.csv', strata)
    csvwrite(OUT / 'by-sport-stratum.csv', sport_strata)
    csvwrite(OUT / 'by-sport.csv', cells)
    csvwrite(OUT / 'balanced-proposal.csv', selected)
    write_json(OUT / 'balanced-proposal.json', dict(status='awaiting_user_review_no_evaluation_or_intervention_authorized',
        people=selected, feasibility=feasibility, heldout_inputs_run=0, interventions_run=False))
    write_json(OUT / 'summary.json', summary)
    write_json(OUT / 'checks.json', dict(people=102, new_responses=204, unique_response_keys=204,
        record_checksums_valid=True, scorer_unchanged=True, grading_recomputed_exact=True,
        original_metadata_unchanged=True, frozen_v2_unchanged=True, old_fixed_pairs_retained_exactly=True,
        source_cohort_matching_preserved=True, fixed_fame_thresholds_unchanged=True,
        selection_only_calibration_cases=2, calibration_score_and_generation_match=True,
        heldout_inputs_run=0, candidate_extraction_run=False, interventions_run=False))
    plot(cells)
    report(summary, people)
    for p in (Path(__file__), ROOT / 'neuron_basis/expansion_screening.py', ROOT / 'tests/test_expansion_screening.py'):
        dest = OUT / 'code' / f'{p.stem}-{digest(p)}.py'
        dest.write_bytes(p.read_bytes())
    paths = [p for directory in (ROOT / 'data/factual_recall/supplement-expansion-screening-v4', OUT)
             for p in directory.rglob('*') if p.is_file() and p.name != 'artifact-manifest.json']
    write_json(OUT / 'artifact-manifest.json', {str(p.relative_to(ROOT)):digest(p) for p in paths})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plot(cells):
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/neuron-basis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(5)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    axes[0].bar(x-.18, [c['new_q1_passed'] for c in cells], .36, label='New Q1 passers')
    axes[0].bar(x+.18, [c['new_q4_passed'] for c in cells], .36, label='New Q4 passers')
    axes[0].set(title='New source cohort: both S1/S2 correct', ylabel='People')
    axes[1].bar(x-.18, [c['retained_pairs'] for c in cells], .36, label='Retained frozen v2 pairs')
    axes[1].bar(x+.18, [c['matched_pairs'] for c in cells], .36, label='After new screening')
    axes[1].axhline(4, color='gray', linestyle=':', linewidth=1)
    axes[1].set(title='Matched pairs within sport and source cohort', ylabel='Pairs')
    for ax in axes:
        ax.set_xticks(x, ['Basketball', 'Baseball', 'Tennis', 'Golf', 'Ice hockey'])
        ax.tick_params(axis='x', rotation=25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    (OUT / 'figures').mkdir(exist_ok=True)
    fig.savefig(OUT / 'figures/screening-feasibility.png', dpi=180)
    plt.close(fig)


def report(summary, people):
    f = summary['feasibility']
    q1, q4 = summary['by_stratum']
    lines = ['# 追加102人のS1/S2スクリーニング結果', '',
        '承認された102人×2書式＝204回答を全件計測した。固定Q1/Q4閾値、モデルrevision・生成設定、表記を考慮した既存採点器を維持した。'
        'E1/E2・ニューロン候補抽出・介入は未実行。元データと固定版v2は変更していない。', '',
        '[102人の採否](people102.csv) ／ [204回答原文](answers204.csv) ／ [全通過者](passed-candidates.csv) ／ '
        '[競技・層別](by-sport-stratum.csv) ／ [対応を揃えた仮名簿](balanced-proposal.csv)', '',
        f'新規の通過者は **Q1={q1["passed"]}/{q1["candidates"]}人、Q4={q4["passed"]}/{q4["candidates"]}人**。'
        '通過はS1/S2両方が正答（2/2）の場合だけとし、片方のみ正答・集合外回答・判定不能を救済していない。', '',
        '## 競技・知名度層別の通過者', '',
        '|競技|層|人数|0/2正答|1/2正答|2/2正答＝通過|', '|---|---|---:|---:|---:|---:|']
    for c in summary['by_sport_stratum']:
        if c['candidates']:
            lines.append(f'|{NAMES[c["sport"]]}|{c["fame_stratum"]}|{c["candidates"]}|{c["correct_0_of_2"]}|'
                         f'{c["correct_1_of_2"]}|{c["passed"]}|')
    lines += ['', '野球は既存の4組を保持し、追加モデル入力を作っていない。表の分母は新しい102人のみ。', '',
        '## 低20人＋高20人を確保できるか', '',
        f'元の通過者と合算した人数は低{f["overall_q1_passed"]}人・高{f["overall_q4_passed"]}人。'
        + ('単純な人数では各20人以上になる。' if f['unbalanced_twenty_each_available'] else '単純な人数でも各20人以上を確保する条件を満たさない。'), '',
        f'競技・候補集団を揃える事前規則では **低{f["matched_per_group"]}人＋高{f["matched_per_group"]}人**、'
        f'{f["paired_sports"]}競技。既存7組を維持し、新たに{f["added_pairs"]}組を追加できる。'
        + ('各群20人・5競技の目標を満たす。' if f['sport_and_source_matched_twenty_each_available'] else '各群20人・5競技の目標は未達。'), '',
        '|競技|旧Q1通過|旧Q4通過|新Q1通過|新Q4通過|保持する組|追加組|合計組|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in summary['by_sport']:
        lines.append(f'|{NAMES[c["sport"]]}|{c["old_q1_passed"]}|{c["old_q4_passed"]}|{c["new_q1_passed"]}|'
                     f'{c["new_q4_passed"]}|{c["retained_pairs"]}|{c["added_pairs"]}|{c["matched_pairs"]}|')
    lines += ['', '新フレームの低群に、元735人の高群を無条件に対応させない。元735人→新候補集団の優先順で各競技最大4組。'
        '既存の仮候補14人は取り換えず、追加人物は実行前に固定したhash順で選ぶ。', '',
        f'由来を無視して競技だけ揃える参考集計では各群{f["source_ignored_pairs_sensitivity_only"]}人。これは主比較を置き換える結果ではない。', '',
        ('各群10人以上・対応する3競技以上という最低運用条件は満たす。ただし検出力保証ではなく、当初の20人ずつの目標達成でもない。' if f['meets_operational_minimum'] and not f['sport_and_source_matched_twenty_each_available'] else
         '各群10人以上・対応する3競技以上という最低運用条件も満たしていない。' if not f['meets_operational_minimum'] else
         '人数の運用条件を満たすが、統計的な検出力を保証するものではない。'), '',
        '![追加通過者と対応人数](figures/screening-feasibility.png)', '',
        '## 新しいQ1通過者', '', '|人物|競技|v/日|平均の正解表記確率|仮名簿採用|', '|---|---|---:|---:|---|']
    for p in sorted((p for p in people if p['passed'] and p['fame_stratum'] == 'Q1'), key=lambda p:(p['sport'],p['final_draw_key'])):
        lines.append(f'|{p["name"]}|{NAMES[p["sport"]]}|{p["median_daily_views"]:.3f}|{p["mean_alias_probability"]:.4f}|'
                     f'{"はい" if p["selected_for_balanced_proposal"] else "予備"}|')
    if not q1['passed']:
        lines.append('|通過者なし|—|—|—|—|')
    lines += ['', '## 人数不足の原因として今回確認できたこと', '',
        f'低群は0/2が{q1["correct_0_of_2"]}人、1/2が{q1["correct_1_of_2"]}人で、2書式にまたがる正答の安定性が不足した。'
        '10人の片方だけ正答を通過へ変更していない。高群が通過しても、同じ競技の低群が通過しなければ組を増やせない。', '',
        '分類外16回答の事後・非盲検レビューでは、ultimate frisbee、curling、table tennis、cricket、rugby、skiingという別競技の明確な回答だった。'
        'この16件では正解競技の表記の取りこぼしは見つからず、採点は変更していない。'
        '[レビュー記録](unclassified-review.json)を保存した。今回の不足を表記の問題だけで説明できる証拠はないが、'
        'モデルが知識を持たないのか、固定した質問書式が適さないのか等は、この段階では切り分けられない。', '',
        '## 採点・再現性・限界', '',
        '- 全102人を計測し、人数到達による早期停止はしていない。表記の許容範囲・人物名・知名度閾値を結果に合わせて変更していない。',
        '- 低群の追加候補48人は全件計測済み。候補プール104人から未計測で残る2人はNBA高群で、低群不足の穴埋めにはならない。',
        '- 校正は既存320人のselect_1を2件だけ再計算し、スコア（許容差1e-5）と生成文・トークンの一致を確認。204回答の分母から除き、E1/E2を校正にも使用していない。',
        '- 正答表記集合の合計確率と競技間log確率差も保存したが、通過の判定は実際の生成文に固定の採点器を適用した結果による。高確率だから通過へ救済しない。',
        '- 分類外の回答は[一覧](unclassified-answers.csv)と原文に保存。自動採点器の変更を伴う結果の置換は行っていない。',
        '- 通過は2書式での正答という操作的な条件で、真の知識や未使用書式への安定性を証明しない。人物を独立単位とし、2書式を独立した人物数に足さない。',
        '- 正答者に条件づけた補助標本なので、低知名度の母集団や知名度の因果効果へ一般化しない。元100人・固定v2・新102人の成績を母集団の改善として合算しない。',
        '- 人数不足や将来の小さな介入効果を、分散表現の証拠としない。今回はニューロン候補抽出・Lens照合・介入の結果ではない。', '',
        '## 次の判断', '',
        '今回の結果と仮名簿を確認してから、目標未達時の追加候補確認・探索規模の変更、または名簿固定後の評価用E1/E2を判断する。'
        '評価で失敗した人の除外・補充はしない。E1/E2と介入は今回の承認範囲に含めず、どちらも未実行。', '',
        '[検証](checks.json) ／ [集計JSON](summary.json) ／ [生成環境](environment.json) ／ '
        '[選択用校正](selection-calibration.json) ／ [手順](../../../experiments/expansion-screening.md)', '']
    (OUT / 'report.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
