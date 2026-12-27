"""Offline participant counts and feasibility after all 640 screening answers."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path

from neuron_basis.answer_scoring import classify_answer
from neuron_basis.supplement_screening import SPORTS, summarize_person, balanced_proposal, screening_roster
from .factual_recall_pilot import ROOT, digest, read_json, write_json

OUTPUT=ROOT/'results/factual_recall/supplement-screening-v1'
NAMES={'basketball':'バスケットボール','baseball':'野球','tennis':'テニス','golf':'ゴルフ','ice_hockey':'アイスホッケー'}


def csvwrite(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=fields);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def main(output):
    m=read_json(output/'manifest.json');assert m['status']=='complete'
    data=read_json(output/'dataset.json');config=read_json(output/'protocol.json')
    assert digest(output/'dataset.json')==config['roster_sha256']
    assert digest(ROOT/config['scorer_path'])==config['scorer_sha256']
    for path,h in read_json(output/'preserved-original.json').items():assert digest(ROOT/path)==h
    with (ROOT/'data/factual_recall/cohort100/eligible-pool.csv').open(encoding='utf-8-sig',newline='') as stream:
        pool=list(csv.DictReader(stream))
    original=read_json(ROOT/'data/factual_recall/cohort100/cohort100-candidates.json')['people']
    reconstructed=screening_roster(pool,original,read_json(ROOT/'data/factual_recall/cohort100/sampling-summary.json'))
    assert reconstructed==data['people']
    assert len(data['people'])==320 and len(m['records'])==640
    records=[];people=[]
    for p in data['people']:
        rows=[]
        for t in config['templates']:
            key=p['qid']+'/'+t['id'];path=output/'screening'/p['qid']/f'{t["id"]}.json'
            assert digest(path)==m['records'][key]
            r=read_json(path)
            assert r['signature']==m['signature']
            assert r['template_id'] in ('select_1','select_2') and r['split']=='selection'
            assert r['name']==p['name'] and r['sport']==p['sport'] and r['fame_stratum']==p['fame_stratum']
            assert r['prompt']==t['text'].format(name=p['name'])
            assert r['generated_label']==classify_answer(r['generation'])
            assert r['correct']==(r['generated_label']==p['sport'])
            assert not r['interventions_run'] and not r['candidate_extraction_run']
            assert sum(__import__('math').exp(v) for v in r['scores']['label_logmasses'].values())<=1+1e-5
            rows.append(r);records.append(r)
        people.append(summarize_person(p,rows))
    quality_path=output/'source-quality-flags.json'
    quality=read_json(quality_path) if quality_path.exists() else None
    flagged={p['qid'] for p in quality['flagged_people']} if quality else set()
    selected,cells,feasibility=balanced_proposal(people)
    chosen={p['qid'] for p in selected}
    for p in people:
        p['selected_for_balanced_proposal']=p['qid'] in chosen
        p['fame_quality_status']='flagged_title_change_low_fame_unverified' if p['qid'] in flagged else 'uniform_title_history_audit_pending'
    for p in selected:
        p['selected_for_balanced_proposal']=True
        p['fame_quality_status']='flagged_title_change_low_fame_unverified' if p['qid'] in flagged else 'uniform_title_history_audit_pending'
    for c in cells:
        for q in ('Q1','Q4'):
            group=[p for p in people if p['sport']==c['sport'] and p['fame_stratum']==q]
            prefix=q.lower()
            c[f'{prefix}_candidates']=len(group)
            for n in range(3):c[f'{prefix}_correct_{n}_of_2']=sum(p['correct_count']==n for p in group)
            assert c[f'{prefix}_passed']==c[f'{prefix}_correct_2_of_2']
    totals=[]
    for q in ('Q1','Q4'):
        group=[p for p in people if p['fame_stratum']==q]
        totals.append(dict(fame_stratum=q,candidates=len(group),passed=sum(p['passed'] for p in group),
            correct_0_of_2=sum(p['correct_count']==0 for p in group),correct_1_of_2=sum(p['correct_count']==1 for p in group),
            correct_2_of_2=sum(p['correct_count']==2 for p in group),responses=2*len(group),
            correct_responses=sum(p['correct_count'] for p in group),
            unclassified_responses=sum(p['unclassified_count'] for p in group)))
    answers=[dict(person_id=r['person_id'],name=r['name'],sport=r['sport'],fame_stratum=r['fame_stratum'],
        template_id=r['template_id'],prompt=r['prompt'],generation=r['generation'],generated_label=r['generated_label'],
        correct=r['correct'],classification_status=r['classification_status'],
        alias_logmass=r['scores']['alias_logmass'],alias_probability=r['scores']['alias_probability'],
        canonical_logp=r['scores']['canonical'],margin=r['scores']['margin'],
        new_tokens=r['generation_details']['new_tokens'],hit_max_new_tokens=r['generation_details']['hit_max_new_tokens']) for r in records]
    csvwrite(output/'answers640.csv',answers);csvwrite(output/'people320.csv',people)
    csvwrite(output/'by-sport.csv',cells);csvwrite(output/'by-stratum.csv',totals)
    fields=list(people[0]);csvwrite(output/'passed-candidates.csv',[p for p in people if p['passed']],fields)
    csvwrite(output/'not-passed-candidates.csv',[p for p in people if not p['passed']],fields)
    csvwrite(output/'unclassified-answers.csv',[r for r in answers if r['generated_label'] is None],list(answers[0]))
    csvwrite(output/'balanced-proposal.csv',selected,list(people[0])+['proposal_status','proposal_within_cell_rank'])
    write_json(output/'balanced-proposal.json',dict(status='awaiting_user_review_only',people=selected,
        feasibility=feasibility,heldout_inputs_run=0,interventions_run=False))
    write_json(output/'summary.json',dict(by_sport=cells,by_stratum=totals,feasibility=feasibility))
    write_json(output/'checks.json',dict(people=320,responses=640,unique_response_keys=len({(r['person_id'],r['template_id']) for r in records}),
        source_roster_reconstructed_exact=True,original_100_overlap=0,original_400_records_unchanged=True,
        scorer_unchanged=True,all_grading_recomputed_exact=True,record_checksums_valid=True,
        fame_boundaries_unchanged=True,all_candidates_processed=True,heldout_inputs_run_new_cohort=0,
        interventions_run=False,neuron_candidate_extraction_run=False,
        uniform_title_audit_complete=False,known_fame_quality_flags=len(quality['flagged_people']) if quality else 0))
    plots(output,cells,feasibility)
    low,high=totals
    lines=['# Q1/Q4各160人：補助標本のスクリーニング結果','',
        '状態：承認済み320人×抽出用2書式＝640回答を全件計測。元の100人・400回答は変更していない。'
        '新規対象の評価用書式、ニューロン抽出、介入は未実行。','',
        '[競技別CSV](by-sport.csv) ／ [320人の採否・理由](people320.csv) ／ '
        '[全通過者](passed-candidates.csv) ／ [640回答原文](answers640.csv) ／ '
        '[対応を揃えた仮候補](balanced-proposal.csv) ／ [手順](../../../experiments/supplement-screening.md)','',
        '## 通過者と目標人数','',
        f'Q1は **{low["passed"]}/160人**、Q4は **{high["passed"]}/160人**が2書式とも正答した。'
        '片方だけ正答や判定不能を通過へ変更していない。結果を見て知名度境界や表記判定を変更していない。','',
        '|競技|Q1候補|Q1通過|Q4候補|Q4通過|競技を揃えた採用可能数：各群|',
        '|---|---:|---:|---:|---:|---:|']
    for c in cells:lines.append(f'|{NAMES[c["sport"]]}|{c["q1_candidates"]}|{c["q1_passed"]}|{c["q4_candidates"]}|{c["q4_passed"]}|{c["balanced_per_group"]}|')
    lines += [f'|計|160|{low["passed"]}|160|{high["passed"]}|{feasibility["balanced_per_group"]}|','',
        ('単純な人数だけなら低20人＋高20人を確保できる。' if feasibility['unbalanced_twenty_each_available'] else
         '単純な人数だけでも低20人＋高20人を確保する条件を満たさない。'),
        ('競技ごとに各群4人を揃える目標も満たす。' if feasibility['sport_balanced_twenty_each_available'] else
         f'競技ごとの上限4人・両群同数という事前規則では、最大で **低{feasibility["balanced_per_group"]}人＋高{feasibility["balanced_per_group"]}人**。低20人＋高20人の目標を満たさない。'),'',
        f'両群の通過者がいる競技は{feasibility["paired_sports"]}競技。'+
        ('両群各10人以上・3競技以上という最低運用基準は満たす。ただし検出力保証ではない。' if feasibility['meets_operational_minimum'] else
         '両群各10人以上・3競技以上という最低運用基準も満たしていない。'),'',
        '![競技別通過者と対応を揃えた採用可能数](figures/screening-feasibility.png)','',
        '各競技の採用可能数はmin(4, Q1通過者, Q4通過者)。通過者のうち誰を仮候補にするかは、'
        '回答確率や意味解釈ではなく、モデル実行前に固定したhash順で決めた。仮候補は結果確認用で、介入対象の実行承認ではない。','',
        '## 0/2・1/2・2/2の内訳','',
        '|層|0/2正答|1/2正答|2/2正答＝通過|正答した回答数|',
        '|---|---:|---:|---:|---:|']
    for g in totals:lines.append(f'|{g["fame_stratum"]}|{g["correct_0_of_2"]}|{g["correct_1_of_2"]}|{g["correct_2_of_2"]}|{g["correct_responses"]}/320|')
    lines += ['', '「通過」は2書式で正答したという操作的な条件で、独立した評価への安定性を確認した意味ではない。'
        '2問を独立試行として偶然正答確率を掛け合わせない。','',
        '## Q1の通過者','']
    lowpass=sorted([p for p in people if p['fame_stratum']=='Q1' and p['passed']],key=lambda p:(p['sport'],p['final_draw_key']))
    if lowpass:
        lines+=['|人物|競技|年別1日平均閲覧数の中央値|平均の正解表記確率|仮候補|','|---|---|---:|---:|---|']
        for p in lowpass:
            status='仮候補・知名度に疑義' if p['qid'] in flagged else '仮候補' if p['qid'] in chosen else '予備'
            lines.append(f'|{p["name"]}|{NAMES[p["sport"]]}|{p["median_daily_views"]:.3f}|{p["mean_alias_probability"]:.4f}|{status}|')
    else:lines+=['この固定Q1範囲では、追加160人にも2/2通過者がいなかった。']
    lines += ['', '## 選別と結果の解釈','',
        '- 元の100人のQ1=0/25・Q4=18/25とは別標本。合算して元標本の成績が改善したとは報告しない。',
        '- 全320人を処理し、目標到達による早期停止をしていない。不合格者の原文・確率・0/2と1/2の区別も保存した。',
        '- 固定の7競技群に分類できない回答は、主採点では非正答とし、別競技の明確な回答や非回答を混同せず原文確認できるようにした。'
        '結果に合わせた手作業による通過の救済はしていない。',
        '- 分類外39回答の事後・非盲検の原文レビューでは、すべて別競技の回答だった。'
        '今回の正解競技の表記の取りこぼしはこの39件では見つからず、主採否は不変。'
        '[確認記録](unclassified-review.json)を保持した。',
        '- Q1/Q4境界は元の735人の候補プール内で固定したもので、全歴代選手に対する四分位ではない。'
        '低知名度でも正答する人の抽出は条件付き選別であり、低知名度の母集団全般や知名度の因果効果へ一般化しない。',
        '- 低群の不正解、既知例不足、小さな将来の介入効果を、分散表現の証拠にしない。',
        '- Q2への拡張、外部候補の追加、別モデルへの変更は今回行っていない。必要なら別の標本・規則としてユーザーと確認する。','',
        '## 知名度指標の品質上の注意','',
        ('追加監査で、Q1通過者Elfrid Paytonの現題名の過去閲覧数が、2025年の記事改名により大幅に過小評価されていたことを確認した。'
         '主集計は固定ラベルを維持して11人とするが、この人を低知名度として採用できるとは扱わない。'
         '当該1人だけを外す参考集計ではQ1通過者10人、対応を揃えた数は各群7人となる。'
         '他候補の同様の問題も未監査なので、これは確定した修正版名簿ではない。'
         '[題名履歴と閲覧数の監査結果](source-quality-audit.md)を参照。'
         '通過者だけに都合よく修正を適用せず、候補全体へ同じ監査を行う必要がある。' if quality else
         '記事名変更による過去閲覧数の過小評価は、固定した現題名の系列を使う方法の限界として残る。'),'',
        '## 再現性と次の段階','',
        '既存のモデルrevision・bfloat16/eager/TF32無効・greedy最大12トークン・表記を考慮した採点器を維持した。'
        '採点前に候補一覧・処理順・最終抽出順・プロトコルを保存し、完了後に全採点と元の400回答のchecksumを検証した。'
        '数値検算のための予備10人中2人への再計算は別に保存し、この320人の分母に含めていない。','',
        '今回の結果と仮候補、知名度指標の品質問題を確認し、題名履歴の一律監査を優先して検討する。'
        'その後に評価用2書式による独立した通常回答の確認を検討する。'
        '評価で失敗した人物を都合よく交換しない。介入はこのスクリーニング結果をユーザーが確認するまで開始しない。','']
    (output/'report.md').write_text('\n'.join(lines))
    for source in [Path(__file__),ROOT/'neuron_basis/supplement_screening.py']:
        (output/'code'/f'{source.stem}-{digest(source)}.py').write_bytes(source.read_bytes())
    print(json.dumps(dict(totals=totals,feasibility=feasibility),ensure_ascii=False,indent=2))


def plots(output,cells,feasibility):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/neuron-basis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig,axes=plt.subplots(1,2,figsize=(12,4.5));x=np.arange(5)
    for shift,q,label,color in [(-.18,'q1','Q1 low','#4c78a8'),(.18,'q4','Q4 high','#e45756')]:
        vals=[c[f'{q}_passed'] for c in cells]
        axes[0].bar(x+shift,vals,width=.34,label=label,color=color)
        for i,c in enumerate(cells):axes[0].text(i+shift,vals[i]+.4,f'{vals[i]}/{c[q+"_candidates"]}',ha='center',fontsize=8)
    axes[0].set(title='Passed both screening prompts',ylabel='People',ylim=(0,40))
    axes[0].legend();axes[0].set_xticks(x,[s.replace('_','\n') for s in SPORTS],rotation=15)
    vals=[c['balanced_per_group'] for c in cells];axes[1].bar(x,vals,color='#54a24b')
    axes[1].axhline(4,color='#555',linestyle='--',label='Target: 4 per sport / group')
    for i,n in enumerate(vals):axes[1].text(i,n+.08,str(n),ha='center')
    axes[1].set(title=f'Balanced proposal: {feasibility["balanced_per_group"]}/20 per group',ylabel='People per group',ylim=(0,5))
    axes[1].set_xticks(x,[s.replace('_','\n') for s in SPORTS],rotation=15);axes[1].legend(fontsize=8)
    fig.tight_layout();dest=output/'figures';dest.mkdir(exist_ok=True)
    fig.savefig(dest/'screening-feasibility.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUTPUT);main(p.parse_args().output)
