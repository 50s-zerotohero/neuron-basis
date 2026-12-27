"""Offline report of the approved cohort's ordinary answers and stability."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from neuron_basis.answer_scoring import classify_answer
from neuron_basis.cohort_baseline_stats import person_summary, summarize_group, adequacy
from .factual_recall_pilot import ROOT, digest, read_json, write_json

OUTPUT=ROOT/'results/factual_recall/cohort100-baseline-v1'
SPORTS={'basketball':'バスケットボール','baseball':'野球','tennis':'テニス','golf':'ゴルフ','ice_hockey':'アイスホッケー'}
QUARTILES=['Q1','Q2','Q3','Q4']


def csvwrite(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def bootstrap_means(people,rng,repeats=10000):
    cells=defaultdict(list)
    for p in people:cells[(p['sport'],p['fame_stratum'])].append(p['evaluation_accuracy'])
    result=np.zeros(repeats)
    for values in cells.values():
        a=np.asarray(values);draw=rng.integers(0,len(a),size=(repeats,len(a)))
        result+=a[draw].sum(1)/len(people)
    return result


def summarize(key,group,rng):
    out=dict(group=key,**summarize_group(group))
    boot=bootstrap_means(group,rng)
    out.update(evaluation_accuracy_ci_low=float(np.quantile(boot,.025)),
               evaluation_accuracy_ci_high=float(np.quantile(boot,.975)))
    return out


def main(output):
    manifest=read_json(output/'manifest.json')
    if manifest['status']!='complete':raise ValueError('Complete all 400 ordinary-answer records first')
    protocol=read_json(output/'protocol.json');dataset=read_json(output/'dataset.json')
    assert digest(output/'dataset.json')==protocol['roster_sha256']
    assert digest(ROOT/protocol['scorer_path'])==protocol['scorer_sha256']
    assert manifest['interventions_run'] is False and manifest['candidate_extraction_run'] is False
    records=[];by_person=defaultdict(list)
    for p in dataset['people']:
        for t in protocol['templates']:
            key=p['qid']+'/'+t['id'];path=output/'baseline'/p['qid']/f'{t["id"]}.json'
            assert digest(path)==manifest['records'][key]
            r=read_json(path)
            assert r['signature']==manifest['signature']
            assert r['generated_label']==classify_answer(r['generation'])
            assert r['correct']==(classify_answer(r['generation'])==p['sport'])
            assert r['name']==p['name'] and r['sport']==p['sport'] and r['fame_stratum']==p['fame_stratum']
            assert r['prompt']==t['text'].format(name=p['name'])
            assert not r['interventions_run'] and not r['candidate_extraction_run']
            masses=np.exp(list(r['scores']['label_logmasses'].values()))
            assert float(masses.sum())<=1+1e-5
            assert r['scores']['alias_logmass']>=r['scores']['canonical']-1e-6
            records.append(r);by_person[p['qid']].append(r)
    assert len(records)==400 and len({(r['person_id'],r['template_id']) for r in records})==400
    people=[person_summary(by_person[p['qid']]) for p in dataset['people']]
    rng=np.random.default_rng(protocol['seed'])
    overall=summarize('all',people,rng)
    sport=[summarize(s,[p for p in people if p['sport']==s],rng) for s in SPORTS]
    fame=[summarize(q,[p for p in people if p['fame_stratum']==q],rng) for q in QUARTILES]
    cells=[dict(sport=s,fame_stratum=q,**summarize_group([p for p in people if p['sport']==s and p['fame_stratum']==q]))
           for s in SPORTS for q in QUARTILES]
    gate=adequacy(people)
    low=[p for p in people if p['fame_stratum']=='Q1'];high=[p for p in people if p['fame_stratum']=='Q4']
    contrast=bootstrap_means(high,rng)-bootstrap_means(low,rng)
    difference={'evaluation_accuracy_q4_minus_q1':np.mean([p['evaluation_accuracy'] for p in high])-np.mean([p['evaluation_accuracy'] for p in low]),
                'person_bootstrap_ci':[float(np.quantile(contrast,.025)),float(np.quantile(contrast,.975))],
                'interpretation':'observational comparison in this fixed sample; not a fame intervention or localization result'}
    write_json(output/'summary.json',dict(overall=overall,by_sport=sport,by_fame=fame,cells=cells,adequacy=gate,fame_contrast=difference))
    csvwrite(output/'person-summary.csv',people);csvwrite(output/'by-sport.csv',sport)
    csvwrite(output/'by-fame.csv',fame);csvwrite(output/'by-sport-fame.csv',cells)
    answers=[]
    for r in records:
        d=r['generation_details'];s=r['scores']
        answers.append(dict(person_id=r['person_id'],name=r['name'],sport=r['sport'],fame_stratum=r['fame_stratum'],
            template_id=r['template_id'],split=r['split'],prompt=r['prompt'],generation=r['generation'],
            generated_label=r['generated_label'],correct=r['correct'],classification_status=r['classification_status'],
            new_tokens=d['new_tokens'],hit_max_new_tokens=d['hit_max_new_tokens'],ended_with_eos=d['ended_with_eos'],
            canonical_logp=s['canonical'],alias_logmass=s['alias_logmass'],alias_probability=s['alias_probability'],
            margin=s['margin'],restricted_prediction=s['restricted_prediction']))
    csvwrite(output/'answers400.csv',answers)
    csvwrite(output/'unclassified-answers.csv',[r for r in answers if r['generated_label'] is None])
    extra_note=''
    review_path=output/'out-of-scope-review.json'
    if review_path.exists():
        review=read_json(review_path)
        reviewed={(r['person_id'],r['template_id']):r for r in review['rows']}
        unknown={(r['person_id'],r['template_id']) for r in records if r['generated_label'] is None}
        assert set(reviewed)==unknown
        extended=[]
        for pid,rows in by_person.items():
            copied=[]
            for r in rows:
                r=dict(r)
                if r['generated_label'] is None:
                    a=reviewed[(pid,r['template_id'])]
                    assert hashlib.sha256(r['generation'].encode()).hexdigest()==a['generation_sha256']
                    r['generated_label']=a['review_label']
                    assert r['correct']==(r['generated_label']==r['sport'])
                copied.append(r)
            extended.append(person_summary(copied))
        ex=summarize_group(extended);csvwrite(output/'extended-stability-supplement.csv',extended)
        write_json(output/'extended-stability-supplement.json',ex)
        outside=sum(r['review_label'] is not None for r in reviewed.values())
        extra_note=(f'38件を事後に手作業で追加レビューしたところ、{outside}件は固定7群に含まれない別の競技、'
            f'{38-outside}件は明確な競技回答ではなかった。今回の正解競技の表記の取りこぼしはこの38件には見つからず、'
            '主正答率・既知区分は不変。集合外の競技も区別した補助集計では、評価2書式の競技一致は'
            f'{ex["evaluation_label_agreement"]}/100人、同じ誤答は{ex["evaluation_stable_wrong"]}人。'
            'この追加レビューは非盲検・事後であり、主解析の固定ラベルと混ぜない。'
            '[レビュー記録](out-of-scope-review.json)と[補助表](extended-stability-supplement.csv)を保存した。')
    templates=[dict(template_id=t['id'],split=t['split'],responses=100,
        correct=sum(r['correct'] for r in records if r['template_id']==t['id']),
        unclassified=sum(r['generated_label'] is None for r in records if r['template_id']==t['id'])) for t in protocol['templates']]
    csvwrite(output/'by-template.csv',templates)
    write_json(output/'checks.json',dict(expected_inputs=400,observed_inputs=400,people=100,
        record_checksums_valid=True,roster_frozen=True,scoring_recomputed_exact=True,
        alias_masses_bounded=True,canonical_dominated_by_alias_mass=True,
        person_is_observation_unit=True,probe_complete=manifest['probe_complete'],
        interventions_run=False,candidate_extraction_run=False))
    figures(output,sport,fame,cells,people)
    p=lambda x:f'{100*x:.1f}%'
    ci=lambda g:f'{p(g["evaluation_accuracy_ci_low"])}–{p(g["evaluation_accuracy_ci_high"])}'
    lines=['# 100人の通常回答：表記を考慮した正答率と安定性','',
        '状態：承認済み名簿100人×固定4書式＝400回答を実測。介入・候補ニューロン抽出は未実行。','',
        '[400回答CSV](answers400.csv) ／ [人物ごとの安定性](person-summary.csv) ／ '
        '[競技×知名度層](by-sport-fame.csv) ／ [再実行手順](../../../experiments/cohort100-baseline.md)','',
        '## 全体の結果','',
        f'主評価の未使用2書式は **{overall["evaluation_correct"]}/200（{p(overall["evaluation_accuracy"])}）**。'
        f'抽出用2書式は{overall["selection_correct"]}/200（{p(overall["selection_accuracy"])}）、'
        f'全4書式は{overall["all_correct"]}/400（{p(overall["all_accuracy"])}）。','',
        f'抽出用2書式とも正答する「安定既知」は **{overall["stable_known"]}/100人**。'
        f'片方のみ正答は{overall["selection_unstable"]}人、両方非正答は{overall["selection_not_correct"]}人。'
        '評価用2書式の成績ではこの区分を選び直していない。','',
        f'評価2書式とも正答は{overall["evaluation_both_correct"]}人、全4書式正答は{overall["all_four_correct"]}人。'
        f'固定7競技群で評価2書式の競技が一致した人は{overall["evaluation_label_agreement"]}人で、そのうち同じ誤答は{overall["evaluation_stable_wrong"]}人。'
        f'両方が自動判定不能だった人は{overall["evaluation_both_unclassified"]}人で、一致に数えていない。','',
        '## 知名度層別','',
        '|層|人数|評価2書式の正答|正答率|人物単位95%区間|抽出2書式とも正答|全4書式正答|',
        '|---|---:|---:|---:|---|---:|---:|']
    for g in fame:lines.append(f'|{g["group"]}|25|{g["evaluation_correct"]}/50|{p(g["evaluation_accuracy"])}|{ci(g)}|{g["stable_known"]}/25|{g["all_four_correct"]}/25|')
    lines+=['','Q1が候補プール内の低知名度、Q4が高知名度。全歴代選手の四分位ではない。','',
        '![知名度層別の正答率と知識状態](figures/fame-accuracy-stability.png)','',
        f'Q4−Q1の評価正答率差は{100*difference["evaluation_accuracy_q4_minus_q1"]:.1f}ポイント、'
        f'人物単位bootstrap区間は{100*difference["person_bootstrap_ci"][0]:.1f}～{100*difference["person_bootstrap_ci"][1]:.1f}ポイント。'
        '固定標本内の観察的な差であり、知名度の因果効果とは解釈しない。','',
        '## 競技別','',
        '|競技|人数|評価2書式の正答|正答率|抽出2書式とも正答|評価2書式で競技一致|全4書式正答|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for g in sport:lines.append(f'|{SPORTS[g["group"]]}|20|{g["evaluation_correct"]}/40|{p(g["evaluation_accuracy"])}|{g["stable_known"]}/20|{g["evaluation_label_agreement"]}/20|{g["all_four_correct"]}/20|')
    lines+=['','![競技×知名度層の正答率と安定既知人数](figures/sport-fame-grid.png)','',
        '各セルは5人。左は評価2書式の10回答、右は抽出2書式とも正答する人数。'
        '10回答を10人の独立事例として扱わない。','',
        '集計全体ではQ4の正答率が高いが、競技別に同じ傾向とは限らない。'
        'アイスホッケーではQ2が7/10、Q4が4/10で単調ではなく、'
        '抽出書式の正答率25%と評価書式の50%にも差がある。'
        '同じモデルでも書式に依存するため、評価書式で正答しただけで安定した知識想起と断定しない。','',
        '## 入力書式と採点上の確認','',
        '|書式|用途|正答数|自動判定不能|','|---|---|---:|---:|']
    for t in templates:lines.append(f'|{t["template_id"]}|{t["split"]}|{t["correct"]}/100|{t["unclassified"]}/100|')
    unclassified=[r for r in answers if r['generated_label'] is None]
    lines+=['',f'自動判定不能は全体で{len(unclassified)}/400件。主正答率では非正答に含め、'
        '認識された別競技の誤答とは分けて保存した。判定不能は知識がないことの証明ではない。'
        '判定器を結果に合わせて変更せず、原文を[確認一覧](unclassified-answers.csv)で示す。','',extra_note,'',
        f'全4書式で競技ラベルが一致した人は{overall["all_label_agreement"]}人、'
        f'生成本文まで完全一致した人は{overall["all_raw_text_identical"]}人。'
        '今回の「安定性」は入力書式を変えたときの安定性。同一入力の反復サンプリングの変動は測っていない。','',
        '## 次の介入比較に必要な既知例','',
        f'事前指定の抽出2書式による安定既知はQ1={gate["q1_stable_known"]}人、Q4={gate["q4_stable_known"]}人。'
        f'両層に既知例がある競技は{len(gate["paired_sports"])}競技。',
        ('事前の運用基準（Q1/Q4各10人以上・両層が揃う3競技以上）を満たした。ただし検出力保証ではない。' if gate['sufficient_by_operational_rule'] else
         '事前の運用基準（Q1/Q4各10人以上・両層が揃う3競技以上）を満たしていない。知名度による局在・分散の主比較には既知例が不足する。'),'',
        '不正解者への介入が小さいことを分散の証拠にしない。既知例を増やすために元の100人を交換しない。'
        '介入へ進む条件と必要な補助標本は、この通常回答の結果をユーザーと確認してから検討する。','',
        '## 方法・再現性・限界','',
        '- Qwen/Qwen3-4Bの固定revision、bfloat16、eager Attention、TF32無効、greedy生成12トークン。'
        '予備実験と同じ継続入力4書式を固定。名簿と採点コードのchecksumで変更を検出する。',
        '- 自由生成はUnicode・大小文字・hockey/ice hockey/ice-hockeyなどの表記を正規化。'
        '否定・競技の併記・後続説明中の単なる言及は正答にしない。有限のprefix判定であり、任意の言い換えを網羅しない。',
        '- 確率は固定20表記の互いに重ならないtoken-prefixイベントを合計し、長さで平均しない。'
        '7競技群内の最大確率予測と自由生成の正誤は別の列。全ての意味的正答の確率ではない。',
        '- 1人に2評価書式・2抽出書式が対応する。区間は人物ごとに2評価結果を平均し、'
        '競技×知名度層内で人物を再標本化した10,000回のpercentile bootstrap。'
        '固定seed。少人数・全員同じ結果のセルで不確実性を十分表せる保証はなく、母集団を代表する信頼区間とは断定しない。',
        '- 通常回答だけでは知識想起と名前からの推測・競技の出力バイアスを完全には区別できない。'
        '正答率や安定性からニューロンの局在・分散は結論しない。',
        '- 予備実験2例で確率と生成を完全再現した。最初の保存処理エラーによる0レコード試行は'
        '`../cohort100-baseline-attempt0/`に保持し、修正版で400件を取得。科学的な条件は変更していない。','',
        'モデルによる回答計測は完了。介入・候補抽出・Neuron Lensの追加照合は今回の実行に含めていない。','']
    (output/'report.md').write_text('\n'.join(lines))
    snapshots=output/'code';source=Path(__file__)
    (snapshots/f'report-{digest(source)}.py').write_bytes(source.read_bytes())
    statsrc=ROOT/'neuron_basis/cohort_baseline_stats.py'
    (snapshots/f'stats-{digest(statsrc)}.py').write_bytes(statsrc.read_bytes())
    print(json.dumps(dict(overall=overall,adequacy=gate),ensure_ascii=False,indent=2))


def figures(output,sport,fame,cells,people):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/neuron-basis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest=output/'figures';dest.mkdir(exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    ys=np.array([g['evaluation_accuracy'] for g in fame])*100
    err=np.array([[g['evaluation_accuracy']-g['evaluation_accuracy_ci_low'] for g in fame],
                  [g['evaluation_accuracy_ci_high']-g['evaluation_accuracy'] for g in fame]])*100
    err=np.maximum(err,0)  # Guard only floating-point cancellation in plot extents.
    axes[0].bar(QUARTILES,ys,color=['#4c78a8','#72b7b2','#f2cf5b','#e45756'],yerr=err,capsize=4)
    for i,g in enumerate(fame):axes[0].text(i,ys[i]+2,f'{g["evaluation_correct"]}/50',ha='center')
    axes[0].set(title='Held-out prompt accuracy',ylabel='Correct responses (%)',ylim=(0,110))
    bottom=np.zeros(4)
    for key,label,color in [('stable_known','2/2 correct','#54a24b'),('selection_unstable','1/2 correct','#f2cf5b'),('selection_not_correct','0/2 correct','#e45756')]:
        values=[g[key] for g in fame];axes[1].bar(QUARTILES,values,bottom=bottom,label=label,color=color);bottom+=values
    axes[1].set(title='Knowledge state from selection prompts',ylabel='People',ylim=(0,31));axes[1].legend(loc='upper left',fontsize=8)
    fig.tight_layout();fig.savefig(dest/'fame-accuracy-stability.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6))
    for ax,key,title,maxv in [(axes[0],'evaluation_correct','Held-out correct responses (out of 10)',10),(axes[1],'stable_known','Selection-stable-known people (out of 5)',5)]:
        arr=np.array([[next(c[key] for c in cells if c['sport']==s and c['fame_stratum']==q) for q in QUARTILES] for s in SPORTS])
        im=ax.imshow(arr,vmin=0,vmax=maxv,cmap='Blues')
        ax.set_xticks(range(4),QUARTILES);ax.set_yticks(range(5),[s.replace('_',' ') for s in SPORTS]);ax.set_title(title)
        for y in range(5):
            for x in range(4):ax.text(x,y,f'{arr[y,x]}/{maxv}',ha='center',va='center',color='white' if arr[y,x]>maxv*.6 else 'black')
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.tight_layout();fig.savefig(dest/'sport-fame-grid.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUTPUT)
    main(p.parse_args().output)
