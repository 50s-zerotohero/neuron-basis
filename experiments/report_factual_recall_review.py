"""Compare saved v2/v3 scoring, rankings, interventions and Neuron Lens evidence."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'neuron-basis-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .factual_recall_pilot import ROOT,digest,rank_candidates,read_json,write_json
from neuron_basis.answer_scoring import classify_answer

METHODS = ['legacy','alias_logmass','margin']
NAMES = {'legacy':'M0: canonical logP','alias_logmass':'M1: alias log mass','margin':'M2: contrastive margin'}
COLORS = dict(zip(METHODS,['#3267a8','#e28b29','#278459']))
WORDS = {'basketball':['basketball','nba','篮球'], 'baseball':['baseball','mlb','棒球'],
         'tennis':['tennis','wimbledon','网球'], 'golf':['golf','pga','高尔夫','高爾夫'],
         'ice_hockey':['hockey','nhl','puck','冰球']}


def node_set(nodes,k):
    return {(n['layer'],n['neuron']) for n in nodes[:k]}


def word_match(text,sport):
    return any(w in str(text).casefold() for w in WORDS[sport])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'results/factual_recall/pilot10-v3')
    args=parser.parse_args()
    out=args.output
    protocol=read_json(out/'protocol.json')
    people=read_json(out/'dataset.json')['people']
    ids=[p['id'] for p in people]
    names={p['id']:p['name'] for p in people}
    sports={p['id']:p['sport'] for p in people}
    reference=ROOT/protocol['reference_directory']
    manifest=read_json(out/'manifest.json')
    if any(manifest['stages'].get(s,{}).get('status')!='complete' for s in ['probe','baseline','mapping','intervention']):
        raise ValueError('Complete all GPU stages first')
    methods=read_json(out/'candidates.json')['methods']
    candidates={method:{p['person_id']:p for p in rows} for method,rows in methods.items()}
    baselines=[]
    for p in people:
        for t in protocol['templates']:
            r=read_json(out/'baseline'/p['id']/f"{t['id']}.json")
            baselines.append(dict(person_id=p['id'],name=p['name'],sport=p['sport'],template_id=t['id'],split=t['split'],
                legacy_correct=r['legacy_correct'],runtime_revised_correct=r['revised_correct'],
                revised_correct=classify_answer(r['generation'])==p['sport'],generation=r['generation'],
                canonical_probability=np.exp(r['scores']['canonical']),alias_probability=r['scores']['alias_probability'],
                margin=r['scores']['margin'],restricted_prediction=r['scores']['restricted_prediction'],
                canonical_numerical_gap=r['canonical_numerical_gap']))
    baseline=pd.DataFrame(baselines)
    baseline.to_csv(out/'baseline-comparison.csv',index=False)
    evaluation=baseline[baseline.split=='evaluation']
    stable=evaluation.groupby('person_id').revised_correct.sum().to_dict()
    strict=baseline.groupby('person_id').revised_correct.sum().to_dict()
    stable_ids={p for p,v in stable.items() if v==2}
    strict_ids={p for p,v in strict.items() if v==4}
    overlaps=[]
    replication=[]
    for p in people:
        pid=p['id']
        score=[]
        for tid in ['select_1','select_2']:
            r=read_json(out/'baseline'/pid/f'{tid}.json')
            if digest(out/r['tensor_file'])!=r['tensor_sha256']:
                raise ValueError('Selection tensor checksum mismatch')
            tensors=torch.load(out/r['tensor_file'],map_location='cpu',weights_only=True)
            score.append(tensors['attribution_canonical'])
        reranked=rank_candidates(score,100)
        old=candidates['legacy'][pid]['ranked']
        replication.append(dict(person_id=pid,overlap100=len(node_set(old,100)&node_set(reranked,100)),
                                ordered_top100_equal=[(n['layer'],n['neuron']) for n in old]==[(n['layer'],n['neuron']) for n in reranked]))
        for method in METHODS:
            new=candidates[method][pid]['ranked']
            for k in [1,3,5,20,100]:
                a,b=node_set(old,k),node_set(new,k)
                overlaps.append(dict(person_id=pid,method=method,k=k,intersection=len(a&b),jaccard=len(a&b)/len(a|b),
                                     top1=f"L{new[0]['layer']}:N{new[0]['neuron']}"))
    overlaps=pd.DataFrame(overlaps)
    overlaps.to_csv(out/'candidate-overlap.csv',index=False)
    write_json(out/'canonical-replication.json',replication)
    rows=[json.loads(line) for line in (out/'interventions.jsonl').read_text().splitlines()]
    for row in rows:
        row['runtime_revised_correct']=row['revised_correct']
        row['revised_correct']=(classify_answer(row['generation'])==sports[row['person_id']]
                                if row['generation'] is not None else None)
    records=pd.DataFrame([dict(key=r['key'],method=r['method'],person_id=r['person_id'],template_id=r['template_id'],
        mode=r['mode'],selection=r['selection'],donor_id=r['donor_id'],k=r['k'],
        canonical=r['deltas']['canonical'],alias_logmass=r['deltas']['alias_logmass'],margin=r['deltas']['margin'],
        runtime_revised_correct=r['runtime_revised_correct'],revised_correct=r['revised_correct'],
        generation=r['generation'],generation_origin=r['generation_origin'],
        restoration_error=r['restoration_error'],reference_canonical_delta=r['reference_canonical_delta']) for r in rows])
    records.to_csv(out/'intervention-comparison.csv',index=False)
    effects=[]
    for method in METHODS:
        for pid in ids:
            for k in protocol['k_values']:
                subset=records[(records.method==method)&(records.person_id==pid)&(records.k==k)]
                selected=subset[(subset['mode']=='resample')&(subset.selection=='selected')]
                random=subset[(subset['mode']=='resample')&subset.selection.str.startswith('random_')]
                zero=subset[(subset['mode']=='zero')&(subset.selection=='selected')]
                value=dict(method=method,person_id=pid,k=k,evaluation_consistent=pid in stable_ids,
                           all_four_consistent=pid in strict_ids,correct_n=int(selected.revised_correct.sum()),
                           generation_n=int(selected.revised_correct.count()))
                for metric in ['canonical','alias_logmass','margin']:
                    value[f'selected_{metric}']=float(selected[metric].mean())
                    value[f'random_{metric}']=float(random[metric].mean())
                    value[f'zero_{metric}']=float(zero[metric].mean())
                    value[f'excess_{metric}']=float(selected[metric].mean()-random[metric].mean())
                effects.append(value)
    effects=pd.DataFrame(effects)
    effects.to_csv(out/'effects-comparison.csv',index=False)
    cohort=[]
    for label,cohort_ids in [('all_10',set(ids)),('eval_consistent',stable_ids),('all_four_consistent',strict_ids)]:
        for method in METHODS:
            for k in protocol['k_values']:
                subset=effects[(effects.method==method)&(effects.person_id.isin(cohort_ids))&(effects.k==k)]
                cohort.append(dict(cohort=label,people=len(cohort_ids),method=method,k=k,
                    mean_alias_delta=float(subset.selected_alias_logmass.mean()),
                    mean_alias_excess=float(subset.excess_alias_logmass.mean()),
                    median_alias_excess=float(subset.excess_alias_logmass.median()),
                    mean_margin_delta=float(subset.selected_margin.mean()),
                    correct_n=int(subset.correct_n.sum()),generation_n=int(subset.generation_n.sum())))
    cohort=pd.DataFrame(cohort)
    cohort.to_csv(out/'cohort-comparison.csv',index=False)
    mapping=read_json(out/'mapping-index.json')
    evidence={(n['layer'],n['neuron']):read_json(out/n['file']) for n in mapping['neurons']}
    single=[r for r in rows if r['mode']=='resample' and len(r['nodes'])==1 and
            (r['selection']=='selected' or r['selection'].startswith('single_'))]
    mapped=[]
    for method in METHODS:
        for pid in ids:
            old_rank={(n['layer'],n['neuron']):n['rank'] for n in candidates['legacy'][pid]['ranked']}
            for selection,nodes in [('selected',candidates[method][pid]['ranked'][:3]),
                                   ('random_control',candidates[method][pid]['random_controls'][0][:3])]:
                for rank,node in enumerate(nodes,1):
                    l,n=node['layer'],node['neuron']
                    ev=evidence[(l,n)]
                    obs=[o for o in ev['observations'] if o['method']==method and o['person_id']==pid and
                         o['selection']==selection and o['split']=='selection']
                    eval_obs=[o for o in ev['observations'] if o['method']==method and o['person_id']==pid and
                              o['selection']==selection and o['split']=='evaluation']
                    poles={o['pole'] for o in obs}
                    pole=next(iter(poles)) if len(poles)==1 else 0
                    label=next((r for r in ev['catalog']['evidence']['labels'] if r['pole']==pole),{})
                    tokens=[r['text'] for r in ev['jlens']['positive' if pole==1 else 'negative'][:20]] if pole else []
                    measured=[r for r in single if r['method']==method and r['person_id']==pid and
                              r['nodes'][0]==dict(layer=l,neuron=n)] if selection=='selected' else []
                    value=dict(method=method,person_id=pid,name=names[pid],sport=sports[pid],selection=selection,
                        rank=rank,layer=l,neuron=n,pole=pole,legacy_rank=old_rank.get((l,n)),
                        evaluation_poles=','.join(map(str,sorted({o['pole'] for o in eval_obs}))),
                        pole_changes_in_evaluation=any(o['pole'] not in poles for o in eval_obs),
                        fires=label.get('fires'),writes=label.get('writes'),
                        jlens_top5=json.dumps(tokens[:5],ensure_ascii=False),
                        fires_word_match=word_match(label.get('fires'),sports[pid]),
                        writes_word_match=word_match(label.get('writes'),sports[pid]),
                        jlens_word_match=word_match(' '.join(tokens),sports[pid]),
                        catalog_url=ev['catalog']['url'],catalog_revision=ev['catalog']['revision'],
                        single_n=len(measured),single_correct_n=sum(bool(r['revised_correct']) for r in measured) if measured else None)
                    for metric in ['canonical','alias_logmass','margin']:
                        value[f'single_{metric}']=float(np.mean([r['deltas'][metric] for r in measured])) if measured else None
                    mapped.append(value)
    mapped=pd.DataFrame(mapped)
    mapped.to_csv(out/'neuron-mapping-comparison.csv',index=False)
    readable=[]
    for method in METHODS:
        for selection in ['selected','random_control']:
            for k in [1,3]:
                subset=mapped[(mapped.method==method)&(mapped.selection==selection)&(mapped['rank']<=k)]
                readable.append(dict(method=method,selection=selection,top_k=k,slots=len(subset),
                    fires_match=int(subset.fires_word_match.sum()),writes_match=int(subset.writes_word_match.sum()),
                    jlens_match=int(subset.jlens_word_match.sum()),
                    writes_and_jlens_match=int((subset.writes_word_match&subset.jlens_word_match).sum())))
    readable=pd.DataFrame(readable)
    readable.to_csv(out/'catalog-word-match.csv',index=False)
    # Same neuron, same catalog and same J-Lens: descriptions should not be relabeled.
    shared=[]
    old_index=read_json(reference/'mapping-index.json')
    for node in old_index['neurons']:
        key=node['layer'],node['neuron']
        if key not in evidence:
            continue
        before,after=read_json(reference/node['file']),evidence[key]
        maximum=0.0
        for sign in ['positive','negative']:
            if [r['id'] for r in before['jlens'][sign]]!=[r['id'] for r in after['jlens'][sign]]:
                raise ValueError('Same-neuron J-Lens tokens changed')
            maximum=max(maximum,max(abs(a['cosine']-b['cosine']) for a,b in zip(before['jlens'][sign],after['jlens'][sign])))
        shared.append(dict(layer=key[0],neuron=key[1],labels_equal=before['catalog']['evidence']['labels']==after['catalog']['evidence']['labels'],
                           maximum_jlens_cosine_gap=maximum))
    write_json(out/'shared-neuron-checks.json',shared)
    legacy=records[records.method=='legacy']
    block_checks=[read_json(p) for p in (out/'restoration').rglob('*.json')]
    per_new=1+len(protocol['k_values'])*(1+protocol['donors']*(1+protocol['random_repeats']))+(len(protocol['single_neuron_ranks'])-1)*protocol['donors']
    expected={'legacy':1280,'alias_logmass':len(ids)*2*per_new,'margin':len(ids)*2*per_new}
    physical_conditions={}
    shared_metric_gaps=[]
    shared_generation_equal=[]
    for row in rows:
        key=(row['person_id'],row['template_id'],row['mode'],row['donor_id'],
             tuple(sorted((n['layer'],n['neuron']) for n in row['nodes'])))
        if key in physical_conditions:
            before=physical_conditions[key]
            shared_metric_gaps.append(max(abs(row['deltas'][m]-before['deltas'][m]) for m in ['canonical','alias_logmass','margin']))
            if row['generation'] is not None and before['generation'] is not None:
                shared_generation_equal.append(row['generation']==before['generation'])
        else:
            physical_conditions[key]=row
    checks=dict(expected_rows=expected,observed_rows=records.method.value_counts().to_dict(),unique_keys=records.key.is_unique,
        repeated_identical_physical_conditions=len(shared_metric_gaps),
        maximum_same_condition_metric_gap=max(shared_metric_gaps,default=0.0),
        same_condition_generation_equal=all(shared_generation_equal),
        maximum_canonical_restoration_error=float(records.restoration_error.max()),
        full_restoration_blocks=len(block_checks),maximum_full_restoration_error=max(r['full_alias_margin_error'] for r in block_checks),
        maximum_old_canonical_delta_gap=float((legacy.canonical-legacy.reference_canonical_delta).abs().max()),
        canonical_ordered_top100_exact=all(r['ordered_top100_equal'] for r in replication),
        baseline_canonical_exact=bool((baseline.canonical_numerical_gap.abs()<1e-5).all()),
        mapped_neurons=len(mapping['neurons']),same_neuron_labels_unchanged=all(r['labels_equal'] for r in shared),
        maximum_same_neuron_jlens_gap=max(r['maximum_jlens_cosine_gap'] for r in shared),
        old_reference_candidates_unchanged=digest(reference/'candidates.json')==protocol['reference_candidates_sha256'],
        old_reference_interventions_unchanged=digest(reference/'interventions.jsonl')==protocol['reference_interventions_sha256'],
        alias_mass_dominates_canonical=all(r['after']['alias_logmass']+1e-6>=r['after']['canonical'] for r in rows),
        alias_masses_bounded=all(sum(np.exp(v) for v in r['after']['label_logmasses'].values())<=1.00001 for r in rows))
    write_json(out/'checks.json',checks)
    if checks['observed_rows']!=expected or not all(checks[k] for k in ['unique_keys','canonical_ordered_top100_exact','baseline_canonical_exact','same_neuron_labels_unchanged','old_reference_candidates_unchanged','old_reference_interventions_unchanged','alias_mass_dominates_canonical','alias_masses_bounded','same_condition_generation_equal']):
        raise ValueError('Comparison integrity check failed')
    if checks['maximum_same_condition_metric_gap']>1e-5:
        raise ValueError('Identical physical interventions changed across methods')

    figures=out/'figures'
    figures.mkdir(exist_ok=True)
    b=evaluation.groupby('person_id')[['canonical_probability','alias_probability']].mean().reindex(ids)
    fig,ax=plt.subplots(figsize=(11,5.5),layout='constrained')
    y=np.arange(10)
    ax.barh(y-.16,b.canonical_probability,height=.3,label='One canonical spelling')
    ax.barh(y+.16,b.alias_probability,height=.3,label='Enumerated equivalent spellings')
    ax.set_yticks(y,[names[p] for p in ids]);ax.invert_yaxis();ax.set_xlim(0,1.02)
    ax.set_xlabel('Mean probability over two evaluation prompts')
    ax.set_title('Same model and answers: scoring change only')
    ax.legend(loc='lower right');fig.savefig(figures/'scoring-comparison.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
    for i,method in enumerate(METHODS[1:]):
        values=overlaps[(overlaps.method==method)&(overlaps.k==100)].set_index('person_id').reindex(ids)
        ax.bar(np.arange(10)+(i-.5)*.35,values.intersection,width=.33,label=NAMES[method],color=COLORS[method])
    ax.set_xticks(range(10),[names[p] for p in ids],rotation=30,ha='right')
    ax.set_ylim(0,105);ax.set_ylabel('Shared neurons with M0 / top 100');ax.legend()
    fig.savefig(figures/'candidate-overlap.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(18,7),sharey=True)
    fig.subplots_adjust(left=.06,right=.99,top=.92,bottom=.16,wspace=.15,hspace=.5)
    for i,(ax,pid) in enumerate(zip(axes.flat,ids)):
        for method in METHODS:
            values=effects[(effects.method==method)&(effects.person_id==pid)]
            ax.plot(values.k,values.selected_alias_logmass,'o-',label=NAMES[method],color=COLORS[method])
            ax.plot(values.k,values.random_alias_logmass,'--',color=COLORS[method],alpha=.45,linewidth=.8)
        ax.axhline(0,color='black',linewidth=.5);ax.set_xscale('log')
        ax.set_xticks(protocol['k_values'],[str(k) for k in protocol['k_values']]);ax.set_xlabel('Number of neurons')
        ax.set_title(names[pid]+('' if pid in stable_ids else '\n[baseline unstable/incorrect]'),fontsize=10)
        if i%5==0:ax.set_ylabel('Change in alias log mass')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.015),ncol=3)
    fig.savefig(figures/'effects-common-metric.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,3.7),layout='constrained',sharey=True)
    for ax,method in zip(axes,METHODS):
        counts=Counter(n['layer'] for p in methods[method] for n in p['ranked'])
        ax.bar(range(36),[counts[l] for l in range(36)],color=COLORS[method])
        ax.set_title(NAMES[method]);ax.set_xlabel('Layer, zero-based')
    axes[0].set_ylabel('Top-100 neuron slots / 10 people')
    fig.savefig(figures/'candidate-layers.png',dpi=150);plt.close(fig)
    top_read=readable[(readable.selection=='selected')&(readable.top_k==1)]
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    for i,column in enumerate(['fires_match','writes_match','jlens_match','writes_and_jlens_match']):
        ax.bar(np.arange(3)+(i-1.5)*.18,top_read.set_index('method').reindex(METHODS)[column],width=.17,label=column)
    ax.set_xticks(range(3),[NAMES[m] for m in METHODS]);ax.set_ylim(0,10.5)
    ax.set_ylabel('Top-1 slots with sport-keyword match / 10')
    ax.set_title('Descriptive keyword screening; not interpretation accuracy')
    ax.legend(fontsize=8);fig.savefig(figures/'catalog-word-match.png',dpi=150);plt.close(fig)
    # Report exact data-derived values; narrative interpretation is stored separately.
    def fmt(value):return str(value).replace('|','\\|').replace('\n',' ')
    btable=['| 人物 | 単一表記の平均確率 | 表記合計の平均確率 | 評価2文の正答数 |','|---|---:|---:|---:|']
    ctable=['| 人物 | M1と旧方式の重複 /100 | M2と旧方式の重複 /100 | 旧1位 → M2の1位 |','|---|---:|---:|---|']
    etable=['| 人物 | M0 ΔlogMass | M1 ΔlogMass | M2 ΔlogMass | 正答数 M0 / M1 / M2 |','|---|---:|---:|---:|---|']
    for pid in ids:
        btable.append(f"| {names[pid]} | {b.loc[pid,'canonical_probability']:.4f} | {b.loc[pid,'alias_probability']:.4f} | {stable[pid]}/2 |")
        ov=overlaps[(overlaps.person_id==pid)&(overlaps.k==100)].set_index('method')
        old,new=candidates['legacy'][pid]['ranked'][0],candidates['margin'][pid]['ranked'][0]
        ctable.append(f"| {names[pid]} | {int(ov.loc['alias_logmass','intersection'])} | {int(ov.loc['margin','intersection'])} | L{old['layer']}:N{old['neuron']} → L{new['layer']}:N{new['neuron']} |")
        values=effects[(effects.person_id==pid)&(effects.k==100)].set_index('method')
        etable.append(f"| {names[pid]} | {values.loc['legacy','selected_alias_logmass']:+.3f} | {values.loc['alias_logmass','selected_alias_logmass']:+.3f} | {values.loc['margin','selected_alias_logmass']:+.3f} | "+' / '.join(f"{int(values.loc[m,'correct_n'])}/{int(values.loc[m,'generation_n'])}" for m in METHODS)+' |')
    mtable=['| 人物 | 方式 | 1位ニューロン | fires | writes | 単独 ΔlogMass | 単独 Δmargin | 正答数 |','|---|---|---|---|---|---:|---:|---:|']
    for r in mapped[(mapped.selection=='selected')&(mapped['rank']==1)].to_dict('records'):
        mtable.append(f"| {r['name']} | {r['method']} | [L{r['layer']}:N{r['neuron']}]({r['catalog_url']}) | {fmt(r['fires'])} | {fmt(r['writes'])} | {r['single_alias_logmass']:+.4f} | {r['single_margin']:+.3f} | {int(r['single_correct_n'])}/{r['single_n']} |")
    notes=(out/'interpretation.md').read_text() if (out/'interpretation.md').exists() else '個別の結果解釈は未記入。'
    tests=read_json(out/'test-results.json') if (out/'test-results.json').exists() else None
    test_line=f"- 全テスト{tests['passed']}件が通過。共有prefixへの勾配合算の数値検算と、語形だけの変化を区別するテストを含む。詳細は`pytest.log`。" if tests else ''
    report=f'''# 同じ10人による採点・候補抽出法の再実験

状態: 実測比較。モデル、10人、4入力書式、bfloat16、人物名最終位置、k、donorを固定した探索的な再実験。前回結果は変更していない。

比較元の[前回報告書](../pilot10-v2/report.md)も保持している。

## 変更と対照

M0は旧方式の候補を固定。M1は許容表記の確率合計のlog、M2は正解の表記合計logPと他の指定競技の合計logPとの差で候補を抽出した。全方式を共通の三指標で評価し、自由生成の正誤を併記した。M0のGPU介入も再適用して新指標を計算し、M0の自由生成文だけは前回の保存値を利用した。

許容表記は大小文字とhockey/ice hockey/ice-hockeyを含む固定20表記。トークン列の重複とprefixの包含を拒否し、二重計上せず確率を加算する。長さで平均しない。列挙したtoken-prefixイベントの確率であり、全ての意味的正答や全言語を網羅する指標ではない。

競合集合は元の5競技、football/soccer群、volleyballの7群。marginはこの有限集合内の対比で、語彙全体の正誤確率とは異なる。詳細な式と実行方法は[再現手順](../../../experiments/factual-recall-review.md)を参照。

## 採点変更だけで何が変わるか

同じ通常生成に対して旧採点は{int(evaluation.legacy_correct.sum())}/20、新しい正規化採点は{int(evaluation.revised_correct.sum())}/20。両評価文で正答した{len(stable_ids)}人と、全4文で正答した{len(strict_ids)}人を別集計した。書式や人物を新たに選び直していない。

途中の採点器には`baseball, and he ...`のような通常の説明まで複数回答と誤判定する不具合があった。これを修正し、保存済みの通常生成・介入生成を全件オフラインで再採点した。確率、勾配、候補、介入自体には影響しない。元JSONのruntime採点を保持し、CSVではruntime値と修正後の値を分けた。来歴は`scoring-correction.json`を参照。

{chr(10).join(btable)}

![同じ回答に対する採点の比較](figures/scoring-comparison.png)

## 候補ニューロンの変化

旧単一表記の勾配を新コードで再計算したところ、全10人で上位100個の順位まで一致した。したがって以下の候補変更は、候補抽出処理の再現失敗によるものではない。

{chr(10).join(ctable)}

![候補集合の重複](figures/candidate-overlap.png)

![候補の層分布](figures/candidate-layers.png)

層分布は各人の上位候補の出現件数で、記憶の保存容量や因果的な分散度ではない。目的関数の単位が異なるため、生の帰属スコアの絶対値で方式の優劣を付けない。

## 介入効果を同じ指標で比較

次は上位100個へのResample、評価2文×3donorの平均。ΔlogMassは正解表記集合のlog確率の介入後−通常時。正答数は自由生成6条件で、当初不安定・不正解だった人物の値を知識喪失と混同しない。

{chr(10).join(etable)}

![共通指標による介入曲線](figures/effects-common-metric.png)

実線は選抜候補、同色破線はその方式の層別個数を揃えたランダム対照の平均。3集合は動作対照で、有意性の検定や信頼区間には使わない。対照との差、ゼロ化、canonicalとmarginの差は`effects-comparison.csv`に保存した。8人/7人の条件付き集計は`cohort-comparison.csv`を参照。

## Neuron Lensとの照合がどう変わったか

カタログとJ-Lensの版は固定。同じニューロンの説明を変更したのではなく、選ばれるニューロンを比較した。和集合{checks['mapped_neurons']}ニューロンの正負pole・活性例・R/S-lens・ローカルJ-Lensを保存した。旧照合と共通するニューロンのlabelsは全て一致し、J-Lens cosineの最大差は{checks['maximum_same_neuron_jlens_gap']:.8f}だった。カタログの厳密な重みrevisionが不明という制限は変わらない。

カタログ出典は[Neuron Lens](https://neuron-lens.com)、a9lim and treetown, with Claude、[固定版データ](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3/tree/cb7aed652361fe603240f12de6110302879263d0)、CC BY 4.0。fires/writesは自動説明の引用で、因果的な役割の確定値ではない。J-Lensの出典は[ローカルの来歴](../../../data/JLENS.md)を参照。

{chr(10).join(mtable)}

![競技語の一致件数](figures/catalog-word-match.png)

競技語の一致は、fires/writesやJ-Lensの上位語に固定キーワードが現れるかという記述統計。意味解釈の正解率でも、因果的に必要なニューロンの割合でもない。選抜・ランダム候補の双方を`catalog-word-match.csv`へ保存した。上位3個までの説明と実測効果を結合した表は`neuron-mapping-comparison.csv`を参照。

## 結果の解釈

{notes}

## 数値・再現性の検証

- 初期のbfloat16バッチ化案は逐次計算との数値差が大きく、選抜前に却下。記録は`pilot10-v3-batch-probe/`に残した。
- 採用方式はprefixごとの1入力forward。独立した条件付き採点との検算差は約1e-6以下、canonical rootは前回と一致。
- 比較介入はM0={expected['legacy']}、M1={expected['alias_logmass']}、M2={expected['margin']}、計{sum(expected.values())}条件。M0にだけ方式非依存の旧交差介入100条件を含めた。
- 各条件の通常canonical予測の復元差の最大値は{checks['maximum_canonical_restoration_error']:.8f}。{checks['full_restoration_blocks']}ブロックで全alias/marginも復元し、最大差は{checks['maximum_full_restoration_error']:.8f}。
- M0のcanonical介入効果と前回記録の最大差は{checks['maximum_old_canonical_delta_gap']:.8f}。旧候補・介入ファイルのchecksumは不変。
- 方式間で同じ座標集合・donor・介入方式になった{checks['repeated_identical_physical_conditions']}条件を照合し、三指標の最大差は{checks['maximum_same_condition_metric_gap']:.8f}。比較可能な自由生成も一致。
- モデルrevision、スコア仕様、入力、donor、候補、対照、コードスナップショット、元テンソルの参照checksumを保存。
{test_line}

## 限界と100人へ進む条件

同じ10人での手法開発であり、知名度との関係、他の人物・モデルへの一般化、人物専用ニューロンの存在を確定しない。有限の表記集合と競合集合に依存し、bfloat16、主語末尾のMLP、未整合のdonor、少数のランダム集合という制限も残る。大きなmargin変化だけで知識が失われたとはせず、表記合計と自由生成を確認する。出力語彙に基づく候補抽出なので、同じ競技語の一致率が増えただけでは機構の説明が改善した証明にもならない。人名処理や一般的な出力劣化を、特定知識への効果から完全に分離する実験も未実施である。

100人へ進む前に、採点・候補抽出の主方式を固定し、表記や競合集合への感度、別名/別関係への転移、ランダム対照の増量を検討する。この10人は本実験の確認標本から除外する。
'''
    (out/'report.md').write_text(report)
    (out/'code'/f'report-{digest(__file__)}.py').write_bytes(Path(__file__).read_bytes())
    scoring=ROOT/'neuron_basis/answer_scoring.py'
    (out/'code'/f'scoring-report-{digest(scoring)}.py').write_bytes(scoring.read_bytes())
    print(json.dumps(checks,ensure_ascii=False,indent=2))
    print('Report:',out/'report.md')


if __name__=='__main__':main()
