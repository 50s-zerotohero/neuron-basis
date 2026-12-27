#!/usr/bin/env python3
"""Reaggregate recorded answers and all intervention conditions, without a model.

Uses the standard library unless --plot is supplied. Recorded scoring is reused;
this is not a fresh model evaluation or a recomputation of tensor gradients.
"""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'published/exploratory-v5'


def read(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def aggregate(source=DEFAULT):
    source=Path(source)
    dataset=read(source/'dataset.json');people={p['qid']:p for p in dataset['people']}
    candidates={p['person_id']:p for p in read(source/'candidates.json')['people']}
    baseline={(pid,t):read(source/'baseline'/pid/f'{t}.json') for pid in people
              for t in ['select_1','select_2','eval_1','eval_2']}
    conditions={}
    for path in sorted((source/'interventions').rglob('*.json')):
        r=read(path);pid,tid,kind,rep,k=r['key'].split('|');rep=int(rep);k=int(k)
        assert pid in people and tid in ['eval_1','eval_2']
        assert r['restoration_error']<=1e-5
        assert r['baseline_correct']==baseline[(pid,tid)]['correct']
        nodes=(candidates[pid]['random_controls'][rep] if kind=='random' else candidates[pid]['ranked'])[:k]
        assert r['nodes']==[dict(layer=n['layer'],neuron=n['neuron']) for n in nodes]
        assert max(abs(r['baseline'][m]-baseline[(pid,tid)]['scores'][m]) for m in ['canonical','alias_logmass','margin'])<=1e-5
        if kind=='identity':
            assert r['generation_details']['token_ids']==baseline[(pid,tid)]['generation_details']['token_ids']
            assert max(abs(v) for v in r['deltas'].values())<=1e-5
        key=(pid,tid,kind,rep,k)
        assert key not in conditions
        conditions[key]=r
    expected=sum(2*(1+len(c['available_k'])*4) for c in candidates.values())
    assert len(conditions)==expected
    person_effects=[];answers=[]
    for pid,c in candidates.items():
        for k in c['available_k']:
            selected=[];control=[]
            for tid in ['eval_1','eval_2']:
                s=conditions[(pid,tid,'selected',0,k)]
                rnd=[conditions[(pid,tid,'random',rep,k)] for rep in range(3)]
                selected.append(s['baseline']['alias_logmass']-s['after']['alias_logmass'])
                control.append(statistics.mean(r['baseline']['alias_logmass']-r['after']['alias_logmass'] for r in rnd))
            person_effects.append(dict(person_id=pid,name=people[pid]['name'],sport=people[pid]['sport'],
                fame_stratum=people[pid]['fame_stratum'],pair_id=people[pid]['pair_id'],k=k,
                selected_drop=statistics.mean(selected),random_mean_drop=statistics.mean(control),
                excess_drop=statistics.mean(selected)-statistics.mean(control)))
    for k in [1,5,20,100]:
        selected=[r for key,r in conditions.items() if key[2]=='selected' and key[4]==k]
        random=[[r for key,r in conditions.items() if key[2]=='random' and key[3]==rep and key[4]==k] for rep in range(3)]
        answers.append(dict(k=k,selected_correct=sum(r['correct'] for r in selected),inputs=len(selected),
            selected_correct_to_wrong=sum(r['baseline_correct'] and not r['correct'] for r in selected),
            selected_wrong_to_correct=sum(not r['baseline_correct'] and r['correct'] for r in selected),
            random_correct=[sum(r['correct'] for r in group) for group in random]))
    groups=[]
    for k in [1,5,20,100]:
        for q in ['Q1','Q4']:
            rows=[r for r in person_effects if r['k']==k and r['fame_stratum']==q]
            groups.append(dict(k=k,fame_stratum=q,people=len(rows),
                mean_selected_drop=statistics.mean(r['selected_drop'] for r in rows),
                mean_random_drop=statistics.mean(r['random_mean_drop'] for r in rows),
                mean_excess=statistics.mean(r['excess_drop'] for r in rows),
                median_excess=statistics.median(r['excess_drop'] for r in rows)))
    pairs=[]
    for pair in dataset['pairs']:
        for k in [1,5,20,100]:
            low=next(r for r in person_effects if r['person_id']==pair['low_id'] and r['k']==k)
            high=next(r for r in person_effects if r['person_id']==pair['high_id'] and r['k']==k)
            pairs.append(dict(**pair,k=k,low_excess=low['excess_drop'],high_excess=high['excess_drop'],
                              high_minus_low=high['excess_drop']-low['excess_drop']))
    summary=dict(people=len(people),pairs=len(dataset['pairs']),baseline_evaluation_correct=sum(
        r['correct'] for (pid,tid),r in baseline.items() if tid.startswith('eval_')),
        baseline_evaluation_inputs=sum(tid.startswith('eval_') for pid,tid in baseline),
        intervention_conditions=len(conditions),condition_counts=dict(Counter(k[2] for k in conditions)),
        group_stats=groups,answer_effects=answers,model_loaded=False)
    if source.resolve()==DEFAULT.resolve():
        reference=read(source/'summary.json')
        assert summary['baseline_evaluation_correct']==reference['baseline_evaluation_correct']
        for actual,expected in zip(groups,reference['group_stats']):
            assert (actual['k'],actual['fame_stratum'])==(expected['k'],expected['fame_stratum'])
            for metric in ['mean_selected_drop','mean_random_drop','mean_excess','median_excess']:
                assert abs(actual[metric]-expected[metric])<1e-10,(actual,expected)
        for actual,expected in zip(answers,reference['answer_effects']):
            for field in ['selected_correct','selected_correct_to_wrong','selected_wrong_to_correct']:
                assert actual[field]==expected[field]
    return summary,person_effects,pairs


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=DEFAULT)
    parser.add_argument('--output',type=Path,default=ROOT/'results/reproductions/saved-summary')
    parser.add_argument('--plot',action='store_true')
    args=parser.parse_args()
    if not args.output.resolve().is_relative_to((ROOT/'results/reproductions').resolve()):
        parser.error('Write new summaries under results/reproductions/')
    for relative,expected in read(ROOT/'published/manifest.json').items():
        assert digest(ROOT/relative)==expected,f'Publication artifact changed: {relative}'
    summary,people,pairs=aggregate(args.input)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    write_csv(args.output/'effects-by-person.csv',people);write_csv(args.output/'effects-by-pair.csv',pairs)
    write_csv(args.output/'group-descriptive.csv',summary['group_stats'])
    if args.plot:
        import os
        os.environ.setdefault('MPLCONFIGDIR','/tmp/neuron-basis-mpl')
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,4))
        for q in ['Q1','Q4']:
            rows=[r for r in summary['group_stats'] if r['fame_stratum']==q]
            ax.plot([r['k'] for r in rows],[r['mean_excess'] for r in rows],marker='o',label=q)
        ax.set(xscale='log',xticks=[1,5,20,100],xticklabels=['1','5','20','100'],
               xlabel='Ablated neurons',ylabel='Excess correct-alias logP drop (nats)',title='Descriptive means; 8 people per group')
        ax.axhline(0,color='gray',linewidth=.6);ax.legend();fig.tight_layout()
        fig.savefig(args.output/'primary-effects.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(status='verified_and_reaggregated',people=summary['people'],
        baseline_correct=summary['baseline_evaluation_correct'],
        selected_correct=[r['selected_correct'] for r in summary['answer_effects']],
        conditions=summary['intervention_conditions'],model_loaded=False),indent=2))


if __name__=='__main__':main()
