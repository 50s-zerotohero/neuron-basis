"""Offline report of the fixed 8-pair intervention pilot; no new model calls."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
import os
from pathlib import Path
import statistics

import torch

from .factual_recall_pilot import ROOT, digest, read_json, write_json, rank_candidates, random_matched_order
from neuron_basis.answer_scoring import classify_answer
from neuron_basis.jlens import LENS_PATH
from scripts.freeze_supplement_title_audit import verify as verify_frozen

OUT = ROOT / 'results/factual_recall/exploratory-intervention-v5'
DATA = ROOT / 'data/factual_recall/exploratory-intervention-v5'
NAMES = dict(basketball='バスケットボール', baseball='野球')


def csvwrite(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(row.get(k), ensure_ascii=False) if isinstance(row.get(k), (dict, list)) else row.get(k)
                             for k in fields})


def average(values):
    return statistics.mean(values) if values else None


def main():
    verify_frozen()
    config = read_json(OUT / 'protocol.json')
    dataset = read_json(OUT / 'dataset.json')
    manifest = read_json(OUT / 'manifest.json')
    assert manifest['status'] == 'complete'
    assert all(manifest['stages'][s]['status'] == 'complete' for s in ('evaluation','extract','mapping','intervene'))
    assert digest(DATA / 'dataset.json') == manifest['signature']['dataset_sha256'] == digest(OUT / 'dataset.json')
    assert digest(DATA / 'protocol.json') == manifest['signature']['protocol_sha256'] == digest(OUT / 'protocol.json')
    sources = {'scorer_sha256':'neuron_basis/answer_scoring.py',
               'runner_sha256':'experiments/exploratory_intervention.py',
               'score_backend_sha256':'experiments/review_factual_recall_pilot.py',
               'model_backend_sha256':'experiments/factual_recall_pilot.py',
               'baseline_backend_sha256':'experiments/cohort100_baseline.py'}
    for key,relative in sources.items():
        assert digest(ROOT / relative) == manifest['signature'][key]
    assert digest(ROOT/'uv.lock') == read_json(OUT/'environment.json')['uv_lock_sha256']
    for p,h in read_json(DATA / 'preserved-original.json').items():
        assert digest(ROOT / p) == h
    people = {p['qid']:p for p in dataset['people']}
    assert len(people) == 16 and len(dataset['pairs']) == 8
    baseline, full = [], {}
    candidates = {p['person_id']:p for p in read_json(OUT / 'candidates.json')['people']}
    maximum_root_gap = 0.
    for person_index, person in enumerate(dataset['people']):
        pid = person['qid']
        attributes = []
        for t in config['templates']:
            path = OUT / 'baseline' / pid / f'{t["id"]}.json'
            r = read_json(path)
            assert digest(path) == manifest['baseline_records'][pid+'/'+t['id']]
            assert r['signature'] == manifest['signature'] and r['split'] == t['split']
            assert not r['intervention_applied'] and r['name'] == person['name']
            assert r['correct'] == (classify_answer(r['generation']) == person['sport'])
            assert digest(OUT / r['tensor_file']) == r['tensor_sha256']
            tensors = torch.load(OUT / r['tensor_file'], map_location='cpu', weights_only=True)
            assert tuple(tensors['activations'].shape) == (36, r['prompt_length'], 9728)
            assert tuple(tensors['residuals_full'].shape) == (36, r['prompt_length'], 2560)
            if t['split'] == 'selection':
                recomputed = (tensors['source_activations'] * tensors['gradients_margin']).sum(1)
                torch.testing.assert_close(recomputed, tensors['attribution_margin'])
                attributes.append(tensors['attribution_margin'])
                gap = float((tensors['source_activations'][:,0] - tensors['activations'][:,r['subject_position']].float()).abs().max())
                maximum_root_gap = max(maximum_root_gap, gap)
                assert max(r['selection_replication_gaps'].values()) <= 1e-5
                assert digest(ROOT / r['selection_reference_path']) == r['selection_reference_sha256']
                reference = read_json(ROOT / r['selection_reference_path'])
                assert r['generation'] == reference['generation']
                assert r['generation_details']['token_ids'] == reference['generation_details']['token_ids']
            del tensors
            full[(pid, t['id'])] = r
            baseline.append(dict(person_id=pid, name=person['name'], sport=person['sport'], fame_stratum=person['fame_stratum'],
                pair_id=person['pair_id'], template_id=t['id'], split=t['split'], correct=r['correct'],
                generated_label=r['generated_label'], generation=r['generation'], alias_logmass=r['scores']['alias_logmass'],
                alias_probability=r['scores']['alias_probability'], margin=r['scores']['margin']))
        c = candidates[pid]
        ranked = rank_candidates(attributes, len(c['ranked']))
        assert ranked == c['ranked']
        for repeat, control in enumerate(c['random_controls']):
            assert control == random_matched_order(ranked, 9728, config['seed']+100*person_index+repeat)
            assert not {(n['layer'],n['neuron']) for n in control} & {(n['layer'],n['neuron']) for n in ranked}
            for k in c['available_k']:
                assert Counter(n['layer'] for n in control[:k]) == Counter(n['layer'] for n in ranked[:k])
    assert len(baseline) == 64
    raw_rows, interventions = [], []
    for key,h in manifest['interventions'].items():
        pid,tid,kind,rep,k = key.split('|')
        path = OUT / 'interventions' / pid / f'{tid}-{kind}-{rep}-k{k}.json'
        assert digest(path) == h
        r = read_json(path)
        assert r['signature'] == manifest['signature'] and r['key'] == key and r['split'] == 'evaluation'
        expected_nodes = (candidates[pid]['ranked'][:int(k)] if kind in ('selected','identity')
                          else candidates[pid]['random_controls'][int(rep)][:int(k)])
        assert r['nodes'] == [dict(layer=n['layer'],neuron=n['neuron']) for n in expected_nodes]
        assert r['k'] == len(r['nodes']) == int(k)
        assert r['mode'] == ('self' if kind == 'identity' else 'zero')
        assert r['restoration_error'] <= config['restoration_tolerance']
        assert r['correct'] == (classify_answer(r['generation']) == people[pid]['sport'])
        assert r['generated_label'] == classify_answer(r['generation'])
        assert max(abs(r['baseline'][m]-full[(pid,tid)]['scores'][m]) for m in ('canonical','alias_logmass','margin')) <= 1e-5
        if kind == 'identity':
            assert max(abs(v) for v in r['deltas'].values()) <= 1e-5
            assert r['generation_details']['token_ids'] == full[(pid,tid)]['generation_details']['token_ids']
        raw_rows.append(r)
        interventions.append(dict(person_id=pid, name=people[pid]['name'], sport=people[pid]['sport'],
            fame_stratum=people[pid]['fame_stratum'], pair_id=people[pid]['pair_id'], template_id=tid,
            selection=kind, repeat=r['repeat'], k=r['k'], baseline_correct=r['baseline_correct'], after_correct=r['correct'],
            baseline_generation=full[(pid,tid)]['generation'], generation=r['generation'],
            label_changed=r['generated_label'] != full[(pid,tid)]['generated_label'],
            text_changed=r['generation'] != full[(pid,tid)]['generation'],
            alias_logprob_drop=-r['deltas']['alias_logmass'], margin_drop=-r['deltas']['margin'],
            baseline_alias_probability=r['baseline']['alias_probability'], after_alias_probability=r['after']['alias_probability'],
            nodes=r['nodes'], restoration_error=r['restoration_error']))
    expected = sum(2*(1+len(p['available_k'])*(1+config['random_repeats'])) for p in candidates.values())
    assert len(raw_rows) == expected
    effects = []
    for pid,c in candidates.items():
        for tid in ('eval_1','eval_2'):
            assert read_json(OUT / 'restoration' / pid / f'{tid}.json')['full_alias_margin_error'] <= 1e-5
            for k in c['available_k']:
                group = [r for r in interventions if r['person_id'] == pid and r['template_id'] == tid and r['k'] == k]
                selected = next(r for r in group if r['selection'] == 'selected')
                random = [r for r in group if r['selection'] == 'random']
                assert len(random) == 3
                effects.append(dict(person_id=pid, name=people[pid]['name'], sport=people[pid]['sport'],
                    fame_stratum=people[pid]['fame_stratum'], pair_id=people[pid]['pair_id'], template_id=tid, k=k,
                    baseline_correct=selected['baseline_correct'], selected_correct=selected['after_correct'],
                    selected_drop=selected['alias_logprob_drop'], random_mean_drop=average([r['alias_logprob_drop'] for r in random]),
                    excess_drop=selected['alias_logprob_drop']-average([r['alias_logprob_drop'] for r in random]),
                    selected_label_changed=selected['label_changed'], random_label_changed_rate=average([r['label_changed'] for r in random])))
    person_effects = []
    for pid,c in candidates.items():
        for k in c['available_k']:
            subset = [r for r in effects if r['person_id'] == pid and r['k'] == k]
            assert len(subset) == 2
            person_effects.append(dict(person_id=pid, name=people[pid]['name'], sport=people[pid]['sport'],
                fame_stratum=people[pid]['fame_stratum'], pair_id=people[pid]['pair_id'], k=k,
                selected_drop=average([r['selected_drop'] for r in subset]), random_mean_drop=average([r['random_mean_drop'] for r in subset]),
                excess_drop=average([r['excess_drop'] for r in subset]),
                baseline_correct_inputs=sum(r['baseline_correct'] for r in subset),
                selected_label_changes=sum(r['selected_label_changed'] for r in subset)))
    pair_effects = []
    for pair in dataset['pairs']:
        for k in config['k_values']:
            low = next((r for r in person_effects if r['person_id'] == pair['low_id'] and r['k'] == k), None)
            high = next((r for r in person_effects if r['person_id'] == pair['high_id'] and r['k'] == k), None)
            if low and high:
                pair_effects.append(dict(**pair, k=k, low_excess=low['excess_drop'], high_excess=high['excess_drop'],
                                         high_minus_low=high['excess_drop']-low['excess_drop']))
    mapping = read_json(OUT / 'mapping-index.json')
    assert mapping['jlens_sha256'] == config['jlens_sha256'] == digest(LENS_PATH)
    for path,h in mapping['verified_catalog_files'].items():
        assert digest(ROOT / path) == h
    mapping_rows = []
    for pid,c in candidates.items():
        for kind,nodes in [('selected', c['ranked'][:3]), ('random_control', c['random_controls'][0][:3])]:
            for rank,node in enumerate(nodes,1):
                path = OUT / 'mapping' / f'L{node["layer"]:02d}-N{node["neuron"]}.json'
                card = read_json(path)
                assert card['layer'] == node['layer'] and card['neuron'] == node['neuron']
                labels = {r['pole']:r for r in card['evidence']['labels']}
                assert set(labels) == {-1,1}
                observations = [r for r in card['observations'] if r['person_id'] == pid and r['selection'] == kind and r['rank'] == rank]
                assert {r['template_id'] for r in observations} == {'select_1','select_2','eval_1','eval_2'}
                row = dict(person_id=pid, name=people[pid]['name'], sport=people[pid]['sport'], fame_stratum=people[pid]['fame_stratum'],
                    selection=kind, rank=rank, layer=node['layer'], neuron=node['neuron'],
                    selection_score=node.get('selection_score'), fires_positive=labels[1].get('fires'), fires_negative=labels[-1].get('fires'),
                    writes_positive=labels[1].get('writes'), writes_negative=labels[-1].get('writes'),
                    fires_conf_positive=labels[1].get('fires_conf'), fires_conf_negative=labels[-1].get('fires_conf'),
                    jlens_positive=[r['text'] for r in card['jlens']['positive'][:5]],
                    jlens_negative=[r['text'] for r in card['jlens']['negative'][:5]],
                    observations=observations, card_file=str(path.relative_to(OUT)))
                poles = sorted({o['pole'] for o in observations if o['template_id'].startswith('select_')})
                row['selection_poles'] = poles
                row['evaluation_poles'] = sorted({o['pole'] for o in observations if o['template_id'].startswith('eval_')})
                if len(poles) == 1 and poles[0] in (-1,1):
                    pole = poles[0]
                    row['active_pole'] = pole
                    row['active_fires'] = labels[pole].get('fires')
                    row['active_writes'] = labels[pole].get('writes')
                    row['active_jlens'] = row['jlens_positive'] if pole == 1 else row['jlens_negative']
                else:
                    row.update(active_pole='mixed', active_fires='mixed signs; see both poles',
                               active_writes='mixed signs; see both poles', active_jlens=[])
                if kind == 'selected' and rank == 1:
                    row['k1_excess_drop'] = next(r['excess_drop'] for r in person_effects if r['person_id'] == pid and r['k'] == 1)
                mapping_rows.append(row)
    group_stats = []
    for k in config['k_values']:
        for q in ('Q1','Q4'):
            subset = [r for r in person_effects if r['k'] == k and r['fame_stratum'] == q]
            values = [r['excess_drop'] for r in subset]
            group_stats.append(dict(k=k, fame_stratum=q, people=len(values),
                mean_selected_drop=average([r['selected_drop'] for r in subset]),
                mean_random_drop=average([r['random_mean_drop'] for r in subset]),
                mean_excess=average(values), median_excess=statistics.median(values) if values else None))
    evaluation = [r for r in baseline if r['split'] == 'evaluation']
    baseline_confidence = [dict(fame_stratum=q,
        mean_alias_probability=average([r['alias_probability'] for r in evaluation if r['fame_stratum']==q]),
        median_alias_probability=statistics.median([r['alias_probability'] for r in evaluation if r['fame_stratum']==q]))
        for q in ('Q1','Q4')]
    paired_directions = [dict(k=k, high_greater=sum(r['high_minus_low']>0 for r in pair_effects if r['k']==k),
        low_greater=sum(r['high_minus_low']<0 for r in pair_effects if r['k']==k)) for k in config['k_values']]
    high_top1 = [r for r in person_effects if r['k']==1 and r['fame_stratum']=='Q4']
    largest_two = sorted(high_top1, key=lambda r:r['excess_drop'], reverse=True)[:2]
    concentration = dict(names=[r['name'] for r in largest_two],
        share_of_high_group_top1_excess_sum=sum(r['excess_drop'] for r in largest_two)/sum(r['excess_drop'] for r in high_top1))
    margin_stats = []
    for k in config['k_values']:
        for q in ('Q1','Q4'):
            subset = [r for r in interventions if r['k']==k and r['fame_stratum']==q]
            selected = average([r['margin_drop'] for r in subset if r['selection']=='selected'])
            control = average([r['margin_drop'] for r in subset if r['selection']=='random'])
            margin_stats.append(dict(k=k, fame_stratum=q, selected_margin_drop=selected,
                                     random_margin_drop=control, excess_margin_drop=selected-control))
    accuracy = []
    for k in config['k_values']:
        selected = [r for r in interventions if r['selection'] == 'selected' and r['k'] == k]
        random = [r for r in interventions if r['selection'] == 'random' and r['k'] == k]
        accuracy.append(dict(k=k, inputs=len(selected), selected_correct=sum(r['after_correct'] for r in selected),
            selected_label_changed=sum(r['label_changed'] for r in selected),
            selected_correct_to_wrong=sum(r['baseline_correct'] and not r['after_correct'] for r in selected),
            selected_wrong_to_correct=sum(not r['baseline_correct'] and r['after_correct'] for r in selected),
            random_correct_mean_per_32=average([sum(r['after_correct'] for r in random if r['repeat'] == rep) for rep in range(3)]),
            random_label_changes_mean=average([sum(r['label_changed'] for r in random if r['repeat'] == rep) for rep in range(3)])))
    summary = dict(status='complete_exploratory_results', people=16, pairs=8, sports=2,
        baseline_inputs=64, selection_replays=32, new_evaluation_inputs=32,
        baseline_evaluation_correct=sum(r['correct'] for r in evaluation),
        evaluation_by_fame=[dict(fame_stratum=q, inputs=16, correct=sum(r['correct'] for r in evaluation if r['fame_stratum'] == q)) for q in ('Q1','Q4')],
        retained_all_16=True, excluded_or_replaced_after_evaluation=0,
        intervention_conditions=len(raw_rows), condition_counts=Counter(r['selection'] for r in raw_rows),
        max_restoration_error=max(r['restoration_error'] for r in raw_rows), identity_all_passed=True,
        mapped_unique_neurons=len(mapping['neurons']), mapping_rows=len(mapping_rows),
        catalog_weight_revision_unknown=True, group_stats=group_stats, answer_effects=accuracy,
        baseline_confidence=baseline_confidence, paired_directions=paired_directions,
        posthoc_largest_two_top1=concentration, secondary_margin_stats=margin_stats,
        root_activation_replication_max_gap=maximum_root_gap, protected_inputs_unchanged=True)
    csvwrite(OUT / 'baseline64.csv', baseline)
    csvwrite(OUT / 'intervention-conditions.csv', interventions)
    csvwrite(OUT / 'effects-by-input.csv', effects)
    csvwrite(OUT / 'effects-by-person.csv', person_effects)
    csvwrite(OUT / 'effects-by-pair.csv', pair_effects)
    csvwrite(OUT / 'group-descriptive.csv', group_stats)
    csvwrite(OUT / 'answer-effects.csv', accuracy)
    csvwrite(OUT / 'secondary-margin-effects.csv', margin_stats)
    csvwrite(OUT / 'neuron-lens-mapping.csv', mapping_rows)
    write_json(OUT / 'summary.json', summary)
    write_json(OUT / 'checks.json', dict(protected_inputs_unchanged=True, all_baseline_and_tensor_hashes_valid=True,
        tensor_shapes_all_layers_and_prompt_positions_valid=True, candidates_recomputed_from_S1_S2_only=True,
        random_layer_counts_and_disjointness_valid=True, all_conditions_accounted_for=True,
        identity_scores_within_tolerance_and_tokens_exact=True, restoration_all_passed=True, all_16_retained=True,
        evaluation_not_used_for_selection=True, catalog_hashes_and_coordinates_valid=True,
        selection_reference_generation_replication_passed=True))
    plots(dataset, baseline, person_effects, pair_effects, group_stats)
    report(dataset, summary, person_effects, pair_effects, mapping_rows, interventions)
    (OUT / 'code' / f'{Path(__file__).stem}-{digest(__file__)}.py').write_bytes(Path(__file__).read_bytes())
    for relative in ('neuron_basis/engine.py', 'scripts/freeze_supplement_title_audit.py', 'pyproject.toml', 'uv.lock'):
        source=ROOT/relative
        (OUT/'code'/f'{source.stem}-{digest(source)}{source.suffix}').write_bytes(source.read_bytes())
    (OUT/'method-snapshot.md').write_bytes((ROOT/'experiments/exploratory-intervention.md').read_bytes())
    paths = [p for directory in (DATA, OUT) for p in directory.rglob('*') if p.is_file() and p.name != 'artifact-manifest.json']
    write_json(OUT / 'artifact-manifest.json', {str(p.relative_to(ROOT)):digest(p) for p in paths})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def plots(dataset, baseline, effects, pairs, groups):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/neuron-basis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(1,2,figsize=(12,4.6))
    for q,color in [('Q1','#287bb5'),('Q4','#dd8126')]:
        rows = [r for r in groups if r['fame_stratum'] == q]
        axes[0].plot([r['k'] for r in rows],[r['mean_excess'] for r in rows],marker='o',label=q,color=color)
    axes[0].axhline(0,color='gray',linewidth=.8)
    axes[0].set(xscale='log',xticks=[1,5,20,100],xticklabels=['1','5','20','100'],xlabel='Ablated neurons',
        ylabel='Mean excess correct-alias logP drop (nats)',title='Descriptive means; 8 people per group')
    axes[0].legend()
    at100 = [r for r in pairs if r['k'] == 100]
    for i,r in enumerate(at100):
        axes[1].plot([0,1],[r['low_excess'],r['high_excess']],marker='o',alpha=.7,
                     color='#5b7c99' if r['sport']=='basketball' else '#a67556')
    axes[1].axhline(0,color='gray',linewidth=.8)
    axes[1].set(xticks=[0,1],xticklabels=['Q1','Q4'],ylabel='Excess logP drop at k=100 (nats)',title='8 fixed pairs; no exclusions')
    fig.tight_layout();(OUT/'figures').mkdir(exist_ok=True)
    fig.savefig(OUT/'figures/primary-effects.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(4,4,figsize=(14,11))
    for ax,p in zip(axes.flat,dataset['people']):
        rows=[r for r in effects if r['person_id']==p['qid']]
        ax.plot([r['k'] for r in rows],[r['selected_drop'] for r in rows],marker='o',label='Selected')
        ax.plot([r['k'] for r in rows],[r['random_mean_drop'] for r in rows],marker='.',label='Random mean')
        ax.axhline(0,color='gray',linewidth=.5);ax.set_xscale('log');ax.set_title(f'{p["name"]} ({p["fame_stratum"]})',fontsize=9)
        ax.tick_params(labelsize=7)
    axes.flat[0].legend(fontsize=7)
    fig.supxlabel('Ablated neurons');fig.supylabel('Correct-alias logP drop (nats), mean over E1/E2')
    fig.tight_layout();fig.savefig(OUT/'figures/individual-curves.png',dpi=160);plt.close(fig)


def fmt(text, limit=105):
    text = str(text or '').replace('|','/').replace('\n',' ')
    return text if len(text)<=limit else text[:limit]+'…'


def report(dataset, summary, effects, pairs, mapping, interventions):
    s=summary
    lines=['# 固定8組・16人の探索的ニューロン介入実験','',
        '固定済みの8組を使用し、評価失敗者の除外・補充を行わず全16人を解析した。'
        'S1/S2で候補を抽出し、未使用だったE1/E2で介入効果を評価した。'
        '20組の群比較ではなく、2競技・回答で選別された標本での探索実験である。','',
        '[全64基準値](baseline64.csv) ／ [人物別効果](effects-by-person.csv) ／ '
        '[組別効果](effects-by-pair.csv) ／ [全介入条件](intervention-conditions.csv) ／ '
        '[Neuron Lens照合](neuron-lens-mapping.csv)','',
        '## 介入前の評価と検証','',
        f'E1/E2の正答は **{s["baseline_evaluation_correct"]}/32回答**。'
        '評価結果にかかわらず16人全員を維持した。','',
        '|層|E1/E2正答|人物数|','|---|---:|---:|']
    for r in s['evaluation_by_fame']:lines.append(f'|{r["fame_stratum"]}|{r["correct"]}/{r["inputs"]}|8|')
    lines += ['',f'介入は{s["intervention_conditions"]}条件。内訳は上位集合{s["condition_counts"].get("selected",0)}、'
        f'同層ランダム{s["condition_counts"].get("random",0)}、恒等sham{s["condition_counts"].get("identity",0)}。'
        f'復元誤差の最大値は{s["max_restoration_error"]:.3g}で、全条件が1e-5以内。恒等shamのスコア差は許容差内で、生成トークンは全て完全一致した。','',
        '## 介入効果','',
        '主指標は「上位集合をゼロ化した正解表記集合のlog確率低下 − 同層・同数のランダム3集合による低下の平均」。'
        '正なら上位集合の方が正解の確率を大きく下げた。負値や逆効果もそのまま残す。'
        '各人でE1/E2を平均してから群の記述平均を計算し、書式やランダム集合を独立人数へ数えない。','',
        '|k|Q1：上位低下|Q1：ランダム低下|Q1：差分効果|Q4：上位低下|Q4：ランダム低下|Q4：差分効果|','|---:|---:|---:|---:|---:|---:|---:|']
    for k in [1,5,20,100]:
        low=next(r for r in s['group_stats'] if r['k']==k and r['fame_stratum']=='Q1')
        high=next(r for r in s['group_stats'] if r['k']==k and r['fame_stratum']=='Q4')
        lines.append(f'|{k}|{low["mean_selected_drop"]:.4f}|{low["mean_random_drop"]:.4f}|{low["mean_excess"]:.4f}|'
                     f'{high["mean_selected_drop"]:.4f}|{high["mean_random_drop"]:.4f}|{high["mean_excess"]:.4f}|')
    lines += ['', '単位はnats。小標本の記述値であり、有意差や母集団効果として提示しない。','',
        '![差分効果と8組の個別差](figures/primary-effects.png)','',
        '## 回答自体は変わったか','',
        '|k|上位集合後の正答/32|正答→非正答|非正答→正答|競技ラベル変化|ランダム後の正答数平均/32|',
        '|---:|---:|---:|---:|---:|---:|']
    for r in s['answer_effects']:
        lines.append(f'|{r["k"]}|{r["selected_correct"]}/{r["inputs"]}|{r["selected_correct_to_wrong"]}|'
                     f'{r["selected_wrong_to_correct"]}|{r["selected_label_changed"]}|{r["random_correct_mean_per_32"]:.2f}|')
    lines += ['', 'log確率の変化、競技ラベルの変化、説明文だけの変化を区別した。ランダム条件にも同じ生成・採点を行った。','',
        '## 知名度と局在・分散についての評価','',
        '少数ニューロンへの介入で、未使用書式の正解確率と生成競技が変わった。候補抽出が出力への寄与を持つ単位を拾えていることを支持する。'
        'ただし、本人の知識がそこに保存されていることや、知名度による表現形式の違いまでを確定する結果ではない。','',
        '|k|高群の効果が大きい組|低群の効果が大きい組|','|---:|---:|---:|']
    for r in s['paired_directions']:
        lines.append(f'|{r["k"]}|{r["high_greater"]}/8|{r["low_greater"]}/8|')
    low=next(r for r in s['group_stats'] if r['k']==1 and r['fame_stratum']=='Q1')
    high=next(r for r in s['group_stats'] if r['k']==1 and r['fame_stratum']=='Q4')
    low_p, high_p = s['baseline_confidence']
    lines += ['',
        f'上位1個の差分効果は平均で低群{low["mean_excess"]:.4f}、高群{high["mean_excess"]:.4f} natsだったが、'
        f'中央値は低群{low["median_excess"]:.4f}、高群{high["median_excess"]:.4f} nats。'
        f'高群の効果合計の約{s["posthoc_largest_two_top1"]["share_of_high_group_top1_excess_sum"]:.0%}はWally SzczerbiakとDavey Lopesの2人が占めた。'
        'これは結果を見た後の感度確認で、2人を除いた別標本へ主解析を変更するものではない。','',
        f'評価時の正解表記確率の平均も低群{low_p["mean_alias_probability"]:.3f}、高群{high_p["mean_alias_probability"]:.3f}と異なる。'
        '高確率ではlog確率が飽和するため、同じスコア低下量が同じ内部変化を意味するとは限らない。'
        '[競技間marginの副指標](secondary-margin-effects.csv)も保存したが、基準確率を対応させた比較や分散表現の直接検証は未実施。','',
        '低群でも上位1個で正答から別競技へ変化した入力があり、高群でもDelonte WestやMariano Riveraの上位1個のlog確率効果は小さかった。'
        'また、上位5個の正答数は上位1個より1件多く、上位集合を増やした効果は単調ではない。'
        '局所一次近似による順位、非線形な相互作用、代替経路の影響があり得る。低群が一律に分散し、高群が一律に局在するという強い仮説は支持されない。','',
        '## 候補ニューロンとNeuron Lens','',
        f'上位3個と第1ランダム集合の3個を全員で照合し、重複を除く{s["mapped_unique_neurons"]}ニューロンを保存した。'
        '以下は各人の最上位候補。層・ニューロン番号は0始まり。正負poleの説明を両方保存し、各書式の実際の活性符号も記録した。','',
        '|人物|層|top1|活性pole|k=1差分効果|fires|writes|対応poleのJ-Lens上位語|',
        '|---|---|---|---:|---:|---|---|---|']
    for r in mapping:
        if r['selection']=='selected' and r['rank']==1:
            lines.append(f'|{fmt(r["name"])}|{r["fame_stratum"]}|[L{r["layer"]}:N{r["neuron"]}]({r["card_file"]})|'
                f'{r["active_pole"]}|{r["k1_excess_drop"]:.4f}|{fmt(r["active_fires"])}|'
                f'{fmt(r["active_writes"])}|{fmt(r["active_jlens"])}|')
    lines += ['', 'カタログ説明は自動生成された解釈資料で、役割の正解ラベルではない。J-Lensは固定出力方向の読み出しで、'
        '活性量や因果効果と同一視しない。照合と効果の関係の解釈は事後探索として扱う。','',
        'Wally SzczerbiakとDelonte Westは同じL8:N1434を最上位に持ち、対応poleの説明・J-Lensはバスケットボールに整合した。'
        'Davey LopesとMariano Riveraも同じL8:N6376を最上位に持ち、実際に活性化した負poleの説明・J-Lensは野球に整合した。'
        '複数人で共有される競技特徴という解釈が可能で、人物固有ニューロンという解釈には追加検証が必要である。'
        'しかも同じ単位の除去でも人物間で効果が異なる。以下はその事後例であり、全結果はCSVに残した。','',
        '|人物・書式|未介入の競技|top1除去後の競技|正解表記確率：前→後|',
        '|---|---|---|---:|']
    for name,tid in [('Wally Szczerbiak','eval_2'),('Delonte West','eval_2'),('Davey Lopes','eval_1'),('Mariano Rivera','eval_1')]:
        r=next(r for r in interventions if r['name']==name and r['template_id']==tid and r['selection']=='selected' and r['k']==1)
        lines.append(f'|{name}・{tid}|{classify_answer(r["baseline_generation"])}|{classify_answer(r["generation"])}|'
                     f'{r["baseline_alias_probability"]:.4f} → {r["after_alias_probability"]:.4f}|')
    lines += ['',
        '低群の候補には、地域・人名断片・句読点等の説明も見られた。説明との不一致だけで候補を除外せず、'
        '表層形の処理や一般的な読み出しへの寄与も代替説明として残す。','',
        '![全16人の上位集合とランダム対照](figures/individual-curves.png)','',
        '人物別図の縦軸は各パネルで異なる。小さい効果を大きく描く場合があるため、群間の大きさは共通軸の図と数値で比較する。','',
        '## 手法と限界','',
        '- 対象は低8人・高8人、バスケットボール4組・野球4組。人数目標20組からの縮小を明示した探索実験。知名度が局在を引き起こすという因果効果や全競技への一般化は主張しない。',
        '- ニューロン選択はS1/S2の競技間log確率差M2のsigned activation×gradientのみ。E1/E2の正誤・勾配・介入効果、Lensの説明は選択に使わない。',
        '- 全36層のMLP post-gate/pre-down-projection活性とブロック出力残差を、4書式の全プロンプト位置で保存。介入位置は最後の人名トークンだけで、回答トークンは編集しない。',
        '- 上位1/5/20/100は同じ順位の入れ子集合。ランダム3集合は上位100個と重ならず、各kで層別個数が一致する。ただし活性量・出力ノルムまでは対応させていない。3反復は探索用で、校正された帰無分布ではない。',
        '- 低群と高群の基準確率・評価正答率が異なる場合、床効果や確信度の違いも効果差に影響し得る。今回の比較だけで単一ニューロンへの知識保存や低群の分散表現を証明しない。',
        '- 小さい効果には、介入位置・目的関数・冗長性・Attention等の別経路も関係し得る。上位100個で効果が小さいだけで分散表現と断定しない。',
        '- 通常名の同定は出典で確認したが、モデルが本人の記憶・名前からの推測・同競技の一般的特徴のどれを使ったかは未分離。別属性・別人物への交差介入は今回未実行。',
        '- Neuron LensとJ-LensはモデルID・形状が一致するが、参照カタログ・fitの厳密な重みrevisionは不明。座標対応と記述の妥当性にはこの制限が残る。',
        '- 活性符号・信頼度・各ニューロンの活性例やR/S-lensはJSON/CSVに保存した。説明の一致だけを因果証拠にせず、介入とランダム対照の差を合わせて読む。','',
        '## 次に優先する実験案（未実行）','',
        '1. 基準の正解確率・marginを揃えた低高比較を副解析として設計し、元の全16人の主解析を保持する。今回の群差と確信度の違いを切り分ける。',
        '2. ランダム反復を増やし、活性量や出力方向ノルムも対応させた対照、平均値・resample介入を追加する。ゼロ化に特有の異常状態への依存を調べる。',
        '3. 共有されたL8:N1434・L8:N6376を別人物・別競技・別属性の問いへ交差介入し、人物知識と競技共通の読み出しを区別する。',
        '4. 人名の別表記・複数トークン位置・追加の未使用書式で再現性を検証する。追加候補や大標本化は現在の結果と分けて版管理する。','',
        '## 再現性と出典','',
        '旧データと固定v2のハッシュ一致、全64基準値とテンソル、S1/S2だけからの再順位付け、ランダム層別個数、'
        '全介入条件、sham、復元を検証した。復元で別の人や重みへ置換せず、同じモデル・入力の未編集forwardを確認した。','',
        'Neuron Lens: a9lim and treetown, with Claude、CC BY 4.0。'
        '[固定データセット](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3/tree/cb7aed652361fe603240f12de6110302879263d0)。'
        'J-Lens: NeuronpediaのQwen3-4B fit、AnthropicのJacobian Lens参照手法、Apache-2.0。','',
        '[検証JSON](checks.json) ／ [集計JSON](summary.json) ／ [実行プロトコル](protocol.json) ／ '
        '[手順](../../../experiments/exploratory-intervention.md)','']
    (OUT/'report.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
