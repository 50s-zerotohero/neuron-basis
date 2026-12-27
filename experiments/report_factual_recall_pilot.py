"""Build tables, static plots and a Markdown report from saved pilot results only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'neuron-basis-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .factual_recall_pilot import DATA, ROOT, digest, read_json, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'results/factual_recall/pilot10-v2')
    parser.add_argument('--comparison', type=Path, default=ROOT/'results/factual_recall/pilot10-v1')
    args = parser.parse_args()
    out = args.output
    dataset, protocol = read_json(out/'dataset.json'), read_json(out/'protocol.json')
    people = dataset['people']
    ids = [p['id'] for p in people]
    names = {p['id']: p['name'] for p in people}
    env = read_json(out/'environment.json')
    manifest = read_json(out/'manifest.json')
    if any(manifest['stages'].get(stage, {}).get('status') != 'complete'
           for stage in ['baseline', 'mapping', 'intervention']):
        raise ValueError('Complete baseline, mapping, and intervention before reporting')
    figures = out/'figures'
    figures.mkdir(exist_ok=True)
    baselines = []
    for version, folder in [('v1', args.comparison), ('v2', out)]:
        for person in people:
            for template in protocol['templates']:
                r = read_json(folder/'baseline'/person['id']/f"{template['id']}.json")
                baselines.append(dict(version=version, person_id=person['id'], name=person['name'],
                                      sport=person['sport'], template_id=template['id'], split=template['split'],
                                      correct=r['correct'], canonical_probability=r['baseline']['probability'],
                                      log_probability=r['baseline']['log_probability'],
                                      generation=r['generation'], generated_sport=r['generated_sport'],
                                      prompt=r['prompt'], subject_position=r['subject_positions'][-1],
                                      analysis_seconds=r['analysis_seconds'], tensor_bytes=r['tensor_bytes']))
    baseline = pd.DataFrame(baselines)
    baseline.to_csv(out/'baseline.csv', index=False)
    evaluation = baseline[(baseline.version=='v2') & (baseline.split=='evaluation')]
    consistency = evaluation.groupby('person_id').correct.sum().to_dict()
    popularity = read_json(ROOT/'data/factual_recall/popularity-2024/manifest.json')
    views = {r['person_id']: r['total_views'] for r in popularity['rows']}
    summaries = []
    for p in people:
        rows = evaluation[evaluation.person_id==p['id']]
        summaries.append(dict(person_id=p['id'], name=p['name'], sport=p['sport'], views_2024=views[p['id']],
                              correct_evaluation_prompts=int(consistency[p['id']]),
                              correct_all_prompts=int(baseline[(baseline.version=='v2') & (baseline.person_id==p['id'])].correct.sum()),
                              mean_canonical_probability=float(rows.canonical_probability.mean())))
    pd.DataFrame(summaries).to_csv(out/'people.csv', index=False)
    interventions = [json.loads(line) for line in (out/'interventions.jsonl').read_text().splitlines()]
    records = pd.DataFrame([{k: v for k, v in r.items() if k not in ('nodes', 'baseline', 'after')} |
                            dict(after_probability=r['after']['probability'],
                                 after_top_token=r['after']['top_tokens'][0]['text'],
                                 evaluation_consistent=consistency[r['person_id']]==2)
                            for r in interventions])
    records.to_csv(out/'interventions.csv', index=False)
    effects = []
    for p in people:
        for k in protocol['k_values']:
            subset = records[(records.person_id==p['id']) & (records.k==k)]
            selected = subset[(subset['mode']=='resample') & (subset.selection=='selected')]
            random = subset[(subset['mode']=='resample') & subset.selection.str.startswith('random_')]
            zero = subset[(subset['mode']=='zero') & (subset.selection=='selected')]
            draws = random.groupby('selection').delta_log_probability.mean()
            effects.append(dict(person_id=p['id'], name=p['name'], k=k,
                                evaluation_consistent=consistency[p['id']]==2,
                                selected_delta=selected.delta_log_probability.mean(),
                                random_delta=random.delta_log_probability.mean(),
                                random_draw_min=draws.min(), random_draw_max=draws.max(),
                                selected_minus_random=selected.delta_log_probability.mean()-random.delta_log_probability.mean(),
                                zero_delta=zero.delta_log_probability.mean(),
                                selected_generation_correct_fraction=selected.generation_correct.mean(),
                                zero_generation_correct_fraction=zero.generation_correct.mean()))
    effects = pd.DataFrame(effects)
    effects.to_csv(out/'effects.csv', index=False)
    hypotheses = read_json(out/'role-hypotheses.json')
    role = {(r['layer'], r['neuron']): r['role_hypothesis'] for r in hypotheses['predictions']}
    assessments = read_json(out/'role-assessments.json') if (out/'role-assessments.json').exists() else {'neurons': []}
    assessment = {(r['layer'], r['neuron']): r for r in assessments['neurons']}
    single_conditions = [r for r in interventions if r['mode']=='resample' and len(r['nodes'])==1 and
                         (r['selection']=='selected' or r['selection'].startswith('single_'))]
    mapping = read_json(out/'mapping-index.json')
    mapped_rows = []
    for neuron in mapping['neurons']:
        data = read_json(out/neuron['file'])
        for pole in [-1, 1]:
            label = next(r for r in data['catalog']['evidence']['labels'] if r['pole']==pole)
            obs = [o for o in data['observations'] if o['pole']==pole]
            evaluation_pairs = {(o['person_id'], o['template_id']) for o in obs
                                if o['selection']=='selected' and o['split']=='evaluation'}
            measured = [r for r in single_conditions if (r['person_id'], r['template_id']) in evaluation_pairs and
                        r['nodes'][0]==dict(layer=neuron['layer'], neuron=neuron['neuron'])]
            conclusion = assessment.get((neuron['layer'], neuron['neuron']), {})
            mapped_rows.append(dict(layer=neuron['layer'], neuron=neuron['neuron'], pole=pole,
                                    selected_people=','.join(sorted({o['person_id'] for o in obs if o['selection']=='selected'})),
                                    control_people=','.join(sorted({o['person_id'] for o in obs if o['selection']=='random_control'})),
                                    fires=label.get('fires'), writes=label.get('writes'),
                                    fires_conf=label.get('fires_conf'), writes_conf=label.get('writes_conf'),
                                    jlens_top5=json.dumps([r['text'] for r in data['jlens']['positive' if pole==1 else 'negative'][:5]], ensure_ascii=False),
                                    role_hypothesis=role.get((neuron['layer'], neuron['neuron']), 'random control'),
                                    single_resample_n=len(measured),
                                    mean_single_resample_delta=np.mean([r['delta_log_probability'] for r in measured]) if measured else None,
                                    single_generation_correct_fraction=np.mean([r['generation_correct'] for r in measured]) if measured else None,
                                    assessment=conclusion.get('assessment') if measured else None,
                                    assessment_note=conclusion.get('note') if measured else None,
                                    card_url=data['catalog']['url'], evidence_file=neuron['file'],
                                    catalog_revision=data['catalog']['revision']))
    pd.DataFrame(mapped_rows).to_csv(out/'neuron-mapping.csv', index=False)
    cross = records[records.selection.str.startswith('cross_')].groupby(
        ['selection', 'person_id', 'evaluation_consistent']).agg(
            delta_log_probability=('delta_log_probability', 'mean'),
            generation_correct_fraction=('generation_correct', 'mean')).reset_index()
    cross.to_csv(out/'cross-effects.csv', index=False)
    # Fixed numerical checks; all raw effects remain available.
    noop = records[records['mode']=='self']
    per_evaluation = (1 + len(protocol['k_values'])*(1+protocol['donors']*(1+protocol['random_repeats']))
                      + (len(protocol['single_neuron_ranks'])-1)*protocol['donors']
                      + len(hypotheses.get('cross_neurons', [])))
    expected_interventions = len(people)*sum(t['split']=='evaluation' for t in protocol['templates'])*per_evaluation
    checks = dict(interventions=len(records), keys_unique=records.key.is_unique,
                  expected_interventions=expected_interventions,
                  intervention_count_matches=len(records)==expected_interventions,
                  every_hook_restored=bool(records.hook_restored.all()),
                  max_restoration_error=float(records.restoration_error.max()),
                  noops=len(noop), max_abs_self_delta=float(noop.delta_log_probability.abs().max()),
                  mapping_neurons=len(mapping['neurons']), catalog_files_verified=len(mapping['verified_catalog_files']),
                  hypotheses_hash_consistent=all(r['hypotheses_sha256']==digest(out/'role-hypotheses.json') for r in interventions),
                  v2_tensor_files=40, v2_tensor_checksums_match=all(
                      digest(out/(r:=read_json(out/'baseline'/p['id']/f"{t['id']}.json"))['tensor_file'])==r['tensor_sha256']
                      for p in people for t in protocol['templates']))
    write_json(out/'checks.json', checks)
    if not all(checks[k] for k in ['intervention_count_matches', 'keys_unique', 'every_hook_restored', 'hypotheses_hash_consistent', 'v2_tensor_checksums_match']):
        raise ValueError('Saved-result integrity check failed')

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)
    for ax, version in zip(axes, ['v1', 'v2']):
        subset = baseline[baseline.version==version]
        values = subset.pivot(index='person_id', columns='template_id', values='canonical_probability').reindex(ids)
        values = values[['select_1', 'select_2', 'eval_1', 'eval_2']]
        image = ax.imshow(values, vmin=0, vmax=1, cmap='viridis', aspect='auto')
        correct = subset.pivot(index='person_id', columns='template_id', values='correct').reindex(ids)[values.columns]
        for y in range(10):
            for x in range(4):
                ax.text(x, y, f'{values.iloc[y,x]:.2f}'+(' *' if correct.iloc[y,x] else ''),
                        ha='center', va='center', color='white' if values.iloc[y,x]<.5 else 'black', fontsize=9)
        ax.set_yticks(range(10), [names[i] for i in ids])
        ax.set_xticks(range(4), ['Select 1', 'Select 2', 'Eval 1', 'Eval 2'])
        ax.set_title(f'{version}: canonical target probability (* = correct full answer)')
    fig.colorbar(image, ax=axes, label='P(canonical continuation)')
    fig.savefig(figures/'baseline.png', dpi=160)
    plt.close(fig)

    importance = []
    for p in people:
        rows = []
        for tid in ['select_1', 'select_2']:
            r = read_json(out/'baseline'/p['id']/f'{tid}.json')
            rows.append(np.array(r['layer_token_importance'])[:, r['subject_positions'][-1]])
        value = np.mean(rows, axis=0)
        importance.append(value/max(value.sum(), 1e-20))
    fig, ax = plt.subplots(figsize=(13, 4.8), constrained_layout=True)
    image = ax.imshow(importance, aspect='auto', cmap='magma')
    ax.set_yticks(range(10), [names[i] for i in ids])
    ax.set_xlabel('Layer (zero-based)')
    ax.set_title('Subject-final attribution by layer (absolute activation x gradient, normalized per person)')
    fig.colorbar(image, ax=ax, label='Fraction of absolute attribution; not causal localization')
    fig.savefig(figures/'layers.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharey=True)
    fig.subplots_adjust(left=.06, right=.99, top=.93, bottom=.16, wspace=.16, hspace=.48)
    for index, (ax, p) in enumerate(zip(axes.flat, people)):
        values = effects[effects.person_id==p['id']]
        ax.plot(values.k, values.selected_delta, 'o-', label='Selected / resample')
        ax.plot(values.k, values.zero_delta, 's-', label='Selected / zero', alpha=.7)
        ax.plot(values.k, values.random_delta, '--', color='gray', label='Layer-matched random')
        ax.fill_between(values.k, values.random_draw_min, values.random_draw_max, color='gray', alpha=.18)
        ax.axhline(0, color='black', linewidth=.6)
        ax.set_xscale('log')
        ax.set_xticks(protocol['k_values'], [str(k) for k in protocol['k_values']])
        ax.set_title(p['name']+('' if consistency[p['id']]==2 else '\n[baseline unstable/incorrect]'), fontsize=10)
        ax.set_xlabel('Number of neurons')
        if index % 5 == 0:
            ax.set_ylabel('Change in canonical log P')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.5, .015), ncol=3)
    fig.savefig(figures/'intervention-curves.png', dpi=160)
    plt.close(fig)

    columns = [f"L{r['layer']}:N{r['neuron']}" for r in hypotheses['cross_neurons']]
    cross_values = cross.pivot(index='person_id', columns='selection', values='delta_log_probability').reindex(ids)
    cross_values = cross_values[[f"cross_L{r['layer']}_N{r['neuron']}" for r in hypotheses['cross_neurons']]]
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    limit = max(float(np.abs(cross_values.to_numpy()).max()), .01)
    image = ax.imshow(cross_values, cmap='coolwarm', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_xticks(range(5), [f"{c}\n{r['expected_sport']}" for c, r in zip(columns, hypotheses['cross_neurons'])], fontsize=8)
    ax.set_yticks(range(10), [names[i] for i in ids])
    for y in range(10):
        for x in range(5):
            ax.text(x, y, f'{cross_values.iloc[y,x]:+.2f}', ha='center', va='center', fontsize=8)
    ax.set_title('Catalog-guided single-neuron zero ablation: canonical log P change')
    fig.colorbar(image, ax=ax)
    fig.savefig(figures/'cross-interventions.png', dpi=160)
    plt.close(fig)

    def clean(text):
        return str(text).replace('|', '\\|').replace('\n', ' ')
    table = ['| 人物 | 主競技 | 2024閲覧数 | 評価2文の正答数 | 正解継続の平均確率 |',
             '|---|---|---:|---:|---:|']
    for r in summaries:
        table.append(f"| {r['name']} | {r['sport']} | {r['views_2024']:,} | {r['correct_evaluation_prompts']}/2 | {r['mean_canonical_probability']:.4f} |")
    changes = ['| 人物 | Resample ΔlogP（k=100） | ランダム対照 | ゼロ化 ΔlogP | Resample後の正答数 |',
               '|---|---:|---:|---:|---:|']
    for r in effects[effects.k==100].to_dict('records'):
        selected = records[(records.person_id==r['person_id']) & (records['mode']=='resample') &
                           (records.selection=='selected') & (records.k==100)]
        changes.append(f"| {r['name']} | {r['selected_delta']:+.3f} | {r['random_delta']:+.3f} | {r['zero_delta']:+.3f} | {int(selected.generation_correct.sum())}/{len(selected)} |")
    mapped_table = ['| 人物 | 順位 | ニューロン | 活性pole | 事前の役割仮説 | 単独Resample ΔlogP | 照合結果 | カタログ |',
                    '|---|---:|---|---|---|---:|---|---|']
    candidates = read_json(out/'candidates.json')['people']
    for p in candidates:
        for node in p['ranked'][:3]:
            data = read_json(out/'mapping'/f"L{node['layer']:02d}-N{node['neuron']}.json")
            poles = sorted({r['pole'] for r in data['observations'] if r['person_id']==p['person_id'] and r['selection']=='selected'})
            measured = [r for r in single_conditions if r['person_id']==p['person_id'] and
                        r['nodes'][0]==dict(layer=node['layer'], neuron=node['neuron'])]
            delta = float(np.mean([r['delta_log_probability'] for r in measured]))
            conclusion = assessment.get((node['layer'], node['neuron']), {}).get('assessment', '判定不能')
            mapped_table.append(f"| {names[p['person_id']]} | {node['rank']} | L{node['layer']}:N{node['neuron']} | {','.join(map(str,poles))} | {clean(role[(node['layer'], node['neuron'])])} | {delta:+.4f} | {clean(conclusion)} | [Neuron Lens]({data['catalog']['url']}) |")
    v1_eval = baseline[(baseline.version=='v1') & (baseline.split=='evaluation')]
    source_rows = '\n'.join(f"- [{p['name']}]({p['source_url']})" for p in people)
    notes_path = out/'interpretation.md'
    notes = notes_path.read_text() if notes_path.exists() else '個別の機構解釈は未記入。表の効果だけで意味的役割を確定しない。'
    tests = read_json(out/'test-results.json') if (out/'test-results.json').exists() else None
    test_note = (f"- 全テスト{tests['full_suite']['passed']}件と、最終runner変更後の専用テスト"
                 f"{tests['focused_after_final_runner_changes']['passed']}件が通過。詳細は`test-results.json`。") if tests else ''
    report = f'''# 知識想起10人の予備実験

状態: 実測結果。100人の確認実験とは独立した手法開発用の10人。

## 対象と方法

モデルは`{env['model']}`、revision `{env['revision']}`、{env['device']}、bfloat16、eager Attention。5競技から手動選定した男性選手2人ずつを対象とした。知名度の母集団から無作為抽出した標本ではない。元データの選定メモの`retired`は不正確で、現役・引退は揃えていない。入力JSONのchecksumを維持するため、訂正は`data/factual_recall/pilot10-errata.json`に別記した。

人物ごとに候補抽出用2文と評価用2文を用いた。全36層のSwiGLU後・down_proj直前の活性と勾配、およびブロック出力残差を全入力位置で保存した。候補は人物名最終トークンでのactivation×gradientを候補抽出用2文で平均し、正の上位100個を選んだ。評価用入力の勾配を候補選択に使用していない。

v1の通常回答を見た後、空欄や質問文の続きを生成する問題を減らすため、全員共通で評価文2種を変更した。v1も保存し、追加の書式探索は行っていない。v2は独立確認ではなく、同じ予備実験内の調整結果である。

評価文の正答はv1で{int(v1_eval.correct.sum())}/20、v2で{int(evaluation.correct.sum())}/20。v2で両評価文に正答したのは{sum(v==2 for v in consistency.values())}/10人、全4文に正答したのは{sum(r['correct_all_prompts']==4 for r in summaries)}/10人。

{chr(10).join(table)}

閲覧数はWikimedia公式APIの2024年英語版Wikipedia・user・all-accessの12か月合計。学習時の出現回数ではない。hockeyの正解継続は` hockey`だが、自由生成では`ice hockey`も正答にする。尤度の低さと知識の欠如を同一視しない。Michael Jordanは主競技basketballという関係で採点する。

![通常時の回答と確率](figures/baseline.png)

![層別の帰属](figures/layers.png)

## 介入と対照

上位k=1,5,20,100を同時に置換した。各人物に異なる3競技からdonorを1人ずつ固定し、同じ評価書式の人物名最終位置の活性を使った。donorのトークン数や知名度までは整合させていない。ランダム対照は各kの層別個数を一致させた入れ子の3集合で、選択候補上位100個と重複しない。小規模な動作対照であり、3集合から有意確率を主張しない。

同じ候補のゼロ化、上位3個の単独Resample、カタログから選んだ競技関連5ニューロンの全10人への交差ゼロ化も行った。候補介入では12トークンまでgreedy生成し、ランダム対照は正解継続の尤度を測定した。生成時は入力の人物位置だけを編集し、KVキャッシュによる後続トークンを編集しない。

以下は評価2文×3donorでの平均。ΔlogPは固定した正解継続の介入後−通常時。負ならその継続の尤度が低下する。Resample後正答数は自由生成6条件であり、通常時不正解の人物における数値を正答喪失の証拠にはしない。

{chr(10).join(changes)}

![候補と対照の介入曲線](figures/intervention-curves.png)

灰色の範囲は3ランダム集合の平均効果の最小〜最大であり、信頼区間ではない。正答できていた人物でも、別の競技の情報を注入するResampleとゼロ化は異なる介入である。ドナーからの属性転送を知識の消去とは呼ばない。

## Neuron Lensとの照合

上位3個×10人と同層ランダム候補3個×10人を対応付け、異なる{checks['mapping_neurons']}ニューロンについて正負両poleを保存した。labels・R/S-lens・活性例を含む元カードと、ローカルJ-Lensを別項目で保存した。使用カタログは`{mapping['catalog_revision']}`、{checks['catalog_files_verified']}ファイルのchecksumを確認した。カタログの厳密な重みrevisionは不明で、モデルID・形状の対応までの確認である。

下表の役割は介入前に保存した仮説で、確定した機能ではない。単独Resampleの効果は評価2文×3donorの平均で、集合介入の効果を各ニューロンへ割り当てた値ではない。照合結果は介入後の探索的な評価として別ファイル`role-assessments.json`に保存した。詳細な説明・読み出し・実測効果・出典は`neuron-mapping.csv`と`mapping/`を参照。活性例はローカル証拠ファイルを参照し、この報告書へ大量転載しない。

{chr(10).join(mapped_table)}

![競技関連候補の交差介入](figures/cross-interventions.png)

## 結果の解釈

{notes}

## 検証と再現

- 全{checks['interventions']}介入のキーは一意、フック解除後の復元確認は全件成功。
- 通常時への復元で最大の対数尤度差は{checks['max_restoration_error']:.8f}。
- self-patching {checks['noops']}件の最大絶対ΔlogPは{checks['max_abs_self_delta']:.8f}。greedy生成も通常時と一致。
- v2の40テンソルファイルのchecksumを再確認。活性・勾配・残差を含む。
- 役割仮説のchecksumが全介入記録と一致。コードの各段階のスナップショットと環境情報を保存。
{test_note}

実行手順はリポジトリの`experiments/factual-recall-pilot.md`を参照。データ、書式、候補、donor、ランダム集合、モデルrevision、途中結果は出力ディレクトリに保存される。

## 限界と次の実験

手動選定10人・1モデル・1関係・男性選手のみの予備実験である。書式調整と意味に基づく5候補の選定を同じ標本で行ったため、効果は探索的である。候補ランキングには高確信度で勾配が小さくなる影響がある。少数ニューロンで効果が出ても記憶全体の保存場所を特定したことにはならず、小効果でも分散表現を証明しない。

同人物の別関係・別名・入力位置を変えた介入、Attentionの局在、複数方式の帰属、より多数のランダム集合、donorの整合は未実施。知名度との関係やentity cellの存在は今回の結果だけで結論しない。

100人への拡大では、対象をモデルの回答前に外部指標で抽出し、この10人を除外する。候補抽出・書式・採点を固定し、正答が安定した人と不安定な人を分ける。hockey/ice hockeyのような正解表記も考慮して指標を整える。

## 正解データの出典

{source_rows}

Neuron Lens: a9lim and treetown, with Claude; dataset CC BY 4.0。活性文脈は元コーパスの条件に従う。J-Lensの出典と互換性は`data/JLENS.md`を参照。
'''
    (out/'report.md').write_text(report)
    (out/'code'/f'report-{digest(__file__)}.py').write_bytes(Path(__file__).read_bytes())
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    print(f'Report: {out/"report.md"}')


if __name__ == '__main__':
    main()
