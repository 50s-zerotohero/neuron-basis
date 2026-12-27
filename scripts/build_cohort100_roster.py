"""Build the review roster only; model execution is deliberately absent."""
from __future__ import annotations

import csv
import argparse
import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from neuron_basis.cohort_sampling import stratify, summarize_months

DATA=ROOT/'data/factual_recall/cohort100'
REPORT=ROOT/'results/factual_recall/cohort100-roster'
SPORTS={'basketball':'バスケットボール','baseball':'野球','tennis':'テニス',
        'golf':'ゴルフ','ice_hockey':'アイスホッケー'}
STATUSES={
 'wikipedia_nba_career_corroborated_official_page_403':'記事のNBA経歴・選手IDを照合／NBA直接取得403',
 'official_mlb_debut_verified':'MLB公式デビュー日確認',
 'wikipedia_rank_verified_official_atp_id_linked':'記事の順位・達成年確認／ATP公式IDリンク',
 'official_pga_career_verified':'PGA公式出場数・大会年確認',
 'official_nhl_regular_season_verified':'NHL公式年度別出場確認',
}


def read(name):return json.loads((DATA/name).read_text())


def write_csv(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for row in rows:
            writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in row.items()})


def history_report(selected):
    rows=[]
    for row in selected:
        path=DATA/f'raw/selected-history/{row["qid"]}.json'
        if not path.exists():raise ValueError(f'Missing selected history: {row["name"]}')
        obj=json.loads(path.read_text());body=obj['body']
        if 'error' in body or body.get('warnings'):raise ValueError(f'History API error: {row["name"]}')
        page=body['query']['pages'][0]
        assert page['pageid']==row['pageid']
        first=page['revisions'][0]['timestamp']
        assert first<'2022-01-01T00:00:00Z'
        cont=body.get('continue',{})
        assert not any(k in cont for k in ('lecontinue','rdcontinue'))
        rows.append(dict(qid=row['qid'],name=row['name'],sport=row['sport'],
            first_revision_timestamp=first,article_id_matches=True,
            current_title_move_log_count=len(body['query'].get('logevents',[])),
            redirect_count=len(page.get('redirects',[])),
            move_or_redirect_results_truncated=False,history_api_url=obj['url']))
    write_csv(REPORT/'history-audit.csv',rows)
    (REPORT/'history-audit.md').write_text('\n'.join([
        '# 抽出100人の記事履歴監査','',
        '100人すべてで、保存したpage IDの一致と2022年1月1日より前の最古revisionを確認した。'
        'モデルは未実行。詳細は[監査CSV](history-audit.csv)。','',
        f'現行題名を指定した2022年以後の移動ログの返却件数合計は{sum(r["current_title_move_log_count"] for r in rows)}。'
        '移動ログとリダイレクト一覧の打ち切りはなかった。最古revisionを1件指定した結果のrvcontinueは正常であり、未完了扱いしない。','',
        'この監査は、旧題名から現行題名へのすべての移動を完全に再構成したものではない。'
        '現行題名が過去にリダイレクトだった場合の訪問や、旧題名での訪問を合算していない。'
        '閲覧数は固定した現行題名の36か月の系列と解釈する。改名による関心の過小評価は残り得る。','',
        '|競技|人数|作成日が期間前|ID一致|', '|---|---:|---:|---:|',
        *[f'|{SPORTS[s]}|20|20|20|' for s in SPORTS],'']))
    return rows


def build(draft=False):
    REPORT.mkdir(parents=True,exist_ok=True)
    selected=[];reserves=[];pools=[];excluded=[];summaries=[];audits=[]
    multisport={x['qid']:x for x in read('multisport-review.json')['reviews'] if x['exclude']}
    for sport in SPORTS:
        official={r['qid']:r for r in read(f'official-{sport}.json')}
        identity={r['qid']:r for r in read(f'article-audit-{sport}.json')}
        eligible=[];reasons=Counter()
        for r in read(f'popularity-{sport}.json'):
            qid=r['qid'];o=official[qid];a=identity[qid];fail=[]
            if qid in multisport:fail.append('documented_professional_multisport')
            if not o['official_eligible']:fail.append('sport_date_qualification_unresolved')
            if not a['bare_name_identity_matches']:fail.append('bare_name_ambiguous_or_wrong_entity')
            if r['popularity_status']!='complete_36_months':fail.append('incomplete_pageviews')
            if not fail:
                months=read(f'raw/pageviews/{qid}.json')['body']['items']
                computed=summarize_months(months)
                assert abs(computed['fame_log1p']-r['fame_log1p'])<1e-12
                r=dict(r,**{k:v for k,v in o.items() if k.startswith(('official_','additional_'))},**a)
                r.update(computed)
                # A genuine zero is a valid observation, not a missing month.
                r['initial_month_views']=next(x['views'] for x in months if x['timestamp']=='2022010100')
                history=DATA/f'raw/selected-history/{qid}.json'
                if history.exists():
                    h=json.loads(history.read_text())['body']
                    pages=h.get('query',{}).get('pages',[])
                    if not pages or pages[0].get('revisions',[{}])[0].get('timestamp','9999')>='2022-01-01T00:00:00Z':
                        fail.append('article_creation_after_window_start')
            if fail:
                reasons.update(fail)
                excluded.append(dict(qid=qid,name=r['name'],sport=sport,reasons=fail,
                    wikipedia_source_url=r['wikipedia_source_url'],
                    official_status=o['official_status'],popularity_status=r['popularity_status']))
            else:eligible.append(r)
        chosen,spares,meta=stratify(eligible,sport=sport)
        meta.update(provisional_pool_n=200,exclusion_counts=dict(reasons))
        summaries.append(meta);selected.extend(chosen);reserves.extend(spares)
        pools.extend(chosen+spares)
        print(sport,'eligible',len(eligible),'selected',len(chosen),flush=True)
    assert len(selected)==100 and len({r['qid'] for r in selected})==100
    pilot={p['name'].casefold() for p in json.loads((ROOT/'data/factual_recall/pilot10.json').read_text())['people']}
    assert not pilot.intersection(r['name'].casefold() for r in selected)
    for row in selected:
        row['selection_status']='draft_pending_history_review' if draft else 'awaiting_user_roster_review'
        row['model_experiment_run']=False
        row['sport_label_ja']=SPORTS[row['sport']]
        row['accepted_answers']=['hockey','ice hockey','ice-hockey'] if row['sport']=='ice_hockey' else [row['sport']]
        row['source_status_ja']=STATUSES[row['official_status']]
    if not draft:
        for row in selected:
            if not (DATA/f'raw/selected-history/{row["qid"]}.json').exists():
                raise ValueError('Unreviewed article history; use --draft then selected_history')
    output={'status':'draft_pending_history_review' if draft else 'awaiting_user_roster_review','model_experiment_run':False,
        'sampling_seed':20261226,'fame_window':[2022,2023,2024],
        'sampling_design':'two-stage pre-popularity random pool; five per within-sport fame quartile',
        'people':selected,'strata':summaries}
    (DATA/'cohort100-candidates.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n')
    (DATA/'sampling-summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2)+'\n')
    (DATA/'reserves.json').write_text(json.dumps(reserves,ensure_ascii=False,indent=2)+'\n')
    write_csv(DATA/'eligible-pool.csv',pools);write_csv(DATA/'exclusions.csv',excluded)
    write_csv(DATA/'reserves.csv',[dict(qid=r['qid'],name=r['name'],sport=r['sport'],fame_stratum=r['fame_stratum'],
        draw_order=r['within_stratum_draw_order'],fame_log1p=r['fame_log1p']) for r in reserves])
    flat=[]
    for index,r in enumerate(selected,1):
        flat.append(dict(number=index,name=r['name'],sport=r['sport'],sport_ja=SPORTS[r['sport']],
            fame_stratum=r['fame_stratum'],views_2022=r['annual_views']['2022'],views_2023=r['annual_views']['2023'],
            views_2024=r['annual_views']['2024'],views_total_3years=r['total_views'],
            median_daily_views=round(r['median_daily_views'],6),fame_log1p=round(r['fame_log1p'],10),
            fame_rank_low_to_high=r['fame_rank_low_to_high'],eligible_pool_n=r['candidate_pool_n'],
            qid=r['qid'],wikipedia_title=r['wikipedia_title'],wikipedia_revision=r['wikipedia_revision'],
            wikipedia_source_url=r['wikipedia_source_url'],official_source_url=r['official_source_url'],
            source_status=r['source_status_ja'],official_evidence=r['official_evidence'],
            additional_stats_source_url=r.get('additional_stats_source_url',''),pageviews_url=r['pageviews_url'],
            career_start_year=r['career_start_year'],career_end_field=r['career_end'],
            country_source_field=r.get('nationality_field',''),
            model_experiment_run=False))
    write_csv(REPORT/'candidates100.csv',flat)
    write_csv(REPORT/'stratum-summary.csv',[dict(sport=sport,sport_ja=SPORTS[sport],fame_stratum=q,
        eligible_pool_n=sum(r['sport']==sport and r['fame_stratum']==q for r in pools),selected_n=5,
        selected_min_daily=min(r['median_daily_views'] for r in selected if r['sport']==sport and r['fame_stratum']==q),
        selected_max_daily=max(r['median_daily_views'] for r in selected if r['sport']==sport and r['fame_stratum']==q))
        for sport in SPORTS for q in ['Q1','Q2','Q3','Q4']])
    figures(pools,selected)
    lines=['# 新規100人の候補者名簿：競技・知名度・閲覧数・出典','',
        ('状態：記事履歴監査前の仮抽出。完成版ではない。' if draft else '状態：名簿確認待ち。')+
        '予備10人との重複なし。モデル推論・候補ニューロン抽出・介入実験は未実行。','',
        '[100人一覧CSV](candidates100.csv) ／ [競技×知名度層の要約](stratum-summary.csv) ／ '
        '[機械可読名簿](../../../data/factual_recall/cohort100/cohort100-candidates.json) ／ '
        '[選定規則](../../../data/factual_recall/cohort100/README.md)','',
        '各競技20人、競技内のQ1（低）～Q4（高）各5人、全体で各層25人。母集団の閲覧数を測る前に、'
        '全公式ID一覧から固定無作為順で各競技200人の仮候補を確認する二段階抽出を採用した。'
        '知名度の四分位は、適格性・通常名の同定・閲覧期間を確認できた候補プール内の順位であり、全歴代選手の四分位ではない。','',
        '知名度は2022～2024年の英語Wikipedia、all-access・userの閲覧数による。'
        '各年の閲覧数÷年の日数を計算し、3値の中央値を使用。F=ln(1+中央値)。'
        '2024年は366日。表の小数は表示用の丸めで、抽出は丸め前の値を使用した。'
        'API欠測をゼロに置換していない。リダイレクトの閲覧数は加算していない。','',
        '正解の出典は、取得時点を固定した人物記事と公式記録へのリンクを併記した。'
        'NBAページは直接取得403のため、記事のNBA経歴・統計・別の選手IDを照合した。'
        'ATPページも自動取得制限があり、記事の順位・達成年と公式IDを対応づけた。'
        'この2競技を「公式本文まで取得済み」とは扱っていない。MLB・NHL・PGAは公式データを保存した。','',
        '## 候補プールと抽出数','',
        '|競技|仮候補|適格・閲覧数確認済み|Q1/Q2/Q3/Q4の候補数|採用数|',
        '|---|---:|---:|---|---:|']
    for meta in summaries:
        lines.append(f'|{SPORTS[meta["sport"]]}|200|{meta["eligible_pool_n"]}|'+
            '/'.join(str(meta['strata'][q]) for q in ['Q1','Q2','Q3','Q4'])+'|20|')
    lines+=['','![知名度の候補プールと抽出者](figures/fame-distribution.png)','',
        '灰色は適格候補プール、色付きは抽出された100人。縦軸は年別1日平均閲覧数の中央値で対数軸。'
        '競技内の相対層なので、別競技で同じQでも閲覧数の絶対水準は異なる。','',
        '## 100人一覧','',
        '出典の「記事」は取得revisionを固定した二次資料、「公式」は公式プロフィール・成績ページ。'
        '各人の具体的な検証値・API URL・取得状態はCSV/JSONで確認できる。','']
    for sport in SPORTS:
        lines += [f'### {SPORTS[sport]}','',
            '|層|対象者|2022年閲覧数|2023年閲覧数|2024年閲覧数|中央値/日|正解の出典|',
            '|---|---|---:|---:|---:|---:|---|']
        for r in selected:
            if r['sport']!=sport:continue
            a=r['annual_views']
            lines.append(f'|{r["fame_stratum"]}|{r["name"]}|{a["2022"]:,}|{a["2023"]:,}|{a["2024"]:,}|{r["median_daily_views"]:,.2f}|'
                f'[記事]({r["wikipedia_source_url"]})・[公式]({r["official_source_url"]})|')
        lines += ['',f'出典確認：{STATUSES[next(r["official_status"] for r in selected if r["sport"]==sport)]}。','']
    lines += ['## 確認事項と限界','',
        '- 名簿は候補案。モデルの回答で対象者や知名度を決めていない。確認後に名簿と実験仕様を固定する。',
        '- 通常名が別の人物・曖昧さ回避ページを指す例、競技・年代の未確認、閲覧数欠測は理由付きで除外した。'
        '[除外一覧](../../../data/factual_recall/cohort100/exclusions.csv)と[予備順位](../../../data/factual_recall/cohort100/reserves.csv)を保持。',
        '- 名簿の出典・記事履歴を追加確認して不備があれば、理由を残して事前順位の候補から再抽出する。'
        'モデル正答率や介入効果を見ての入れ替えは行わない。',
        '- テニスは2020年以前の日付を持つ自己最高順位200位以内の証拠がある人に限定した。'
        'ATP成立以前の世界順位・国内順位は除外した。'
        '[順位体系の修正記録](../../../data/factual_recall/cohort100/tennis-ranking-correction.json)を保存。'
        '2021年以後に自己最高を更新した人の過去の適格性を網羅していない。',
        '- 記事・公式IDの充実度や名前の曖昧さによるカバレッジの偏りがある。'
        '英語Wikipedia閲覧数は学習頻度や世界的知名度ではない。',
        '- 現役/引退、国籍、活動年代の分布は未調整の抽出結果。'
        '選定の再現性を優先し、見栄えのよい組合せへ手動交換していない。',
        '- 氏名別表記と出生年の情報源間の不一致は[対応メモ](../../../data/factual_recall/cohort100/identity-notes.json)に保持。'
        '出生年の未解決値を確定した調整変数として使わない。',
        '- 作成日・記事移動履歴の詳細監査結果は[履歴監査](history-audit.md)に記録する。',
        '', 'モデル実験は、この名簿の確認後に別の作業として開始する。','']
    (REPORT/'roster.md').write_text('\n'.join(lines))
    checks={'people':100,'distinct_qids':len({r['qid'] for r in selected}),'pilot_name_overlap':[],
        'sport_counts':dict(Counter(r['sport'] for r in selected)),
        'stratum_counts':dict(Counter(r['fame_stratum'] for r in selected)),
        'sport_stratum_counts':dict(Counter(r['sport']+'/'+r['fame_stratum'] for r in selected)),
        'all_36_months_validated':True,'fame_calculation_recomputed':True,'model_experiment_run':False}
    (REPORT/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
    if not draft:history_report(selected)


def figures(pools,selected):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/neuron-basis-mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import random
    fig,axes=plt.subplots(1,5,figsize=(15,4.4),sharey=True)
    colors=['#4c78a8','#72b7b2','#f2cf5b','#e45756']
    rng=random.Random(20261226)
    for ax,sport in zip(axes,SPORTS):
        for r in pools:
            if r['sport']!=sport:continue
            q=int(r['fame_stratum'][1]);ax.scatter(q+rng.uniform(-.16,.16),r['median_daily_views'],s=10,color='#bbb',alpha=.55)
        for r in selected:
            if r['sport']!=sport:continue
            q=int(r['fame_stratum'][1]);ax.scatter(q+rng.uniform(-.1,.1),r['median_daily_views'],s=34,color=colors[q-1],edgecolor='white',linewidth=.4,zorder=3)
        ax.set_title(sport.replace('_',' '));ax.set_xticks([1,2,3,4],['Q1','Q2','Q3','Q4']);ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Median daily pageviews\n(annual averages, 2022–2024)',fontsize=11)
    fig.suptitle('Fixed candidate pools (gray) and selected athletes (color); no model evaluation')
    fig.tight_layout();(REPORT/'figures').mkdir(exist_ok=True)
    fig.savefig(REPORT/'figures/fame-distribution.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--draft',action='store_true')
    build(draft=parser.parse_args().draft)
