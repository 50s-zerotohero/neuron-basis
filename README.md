# neuron-basis

Qwen3-4Bで、人物から競技を答えるときのMLPニューロンを調べた探索研究と、ローカル解析UIのコードです。候補はS1/S2の競技間marginへの推定寄与から選び、未使用のE1/E2で介入を評価し、Neuron Lens / J-Lensと照合しました。

**公開準備中：このリポジトリはPrivateのまま確認するための版です。** 自作コードは[MIT](LICENSE)、第三者資料の条件は[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)に記載しています。

## まず読む

- [記事の図付きプレビュー](docs/ARTICLE.md)／[Zenn用の未公開原稿](articles/neuron-basis-recall.md)／[PDF](exports/neuron-basis-recall.pdf)
- [結果・反例・限界](docs/RESULTS.md)
- [再現手順](docs/REPRODUCIBILITY.md)／[配布データと省略範囲](docs/DATA.md)
- [公開予定内容の確認](docs/PUBLICATION_REVIEW.md)／[ファイル一覧](docs/publication-file-list.csv)

## 結果の概要

最終標本は低知名度8人＋高知名度8人、バスケットボール・野球の8組16人です。元の各群20人・5競技という目標には届かず、回答で選別された小標本の探索結果として扱います。評価で誤答した人も交換していません。

|条件|E1/E2の正答数|
|---|---:|
|未介入|28/32|
|上位1個をゼロ化|21/32|
|上位5個|22/32|
|上位20個|18/32|
|上位100個|12/32|
|同層・同数のランダム対照|全k・3集合とも28/32|

少数単位への介入で回答が変わる例と、競技関連の解釈に整合する候補を確認しました。同じ単位でも人物により依存度が異なります。知名度による局在・分散の違い、人物専用の記憶保存場所、他課題への一般化は未確定です。

![差分効果と対応8組](published/exploratory-v5/figures/primary-effects.png)

## モデルを使わずに結果を確認する

Python 3.12の標準ライブラリだけで、配布ファイルのSHA256照合と保存済み64基準値・544介入条件の再集計ができます。ネットワーク・GPU・モデルは不要です。

```bash
git clone https://github.com/50s-zerotohero/neuron-basis.git
cd neuron-basis
python scripts/summarize_published_results.py
```

出力は`results/reproductions/saved-summary/`です。保存済み採点の再集計であり、モデルの再評価や元テンソルからの候補再計算ではありません。

## 環境とCPUテスト

Linux/WSL、Python 3.12、[uv](https://docs.astral.sh/uv/)を使用します。

```bash
uv sync --locked
uv run python -m pytest -q
uv run python -m experiments.reproduce_exploratory_intervention --check
uv run python scripts/summarize_published_results.py --plot
```

テストと`--check`はモデル重みを読み込みません。`--plot`は保存結果から曲線を生成します。

## 新しいGPU実験を行う場合

指定revisionのQwen3-4B、J-Lens、Neuron Lensカタログを準備し、明示的に`--run-model`を付けて実行します。[ダウンロード・段階実行・出力先・検証範囲](docs/REPRODUCIBILITY.md)を先に確認してください。

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model
```

この公開準備では追加のモデル実験を行っていません。公開用入口の入力検証・CPUテスト・保存結果の再集計を確認していますが、新入口によるGPU全行程の再実行は未実施です。

## 構成

|場所|内容|
|---|---|
|`neuron_basis/`|活性・勾配、介入、Lens、採点、ローカルAPI|
|`experiments/`|元の実験コードと公開用の再現入口|
|`published/inputs/`|固定16人・科学的条件・32件の選択用参照回答|
|`published/exploratory-v5/`|基準値、全介入記録、候補、表、グラフ、軽量な照合カード|
|`published/history/`|元100人と補助標本の経緯を確認する小さな表|
|`web/`|ローカル解析UI|
|`tests/`|小さな合成モデル等を用いたCPU検証|

モデル重み、J-Lens本体、カタログ全表、全層テンソル、API原文の収集キャッシュ、巨大固定アーカイブ、UIの個別実行結果はGitに含めません。原本はローカルに保持しています。

## ローカルUI

ローカルにQwen3-4Bの重みを準備してから起動します。モデルは解析要求時に読み込みます。

```bash
uv run python -m uvicorn neuron_basis.api:app --host 127.0.0.1 --port 8765
```

<http://localhost:8765> で、入力間比較、ニューロンの照合や介入を操作できます。[詳しい機能](docs/local-lab-guide.md)
