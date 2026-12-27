# 再現手順

## 1. GPUもモデルも使わない再集計

```bash
python scripts/summarize_published_results.py
```

標準ライブラリだけで`published/manifest.json`のハッシュを照合し、64基準値と544介入JSONを読みます。ノード座標、基準スコアとの対応、恒等sham、復元、人物ごとのE1/E2平均、ランダム3集合との差分を再集計し、配布した群平均・中央値と一致することを検証します。出力は`results/reproductions/saved-summary/`です。

保存された正誤を使う再集計であり、採点器を変更した再採点、テンソルからの候補再抽出、Neuron Lensの新規取得ではありません。生の生成文は[544条件CSV](../published/exploratory-v5/intervention-conditions.csv)とJSONから確認できます。

## 2. 記録環境とCPU検証

Linux/WSL、Python 3.12、`uv.lock`を使用します。元実験はRTX 5090、bfloat16・eager Attention・TF32無効でした。[元の環境記録](../published/exploratory-v5/environment.json)

```bash
uv sync --locked
uv run python -m pytest -q
uv run python -m experiments.reproduce_exploratory_intervention --check
uv run python scripts/summarize_published_results.py --plot
```

`--check`は配布ハッシュ・16人と32選択用参照回答を検証し、モデルをロードしません。CPUテストは小さな合成モデルや保存データを使います。`--plot`は集計結果から記述平均の曲線を生成します。

## 3. 外部依存の準備（意図してGPU実験を行う場合のみ）

この節からはネットワーク取得や新しいモデル計算が発生します。Gitには外部重みやカタログ全表を同梱していません。

### Qwen3-4B

revision：`1cfa9a7208912126459214e8b04321603b3df60c`。

```bash
uv run hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
```

### J-Lens

Neuronpediaのfit revision：`725c0b375bb3b5a8b3a2883744c59ab34bd7145a`。

```bash
uv run python scripts/download_jlens.py
```

想定ファイル：`data/jlens/qwen3-4b/jlens/Salesforce-wikitext/Qwen3-4B_jacobian_lens.pt`。
プロトコルのSHA256：`9c94a43ac2db2debbab36acb74480f49a3ac411fb3d7fa8e5461377028e74606`。
モデルID・形状は対応しますが、fitの厳密な重みrevisionは不明です。[来歴](../data/JLENS.md)

### Neuron Lens

revision：`cb7aed652361fe603240f12de6110302879263d0`。

```bash
uv run python scripts/prefetch_catalog.py
```

`data/neuron_lens/`にlabels・reads・actsを保存します。取得元・SHA256を記録し、mapping段階で照合します。[出典と条件](../data/README.md)

## 4. 新しいモデル実験

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model
```

既定出力は`results/reproductions/exploratory-v5/`。人物・順序・競技・知名度層・4書式・k・乱数条件は固定です。全36層・全プロンプト位置の活性と残差を生成するため、数GBの出力と十分なGPUメモリが必要です。

1. `evaluation`：未編集E1/E2基準値。誤答しても交換しない。
2. `extract`：S1/S2のみでM2のsigned activation×gradientを計算。参照の生成・スコアを再現できるか確認。
3. `mapping`：上位3個と第1ランダム集合の3個をNeuron Lens / J-Lensに照合。
4. `intervene`：人名最終位置の上位1/5/20/100、同層ランダム3集合、恒等sham。各条件後に復元確認。

段階指定例：

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model --stages evaluation extract
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  uv run python -m experiments.reproduce_exploratory_intervention --run-model --stages mapping intervene
```

前提段階が未完了なら拒否します。再開時は保存ファイルと署名を確認します。コード・入力が変わった場合は、新しい`--output results/reproductions/別名`を指定してください。配布済みデータへの上書きは認めません。

新しい実行の再集計：

```bash
uv run python scripts/summarize_published_results.py \
  --input results/reproductions/exploratory-v5 \
  --output results/reproductions/new-run-summary --plot
```

## 5. 元コードとの差分と検証範囲

元の`exploratory_intervention.py`は、固定済みの大きな履歴アーカイブに依存します。公開用`ReproductionPilot`は初期化と保護対象の検証先を軽量配布物へ置き換え、モデル読み込み・スコア・勾配取得・順位・照合・介入・復元は元クラスのメソッドを継承します。参照パスだけを配布先へ変更し、科学的な条件と人物は変更していません。新出力の署名は元の実行と区別します。

公開準備で確認したのは、保存結果の再集計、CPUテスト、公開用入口のモデルを使わない入力検証です。新入口によるGPU全行程は未実施です。ハードウェア・ライブラリ差で許容差を超えた場合、基準を黙って緩めず停止します。

旧予備10人・名簿収集・アーカイブ用のソースも保持していますが、全ての入力・取得原文・テンソルは配布していません。新しいcloneでは、本ページの再集計と公開用モデル実験入口を使用してください。

## 6. 記事PDFの扱い

[完成済みPDF](../exports/neuron-basis-recall.pdf)を同梱しています。`scripts/export_zenn_neuron_pdf.py`は記事用の補助ツールで、基本環境に加えてBeautifulSoup、fontTools、MarkdownIt、PyYAML、Pillow、PyMuPDF、PlaywrightのChromiumが必要です。現在のフォント設定はWSLから参照できるWindowsのMeiryoを前提とします。フォント本体は配布していません。これはモデル実験や保存結果の再集計には不要です。
