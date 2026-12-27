# Zenn記事用の図

- 図1 `residual-workspace-v2.png`：以前の右側の図を画像編集ツールで調整。「共有の作業メモ」という比喩を示す概念図。月などの特徴名・追加順・消去は今回の実測結果ではない。「前半層／中間層／後半層」を「更新の例」へ変更した。
- 図2 `swiglu-jlens-v2.png`：以前の左側のMLP図を画像編集ツールで調整した構造図。Down Projectionの1列が1ニューロンの固定出力ベクトルであることと、J-Lensが解析用であることを補足した。
- 図3 `fixed-output-direction.png` / `.svg`：既存の図を継続使用。固定の出力ベクトルwと、文脈によって変わる活性a(x)を分ける概念図。
- `layers-and-features.png` / `.svg`：以前の下書きで使用した概念図。今回の本文からは外し、削除せず保持した。
- `original-reference.png`：ユーザーから添付された旧図をそのまま保存した参照原本。記事には埋め込んでいない。

いずれも論文の図を転載したものではなく、説明のための図。2次元の矢印、係数、特徴名、追加順は、測定したニューロン活性や実測回路ではない。規格化などの詳細は省略している。

参考にした構造・概念：

- [Neuron Basis研究](https://alignment.anthropic.com/2026/neuron-basis-theory/)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

図1・図2の編集には組み込み`image_gen.imagegen`を使用し、`original-reference.png`を参照した。最終プロンプト全文は`image-edit-prompts-v2.json`、参照元・ファイルSHA256は[公開用の来歴](../../published/figure-provenance.json)に保存している。新たなモデルの活性計測や介入実験は行っていない。

図3と旧版の描画ソース：`scripts/draw_zenn_neuron_diagrams.py`。日本語フォントを指定し、MatplotlibでPNGとSVGを生成する。フォント本体は同梱していない。

Zenn用Markdownは`articles/neuron-basis-recall.md`。Zenn連携リポジトリでは、`articles/`とこの`images/`を同じルートの下へ配置する。Webエディタを使う場合はPNGを画像アップロードし、本文の画像URLを差し替える。
