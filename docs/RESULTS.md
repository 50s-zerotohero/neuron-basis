# 固定8組・16人の探索的ニューロン介入実験

公開準備用の軽量版。実測値は原本と同一。全層テンソル、外部カタログ全体、固定アーカイブは配布に含めず、照合カードから発火文脈の抜粋を省略した。原本での検証結果と、この配布版で可能な再集計は区別する。

固定済みの8組を使用し、評価失敗者の除外・補充を行わず全16人を解析した。S1/S2で候補を抽出し、未使用だったE1/E2で介入効果を評価した。20組の群比較ではなく、2競技・回答で選別された標本での探索実験である。

[全64基準値](../published/exploratory-v5/baseline64.csv) ／ [人物別効果](../published/exploratory-v5/effects-by-person.csv) ／ [組別効果](../published/exploratory-v5/effects-by-pair.csv) ／ [全介入条件](../published/exploratory-v5/intervention-conditions.csv) ／ [Neuron Lens照合](../published/exploratory-v5/neuron-lens-mapping.csv)

## 介入前の評価と検証

E1/E2の正答は **28/32回答**。評価結果にかかわらず16人全員を維持した。

|層|E1/E2正答|人物数|
|---|---:|---:|
|Q1|13/16|8|
|Q4|15/16|8|

介入は544条件。内訳は上位集合128、同層ランダム384、恒等sham32。復元誤差の最大値は0で、全条件が1e-5以内。恒等shamのスコア差は許容差内で、生成トークンは全て完全一致した。

## 介入効果

主指標は「上位集合をゼロ化した正解表記集合のlog確率低下 − 同層・同数のランダム3集合による低下の平均」。正なら上位集合の方が正解の確率を大きく下げた。負値や逆効果もそのまま残す。各人でE1/E2を平均してから群の記述平均を計算し、書式やランダム集合を独立人数へ数えない。

|k|Q1：上位低下|Q1：ランダム低下|Q1：差分効果|Q4：上位低下|Q4：ランダム低下|Q4：差分効果|
|---:|---:|---:|---:|---:|---:|---:|
|1|0.1489|0.0193|0.1296|0.8519|-0.0045|0.8564|
|5|0.3995|0.0224|0.3772|1.2518|-0.0025|1.2542|
|20|0.5278|0.0042|0.5236|1.3616|-0.0047|1.3663|
|100|0.8871|0.0025|0.8846|1.2176|0.0073|1.2103|

単位はnats。小標本の記述値であり、有意差や母集団効果として提示しない。

![差分効果と8組の個別差](../published/exploratory-v5/figures/primary-effects.png)

## 回答自体は変わったか

|k|上位集合後の正答/32|正答→非正答|非正答→正答|競技ラベル変化|ランダム後の正答数平均/32|
|---:|---:|---:|---:|---:|---:|
|1|21/32|7|0|8|28.00|
|5|22/32|6|0|7|28.00|
|20|18/32|10|0|11|28.00|
|100|12/32|16|0|18|28.00|

log確率の変化、競技ラベルの変化、説明文だけの変化を区別した。ランダム条件にも同じ生成・採点を行った。

## 知名度と局在・分散についての評価

少数ニューロンへの介入で、未使用書式の正解確率と生成競技が変わった。候補抽出が出力への寄与を持つ単位を拾えていることを支持する。ただし、本人の知識がそこに保存されていることや、知名度による表現形式の違いまでを確定する結果ではない。

|k|高群の効果が大きい組|低群の効果が大きい組|
|---:|---:|---:|
|1|5/8|3/8|
|5|5/8|3/8|
|20|6/8|2/8|
|100|5/8|3/8|

上位1個の差分効果は平均で低群0.1296、高群0.8564 natsだったが、中央値は低群0.1550、高群0.2060 nats。高群の効果合計の約86%はWally SzczerbiakとDavey Lopesの2人が占めた。これは結果を見た後の感度確認で、2人を除いた別標本へ主解析を変更するものではない。

評価時の正解表記確率の平均も低群0.249、高群0.838と異なる。高確率ではlog確率が飽和するため、同じスコア低下量が同じ内部変化を意味するとは限らない。[競技間marginの副指標](../published/exploratory-v5/secondary-margin-effects.csv)も保存したが、基準確率を対応させた比較や分散表現の直接検証は未実施。

低群でも上位1個で正答から別競技へ変化した入力があり、高群でもDelonte WestやMariano Riveraの上位1個のlog確率効果は小さかった。また、上位5個の正答数は上位1個より1件多く、上位集合を増やした効果は単調ではない。局所一次近似による順位、非線形な相互作用、代替経路の影響があり得る。低群が一律に分散し、高群が一律に局在するという強い仮説は支持されない。

## 候補ニューロンとNeuron Lens

上位3個と第1ランダム集合の3個を全員で照合し、重複を除く88ニューロンを保存した。以下は各人の最上位候補。層・ニューロン番号は0始まり。正負poleの説明を両方保存し、各書式の実際の活性符号も記録した。

|人物|層|top1|活性pole|k=1差分効果|fires|writes|対応poleのJ-Lens上位語|
|---|---|---|---:|---:|---|---|---|
|Rastko Cvetković|Q1|[L10:N1565](../published/exploratory-v5/mapping/L10-N1565.json)|1|0.2893|Slavic and Balkan country and language names (Croatian, Slovenia, Bosnia, Yugoslavia)|Slavic and Balkan countries and languages (Croatian, Serbian, Slovak, Bulgarian)|[' Croatian', ' Sloven', ' Serbian', ' Slovenia', ' Yugosl']|
|Derrick Zimmerman|Q1|[L4:N1719](../published/exploratory-v5/mapping/L04-N1719.json)|-1|0.2238|Surnames and first names of people, especially in celebrity or author contexts|Closing punctuation with quotes and line breaks (?", ？」, */⏎)|[" '&#", '企业提供', 'っぱ', '版权归', ' équipé']|
|Jackie Moreland|Q1|[L6:N8929](../published/exploratory-v5/mapping/L06-N8929.json)|-1|0.1350|Zechariah and Zachary biblical names|selection and assignment wording (selection, selecting, assigning, challenges)|['巯', ' multicast', 'pgsql', 'Perl', 'andalone']|
|Wally Szczerbiak|Q4|[L8:N1434](../published/exploratory-v5/mapping/L08-N1434.json)|1|2.2765|Basketball and NBA terms|Basketball, NBA, and team names|[' NBA', '篮', '姚明', '篮球', ' Knicks']|
|Wesley Matthews|Q4|[L9:N1339](../published/exploratory-v5/mapping/L09-N1339.json)|1|0.2935|basketball: Lakers, Knicks, NBA, averaging points, Westbrook|stock and sports trade: NYSE, investors, stock exchange, Steelers, Lakers|['鹈', '猩', '下跌', '贾', 'Bird']|
|Delonte West|Q4|[L8:N1434](../published/exploratory-v5/mapping/L08-N1434.json)|1|0.0004|Basketball and NBA terms|Basketball, NBA, and team names|[' NBA', '篮', '姚明', '篮球', ' Knicks']|
|Gary Gregor|Q1|[L4:N7676](../published/exploratory-v5/mapping/L04-N7676.json)|1|0.0481|"clockwise"/"CW" and clock-related terms|ellipses and quoted ellipses closing lines (...)|[' "#', 'Hints', '觃', ' "\'.', ' "->']|
|Artis Gilmore|Q4|[L9:N1927](../published/exploratory-v5/mapping/L09-N1927.json)|1|0.1184|basketball teams, games and players|basketball and NBA terms, plus graphics shader terms|['篮球', '姚明', ' Basketball', ' NBA', ' Knicks']|
|Frank Mancuso|Q1|[L6:N9665](../published/exploratory-v5/mapping/L06-N9665.json)|1|0.1819|French names like Rousseau, François|closing quotes and brackets after nouns|['UrlParser', '楦', '屐', '@ResponseBody', '凫']|
|Francisco Rosario|Q1|[L4:N8448](../published/exploratory-v5/mapping/L04-N8448.json)|-1|0.1749|"Ros"/"Rosario" name fragments and "rough/rose" words|closing quotes and quotation punctuation (."", .\", ."⏎⏎)|[' (--', '逡', 'eka', 'ゑ', '-operator']|
|Elmer Riddle|Q1|[L7:N4167](../published/exploratory-v5/mapping/L07-N4167.json)|-1|0.0221|US sports and Southern place names (baseball, Arkansas, Iowa)|American sports, states and regional US places|['Intialized', ' Alabama', ' Pruitt', 'PageIndex', ' Hogan']|
|Johnny Schmitz|Q1|[L5:N6373](../published/exploratory-v5/mapping/L05-N6373.json)|-1|-0.0381|surname endings after first names (Zoon, Henriksen, Erichson)|Chinese/Western political and news terms (广播, 判决, 典礼)|['SetActive', 'ModelState', '湿地', '管委会', '姊']|
|Zoilo Versalles|Q4|[L9:N8244](../published/exploratory-v5/mapping/L09-N8244.json)|-1|0.0121|Portuguese and Brazilian names/places|Brazilian, Portuguese and Oliveira-related terms|[' Oliveira', '葡萄牙', ' Santos', ' Maduro', ' brazil']|
|Mariano Rivera|Q4|[L8:N6376](../published/exploratory-v5/mapping/L08-N6376.json)|-1|0.0019|baseball and sports terms (pitcher, inning, fastball, outfield)|baseball and sports (baseball, pitcher, MLB, softball, golf)|[' Baseball', ' baseball', ' MLB', ' batting', ' Cubs']|
|Asdrúbal Cabrera|Q4|[L9:N1985](../published/exploratory-v5/mapping/L09-N1985.json)|-1|0.5327|baseball bases and base-running terms like second, hit, and singled|education, schools, and teachers|['秫', '理事', '民政', '蔗', ' Duffy']|
|Davey Lopes|Q4|[L8:N6376](../published/exploratory-v5/mapping/L08-N6376.json)|-1|3.6159|baseball and sports terms (pitcher, inning, fastball, outfield)|baseball and sports (baseball, pitcher, MLB, softball, golf)|[' Baseball', ' baseball', ' MLB', ' batting', ' Cubs']|

カタログ説明は自動生成された解釈資料で、役割の正解ラベルではない。J-Lensは固定出力方向の読み出しで、活性量や因果効果と同一視しない。照合と効果の関係の解釈は事後探索として扱う。

Wally SzczerbiakとDelonte Westは同じL8:N1434を最上位に持ち、対応poleの説明・J-Lensはバスケットボールに整合した。Davey LopesとMariano Riveraも同じL8:N6376を最上位に持ち、実際に活性化した負poleの説明・J-Lensは野球に整合した。複数人で共有される競技特徴という解釈が可能で、人物固有ニューロンという解釈には追加検証が必要である。しかも同じ単位の除去でも人物間で効果が異なる。以下はその事後例であり、全結果はCSVに残した。

|人物・書式|未介入の競技|top1除去後の競技|正解表記確率：前→後|
|---|---|---|---:|
|Wally Szczerbiak・eval_2|basketball|baseball|0.8227 → 0.0154|
|Delonte West・eval_2|basketball|basketball|0.9993 → 0.9984|
|Davey Lopes・eval_1|baseball|golf|0.9330 → 0.0157|
|Mariano Rivera・eval_1|baseball|baseball|0.9952 → 0.9979|

低群の候補には、地域・人名断片・句読点等の説明も見られた。説明との不一致だけで候補を除外せず、表層形の処理や一般的な読み出しへの寄与も代替説明として残す。

![全16人の上位集合とランダム対照](../published/exploratory-v5/figures/individual-curves.png)

人物別図の縦軸は各パネルで異なる。小さい効果を大きく描く場合があるため、群間の大きさは共通軸の図と数値で比較する。

## 手法と限界

- 対象は低8人・高8人、バスケットボール4組・野球4組。人数目標20組からの縮小を明示した探索実験。知名度が局在を引き起こすという因果効果や全競技への一般化は主張しない。
- ニューロン選択はS1/S2の競技間log確率差M2のsigned activation×gradientのみ。E1/E2の正誤・勾配・介入効果、Lensの説明は選択に使わない。
- 全36層のMLP post-gate/pre-down-projection活性とブロック出力残差を、4書式の全プロンプト位置で保存。介入位置は最後の人名トークンだけで、回答トークンは編集しない。
- 上位1/5/20/100は同じ順位の入れ子集合。ランダム3集合は上位100個と重ならず、各kで層別個数が一致する。ただし活性量・出力ノルムまでは対応させていない。3反復は探索用で、校正された帰無分布ではない。
- 低群と高群の基準確率・評価正答率が異なる場合、床効果や確信度の違いも効果差に影響し得る。今回の比較だけで単一ニューロンへの知識保存や低群の分散表現を証明しない。
- 小さい効果には、介入位置・目的関数・冗長性・Attention等の別経路も関係し得る。上位100個で効果が小さいだけで分散表現と断定しない。
- 通常名の同定は出典で確認したが、モデルが本人の記憶・名前からの推測・同競技の一般的特徴のどれを使ったかは未分離。別属性・別人物への交差介入は今回未実行。
- Neuron LensとJ-LensはモデルID・形状が一致するが、参照カタログ・fitの厳密な重みrevisionは不明。座標対応と記述の妥当性にはこの制限が残る。
- 活性符号・信頼度・各ニューロンの活性例やR/S-lensはJSON/CSVに保存した。説明の一致だけを因果証拠にせず、介入とランダム対照の差を合わせて読む。

## 次に優先する実験案（未実行）

1. 基準の正解確率・marginを揃えた低高比較を副解析として設計し、元の全16人の主解析を保持する。今回の群差と確信度の違いを切り分ける。
2. ランダム反復を増やし、活性量や出力方向ノルムも対応させた対照、平均値・resample介入を追加する。ゼロ化に特有の異常状態への依存を調べる。
3. 共有されたL8:N1434・L8:N6376を別人物・別競技・別属性の問いへ交差介入し、人物知識と競技共通の読み出しを区別する。
4. 人名の別表記・複数トークン位置・追加の未使用書式で再現性を検証する。追加候補や大標本化は現在の結果と分けて版管理する。

## 再現性と出典

旧データと固定v2のハッシュ一致、全64基準値とテンソル、S1/S2だけからの再順位付け、ランダム層別個数、全介入条件、sham、復元を検証した。復元で別の人や重みへ置換せず、同じモデル・入力の未編集forwardを確認した。

Neuron Lens: a9lim and treetown, with Claude、CC BY 4.0。[固定データセット](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3/tree/cb7aed652361fe603240f12de6110302879263d0)。J-Lens: NeuronpediaのQwen3-4B fit、AnthropicのJacobian Lens参照手法、Apache-2.0。

[検証JSON](../published/exploratory-v5/checks.json) ／ [集計JSON](../published/exploratory-v5/summary.json) ／ [実行プロトコル](../published/exploratory-v5/protocol.json) ／ [手順](REPRODUCIBILITY.md)
