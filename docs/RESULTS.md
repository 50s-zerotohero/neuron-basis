# Exploratory neuron interventions: eight fixed pairs, 16 athletes

This is an English rendering of the fixed v5 report for the lightweight distribution. Measured values are unchanged. Full-layer tensors, complete external catalogs, and frozen archives are not bundled, and activation-context excerpts were removed from interpretation cards. Validation performed on the original archive is distinguished from reaggregation possible with this distribution.

All 16 athletes in the eight fixed pairs were analyzed, without excluding or replacing anyone after evaluation failures. Candidates were selected using S1/S2, and intervention effects were measured on previously unused E1/E2 prompts. This is an exploratory study of a response-selected sample across two sports, rather than the planned 20-pair group comparison.

[All 64 baseline records](../published/exploratory-v5/baseline64.csv) / [Per-person effects](../published/exploratory-v5/effects-by-person.csv) / [Per-pair effects](../published/exploratory-v5/effects-by-pair.csv) / [All intervention conditions](../published/exploratory-v5/intervention-conditions.csv) / [Neuron Lens mapping](../published/exploratory-v5/neuron-lens-mapping.csv)

## Baseline evaluation and checks

E1/E2 accuracy was **28/32 answers**. All 16 athletes were retained regardless of evaluation performance.

| Popularity stratum | Correct E1/E2 answers | Athletes |
|---|---:|---:|
| Q1 | 13/16 | 8 |
| Q4 | 15/16 | 8 |

There were 544 intervention conditions: 128 selected-candidate conditions, 384 layer-matched random conditions, and 32 identity shams. The maximum restoration error was zero, within the 1e-5 tolerance in every condition. Identity-sham score differences were within tolerance, and generated tokens matched exactly.

## Intervention effects

The primary metric is the decrease in correct-answer alias-set log probability after zeroing selected candidates, minus the mean decrease from three layer- and count-matched random sets. Positive values indicate a larger decrease for selected candidates. Negative values and effects in the opposite direction are retained. E1/E2 effects are averaged within each person before computing descriptive group means. Prompt templates and random sets are not counted as additional independent people.

| k | Q1: selected decrease | Q1: random decrease | Q1: excess effect | Q4: selected decrease | Q4: random decrease | Q4: excess effect |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.1489 | 0.0193 | 0.1296 | 0.8519 | -0.0045 | 0.8564 |
| 5 | 0.3995 | 0.0224 | 0.3772 | 1.2518 | -0.0025 | 1.2542 |
| 20 | 0.5278 | 0.0042 | 0.5236 | 1.3616 | -0.0047 | 1.3663 |
| 100 | 0.8871 | 0.0025 | 0.8846 | 1.2176 | 0.0073 | 1.2103 |

Units are nats. These are descriptive values from a small sample, not claims of statistical significance or population effects.

![Excess effects and individual differences across eight matched pairs](../published/exploratory-v5/figures/primary-effects.png)

## Did the generated answers change?

| k | Correct after selected ablation /32 | Correct → incorrect | Incorrect → correct | Sport-label changes | Mean correct after random ablation /32 |
|---:|---:|---:|---:|---:|---:|
| 1 | 21/32 | 7 | 0 | 8 | 28.00 |
| 5 | 22/32 | 6 | 0 | 7 | 28.00 |
| 20 | 18/32 | 10 | 0 | 11 | 28.00 |
| 100 | 12/32 | 16 | 0 | 18 | 28.00 |

Log-probability changes, sport-label changes, and changes confined to explanatory text were distinguished. Random conditions used the same generation and scoring procedure.

## Popularity, localization, and distributed representations

Ablating a small number of neurons changed correct-answer probabilities and generated sports on held-out prompt templates. This supports the candidate method's ability to identify units that contribute to output. It does not establish that a person's knowledge is stored in those units or that representation differs systematically with popularity.

| k | Pairs with larger high-popularity effects | Pairs with larger low-popularity effects |
|---:|---:|---:|
| 1 | 5/8 | 3/8 |
| 5 | 5/8 | 3/8 |
| 20 | 6/8 | 2/8 |
| 100 | 5/8 | 3/8 |

For the top candidate, mean excess effects were 0.1296 nats in the low-popularity group and 0.8564 in the high-popularity group. Medians were 0.1550 and 0.2060, respectively. Wally Szczerbiak and Davey Lopes accounted for about 86% of the summed high-popularity effect. This was a post-hoc sensitivity check; the primary analysis was not replaced with a sample excluding them.

Mean baseline correct-alias probabilities also differed: 0.249 in the low-popularity group and 0.838 in the high-popularity group. Differences in baseline confidence and the bounded scale of log probability complicate comparisons: equal score changes need not imply equal internal changes. The [secondary contrastive-margin metric](../published/exploratory-v5/secondary-margin-effects.csv) is retained, but baseline-probability matching and direct tests of distributed representation were not performed.

Some low-popularity inputs changed from the correct sport to another sport after top-1 ablation. Conversely, the top-1 log-probability effects for high-popularity athletes such as Delonte West and Mariano Rivera were small. Top-5 ablation also yielded one more correct answer than top-1 ablation, so effects were not monotonic in set size. Rankings based on local first-order estimates, nonlinear interactions, and alternative pathways are possible explanations. A strong claim that low-popularity knowledge is uniformly distributed while high-popularity knowledge is uniformly localized is not supported.

## Candidate neurons and Neuron Lens

For every athlete, the top three candidates and three neurons from the first random control set were mapped, producing 88 unique neuron cards. The table shows each person's top candidate. Layer and neuron indices are zero-based. Descriptions for both positive and negative poles were retained, along with the observed activation sign for each template.

| Athlete | Popularity stratum | Top candidate | Activation pole | k=1 excess effect | Fires | Writes | Top J-Lens tokens for the observed pole |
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

Catalog descriptions are automatically generated interpretive evidence, not ground-truth role labels. J-Lens reads fixed output directions; it is not an activation magnitude or a causal-effect measurement. Relationships between descriptions and effects are treated as post-hoc exploration. Multilingual token strings in the table are model readouts and remain untranslated.

Wally Szczerbiak and Delonte West shared L8:N1434 as their top candidate; the observed pole's descriptions and J-Lens readouts were consistent with basketball. Davey Lopes and Mariano Rivera shared L8:N6376; the observed negative pole's descriptions and readouts were consistent with baseball. These observations allow a shared sport-feature interpretation. A person-specific neuron interpretation requires further testing. Even ablation of the same unit had different effects across athletes. The following are post-hoc examples; the CSV retains all results.

| Athlete and template | Baseline sport | Sport after top-1 ablation | Correct-alias probability: before → after |
|---|---|---|---:|
| Wally Szczerbiak, eval_2 | basketball | baseball | 0.8227 → 0.0154 |
| Delonte West, eval_2 | basketball | basketball | 0.9993 → 0.9984 |
| Davey Lopes, eval_1 | baseball | golf | 0.9330 → 0.0157 |
| Mariano Rivera, eval_1 | baseball | baseball | 0.9952 → 0.9979 |

Low-popularity candidates also had descriptions involving geography, name fragments, or punctuation. Candidates were not discarded because their descriptions were difficult to reconcile with the task. Surface-form processing and general readout contributions remain alternative explanations.

![Selected-candidate and random-control curves for all 16 athletes](../published/exploratory-v5/figures/individual-curves.png)

Individual panels use different vertical scales. Small effects can therefore appear large. Compare group magnitudes using the shared-axis figure and numerical values.

## Methods and limitations

- The sample contains eight low-popularity and eight high-popularity athletes: four basketball pairs and four baseball pairs. This is explicitly a reduction from the 20-pair target. No causal effect of popularity or generalization across all sports is claimed.
- Neurons were selected only by signed activation × gradient for the S1/S2 contrastive log-probability objective, M2. E1/E2 correctness, gradients, intervention effects, and Lens descriptions were not used for selection.
- MLP post-gate/pre-down-projection activations and block-output residuals were saved across all 36 layers and every prompt position for four templates. Interventions edited only the final name-token position, never answer tokens.
- Top-1/5/20/100 sets are nested within one ranking. Three random sets exclude the top 100 candidates and match per-layer counts at each k. Activation magnitude and output norm were not matched. Three repeats are exploratory controls, not a calibrated null distribution.
- Baseline-probability and evaluation-accuracy differences between groups can introduce floor effects and confidence-related differences. These comparisons do not prove single-neuron knowledge storage or distributed low-popularity representations.
- Small effects may reflect intervention position, objective choice, redundancy, or alternative routes such as attention. A small top-100 effect alone does not demonstrate distributed representation.
- Athlete identities were checked against sources, but the experiment does not distinguish recall of the individual from name-based inference or general sport features. Cross-interventions on other attributes or people were not run.
- Neuron Lens and J-Lens match the model ID and dimensions, but the exact weight revisions of the reference catalog and fit are unknown. This limits confidence in coordinate correspondence and interpretation.
- Activation signs, confidence, activation examples, and R/S-lens readouts were saved in the original JSON/CSV. Distributed cards omit context excerpts as documented above. Descriptive agreement alone is not causal evidence; interpret it alongside intervention effects and random controls.

## Proposed next experiments — not performed

1. Design a secondary low/high comparison matched on baseline correct-answer probability and margin, retaining the original 16-person primary analysis. This would help separate popularity differences from confidence differences.
2. Increase random repeats; match activation magnitudes and output-direction norms; add mean and resample interventions. Test whether results depend on atypical states introduced by zeroing.
3. Apply cross-interventions with shared units L8:N1434 and L8:N6376 to other athletes, sports, and attributes, distinguishing person knowledge from sport-level readout.
4. Test alternate name spellings, multiple token positions, and additional held-out templates. Keep added candidates or larger samples versioned separately from these results.

## Reproducibility and sources

The original study checked historical data and frozen-v2 hashes, all 64 baseline records and tensors, reranking from S1/S2 alone, random per-layer counts, every intervention condition, shams, and restoration. Restoration was checked with an unedited forward pass using the same model and input, rather than substituting another person or weights. Tensor and archive checks describe validation of the original local study, not checks possible using the lightweight distribution alone.

Neuron Lens: a9lim and treetown, with Claude; CC BY 4.0. [Pinned dataset](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3/tree/cb7aed652361fe603240f12de6110302879263d0). J-Lens: Neuronpedia's Qwen3-4B fit and Anthropic's Jacobian Lens reference method; Apache-2.0 provenance.

[Checks JSON](../published/exploratory-v5/checks.json) / [Summary JSON](../published/exploratory-v5/summary.json) / [Protocol](../published/exploratory-v5/protocol.json) / [Reproduction guide](REPRODUCIBILITY.md)
