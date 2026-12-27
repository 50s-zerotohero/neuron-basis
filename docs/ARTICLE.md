# Can We Read LLM Neurons? Testing Ideas from Neuron Basis Research

This is an English rendering of the research article. The outdated Japanese Zenn draft is kept locally and is not distributed in this repository. The original Japanese illustrations are retained, with English captions below. The [existing PDF](../exports/neuron-basis-recall.pdf) is in Japanese.

Ask an LLM, "What sport does this athlete play?" and it may answer, "Baseball."

What happens inside the model before that answer appears? Could we find a component related to baseball, temporarily turn it off, and change the answer?

Individual neurons have long been considered difficult to interpret. Recent work is revisiting them by asking **not only what makes a neuron activate, but also what it adds to the computation**.

One example is Anthropic's [Returning to the neuron basis for interpretability, part 1](https://alignment.anthropic.com/2026/neuron-basis-theory/).

Inspired by that work, I investigated athlete-to-sport recall in a local Qwen3-4B model. This article explains why neuron-level analysis is being revisited and what I could test directly. This is a small investigation of some of the ideas using a different model and sample, not a reproduction of every experiment in the original research.

**The main result: turning off just one candidate per athlete, selected by its estimated contribution to the answer, reduced correct responses from 28/32 to 21/32. Random controls stayed at 28/32. Even athletes sharing the same "baseball-related" candidate depended on it to different degrees.** The rest of the article explains how these components were interpreted and tested.

## Why were individual neurons difficult to interpret?

A neuron here is a small computational unit in a neural network, not a biological brain cell. This article focuses on neurons inside MLP blocks.

If a neuron activated only during baseball discussions, calling it baseball-related would seem reasonable.

But the same neuron can activate for several apparently unrelated topics. This is the problem of **polysemanticity**. A model may also represent many features using overlapping directions in a limited number of dimensions, a phenomenon called **superposition**. [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html) investigates conditions that produce such representations in small models.

Simply finding a neuron that "lights up" and giving it a name is therefore insufficient to explain the mechanism.

Researchers have also developed other ways to examine internal representations:

| Method | What it does | Example question |
|---|---|---|
| Probe | Trains a small model to read information from intermediate activations | Can an athlete's sport be decoded from this layer? |
| Sparse autoencoder, or SAE | Represents activations using many features, with only a few active at a time | Are there interpretable features spanning multiple original neurons? |

These are useful tools for understanding LLMs. However, decoding information and explaining how the original model uses it to produce an answer are different questions. SAE features can also be intervened on, and these methods can complement analysis of original neurons.

For background, see [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644) and [Towards Monosemanticity](https://www.anthropic.com/research/towards-monosemanticity-decomposing-language-models-with-dictionary-learning). This is not a sequence in which each method appeared and replaced its predecessor.

## Reading intermediate representations with a lens

Internal states are large arrays of numbers. Looking at the numbers alone does not tell us what they represent.

A lens maps these numerical states to something we can inspect, such as words.

For example, a model might ultimately answer only "8," while an intermediate representation contains information related to spiders. The idea is that knowledge about a spider's eight legs may be present during computation even when the word "spider" is absent from the final answer.

Anthropic's [Verbalizable Representations Form a Global Workspace in Language Models](https://transformer-circuits.pub/2026/workspace/) studies J-Lens readouts and interventions on intermediate representations, including questions about spider legs.

J-Lens approximates which tokens an internal direction tends to promote through subsequent layers. A readout containing "basketball" and "NBA" suggests a possible basketball-related direction.

This gives us **a way to inspect information that does not appear in the answer**. It is an approximation with limited coverage, rather than a complete transcript of a model's thoughts.

A lens can examine the direction written by one neuron as well as a layer's overall state.

## The residual stream as a shared working note

Before asking what a neuron writes, consider where it writes.

Attention and MLP blocks read and update an internal state called the **residual stream**. A useful analogy is a shared working note at each token position. The actual state is a numerical vector, not a written document.

![Conceptual illustration of moon-related features being added to or updated in a shared working note](../images/neuron-basis-recall/residual-workspace-v2.png)
*Figure 1. A conceptual analogy for the residual stream. The Japanese feature labels correspond to "moon," "style/format," "night," "crescent moon," and "space." The moon → night → crescent moon → space sequence is an illustrative association, not a measured processing order or layer assignment in the athlete–sport experiment.*

The boxes represent features related to concepts such as the moon or writing style. As processing proceeds, relevant cues may be added and the strengths of existing information may change.

The style/format box disappears partway through the illustration to suggest changes in which information is emphasized. It is not evidence of complete deletion or a claim that words occupy separate boxes.

The working-note analogy also does not imply that the model implements human working memory.

Who updates this note? Roughly, attention gathers information from the current and earlier positions, while an MLP adds or changes features according to the context at that position.

Attention heads transform internal representations, weight them, and combine them. They do not directly add token strings or their dictionary meanings, and one head need not correspond to one concept.

Attention and MLP updates repeat across layers. Final normalization and the LM head then convert the resulting representation into predictions for the next token. The LM head is distinct from an attention head. For background on the architecture, see [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

Within this picture, what does a single MLP neuron write?

## Separate what activates a neuron from what it writes

Two questions help clarify a neuron's role:

- In what contexts does it activate?
- When it activates, what does it add to the subsequent computation?

Looking only at the first question can make a neuron seem uninterpretable when it responds to unrelated topics. Yet it may contribute something shared across those contexts.

The following diagram shows a SwiGLU-style MLP, as used in Qwen3.

![SwiGLU structure: elementwise gate/up multiplication determines activations, which down projection writes to the residual stream](../images/neuron-basis-recall/swiglu-jlens-v2.png)
*Figure 2. A structural diagram of a SwiGLU MLP. Elementwise multiplication of gate and up components determines each neuron's activation. One column of the down-projection matrix corresponds to one neuron's output vector. The dashed J-Lens connection is an analysis tool, not part of the model's computation. Details such as normalization are omitted.*

The key point is simple: the input determines how strongly a neuron acts, and this value controls its contribution to the shared state.

Figure 2 depicts the whole MLP. Down projection is a matrix combining contributions from many neurons. Focusing on one column, a single neuron's contribution has the form

$$
\text{Neuron contribution} = a(x)\,\mathbf{w}
$$

Here, $a(x)$ describes how strongly the neuron acts in the current context, and $\mathbf{w}$ is its output direction.

Think of a vector as an arrow with a direction and a length. Depending on the input, the same arrow can be stretched, shortened, or reversed.

**The fixed quantity is the output vector $\mathbf{w}$, not the output value itself.** Strength depends on the input, and a negative $a(x)$ reverses the contribution. See [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) for the SwiGLU structure.

![Conceptual illustration: different contexts scale or reverse the same fixed output vector](../images/neuron-basis-recall/fixed-output-direction.png)
*Figure 3. A conceptual view of one neuron from Figure 2. Its activation scales or reverses the same output vector. The coefficients 2, 0.5, and −1 and the two-dimensional arrows are illustrative, not measured neuron values from this experiment.*

This structure lets us investigate what a neuron writes, rather than only collecting texts that activate it. Its actual effect still depends on the surrounding state and subsequent computation. A fixed vector is not a device that always produces one fixed word.

The Neuron Basis research uses both activation contexts and output directions to form hypotheses, then tests them by ablating neurons or adding output directions. The point is that output analysis can make some neurons more interpretable, not that all polysemanticity has been solved.

## What does Anthropic's "over 90%" result mean?

Even with a fixed output vector, later layers might interpret its contribution differently. The original research therefore asked: **if a neuron's output direction promotes a target token, does adding that direction at another layer still promote the token?**

Consider a hypothetical baseball-related neuron. This is an illustration for this article, not an identification of a particular neuron in the original paper.

Take the direction it writes and add it at a different layer. If adding it earlier or somewhat later still promotes `baseball`, that strengthens the interpretation of this direction as contributing baseball-related information.

If the effect instead changed arbitrarily from baseball to weather depending on the layer, assigning a stable role would be harder.

The experiment transfers **only the output direction**, not the entire neuron and its input-dependent activation mechanism.

For indirect effects that act through subsequent processing, the target-token output score exceeded that of a same-magnitude random direction in **90.4–97.5% of selected concept–layer pairs**.

| Model | Selected concepts | Concept–layer pairs outperforming random controls |
|---|---:|---:|
| Llama-3.1-8B-Instruct | 1,254 | 97.5% |
| Qwen3-8B | 141 | 91.4% |
| Qwen3-14B | 926 | 93.3% |
| OLMo-3-32B | 147 | 90.4% |

Source: [Neuron Basis research, Finding 2 and Appendix C.2, Table C1](https://alignment.anthropic.com/2026/neuron-basis-theory/). These indirect-effect results exclude the final 10% of layers. Directions were first selected for reliably promoting their target token at the original layer. The percentages are not the fraction of all neurons whose meaning was explained, nor the fraction of cases in which the target token was necessarily generated.

The result supports the idea that **selected neuron output directions often retain a concept-related effect when moved across layers**. It adds intervention evidence to the architectural fact that an output vector is fixed.

This is why it encourages neuron-level analysis: **we can form testable hypotheses about what a component adds, alongside hypotheses about what activates it.** That gives us a practical way to investigate a complex computation in terms of its original components. Cross-layer results do not guarantee identical meaning in every possible input context.

The original work also reports that, in a random sample of eligible signed mid-layer neuron directions with measurable output effects, roughly 1% or fewer added two unrelated concepts in a single activation. This further motivates separating what activates a neuron from what it writes. See [Finding 1 and Appendix B](https://alignment.anthropic.com/2026/neuron-basis-theory/).

My local experiment did not repeat the layer-transfer experiment or the polysemanticity-frequency survey. It used those findings as motivation to read neuron directions and test their contributions to particular answers.

## Returning to the model's original components

Anthropic's December 2026 [Interpretability team priorities update](https://transformer-circuits.pub/2026/priorities-update/index.html) describes a focus on original model components, including neurons and attention heads, when investigating specific behaviors.

Working with original components allows hypotheses to be tested by direct interventions on the original model. The update also discusses studying the original computation without depending on what a replacement model captures. This is a change in research emphasis, not a wholesale rejection of SAEs.

[Neuron Lens](https://neuron-lens.com/) provides descriptions, readouts, and activation evidence for individual neurons. J-Lens, the readout method, is distinct from Neuron Lens, the tool and catalog.

Instead of treating a candidate as just an index, we can form a hypothesis such as "this component may write a baseball-related direction."

That leads to a concrete question:

**Does this component actually contribute when the model answers "baseball" for this athlete?**

Anthropic's layer-transfer experiment asks whether a direction promotes the same concept at other layers. My experiment asks whether stopping a component's contribution at a particular name position affects the answer about that person's sport.

If the component strongly supports a baseball answer, ablating it should make `baseball` less likely. If other components provide enough support, the answer may remain unchanged. I tested this in Qwen3-4B.

## The local experiment: what I wanted to test

The preceding figures explain architecture and concepts; the "over 90%" figures are Anthropic's results. From here, the article describes **what changed when I directly manipulated neurons in the local model**.

| Earlier explanation or published finding | Scope of this experiment |
|---|---|
| Figure 1: shared-note analogy using moon-related features | Activations and answer effects during athlete-to-sport recall |
| Figure 2: SwiGLU structure and J-Lens readout target | Candidate selection, comparison with descriptions, and zero ablation |
| Figure 3: activation scales or reverses a fixed output arrow | Answers and correct-alias probabilities before and after zeroing |
| Anthropic: transferred directions outperform controls in over 90% of selected concept–layer pairs | Not repeated here; this experiment ablated candidates at name-token positions |

The task was simple:

```text
Athlete name → Primary sport
```

I asked Qwen3-4B about athletes' sports and looked for MLP neurons likely to contribute to the answer.

After developing the method with 10 athletes, I evaluated a separate 100-person cohort selected before inspecting answers. There were too few reliably correct low-popularity examples, so I retained the original cohort and screened supplemental samples separately. The final intervention study used 16 basketball and baseball athletes. They were selected for correct screening answers and are treated as a separate exploratory sample, not combined with the original cohort's accuracy.

The procedure was:

1. Prepare two selection prompts for each athlete.
2. Search all 36 MLP layers for candidates estimated to promote the correct sport over competing sports.
3. Temporarily ablate candidates using two other, held-out prompts.
4. Compare with ablation of the same number of random neurons from the same layers.

An estimated contribution is not a guarantee of a large intervention effect, so the last step matters. Candidates were selected per athlete and zeroed only at the final token of the person's name. Model weights were not changed, and the model was not retrained.

Candidate ranking used estimated contributions to the contrastive sport score. Lens descriptions were consulted afterward. Candidates were not reselected for readable descriptions or based on evaluation answers.

The three random control sets matched **the number of neurons per layer and the intervention position within the name**. If a candidate set contained two neurons from one layer and three from another, a random set contained the same counts from those layers. Controls excluded that athlete's top 100 candidates. Activation magnitude was not matched.

Scoring allowed equivalent answer forms, such as `hockey` and `ice hockey`, so a wording change alone would not be mistaken for loss of knowledge.

## Turning off candidates changed answers

Without intervention, 28 of the 32 responses were correct: 16 athletes, each with two evaluation prompts.

| Condition | Correct answers |
|---|---:|
| Baseline | 28/32 |
| Ablate each athlete's top 1 candidate | 21/32 |
| Top 5 | 22/32 |
| Top 20 | 18/32 |
| Top 100 | 12/32 |
| Layer- and count-matched random ablation | 28/32 at every k for all three sets |

These are 32 answers from 16 people, not 32 independent people. Baseline failures were retained without replacing athletes.

Ablating just one selected candidate changed seven correct answers into incorrect ones. The matched random controls did not show this accuracy decrease. This is evidence that the ranking identified components contributing to the answers.

More ablated candidates did not simply mean fewer correct answers. Moving from top-1 to top-5 restored both Lopes answers but made one Cabrera answer incorrect, changing the total from 21 to 22.

The ranking is a local estimate computed on different prompts, not a complete prediction of simultaneous multi-neuron interventions. Interactions in subsequent processing or alternative routes are possible explanations, but this experiment did not identify which mechanism caused the reversal.

A post-hoc review of saved top-100 outputs found that all 20 incorrect responses, including the 16 that had been correct at baseline, began with another sport. For example, Zimmerman changed from `basketball` to `baseball`, and one Schmitz answer changed from `baseball` to `golf`. This inspection did not change the scoring.

Some continuations later contradicted the initial sport or drifted into another question. Generations were limited to 12 new tokens, so these observations do not establish preserved general language-generation quality. Reduced accuracy is not, by itself, evidence that knowledge was erased.

## Athletes can share a baseball-related component but depend on it differently

Neuron Lens and J-Lens readouts suggested sport-related interpretations for some candidates. Evidence was saved for 88 unique candidate and random-control neurons.

For Davey Lopes and Mariano Rivera, the same neuron, `L8:N6376`, ranked first. Descriptions and readouts for the actually observed activation sign were consistent with baseball and MLB. Layer indices are zero-based.

Yet ablating that neuron produced different outcomes:

| Athlete | Baseline answer on one evaluation prompt | After ablating the shared top candidate |
|---|---|---|
| Davey Lopes | baseball | golf |
| Mariano Rivera | baseball | baseball |

On this prompt, Lopes's correct-alias probability fell from about 93.3% to about 1.6%. Rivera's changed from about 99.5% to about 99.8%, and the answer remained baseball.

Sharing a component does not imply depending on it equally.

This is the connection to Anthropic's results: output-direction meaning motivates a hypothesis that a component is baseball-related, and intervention tests its role in a particular answer. Here, the intervention affected Lopes's answer while Rivera's answer was maintained. **Interpreting meaning becomes a starting point for testing a component's actual contribution.**

Rivera may have other supporting routes, but this study did not trace them. These two cases were also chosen as explanatory examples after inspecting the results. Candidates with descriptions unrelated to the sport, and candidates with small intervention effects, remain in the records.

Neuron Lens descriptions are automatically generated role hypotheses. Descriptions alone do not identify a storage location for baseball knowledge; they need to be read alongside interventions.

## Which ideas from prior work did this confirm?

The following observations were consistent with ideas from earlier research:

| Prior idea or finding | What this experiment observed |
|---|---|
| [Knowledge Neurons](https://arxiv.org/abs/2104.08696): identify fact-related neurons and change the expression of facts by manipulating them | Candidate interventions changed sport answers in a different model using a different selection method |
| [Neuron Basis research](https://alignment.anthropic.com/2026/neuron-basis-theory/): output-direction analysis can help interpret fact-related neurons | Some sport-related readouts were consistent with intervention effects |
| [Activation Patching methodology](https://arxiv.org/abs/2309.16042): localization depends on metrics and intervention methods | In the pilots, changing alias handling and candidate extraction changed candidates and measured effects |

These are related observations, not a reproduction of every protocol or quantitative claim in those papers.

The study did not establish that knowledge about famous people is concentrated in fewer neurons while knowledge about less famous people is distributed. The high-popularity group had larger mean effects, but some effects were dominated by a few athletes, and some pairs showed the opposite pattern.

An answer changing after ablation also does not show that all relevant knowledge is stored in the ablated unit. The intervention might affect recognizing a person, retrieving a sport, or producing the answer word. These possibilities require further separation. This small sample and three random control sets do not support claims of statistical significance or universality.

## Why is neuron-level analysis useful?

The interesting step was moving beyond reading plausible words from internal numbers.

**We can propose a role, manipulate an original component of the model, and test what happens to an answer.**

A hypothesis that a component is baseball-related leads to a prediction about ablating it. Sometimes that prediction holds. Another athlete using the same component may retain the answer. That difference becomes the next research question.

This is not a complete explanation of an LLM. It is a concrete way to investigate mechanisms by testing components that can actually change an answer.

### Experiment, figures, and interpretation sources

All local results in this article come from the fixed research release; no additional experiments were run for the article or its English translation. The model was Qwen3-4B at revision `1cfa9a7208912126459214e8b04321603b3df60c`. The final intervention sample contained 16 athletes across two sports.

Figures 1 and 2 were adapted from previously prepared project diagrams. Figures 1 and 3 are conceptual illustrations, and Figure 2 is an architectural schematic. None is a measured circuit diagram or activation plot. Their original Japanese labels are retained.

Neuron Lens descriptions and readouts came from the [pinned catalog](https://huggingface.co/datasets/stdlogits/neuron-lens-qwen3/tree/cb7aed652361fe603240f12de6110302879263d0), by a9lim and treetown, with Claude, under CC BY 4.0. J-Lens used [Neuronpedia's Qwen3-4B fit](https://huggingface.co/neuronpedia/jacobian-lens/tree/725c0b375bb3b5a8b3a2883744c59ab34bd7145a/qwen3-4b/jlens/Salesforce-wikitext). Exact model weight revisions for the catalog and fit are unknown; correspondence was checked only at the model-ID and dimension level.

For code and records, see the [README](../README.md), [detailed results](RESULTS.md), [reproduction guide](REPRODUCIBILITY.md), and [candidate mapping table](../published/exploratory-v5/neuron-lens-mapping.csv).

### Glossary

| Term | Meaning in this article |
|---|---|
| MLP | A block that updates internal features according to the context at each position |
| SwiGLU | The MLP structure used here, with context-dependent activations and fixed output directions |
| Residual stream | The numerical state read and updated across layers at each position |
| J-Lens | A method approximating which tokens an internal direction promotes |
| Neuron Lens | A tool and catalog of neuron descriptions, readouts, and activation examples |
| Intervention / zero ablation | Temporarily setting selected neuron activations at a specific position to zero and measuring the effect |
