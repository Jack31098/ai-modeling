# Qwen3 English one-boundary experiment

**Implementation evidence only.** The trained Qwen3-0.6B-Base weight file was absent. The browser blocked the weight link and the download authorization gate reported declined permission. The offline trained-model command stopped at its checkpoint check. The [structural test](../experiments/qwen_fold/results/qwen3-english-b14-20261215-structure-only.json) ran with a deterministic, randomly initialized full Qwen3 architecture, seed 120615, and both verified native tokenizer files. There is no trained semantic result, teacher-qualified denominator or generation speed measurement.

## Question and choice

The [previous attribution check](2026-12-15-四合一解码时序与缓存归因.md) exposed damage from merging attention history on H-Net. Qwen3 uses native subword tokens. This first English experiment tests the mechanics of making **one** reduction between complete pretrained decoder layers. A midpoint after zero-based layer 13 retains contextual features and leaves exactly half of the 28 layers available for reducing cache usage. This was a design choice without a layer sweep.

Native lower layers 0–13 process the whole prefix. Before projecting Q/K/V at layer 14, the selected hidden rows become a shorter residual stream. Every upper layer 14–27 runs on that shorter sequence. The last accepted token remains a real dense query. The same final normalization and tied language-model head produce its next-token prediction. No pre-seam logits are replaced. Each new suffix token keeps its original position. No FFN compensation, ordered head or previous checkpoint adapter is used.

The controls at the same rule boundaries are last state, arithmetic mean, and normalized weights proportional to 1 through group length. Last-state selection preserves one causal contextual vector. The mean treats all members equally. Linear recency weighting distinguishes a middle swap for unequal middle vectors but cannot recover arbitrary order. An equal-row uniform partition with mean pooling controls boundary placement, subject to its different span-length distribution. The optional +ln(size) arm changes only the mean arm's historical attention bias on folded columns. The correction would be exact for the mass of identical scores, which is unlikely for real keys. Singletons, new columns and the row's self-column get no bonus.

There is also a separate late K/V control. It pays for dense upper prefill, advances each rotary key to the last source position by its phase difference, then averages keys and values per group. It preserves the original dense first prediction and only changes subsequent attention. A CPU algebra check compared the shared-frame keys with rotating a pre-rotation mean directly. No literal average of mismatched rotary phases was added.

## Prefix policy and counterexample

Adapt the [earlier pending/commit policy](../training/word_boundary_v0_2/README.md) at whole native token boundaries. English continuation pieces may join the preceding word. Digit runs may absorb one known unit. Punctuation and unsupported fragments pass through intact. Cap spans at four tokens. No implicit EOF flush occurs at the cut. Word and number boundaries revealed by the next token get the previous token's rotary anchor and the later token's decision time. Release order is monotone. Only predictions at or beyond the accepted seam are exposed. A budget-matched fixed partition is computed only after observing the prefix. It is a snapshot control, not a previously knowable streaming budget.

With the same accepted prefix ending in `12`, the digits at indices 9 and 10 stayed separate. The punctuation branch closed the number at anchor 10 with decision index 11. The unit branch closed `12 kg` at anchor 11 with decision index 11. While that unit itself is the last query it remains protected. The following punctuation permits storing the complete number and unit together. Across all four rule-based hidden-state arms, scores predicting the differing token had zero maximum difference. Scores after consuming that token differed by at least 0.904 in maximum absolute logit difference in this fixture. This validates a causal path for this test, without measuring factual accuracy.

## Recorded evidence

The parity check preceded the interventions. Against native Transformers Qwen3 at 33 accepted IDs plus seven continuation IDs, maximum absolute discrepancies were zero for prefix logits, continuation logits and all 28 layers' K/V in both segments. This comparison uses the same test weights on both sides. The source windows were the previous two held-out books and two English Wikipedia articles. Their byte hashes were checked before native tokenization. Each supplied a prefix of 192 IDs followed by 16 target IDs.

| Window | Upper prefix rows | Example group, inclusive | Anchor | Reveal | First suffix physical slot | First suffix RoPE |
|---|---:|---|---:|---:|---:|---:|
| Gutenberg 0 | 183 | 6–7 | 7 | 8 | 183 | 192 |
| Gutenberg 8 | 176 | 2–3 | 3 | 4 | 176 | 192 |
| Wiki 0 | 159 | 0–3 | 3 | 3 | 159 | 192 |
| Wiki 1 | 176 | 7–8 | 8 | 9 | 176 | 192 |

The four prefixes had 34 merged pairs, five triples and ten quadruples. Among these 49 spans, 39 were recognized one token after their anchor and ten at their anchor. The average anchor-to-decision lag was 0.796 native arrivals. The last-query guard is a separate restriction. The equal-budget uniform control retained the same tail and 694 rows, with 74 pairs and 620 singletons. It cannot control both span length and placement independently.

| FP32 cache over the four prefix snapshots | Dense bytes | Folded bytes | Saved |
|---|---:|---:|---:|
| Lower 14 layers | 88,080,384 | 88,080,384 | 0% |
| Upper 14 layers | 88,080,384 | 79,593,472 | 9.64% |
| All 28 layers | 176,160,768 | 167,673,856 | 4.82% |

K and V storage sizes and distinct backing addresses were checked for every layer. Each native position costs 8,192 bytes per layer in FP32, from eight KV heads of width 128. After 15 new positions per window the original cached columns were unchanged. The hidden-state interventions projected 694 prefix rows per upper layer, while the late K/V control projected 768 before retaining 694. These are sums over sequential windows. Model weights, activation workspace, pooling matrices and metadata are outside these KV counts. Gate-free rule segmentation alone produced modest savings on this sample. The unoptimized prototype uses a dense temporary pooling matrix.

## Limits

All five regression tests passed, including real merged spans in both members of all 12 planned English counterfactual pairs. Zero pairs were evaluated for semantic quality, so no teacher qualification rate or method ranking follows. The trained run still requires the [verified base checkpoint and execution instructions](../experiments/qwen_fold/README.md). The structural smoke used the same native Qwen3 class with synthetic parameters and took 18.52 seconds including initialization. There was no training, other model inference, language-quality extrapolation or rolling generation benchmark.
