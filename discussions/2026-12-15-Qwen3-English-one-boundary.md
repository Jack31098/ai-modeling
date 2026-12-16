# Qwen3 English one-boundary experiment

**Frozen Base inference completed.** The locally supplied [Qwen3-0.6B-Base checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) resolved the earlier missing-file blocker. Its 1,192,135,096 bytes and SHA-256 matched the pinned manifest. The [trained trace](../experiments/qwen_fold/results/qwen3-english-b14-20261215.json) contains every measurement below. The earlier [random-weight trace](../experiments/qwen_fold/results/qwen3-english-b14-20261215-structure-only.json) is retained solely for layout regression tests. See [inputs, hashes and commands](../experiments/qwen_fold/README.md).

Across 64 held-out targets, uniform mean pooling had the smallest average discrepancy from the teacher among the reductions. At the same row budget, rule mean retained both directions of five of the six qualified contrastive pairs, uniform mean four. The tiny denominators and concentrated errors leave the choice of segmenter open.

## Question and choice

The [previous attribution check](2026-12-15-四合一解码时序与缓存归因.md) exposed damage from merging attention history on H-Net. Qwen3 uses native subword tokens. This first English experiment tests the mechanics of making **one** reduction between complete pretrained decoder layers. A midpoint after zero-based layer 13 retains contextual features and leaves exactly half of the 28 layers available for reducing cache usage. This was a design choice without a layer sweep.

Native lower layers 0–13 process the whole prefix. Before projecting Q/K/V at layer 14, the selected hidden rows become a shorter residual stream. Every upper layer 14–27 runs on that shorter sequence. The last accepted token remains a real dense query. The same final normalization and tied language-model head produce its next-token prediction. No pre-seam logits are replaced. Each new suffix token keeps its original position. No FFN compensation, ordered head or previous checkpoint adapter is used.

The controls at the same rule boundaries are last state, arithmetic mean, and normalized weights proportional to 1 through group length. Last-state selection preserves one causal contextual vector. The mean treats all members equally. Linear recency weighting distinguishes a middle swap for unequal middle vectors but cannot recover arbitrary order. An equal-row uniform partition with mean pooling controls boundary placement, subject to its different span-length distribution. The optional +ln(size) arm changes only the mean arm's historical attention bias on folded columns. The correction would be exact for the mass of identical scores, which is unlikely for real keys. Singletons, new columns and the row's self-column get no bonus.

There is also a separate late K/V control. It pays for dense upper prefill, advances each rotary key to the last source position by its phase difference, then averages keys and values per group. It preserves the original dense first prediction and only changes subsequent attention. A CPU algebra check compared the shared-frame keys with rotating a pre-rotation mean directly. No literal average of mismatched rotary phases was added.

## Prefix policy and counterexample

Adapt the [earlier pending/commit policy](../training/word_boundary_v0_2/README.md) at whole native token boundaries. English continuation pieces may join the preceding word. Digit runs may absorb one known unit. Punctuation and unsupported fragments pass through intact. Cap spans at four tokens. No implicit EOF flush occurs at the cut. Word and number boundaries revealed by the next token get the previous token's rotary anchor and the later token's decision time. Release order is monotone. Only predictions at or beyond the accepted seam are exposed. A budget-matched fixed partition is computed only after observing the prefix. It is a snapshot control, not a previously knowable streaming budget.

With the same accepted prefix ending in `12`, the digits at indices 9 and 10 stayed separate. The punctuation branch closed the number at anchor 10 with decision index 11. The unit branch closed `12 kg` at anchor 11 with decision index 11. While that unit itself is the last query it remains protected. The following punctuation permits storing the complete number and unit together. The segmentation check compares plans at these cuts. Separately, the logit test resumes one frozen prefix cache from before the digits and feeds the two digits and either ` kg` or `.` under a causal mask. Across all four rule-based hidden-state arms the common queries had zero maximum logit difference. After consuming the differing token the maximum differences ranged from 19.319 to 20.126. This checks the sampled continuation and planning logic. It does not validate an online cache that recompacts at every step.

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

After appending the 15 teacher-forced IDs per window the all-layer totals were 189,923,328 and 181,436,416 bytes. The suffix queries use native positions 192–206 and the last prediction targets position 207. All suffix positions remain dense. The first prediction uses the real query at 191.

## Held-out next-token quality

Each cell is a mean over the same four windows. KL uses the dense teacher as the first argument. NLL uses the actual native target ID. Both are in nats per token. The last two columns omit each window's first prediction so the late K/V diagnostic receives no credit for reusing that dense prediction.

| Arm | KL, 64 | NLL, 64 | ΔNLL vs dense | KL, last 60 | NLL, last 60 |
|---|---:|---:|---:|---:|---:|
| Dense | 0 | 2.29197 | 0 | 0 | 2.39327 |
| Rule last | 0.27663 | 2.61945 | +0.32748 | 0.29366 | 2.74286 |
| Rule mean | 0.07390 | 2.35141 | +0.05944 | 0.07868 | 2.45799 |
| Rule recency | 0.09871 | 2.34128 | +0.04932 | 0.10482 | 2.44709 |
| Uniform mean | 0.01349 | 2.33715 | +0.04519 | 0.01237 | 2.43227 |
| Rule mean + ln(size) | 0.07591 | 2.35429 | +0.06232 | 0.08068 | 2.45892 |
| Late aligned K/V, dense prefill | 0.30965 | 2.61137 | +0.31941 | 0.33029 | 2.73397 |

| Paired window | Rule mean KL | Uniform mean KL | Rule mean ΔNLL | Uniform mean ΔNLL |
|---|---:|---:|---:|---:|
| Gutenberg 0 | 0.00298 | 0.02951 | −0.01862 | +0.11501 |
| Gutenberg 8 | 0.26265 | 0.00371 | +0.33325 | +0.01559 |
| Wiki 0 | 0.02586 | 0.01120 | −0.10064 | −0.00853 |
| Wiki 1 | 0.00412 | 0.00956 | +0.02377 | +0.05868 |

The mean KL comparison splits two wins apiece. Gutenberg 8 accounts for 88.9% of total rule-mean KL. Inspection of the accepted IDs shows four mentions of the name `Mina` at 2–3, 20–21, 62–63 and 75–76. The rules merge all four. The budget control leaves each of those eight IDs separate. The name recurs in the suffix. This is a candidate explanation only. No token-level loss attribution or selective ablation was run. Wiki 0 contributes 95.9% of rule-last KL and 89.0% of recency KL. It includes a four-token merge starting at position zero and five four-digit years. The uniform partition leaves position zero intact. These interventions differ in several ways.

## Teacher-qualified counterfactuals

These independent synthetic English probes are separate from the corpus windows. Each prompt pair swaps the evidence. Both directions must favor the correct next ID over the foil under the dense model for inclusion. The scores count pairs that still pass in both directions after folding. The test compares only the first differing native ID, without scoring a full name or quantity. All 24 prompts had at least two genuine merged spans. Late K/V has no independent first prediction.

| Task | Dense qualified / proposed | Rule last | Rule mean | Rule recency | Uniform mean | Rule mean + ln(size) |
|---|---:|---:|---:|---:|---:|---:|
| First position | 3/3 | 0/3 | 3/3 | 2/3 | 3/3 | 3/3 |
| Repeated entity | 1/3 | 0/1 | 0/1 | 0/1 | 1/1 | 0/1 |
| Number with unit | 0/3 | — | — | — | — | — |
| Relative order | 2/3 | 0/2 | 2/2 | 1/2 | 0/2 | 2/2 |
| Total | 6/12 | 0/6 | 5/6 | 3/6 | 4/6 | 5/6 |

## Interpretation and limits

I would keep arithmetic mean as the cheap starting point for these rules. It had lower KL and more preserved pairs than the two other rule poolers, although recency had slightly better NLL. The historical mass correction did not improve aggregate KL or NLL. The late K/V arm changes both the origin of the cached states and where pooling occurs. It cannot isolate a pure RoPE effect. Two order pairs cannot establish general order preservation, and there is no qualified numeric comparison. A useful future diagnostic would hold the group length distribution and initial position policy fixed while changing boundary placement. This smoke stopped before that intervention.

One offline trained run on the Radeon 8060S took 9.719 s from model construction through final GPU synchronization, excluding file verification, tokenization and report writing. Peak PyTorch tensor allocation was 2,691,879,936 bytes across all arms. Lower-layer work was shared. The paired scores use teacher forcing with a single frozen prefill plan. There is no per-arm timing, rolling compaction, training, or measured generation speedup. The original command subsequently verified the saved trace. Six regression tests passed, including an offline audit of the trained margins and physical row counts.
