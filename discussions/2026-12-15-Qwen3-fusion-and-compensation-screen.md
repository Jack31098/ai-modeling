# Qwen3 B14 English fusion and compensation screen

**Decision for local work, 15 December 2026.** Keep equal-budget uniform mean as the reference for average suffix quality. Keep rule mean as the zero-residual control and the test bed for a small correction. There is no established semantic winner. The positive signed moment is a useful feature to test, with insufficient evidence to select a fixed weighting policy. The one trainable priority is a near-zero gated residual at closure. All learned options below are proposals.

[Measured trace](../experiments/qwen_fold/results/qwen3-b14-fusion-screen-20261215.json) · [Entry point and reproduction](../experiments/qwen_fold/README.md) · [Prior smoke](2026-12-15-Qwen3-English-one-boundary.md)

## Scope and method

Run `qwen3-b14-fusion-screen-20261215` used the verified frozen Qwen3-0.6B-Base revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, native tokenizer, normalization and tied head, eager FP32, Windows Radeon 8060S. One seam follows layer 13, using zero-based indices. Layers 0–13 process every original ID. The shorter hidden sequence enters layer 14 before Q/K/V projection, and all layers 14–27 process the compact history. Only the real last query and subsequent native suffix queries produce scored logits. No decoder changes, new weights, training, downloads or H-Net comparison.

The fixed test slice uses Gutenberg test indices 0, 4, …, 44 (two windows per held-out book, six books) and English Wiki indices 0–11 (12 held-out articles). These include the four original windows. Their old dense, rule and uniform scores matched within 1e−5. The previous trace lacks per-token logits needed for paired KL and timing. A single expanded run shared lower work across arms and scored 24 × 16 = 384 actual suffix targets after 192 IDs, teacher forced. Test windows and probes informed this screen and are no longer pristine model-selection holdouts.

A rule span has at most four accepted English subword IDs. The original rule, both signed variants and the zero-gain control share every span, anchor, tail and release time. For a group of length m, let μ be its mean and let s be the sum of hᵢ weighted by (2i + 1 − m) / Σⱼ|2j + 1 − m| for zero-based i. Set s = 0 for a singleton. One row is μ + αs. α = 0 reproduces the old rule matrix exactly. α = ±1/8 tests direction with the same absolute coefficient change. A two-token group uses (7/16, 9/16) or its reversal. Coefficients fold into the same pooling multiply. No moment survives the seam. Sign reversal tests directional weighting, which can also act as a recency bias. It does not identify abstract order encoding.

The fixed control divides the closed prefix as evenly as possible into the rule budget, preserving the identical dense tail. It is a seam-time budget match. The rule has 208 pairs, 68 triples and 71 quadruples. The uniform plan has 557 pairs and no longer merges. Thus a boundary comparison also changes the distribution of widths. Among rule merges, 276 close one arrival after the anchor and 71 close on the anchor. The latest query stays unmerged even if its span could close.

## Fusion shortlist and measured quality

KL is dense teacher to student. NLL scores the true native ID. Units are nats per target. The final columns count windows with strictly smaller loss than rule mean.

| Arm | KL | NLL | ΔNLL vs dense | Median window KL | KL wins | NLL wins |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0 | 2.84885 | 0 | 0 | — | — |
| Uniform mean | 0.05654 | 2.92945 | +0.08060 | 0.01443 | 11/24 | 10/24 |
| Rule mean, α = 0 | 0.16882 | 3.02109 | +0.17224 | 0.01214 | — | — |
| Rule +1/8 | 0.14523 | 3.00330 | +0.15444 | 0.01438 | 11/24 | 8/24 |
| Rule −1/8 | 0.18854 | 3.03627 | +0.18741 | 0.01115 | 11/24 | 13/24 |

| Arm | Gutenberg KL / NLL | Wiki KL / NLL | Added 20 windows KL / NLL |
|---|---:|---:|---:|
| Dense | 0 / 2.98155 | 0 / 2.71616 | 0 / 2.96023 |
| Uniform mean | 0.01711 / 3.01737 | 0.09596 / 2.84153 | 0.06514 / 3.04791 |
| Rule mean | 0.08384 / 3.06000 | 0.25380 / 2.98218 | 0.18780 / 3.15503 |
| Rule +1/8 | 0.06545 / 3.04779 | 0.22502 / 2.95881 | 0.16530 / 3.13888 |
| Rule −1/8 | 0.09719 / 3.06913 | 0.27989 / 3.00341 | 0.20684 / 3.16917 |

### Sensitivity to individual windows

Each omission removes the same window from all arms. The table gives the range over all 24 means of 23 windows. Δ columns are paired differences from rule mean in each omission. The trace stores every omission. These ranges are sensitivity checks, not confidence intervals. Two Gutenberg windows share each book.

| Arm | KL range | NLL range | ΔKL vs rule | ΔNLL vs rule |
|---|---|---|---|---|
| Dense | 0 | 2.74798 to 2.92675 | — | — |
| Uniform mean | 0.01918 to 0.05891 | 2.83140 to 2.98620 | −0.11843 to −0.07336 | −0.10143 to −0.03875 |
| Rule mean | 0.09254 to 0.17611 | 2.93084 to 3.06802 | 0 | 0 |
| Rule +1/8 | 0.07237 to 0.15150 | 2.91221 to 3.05377 | −0.02531 to −0.01249 | −0.01986 to −0.00435 |
| Rule −1/8 | 0.10287 to 0.19669 | 2.94674 to 3.08029 | +0.01033 to +0.02085 | +0.01006 to +0.01613 |

Uniform mean still beats +1/8 on mean KL and NLL after any one omission. Large errors matter. W3, W9, G28 and G8 account for nearly all of the net KL improvement of uniform over rule mean. W9 alone supplies about 77% of the net NLL improvement for +1/8 over rule mean. The latter has a slightly worse median paired NLL difference (+0.00162). The direction test supports taking the signed feature to a controlled trial while leaving its magnitude and general utility open. Negative gain remains a control. The prior last-row, linear recency, log-count and late K/V arms were not repeated.

## Mina attribution at equal budget

This hypothesis was chosen after inspecting G8 in the first smoke. In G8, all interventions use the same prefix and suffix, frozen network, 176 upper rows, same width histogram and same query. Protecting Mina splits four two-ID occurrences beginning at 2, 20, 62 and 75. The placebo instead splits four non-name doublets beginning at 9, 47, 73 and 124. Both repay the four additional rows by folding exactly the same pairs of ordinary singleton words starting at 6, 24, 43 and 88. Repayment locates two-token spans near the relevant region. The placebo matches counts and widths but cannot match all lexical, recurrence and distance properties. The manual choices are specific to the observed prefix and only available at the seam.

| G8 arm | 16-token KL | 16-token NLL | Name KL / NLL | Other 14 KL / NLL | P(ina following M) |
|---|---:|---:|---:|---:|---:|
| Dense | 0 | 1.60861 | 0 / 1.20858 | 0 / 1.66576 | 99.56% |
| Rule mean | 0.26265 | 1.94186 | 2.08471 / 3.78099 | 0.00236 / 1.67912 | 1.55% |
| Protect Mina | 0.00222 | 1.61521 | 0.00159 / 1.17307 | 0.00231 / 1.67838 | 99.60% |
| Matched placebo | 0.26493 | 1.94692 | 2.10457 / 3.84772 | 0.00212 / 1.67538 | 1.50% |
| Uniform mean | 0.00371 | 1.62420 | 0.00197 / 1.26715 | 0.00395 / 1.67520 | 99.55% |
| Rule +1/8 | 0.13018 | 1.84235 | 1.02286 / 3.00571 | 0.00265 / 1.67616 | 13.69% |
| Rule −1/8 | 0.36176 | 2.02363 | 2.87844 / 4.42121 | 0.00224 / 1.68112 | 0.31% |

Suffix offsets 3 and 4 are the two IDs of the name. Offset 4 alone contributes 98.2% of G8 rule KL. The probability column is exp(−NLL at offset 4), conditional on teacher forcing the first ID. The paired intervention localized a specific completion failure. It does not establish a general entity detector, an optimal protection policy or whether the failure lies in the keys, values or downstream computation.

## Contrastive probes

The 12 original pairs plus 16 fixed additional English pairs are synthetic and separate from corpus losses. A pair qualifies only when both dense correct-minus-foil logits are positive. Scores count both directions correct, using just the first distinct candidate ID. Role trials hold both names in the same surface order and change who sent a letter. Other tasks swap the evidence. Positions are a separate first-item test.

| Task | Dense qualified / proposed | Uniform mean | Rule mean | +1/8 | −1/8 |
|---|---:|---:|---:|---:|---:|
| Repeated entity | 5/7 | 5/5 | 4/5 | 4/5 | 4/5 |
| Number and unit | 0/7 | — | — | — | — |
| Sender role | 1/4 | 1/1 | 0/1 | 0/1 | 0/1 |
| Relative order | 2/7 | 0/2 | 2/2 | 2/2 | 2/2 |
| First position | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 |
| Total | 11/28 | 9/11 | 9/11 | 9/11 | 9/11 |

There is no qualified numerical evidence. The one role pair and two order pairs are too few to rank policies. No signed variant improved the pair count. The short synthetic probes do not test the second subword error localized in G8.

## State, visibility and overhead

The native no-fold parity test used a prefix of 33 and continuation of seven. Maximum absolute logit and K/V differences were zero at both stages across all 28 layers. The logged row tuple is (first, original RoPE anchor, reveal, kind). For instance, G8's first name ends at 3 and is recognized at 4. Its first suffix input goes to upper slot 176 at RoPE position 192. All scored suffix queries use the original timeline. The last real prefix query at 191 predicts 192. Fifteen more queries at 192–206 score through 207. Changing continuation input 199 altered no earlier query in all seven G8 arms (maximum difference zero), then changed the query at 199. The prefill receives only the accepted 192 IDs. The plan is fixed during continuation. No earlier logits are reissued and rolling re-compaction was not tested.

Each FP32 row costs 8,192 bytes per layer for K and V. Projection traces, layerwise tensor shapes, independent backing storage sizes and preservation of old columns after append were checked. Totals below sum sequential snapshots over the 24 windows. All four folded arms have identical physical counts within each window. Lower layers retain their full native cache. The upper layers have no per-member side cache. Dense teacher tensors and shared lower outputs used by the harness are outside each arm’s decode KV.

| Across 24 windows | Lower bytes | Upper bytes | Total bytes |
|---|---:|---:|---:|
| Dense prefix | 528,482,304 | 528,482,304 | 1,056,964,608 |
| Folded prefix | 528,482,304 | 464,601,088 | 993,083,392 |
| Dense after 15 appends | 569,769,984 | 569,769,984 | 1,139,539,968 |
| Folded after 15 appends | 569,769,984 | 505,888,768 | 1,075,658,752 |

Upper projections total 4,608 → 4,051 per upper layer. Prefix savings are 12.09% for upper KV and 6.04% for total KV. G8 alone is 44,040,192 → 42,205,184 bytes at the seam and 47,480,832 → 45,645,824 after the suffix, including both manual interventions. Model parameters, the logical position counter, working storage and evaluation logs are outside KV totals.

### Measured synchronized wall time

Times in ms per window are medians except for the last two single G8 observations. Plans include ID decoding and grouping where required. Pool includes constructing the dense temporary matrix, transferring it and multiplying. Upper includes pool. The suffix uses the whole 15-ID continuation in one causal call. Total sums plan, shared lower, upper and suffix per window before taking the median. The lower median was 58.91 ms. The paired column takes each window’s difference from rule mean first. G8 rule total was 161.43 ms.

| Arm | Plan | Pool | Upper incl. pool | Suffix | Total | Paired Δ vs rule |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 0.08 | 0 | 65.64 | 46.60 | 175.09 | +1.45 |
| Uniform mean | 1.64 | 1.07 | 64.38 | 44.75 | 167.15 | +0.05 |
| Rule mean | 1.48 | 1.33 | 63.09 | 45.99 | 168.44 | 0 |
| Rule +1/8 | 1.48 | 1.06 | 64.89 | 43.63 | 166.67 | −2.45 |
| Rule −1/8 | 1.48 | 1.14 | 64.95 | 43.48 | 170.65 | +3.23 |
| Protect Mina, G8 | 1.28 | 0.85 | 62.39 | 42.33 | 162.60 | +1.17 |
| Placebo, G8 | 1.08 | 0.73 | 61.64 | 41.23 | 160.57 | −0.86 |

Run time was 27.04 s from model construction through the last inference checkpoint, excluding input validation and final report writing. Peak allocated PyTorch tensors were 2,670,001,152 bytes across the harness. Timed segments exclude metric calculations and cache inventory. Lower work and plans were shared and charged once to each relevant arm for comparison. Order rotated, with a single observation per arm and window. Synchronization, CPU setup, different sequence lengths and warm-up affect these measurements. Differences at the millisecond scale should not be read as a generation speedup.

## Compensation shortlist by stage

Only one learned candidate merits first billing. The remaining entries are conditional diagnostics. No learned compensation was run. All proposals keep the native head and the same 14/14 boundary, use only inputs available by release and retain one upper row per closed span. Parameter counts assume bias-free projections, d = 1,024, rank r = 8, key width k = 8 × 128 = 1,024, and fixed RMS normalization N. MACs count the two or three matrix products only. An FP32 parameter costs four bytes. No proposal retains extra persistent KV or a parallel decoder. The screen had 4,608 incoming prefix IDs and 347 non-singleton closures.

Every learned comparison below uses the same two supervision conditions. **A** is CE on the 16 real suffix IDs. **B** is CE + 1.0 × KL(dense ‖ student) per target at temperature 1, using frozen dense logits for exactly the same context. Both losses are averaged across the same valid targets. Match optimizer, examples, masks, grouping, step count and initialization within each comparison. The teacher is loss-only.

| Stage and status | Failure under test and exact insertion | Parameter and compute price | Matched ablation and supervision |
|---|---|---|---|
| Before pooling · pending, secondary | A uniform average may erase which part supplied a feature. At the output of layer 13, encode incoming member j as h′ⱼ = hⱼ + U[eⱼ ⊙ V N(hⱼ)]. Use its observed within-group index 0–3, then pool. Bypass singletons and open queries at readout. | 2dr + 4r = 16,416 parameters. Budget 16,384 MACs per arriving ID, up to 75.50M for this slice. A pending implementation may buffer up to 4d FP32 values (16 KiB) or accumulate partial sums. No completed-group side vector. | A vs B. Keep identical projections and table, replace position lookup by the average table entry, then check permuted offsets at evaluation. This costs work even on arrivals that never merge. |
| At closure · **primary, pending** | G8 suggests some groups need a direction-dependent adjustment. Replace only a non-singleton row before layer 14 by z = μ + U[(V N(s)) ⊙ sigmoid(G N(μ))]. Initialize U to zero and G to zero, so the initial row equals μ and gate equals 0.5. Use only μ and s computed on accepted layer-13 vectors. | 3dr = 24,576 parameters (96 KiB FP32), 24,576 MACs per actual merge, 8,527,872 across 347 merges. The moment costs an additional span reduction. Two d-vectors for mean and moment are 8 KiB transient per active group. Discard them after writing z. | A vs B. Compare to μ + U[0.5 V N(s) + G N(μ)], same inputs, matrices, initialization, MACs and no multiplicative gate. Also evaluate zero correction and sign reversal of s on the same examples. |
| Upper attention · count measured previously, drop as default. Key residual pending | A good summary may be hard to retrieve. At layer 14 only, add UₖVₖ N(z) to the raw key projection of folded rows before per-head key normalization and anchor RoPE. Leave Q and V native. This directly changes retrieval scores. | r(d + k) = 16,384 parameters and MACs per folded row, 5.69M MACs here. Write the corrected key to the original slot. The earlier parameter-free +ln(size) bias instead required group counts for subsequent queries. | A vs B for the learned test. Compare to zero and the same rank update to V only at equal cost, with pooling frozen. Prior four-window log-count KL/NLL were 0.07591/2.35429 vs 0.07390/2.35141 for plain rule mean. Count bias and an adaptive key update are different interventions. |
| Upper FFN · pending, lower priority | Retrieval may be adequate while the pretrained MLP misprocesses a pooled residual stream. At layer 14 only, take the post-attention normalized MLP input x and add U SiLU(Vx) in parallel to that MLP output before the residual addition on folded rows only. | 2dr = 16,384 parameters and MACs per folded row, 5.69M MACs here. One r-vector per processed row is temporary. No change to layer-14 attention or its stored K/V. Later layers may change. | A vs B. Compare to zero and same-rank UVx, with all attention modules and pooling frozen. Verify identical layer-14 attention outputs for the intervention and control. |

An isolated key or FFN trial starts from the original frozen rule mean. No trial stacks corrections. For the attention control, a value-only update tests payload access at the same width. Any improvement in suffix loss still includes all downstream propagation. A full per-token reconstruction target would change the objective and is excluded.

### Proposed bounded local training protocol, not launched

1. Freeze Base, tokenizer, rule boundaries, original positions and head. Use only the existing local English train splits. Fix 64 Gutenberg and 64 Wiki train windows in manifest order after deterministic length/UTF-8 checks. Use eight validation windows per domain from the existing disjoint validation splits. Keep these 24 diagnostic windows out of all gradient and stopping decisions. Reserve fresh untouched test documents for confirmation where available. Additional windows from the same six test books do not constitute new independent authors.
2. Train only the closure candidate and its parameter-matched additive control under A and B, four small fits total if separately approved. Fix seed 120615, effective batch four with microbatch one, AdamW at 0.001, no weight decay, gradient norm cap 1, one pass, 32 updates and 2,048 target tokens per fit. The strict cap is 128 updates total. Reuse detached lower outputs and teacher targets when checkpoint, full ID sequence, seam and dtype match. Backpropagate through the frozen upper network to the merged rows. Never pass dense upper KV into a student.
3. Check initial equality to mean and reject nonfinite runs. Score the fixed endpoint with the same CE and KL metrics, paired windows and both-direction margins. Report overall and per-domain changes, leave-one-out ranges, count of improved windows, entity continuation loss, sign sensitivity and overhead. Require the gate to improve both validation metrics against the additive control under the same loss, with direction stable to dropping any one validation window, before considering a larger trial. If it fails, retain the simple reference. Re-evaluate order and role with more qualified pairs before any semantic claim. Never use Mina-specific oracle choices in training.

This proposal does not budget for a larger sweep, remote hardware or a decoder redesign.
