# Qwen3 B14 rank-8 corpus pilot

**Decision.** Keep the additive residual as the simpler learned control if rule boundaries are required. Uniform mean remains the lowest-loss folded baseline on the fresh windows. The gate missed its prespecified validation criterion. Neither training objective has a consistent advantage for the additive operator. Stop at this budget.

[Full trace](../experiments/qwen_fold/results/qwen3-b14-r8-fit-20261215.json) · [Paired summary and all omissions](../experiments/qwen_fold/results/qwen3-b14-r8-fit-20261215-summary.json) · [Reproduction commands](../experiments/qwen_fold/README.md)

## What changed after real training

The four frozen-backbone fits completed on 128 real English corpus windows. On 24 new windows, additive CE + KL reduced mean KL by 58.4% and closed 59.1% of the true-token NLL gap from rule mean to dense. This is a comparison against the same rule groups. Uniform mean retained exactly as many rows and still had lower average KL and NLL. Whether an adapter would help uniform grouping was outside this four-fit design.

All paired cells below are **KL / NLL**, in nats per native target, lower is better. KL is forward KL from the frozen dense teacher. No-fit rule mean is zero correction. The 384 fresh suffix targets were excluded from training and validation.

| Arm | Fresh 24 | Gutenberg 12 | Wiki 12 | Earlier 23, G8 excluded |
| --- | ---: | ---: | ---: | ---: |
| Dense | 0.000000 / 2.794731 | 0.000000 / 3.239511 | 0.000000 / 2.349951 | 0.000000 / 2.902777 |
| Rule mean | 0.172661 / 2.955246 | 0.071347 / 3.323266 | 0.273975 / 2.587225 | 0.164738 / 3.068016 |
| Uniform mean | 0.016654 / 2.823746 | 0.012559 / 3.249936 | 0.020750 / 2.397556 | 0.058832 / 2.986203 |
| Additive CE | 0.074159 / 2.860847 | 0.028181 / 3.274694 | 0.120138 / 2.447001 | 0.102920 / 3.005620 |
| Gated CE | 0.103127 / 2.888327 | 0.043348 / 3.293544 | 0.162905 / 2.483110 | 0.106199 / 3.006722 |
| Additive CE + KL | 0.071877 / 2.860302 | 0.026508 / 3.274826 | 0.117246 / 2.445777 | 0.102915 / 3.005562 |
| Gated CE + KL | 0.096396 / 2.882565 | 0.041595 / 3.291887 | 0.151197 / 2.473244 | 0.105721 / 3.006018 |

### Paired fresh-window differences

LOO drops one complete window from both arms, leaving 23. Counts are out of 24. The paired JSON includes every omission and corresponding validation and earlier-window analyses. Omission ranges measure sensitivity to individual windows, not sampling confidence intervals. The test-window results were inspected only after all 32 updates.

| First minus second | ΔKL | ΔNLL | Windows lower KL / NLL | LOO ΔKL range | LOO ΔNLL range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive CE − Rule mean | -0.098502 | -0.094398 | 20 / 15 | -0.103114 to -0.043855 | -0.103088 to -0.038099 |
| Gated CE − Rule mean | -0.069535 | -0.066919 | 18 / 14 | -0.073415 to -0.025277 | -0.074174 to -0.021206 |
| Additive CE + KL − Rule mean | -0.100784 | -0.094944 | 19 / 15 | -0.105549 to -0.046230 | -0.104252 to -0.038528 |
| Gated CE + KL − Rule mean | -0.076265 | -0.072680 | 18 / 14 | -0.080070 to -0.029696 | -0.080778 to -0.024273 |
| Gated CE − Additive CE | +0.028967 | +0.027480 | 8 / 8 | +0.018578 to +0.030342 | +0.016893 to +0.029187 |
| Gated CE + KL − Additive CE + KL | +0.024519 | +0.022264 | 8 / 8 | +0.016534 to +0.025688 | +0.014255 to +0.023640 |
| Additive CE + KL − Additive CE | -0.002282 | -0.000546 | 13 / 10 | -0.002471 to -0.000840 | -0.001163 to +0.000867 |
| Gated CE + KL − Gated CE | -0.006730 | -0.005762 | 18 / 16 | -0.007082 to -0.004332 | -0.006603 to -0.003067 |
| Additive CE + KL − Uniform mean | +0.055223 | +0.036556 | 11 / 11 | +0.023315 to +0.059380 | +0.005034 to +0.049292 |

The additive CE + KL median window differences versus rule mean were −0.001953 KL and −0.002542 NLL. The means were much larger. Three windows account for essentially all the net NLL reduction.

| Fresh window | Rule mean NLL | Additive CE + KL NLL | Uniform mean NLL |
| --- | ---: | ---: | ---: |
| test-W22 | 3.966045 | 2.573528 | 1.811975 |
| test-G37 | 3.218429 | 2.689283 | 2.390236 |
| test-W18 | 1.889703 | 1.484743 | 1.446503 |

In a **post hoc** sensitivity check omitting these three largest NLL improvements together, the other 21 windows averaged +0.002284 NLL for additive CE + KL versus rule mean. The analogous CE-only difference was +0.001069. The full predeclared slice remains the primary comparison. No single window reverses the aggregate improvement, yet a small cluster of severe failures drives its size.

## Learning curves and gate decision

Each cell shows KL / NLL on the same 16 validation windows, 256 targets. Dense was 0 / 3.101385, rule mean 0.027429 / 3.121377, uniform mean 0.020042 / 3.123568 at every checkpoint.

![Validation change relative to rule mean](../experiments/qwen_fold/results/qwen3-b14-r8-fit-20261215-curves.svg)

| Step | Additive CE | Gated CE | Additive CE + KL | Gated CE + KL |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.027429 / 3.121377 | 0.027429 / 3.121377 | 0.027429 / 3.121377 | 0.027429 / 3.121377 |
| 8 | 0.027002 / 3.120754 | 0.027254 / 3.121118 | 0.027070 / 3.120831 | 0.027247 / 3.121087 |
| 16 | 0.026053 / 3.119561 | 0.026645 / 3.120233 | 0.026455 / 3.120227 | 0.026689 / 3.120316 |
| 24 | 0.025896 / 3.119727 | 0.026084 / 3.119430 | 0.027197 / 3.120550 | 0.026354 / 3.119829 |
| 32 | 0.025675 / 3.119523 | 0.026332 / 3.119259 | 0.026522 / 3.120087 | 0.026781 / 3.119840 |

The gate was required to improve both validation metrics over the matched additive fit under the same loss and to keep that direction under every single omission. It produced slightly lower NLL but higher KL under each objective. The KL difference remained positive in every omission, and the NLL difference could reverse. Adding teacher KL also slightly worsened both validation metrics for both architectures. On the fresh additive comparison, its NLL benefit was only 0.000546 and changes sign under some omissions. Neither comparison establishes a general training objective.

| First minus second | ΔKL | ΔNLL | Windows lower KL / NLL | LOO ΔKL range | LOO ΔNLL range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive CE − Rule mean | -0.001754 | -0.001854 | 7 / 7 | -0.003136 to -0.000761 | -0.003212 to +0.001264 |
| Gated CE − Rule mean | -0.001097 | -0.002118 | 8 / 8 | -0.002552 to -0.000180 | -0.003207 to +0.000470 |
| Additive CE + KL − Rule mean | -0.000907 | -0.001290 | 7 / 8 | -0.002345 to +0.000155 | -0.002773 to +0.002242 |
| Gated CE + KL − Rule mean | -0.000648 | -0.001537 | 7 / 7 | -0.002273 to +0.000312 | -0.002761 to +0.001423 |
| Gated CE − Additive CE | +0.000657 | -0.000264 | 6 / 8 | +0.000409 to +0.000899 | -0.001351 to +0.000331 |
| Gated CE + KL − Additive CE + KL | +0.000259 | -0.000248 | 5 / 9 | +0.000044 to +0.000650 | -0.001087 to +0.000265 |
| Additive CE + KL − Additive CE | +0.000847 | +0.000564 | 4 / 6 | +0.000636 to +0.000925 | +0.000177 to +0.000978 |
| Gated CE + KL − Gated CE | +0.000449 | +0.000581 | 6 / 6 | +0.000279 to +0.000616 | +0.000156 to +0.000953 |

The validation win counts are out of 16. Reversing the signed moment at evaluation gave the following results using the same trained weights. The gate was more sensitive to direction. This perturbation changes the value of a feature, so it cannot establish linguistic order comprehension.

| Fit | Native sign KL / NLL | Reversed sign KL / NLL |
| --- | ---: | ---: |
| Additive CE | 0.025675 / 3.119523 | 0.025445 / 3.120426 |
| Gated CE | 0.026332 / 3.119259 | 0.033711 / 3.127426 |
| Additive CE + KL | 0.026522 / 3.120087 | 0.025846 / 3.121012 |
| Gated CE + KL | 0.026781 / 3.119840 | 0.034504 / 3.127441 |

Online training blocks of eight consecutive updates use different examples. The fixed validation curves above are the cleaner comparison of progress.

| Updates | Additive CE | Gated CE | Additive CE + KL | Gated CE + KL |
| --- | ---: | ---: | ---: | ---: |
| 1–8 | 0.176249 / 3.233596 | 0.178143 / 3.235452 | 0.174614 / 3.232288 | 0.177522 / 3.234952 |
| 9–16 | 0.076021 / 2.986464 | 0.081763 / 2.992367 | 0.074079 / 2.984367 | 0.080823 / 2.991343 |
| 17–24 | 0.070618 / 2.826633 | 0.091238 / 2.846537 | 0.068374 / 2.824490 | 0.088220 / 2.843927 |
| 25–32 | 0.054474 / 2.806038 | 0.076339 / 2.826035 | 0.055112 / 2.807883 | 0.067518 / 2.818431 |

## Teacher-qualified unseen probes

A pair qualifies only when both dense margins for the correct versus foil next ID are positive. Only the first different ID is compared. All 48 distinct prompts had a real merge. Entities repeat a captain's name. Numbers repeat a two-digit parcel weight with kg. The number task is a copying probe, with no competing quantity in the prompt. Role reverses who lent a book while maintaining the order of names. Order asks who finished last. There were six pairs per task. The denominator for every non-dense entry is the number of qualified pairs, not the number proposed.

| Task | Dense qualified | Rule mean | Uniform mean | Additive CE | Gated CE | Additive CE + KL | Gated CE + KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| entity | 6/6 | 5/6 | 4/6 | 6/6 | 5/6 | 6/6 | 5/6 |
| number | 6/6 | 5/6 | 6/6 | 4/6 | 5/6 | 4/6 | 4/6 |
| role | 1/6 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| order | 1/6 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 | 0/1 |
| all | 14/24 | 10/14 | 10/14 | 10/14 | 10/14 | 10/14 | 9/14 |

Both additive fits gained one entity pair and lost one number pair versus rule mean. The total remained 10/14. One qualifying pair each for role and order is insufficient to judge either capability. These new prompts differ from the previously screened templates.

## Mina, held separately

No G8 signal entered training or checkpoint selection. No name protection or reallocation was applied. Both name tokens are scored under teacher forcing. Joint NLL is the sum for the two IDs given the preceding context.

| Arm | G8 KL / NLL | First ID NLL | Second ID NLL | Joint NLL | P(ina given M) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 0.000000 / 1.608612 | 2.412762 | 0.004390 | 2.417151 | 99.56% |
| Rule mean | 0.262653 / 1.941858 | 3.397060 | 4.164921 | 7.561982 | 1.55% |
| Uniform mean | 0.003706 / 1.624197 | 2.529747 | 0.004560 | 2.534307 | 99.55% |
| Additive CE | 0.026948 / 1.757504 | 4.302250 | 0.301224 | 4.603474 | 73.99% |
| Gated CE | 0.042720 / 1.792399 | 4.622117 | 0.531906 | 5.154023 | 58.75% |
| Additive CE + KL | 0.022490 / 1.744383 | 4.141370 | 0.243838 | 4.385208 | 78.36% |
| Gated CE + KL | 0.031944 / 1.771389 | 4.435429 | 0.374685 | 4.810114 | 68.75% |

Training partially repaired the continuation while worsening the first ID for every adapter. A higher conditional probability for the second ID cannot be read as complete recovery of the name. This is a single mechanism diagnostic.

## Scope and controls

One local experiment on the Windows Radeon 8060S followed [the frozen protocol](2026-12-15-Qwen3-fusion-and-compensation-screen.md) at commit `0f4cdc1`. The native tokenizer, head and all 596,049,920 Qwen3-0.6B-Base parameters remained frozen. Revision `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` was verified by weight SHA-256. No other checkpoint, new corpus, remote GPU or decoder change was used.

English windows contain 192 accepted native IDs and 16 teacher-forced targets. The single boundary is between zero-based layers 13 and 14. Closed groups of at most four IDs use the original last member as the rotary anchor. A rule requiring another token becomes available only on its arrival. The open tail and last query remain dense. Only the query at 191 and subsequent native queries score the suffix. Historical logits are never reclaimed. The fixed comparator uses the rule budget at the observed seam and uniform widths on the closed part. It controls retained rows and can change the width distribution.

For each non-singleton span, μ is the arithmetic mean. The signed moment s is a sum of the same layer-13 vectors with zero-based coefficients (2i + 1 − m) / Σⱼ|2j + 1 − m| for length m. N is fixed unweighted RMS normalization with ε = 1e−6. V and G project from 1,024 to 8, U projects from 8 to 1,024. All are bias-free.

| Closure update | Single row consumed by layer 14 |
|---|---|
| Additive | μ + U[0.5 V N(s) + G N(μ)] |
| Gated | μ + U[(V N(s)) ⊙ sigmoid(G N(μ))] |

Each fit had 24,576 trainable scalars, equivalent to 98,304 parameter bytes in FP32, and about 24,576 projection MACs per non-singleton group. The moment is transient. G and U started at zero. V used identical PyTorch Linear initialization at seed 120615. The first step therefore updates only U. At every update, the same four windows were processed as four microbatches of one in alternating Gutenberg and Wiki order. The four optimizers ran in lockstep, sharing detached lower outputs and a single loss-only dense distribution per example. The student computed its own compact upper K/V.

Either minimize true next-ID CE or add forward KL(dense ‖ student) at coefficient 1 and temperature 1, both averaged over the same 16 positions. AdamW used learning rate 0.001, zero decay, default betas and gradient clipping at norm 1. Each fit had exactly 32 updates, one pass and 2,048 supervised target IDs. All comparisons use step 32. No validation-based checkpoint or hyperparameter selection.

## Data separation

| Partition | Gutenberg | English Wikipedia | Purpose |
|---|---|---|---|
| Train | First 64 eligible train blocks, three books | First 64 eligible articles | One shared manifest |
| Validation | Eight blocks from four books | Eight articles | Fixed curve and gate decision |
| Fresh windows | 12 blocks from six test books, test indices 1, 5, …, 45 | 12 articles at test indices 12–23 | Primary held-out confirmation |
| Previous screen | 11 book blocks excluding G8 | 12 articles | Revisited diagnostic only |
| G8 | One previously inspected window | — | Mina diagnostic only |

The 24 fresh test windows did not appear in the previous Qwen screen. Gutenberg shares the prior six test books. Only the Wiki articles are new test documents. Test and validation books, authors and articles are disjoint from training. Ordering by the original manifest limits training coverage to three books. Probe prompts are synthetic and held out from this pilot. Nothing here establishes absence from Base pretraining.

The source caches and all chosen block hashes were verified. All 192 selected blocks and their 208-ID windows are unique. Across train versus all held-outs, exhaustive starting-position checks found zero common 64-byte strings in the source blocks, zero common 16-ID strings and zero complete target-suffix matches. There were no exact probe prompt matches in train windows or the previous probe set. The trace includes source IDs, offsets, hashes of each block, token sequence and plan, and the ordered manifest fingerprint.

## Physical state, isolation and timing

| Slice | Prefix rows per upper layer | Lower KV bytes | Upper KV bytes | Total KV bytes | Total after 15 appends |
| --- | ---: | ---: | ---: | ---: | ---: |
| val dense | 3,072 | 352,321,536 | 352,321,536 | 704,643,072 | 759,693,312 |
| val compact | 2,737 | 352,321,536 | 313,901,056 | 666,222,592 | 721,272,832 |
| test dense | 4,608 | 528,482,304 | 528,482,304 | 1,056,964,608 | 1,139,539,968 |
| test compact | 4,084 | 528,482,304 | 468,385,792 | 996,868,096 | 1,079,443,456 |
| prior dense | 4,416 | 506,462,208 | 506,462,208 | 1,012,924,416 | 1,092,059,136 |
| prior compact | 3,875 | 506,462,208 | 444,416,000 | 950,878,208 | 1,030,012,928 |

These are sums of individual FP32 K/V storage sizes over sequential windows, excluding weights, transient activations, loss tensors and allocator slack. Every compact arm had identical budgets per window. On the fresh test slice the prefix savings were 11.37% for layers 14–27 and 5.69% overall. Lower layers 0–13 retain original positions and their full K/V, as required. Queries at the accepted seam and onward use the original head. No adapter parameter is added to attention, FFN or decoder.

- A 33-token native prefix plus seven continuation IDs gave zero maximum absolute logit and K/V differences versus the no-fold path. At step zero, the four student logits were bitwise equal to rule mean on all 16 validation windows.
- Every training and evaluation suffix path checked the number of rows entering all 14 upper layers, the 28 layers' physical K/V shapes, distinct backing storage and exact bytes. Upper storage grows by one row per accepted suffix ID. No original upper K/V for discarded positions is passed to the student.
- On validation G0 the student ran without constructing any dense teacher. All upper layers projected 174 rows, the next physical slot was 174 and the next RoPE position was 192. After fixing allowed K/V, replacing the entire old layer-13 hidden tensor with NaNs changed freshly recomputed suffix logits by zero for every fit. Changing input position 199 changed no earlier query, then changed the current query. These checks cover the sampled fixed-seam path. Open-ended rolling compaction and generation speed remain unmeasured.
- Backbone weights were checked for zero gradients during training. The SHA-256 of all named FP32 parameters matched before and after, including the shared embedding and native head. The adapter sees only μ and s for actual merges. No raw token ID, answer, dense upper cache, protected-name flag or per-member hidden side path enters the learned branch.
- Each checkpoint was reloaded and compared tensor by tensor. All 128 pre-clip gradient norms were finite and nonzero. V, G and U all received nonzero gradients by the last update. The table shows pre-clip adapter norms and individual paths' synchronized forward, backward and optimizer times. Shared preparation and teacher work are separate.

| Fit | Minimum norm | Maximum norm | Clipped steps | Final V / G / U norms | Arm seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Additive CE | 0.016283 | 0.569656 | 0 | 0.012424 / 0.035004 / 0.263277 | 27.89 |
| Gated CE | 0.009024 | 1.538236 | 1 | 0.022268 / 0.009731 / 0.182598 | 27.95 |
| Additive CE + KL | 0.019607 | 1.294918 | 5 | 0.014221 / 0.039847 / 0.252047 | 27.74 |
| Gated CE + KL | 0.010955 | 2.963614 | 3 | 0.025146 / 0.011245 / 0.182553 | 27.71 |

The single run took 277.46 seconds from asset checks through final parameter hashing and the last checkpoint timestamp, excluding interpreter startup and final serialization. Training updates took 135.31 seconds, including 23.23 seconds shared preparation and teacher work. Peak allocated GPU tensors were 2,915,143,168 bytes (2.715 GiB). PyTorch peak reserved was 3,026,190,336 bytes. These are process-wide allocator readings. The 16 regression tests and saved-result verification ran separately.

Four local safetensors checkpoints in `models/qwen3-b14-r8-fit-20261215` are 98,528 bytes each. SHA-256 values are in the trace. Neither the original Base weights nor learned weights are synced to Git.

**Limit of inference.** This is a single seed, a short one-pass fit with a small source mix and a fixed layer choice. Results support the trainability of a local correction on these samples. They do not establish a ceiling on gating, order recovery, segmentation or larger-scale training.
