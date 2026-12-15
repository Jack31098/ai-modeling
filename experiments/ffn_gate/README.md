# Independent compensation gate on the H-Net shared FFN path

## Inference-only closure diagnostic

Run `causal4-attribution-20261215` uses the four frozen windows from the physical compaction smoke. [Paired results](results/causal4-attribution-20261215.json), [matched-length checks](results/causal4-attribution-20261215-routes.json) and [interpretation](../../discussions/2026-12-15-四合一解码时序与缓存归因.md).

```powershell
& .\.venv-hnet\Scripts\python.exe -B -m unittest experiments.ffn_gate.test_causal
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.ffn_gate.evaluate --causal-attribution
```

The entry point validates saved results if present. For a fresh reproduction use an isolated checkout without the two attribution JSON outputs, a fresh cache with the same english.bin and wiki.bin as below, the article manifest, the original causal4-m1 result and the locked H-Net. Interrupted windows resume under the existing GPU lock. No compensation weights are applied. The dense original, delayed EMA release, late readout pooling and late KV oracle share one dense inner prefill. Only the early fold projects fewer prefix rows. The late oracle averages values and averages keys after moving their rotary phases to closure. It retains the same cache size as early folding. Paired deltas are right minus left relative to the same dense teacher. The separate kl_left_to_right field directly compares the two predictions.

## Follow-up with physical inner compaction

Run `causal4-m1-20261215` uses the same evaluation entry point with an explicit flag. [Report](../../discussions/2026-12-15-内层四合一因果冒烟.md) and [recorded traces](results/causal4-m1-20261215.json). The previous gate study below still describes the dense-position FFN proxy.

From the checkout on Windows, run the following commands.

```powershell
& .\.venv-hnet\Scripts\python.exe -B -m unittest experiments.ffn_gate.test_causal
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.ffn_gate.evaluate --causal-smoke
```

The flag uses the existing GPU lock. If the report exists it checks the saved run, including the original dense scores and the actual projected and cached sizes, then exits without launching GPU scoring. For a fresh reproduction use a separate copy of the checkout without this one generated JSON and a fresh cache directory. The g35-s32-20261215 local bundle supplies B.pt, stats.pt and english.bin in FFN_ENGLISH_CACHE, wiki.bin in its sibling g35-s32-20261215, and articles.jsonl, M1.pt and evaluation.json in models/g35-s32-20261215. The original locked H-Net weights are also required. No network or training step is part of this smoke.

This is a batch-one prefill plus teacher-forced continuation. Physical attention rows are compacted before the first projection and retain the closing event's original rotary coordinate. Pre-closure decoder steps hold the previous output. The outer-preserving reader saves recurrent histories, convolution tails, routing queries, EMA carries, outer attention caches and the last root decoder input. The strict reader starts from the terminal inner readout, compact inner KV and next position only. First-byte pair predictions use the terminal readout. Later suffix positions issue fresh queries against the saved cache. The strict reset also changes routing and decoder initial conditions. This code does not implement repeated online tail closure or measure generation acceleration.

## Earlier FFN-sharing experiment

Run `g35-s32-20261215` reuses the [English B checkpoint](../ffn_english/README.md) and the frozen H-Net 2-stage L network. Everything scored here is a **teacher-forced FFN-sharing proxy**. The fine residuals, fine attention keys and values, outer encoder skips and dechunking remain in the network. Earlier members of a completed group may receive information from later members. Only predictions after the prefix has closed are evaluated.

## Model

Each of 26 layers averages its four normalized FFN inputs to form z. It computes the original SwiGLU h(z) and, for completed prefix groups only, broadcasts the same update back to all four residuals. The suffix and incomplete groups use the unmodified original FFN. The no-compensation path is D h. The frozen reference B uses a precomputed down matrix and bias for D h + 0.25 B(h). Write B(h) = v C + c with v = h A + a. The affine factors include all training scales and offsets. Shapes follow row vectors.

The learned update added to that frozen reference is

$$
 (v \odot 0.25 \tanh([\mathrm{rmsnorm}(v),s,1] T_\ell)) C.
$$

Each T is 68 by 35, initialized at zero. Only T is trained. This gives 61,880 trainable scalars across 26 layers. No new gate multiplies the original FFN output. The effective gain on each rank component ranges from zero to 0.5. The constant part of B keeps its gain of 0.25.

Compute s once from first-layer contextualized vectors x1 through x4, using only the completed group. The two arms use the same fixed seeded 1,536 by 32 Gaussian projection (seed 1009) and RMS normalization. One projects the mean. The other projects (−3x1 − x2 + x3 + 3x4) / 10. Both pass the resulting 32 numbers unchanged to every layer. The shuffled control reuses the ordered checkpoint and rotates donors across prefixes at the same group ordinal within an evaluation batch. If no other prefix is long enough it uses the preceding group. This is an inference ablation. It does not retrain a third gate.

The original down and a separately merged down are both needed in the literal dual-matrix replay. The dynamic term is input-dependent and cannot generally be merged into a fixed matrix. The compact implementation instead evaluates D h + (v ⊙ (0.25 + δ)) C + 0.25 c, avoiding the second dense matrix. [Cost measurements](results/cost.json) include both implementations and numerical equivalence checks.

## Data

The [source record](results/source.json) pins a single 26,418,724-byte compressed English Wikipedia XML shard by SHA-1 and SHA-256. [Wikimedia checksum list](https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-sha1sums.txt) and [Wikipedia licensing](https://en.wikipedia.org/wiki/Wikipedia:Copyrights). Text by English Wikipedia contributors, generally [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), with page-specific exceptions. Each row in [articles.jsonl](results/articles.jsonl) contains the article and revision IDs, excerpt hash and clean byte offset. Revision attribution uses https://en.wikipedia.org/w/index.php?oldid={rev} and that page's history. The archive contains the unmodified compressed source and locally cleaned excerpts. Keep the same source attribution and license with excerpts.

Only main-namespace nonredirect articles contribute. The conservative prose filter removes templates, tags, markup and short lines. It is a heuristic, with potential topic and writing-style bias. Normalize for exact and leading-content deduplication, hash page IDs into disjoint partitions, sort within partitions by a fixed digest and select at most one 1,152-byte contiguous UTF-8 window per article. Reject any candidate sharing an aligned 64-byte anchor with the preceding sample or Gutenberg corpus. This catches all common contiguous spans of at least 128 bytes, including shifted matches. It cannot detect every paraphrase. The first 384 / 768 / 1,536 training articles give W1 / W2 / W4. W4b extends W4 to 1,984 windows to check a larger block budget. The [fixed Gutenberg test](../ffn_english/sources.json) retains all 48 windows from six author-disjoint books. The fixed Wiki test uses 48 other articles. Test sources never train either gate. No claim is made about the original model's pretraining overlap.

G1 uses all 384 Gutenberg training windows in a fixed order. M1 alternates batches of 16 from the first 192 W1 and first 192 G1 windows. Each 1× fit uses 442,368 input bytes and 49,152 supervised suffix bytes. All arms start from the same frozen B trained previously on Gutenberg. These comparisons isolate the gate-training mixture only. Longer runs add both articles and optimizer steps, with one seed.

## Measurements

Optimize mean teacher KL plus 0.1 times true-byte NLL on 128 bytes after a 1,024-byte prefix. Backpropagate through all 26 intervened layers and the decoder. Use FP32 routing, FP16 autocast for teacher and student training passes, FP32 loss, gradient scale 64, AdamW at 0.005 and gradient clipping at norm 1. Each gate has its own optimizer. The mixed fit reuses training teacher predictions by byte hash. The old local FFN inputs are valid for the fixed-input swap diagnostic only. Recompute suffix distributions once per test batch in FP32, with FP64 scoring.

* [Quality curves](results/curves.csv) include suffix KL, true NLL, agreement with the teacher, first-byte metrics and contrastive accuracy. [Summary](results/summary.json) includes 10,000 paired bootstrap draws by book or article. The six-book interval is descriptive. Intervals exclude training-seed variation and multiple-comparison adjustment.
* [Order prompts](pairs.py) have two one-byte letters swapped in full raw prefixes. The answer is the first byte after the 1,024-byte prefix. Positive correct-minus-alternative log probability counts as a correct contrast. Both members must be correct for a paired success. Letter identities and first/second answers are counterbalanced. Four templates give 32 pairs. A separate eight-pair diagnostic adjusts only background spacing using routing without looking at scores. The first eligible inner positions identify where a byte could first be represented. Context can also affect later positions. These diagnostics do not measure general language understanding.
* [Fixed-input swap](results/swap.json) uses cached first-layer vectors, FP64 arithmetic and a 1e−10 change threshold. [CPU check](results/cpu_check.json) and the GPU cost check intervene on the residual after the first shared update. A change in suffix predictions demonstrates that an order-sensitive path remains.
* Timing uses synchronized end-to-end encoding, inner replay and decoding of input tensors already on the GPU, with warm-up and five randomized repeats. It excludes model load, disk reads, host tokenization and scoring. Matrix MACs count actual dispatched dense mm, addmm and bmm shapes, excluding elementwise work. Tensor sizes count live operands for a given layout. Incremental allocator peaks exclude shared preloaded weights. The full KV byte calculation is a layout estimate from observed K/V sizes. This implementation does not maintain an incremental cache.

## Reproduction

Use the previous project environment and the same [model lock](../../model-locks/hnet-2stage-l.json). Restore B.pt, stats.pt, english.bin and the old test feature shards to FFN_ENGLISH_CACHE. The new cache is a sibling directory named for the run. Keep training progress files together for a restart. A lock prevents concurrent training and scoring. Use a new cache and new run ID when changing the experiment. The original dump argument can be the downloaded latest alias if its digest still matches.

```powershell
$dump = Join-Path $HOME "Downloads\enwiki-latest-pages-articles16.xml-p20460153p20570392.bz2"
python -m experiments.ffn_gate.wiki $dump
python -m experiments.ffn_gate.path
python -m experiments.ffn_gate.precision
python -m experiments.ffn_gate.align
python -m experiments.ffn_gate.train
python -m experiments.ffn_gate.extend
python -m experiments.ffn_gate.check
python -m experiments.ffn_gate.mechanism
python -m experiments.ffn_gate.evaluate
python -m experiments.ffn_gate.cost
python -m experiments.ffn_gate.summarize
python -m experiments.ffn_gate.chart
python -m experiments.ffn_gate.bundle $dump
```

Training and GPU scoring use PyTorch ROCm. The alignment precheck, fixed-input swap and CPU integration check can use CPU PyTorch. Use the recorded alignment file when reproducing the exact held-out test. The ignored local models directory holds gate weights, article manifest, exact sample indices, batch log, per-window evaluation and a run archive. The archive omits the base H-Net model and old multi-GB feature cache.
