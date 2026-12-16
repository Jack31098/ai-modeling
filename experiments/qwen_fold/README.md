# Qwen3 English one-boundary smoke

[Method and results](../../discussions/2026-12-15-Qwen3-English-one-boundary.md) · [Trained Base trace](results/qwen3-english-b14-20261215.json) · [Structural trace](results/qwen3-english-b14-20261215-structure-only.json)

The trained trace records **frozen Qwen3-0.6B-Base** on a Radeon 8060S. The user supplied the single weight file locally. Its size and SHA-256 matched the pinned revision. The earlier seeded random run remains a separate layout fixture. The trained entry point refuses to load a different checkpoint. Neither entry point downloads anything, trains parameters, or uses a previous model's learned head.

## Inputs and provenance

- [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd), Apache-2.0. The [config](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/config.json) parameters are explicit in assets.py. The single [weight file](https://huggingface.co/Qwen/Qwen3-0.6B-Base/blob/da87bfb608c14b7cf20ba1ce41287e8de496c0cd/model.safetensors) is 1,192,135,096 bytes. Its required SHA-256 is `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`.
- The default asset directory is `models/Qwen3-0.6B-Base/da87bfb608c14b7cf20ba1ce41287e8de496c0cd`. Its parent and the exact Hugging Face snapshot directory are also recognized. File size and SHA-256 are checked before model loading. The tokenizer JSON and tokenizer configuration must match their pinned Git blob IDs. [Revision-specific file manifest used for the two Git IDs](https://huggingface.co/flymy-ai/decision-fast-preview/blob/main/base-model.json). The tested local copies under `models/cola2/hf-db876b905cf7` matched both. Only the two verified tokenizer files are loaded. No chat template is applied.
- Transformers 4.57.6, tokenizers 0.22.2, safetensors 0.8.0, PyTorch 2.9.1+rocm7.2.1, Python 3.12.14. The local dependency directory is `models/cola2/deps`. The existing DLL preload helper is used on Windows. Both paths execute the native Transformers Qwen3 decoder in eager FP32.
- Keep the cached English bytes, old article manifest and [four-window source hashes](../ffn_gate/results/causal4-m1-20261215.json) from the [prior experiment](../ffn_gate/README.md). Only its corpus, metadata and GPU lock are reused. The first 192 native IDs of each window are the prefix. The next 16 are the fixed targets. The lower and upper caches consume the first 15 target IDs during teacher forcing.

## Entry points

Run in the checkout. The first command requires the official trained weights for fresh inference. The second explicitly requests a structural test. The tests compare the saved traces, check both caches, and recompute teacher qualification from the saved margins without running the model. A completed report is verified and reused. To reproduce from scratch use a separate checkout without the corresponding output JSON.

```powershell
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.smoke
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.smoke --structure-only
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m unittest experiments.qwen_fold.test_fold
```

The trained path first checks split versus native forward logits and per-layer K/V, then scores each of six interventions against the no-fold teacher. It records KL and NLL in nats per native token, first-step KL and post-first metrics. The post-prefill KV-only diagnostic inherits the dense first logit. It is therefore excluded from the first-token contrastive test. That test contains 12 English pairs, three per task. A pair qualifies only if both dense teacher margins are positive. Targets compare the first differing token of two names or the first digit of two numbers. Semantic results are omitted entirely from structural output.

## Inference-only fusion screen

[Report and module shortlist](../../discussions/2026-12-15-Qwen3-fusion-and-compensation-screen.md) · [Saved screen](results/qwen3-b14-fusion-screen-20261215.json)

The follow-up keeps the original trained trace for parity on the overlapping windows. It needs the same local assets and corpora. Use the existing entry point under the shared GPU lock. With a completed screen the first command verifies the saved output before model loading. An interrupted run can resume from the per-window and per-pair partial file. To reproduce fresh in a separate checkout, keep both original smoke traces and omit only the screen result and partial file.

```powershell
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.smoke --screen
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m unittest -v experiments.qwen_fold.test_fold experiments.qwen_fold.test_screen
```

The screen uses 24 fixed windows and 28 contrastive pairs. The report stores every rule and budget plan, G8 transfers, per-target scores, projection rows, KV inventories, synchronized timings, paired omissions and contrastive margins. Each value in `analysis.loo` uses the remaining 23 windows after excluding the keyed window. Metric order is KL then NLL. In `analysis.mina` each metric lists the two name targets followed by the other 14 as separate means. No raw corpus excerpts or weights are part of the trace. Tests reconstruct all control plans and contrastive IDs offline.

## Bounded merge-only training

[Protocol and results](../../discussions/2026-12-15-Qwen3-B14-rank8-corpus-pilot.md) · [Trace](results/qwen3-b14-r8-fit-20261215.json) · [Paired summary](results/qwen3-b14-r8-fit-20261215-summary.json)

The entry point uses the local Base snapshot, English caches, ROCm environment and GPU lock above. The first command verifies and reuses a completed report before model loading. With no report, it resumes the matching local progress file or fits four adapters in lockstep. A clean reproduction needs a separate checkout with the original assets and no prior fit report or progress file. Avoid concurrent GPU work.

```powershell
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.smoke --fit-r8
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.fit_report
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m unittest -v experiments.qwen_fold.test_fold experiments.qwen_fold.test_screen experiments.qwen_fold.test_fit
```

The report builder and audit tests perform no Base inference or training. Each paired entry uses the first arm minus the second, with arrays ordered KL then NLL. For each omitted window, the mean difference on the remaining windows is in `loo`. The saved model directory `models/qwen3-b14-r8-fit-20261215` is local and excluded from Git. It holds four final adapter safetensors files and the resumable optimizer state. The trace includes their adapter hashes, data and probe fingerprints, every update and all fixed validation checkpoints. No model weights or corpus excerpts are checked in.

## Paired CE training to 1,024 steps

[Scaling report](../../discussions/2026-12-15-Qwen3-B14-1024-paired-CE.md) · [Locked design](results/qwen3-b14-ce1024-20261215/design.json) · [Summary](results/qwen3-b14-ce1024-20261215/summary.json)

The two arms start fresh for each seed. They use exactly the same rule spans, full-ID minibatches, normalized features, parameter count, CE objective and schedule. A second seed requires a completed first pair. Each command below is local. The paired entry point takes the shared GPU lock, reuses completed traces and resumes partial progress. All scripts read existing assets only. Run the following from the project root.

```powershell
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.scale_data
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.smoke --scale-ce 120616
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.smoke --scale-ce 120617
& .\.venv-hnet\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.scale_report
& .\.venv-hnet\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.scale_chart
& .\.venv-hnet-rocm\Scripts\python.exe -B -X utf8 -u -m experiments.qwen_fold.scale_audit
```

The input builder reuses the previous English caches plus the local English Wikipedia shard in Downloads and the existing PG11 snapshot under `models/word-boundary-sources`. Source and token hashes must agree with the locked manifest. The local directory `models/qwen3-b14-ce1024-20261215` contains token IDs, per-seed console logs, optimizer states and per-arm adapter files for updates 0, 128, 512 and 1,024. For a fresh reproduction, use a separate checkout with these source assets, the locked design and no seed result JSON or local progress for the new run. Completed results, planning metadata, per-step CE and gradient norms, evaluation losses, KV counts, checkpoint hashes and probe margins are versioned. Raw excerpts, optimizer states and weights stay local.

The analysis and chart need only the committed result JSON files and NumPy. The full audit also checks local token IDs and checkpoint contents. It performs no Base forward pass. Both seeds use the same test windows. The analysis averages losses across seeds for each window before sampling document clusters.

## Interpreting recorded positions

Each row records the inclusive first ID index, last native ID index used as the rotary anchor, earliest observed decision index and rule type. Indices start at zero. Unclosed tokens are represented by individual tail rows available on arrival. The last query is always protected, so a multi-token group ending at the current query cannot be physically merged until a later query. The fixed baseline uses the row budget learned at the prefix seam, so its plan is released only at that seam. It divides closed history evenly, with adjacent widths differing by at most one, and retains the identical tail.

Only the last query at the accepted prefix and subsequent native suffix queries produce predictions. Earlier prompt logits are never recomputed as predictions. Lower layers operate in the original timeline. The upper physical causal mask and original rotary positions are separate. The snapshot is fixed during the short continuation. This is not an online rolling compactor or a speed benchmark.
