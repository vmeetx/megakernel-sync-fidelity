# msaroufim/megakernels-vs-cuda-graphs: what it already measures
Clone: repos/megakernels-vs-cuda-graphs @ 2ff7b2f788b3fb5435328f7b7eab50d21a8de44d

| Item | Value | Source |
|---|---|---|
| Comparison | conventional 100-kernel graphs+PDL vs unmodified Hazy megakernel | README.md:34-35, RESULTS.md:65-67 |
| Hardware | H100 SXM 132 SM and H200; CUDA 12.8; drivers differ (580.159.04 / 570.133.20) | RESULTS.md:60-63, H100_PROTOCOL.md:7 |
| Model/workload | Llama-3.2-1B-Instruct BF16, batch 1, 32 in, 128 out, 127 timed decode steps, KV cap 16384 | RESULTS.md:19-22, docs/PROTOCOL.md:7 |
| Estimand | mean µs per decode step (mean of process means); throughput ratio = geometric mean, hierarchical bootstrap CI | RESULTS.md:12-13 |
| Result H100 | 979.51 vs 972.78 µs; Hazy +0.69% [0.67, 0.72] | RESULTS.md:9 |
| Result H200 | 794.74 vs 759.83 µs; Hazy +4.59% [4.50, 4.71] | RESULTS.md:10 |
| Design | 8 prompts x 3 fresh processes, 5 warmups + 10 timed, balanced AB/BA, serial on one GPU UUID | RESULTS.md:24-29 |
| Correctness | KL/NLL vs HF FP32; conventional passes, Hazy misses | RESULTS.md:33-49 |
| Rungs available | graph vs native mode (matched_final.py:39); `pdl` flag (kernels/candidate.py:21); PDL refuses < sm_90 (candidate.py:62-63) |
| Batch | batch 1 only: no batch parameter in candidate.py or Hazy latency demo (grep, 0 hits) | INFERRED from grep |

## What it does NOT measure (our extension)
1. The ladder rungs below graphs+PDL as a timed result: eager and graphs-without-PDL (flags exist but are not reported).
2. The intermediate rung: Hazy's own per-op routines launched as separate kernels under graphs+PDL.
3. A measured floor (read-only bandwidth probe); bubble attribution.
4. Any regime other than batch 1 (no batch axis, no model-size axis).
5. The historical vLLM/SGLang baseline (stated as out of scope, RESULTS.md:56).
Caveat it states itself: FP32 vs BF16 logits, so not an identical-arithmetic ablation (RESULTS.md:53-54).
