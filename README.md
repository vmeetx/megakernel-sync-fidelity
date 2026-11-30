# megakernel-sync-fidelity

This is an independent study of cross-SM synchronization in the HazyResearch low-latency Llama-3.2-1B megakernel.
It asks two things:
- what correct memory ordering costs;
- whether the missing ordering affects numerical fidelity.

It measures the megakernel against a CUDA Graphs + PDL baseline, using the harness from
[msaroufim/megakernels-vs-cuda-graphs](https://github.com/msaroufim/megakernels-vs-cuda-graphs) @ `2ff7b2f`
(vendored kernel: Hazy `7309cec`). The study is not affiliated with any of these projects.

## Baseline facts (from that repo)
- **Workload:** batch 1, BF16, 32 prompt tokens, 128 output tokens (127 timed decode steps), CUDA Graph replay, KV capacity 16384.
- **Speed:** the megakernel's decode throughput is +0.69% on H100 and +4.59% on H200 (`README.md:12-13`).
- **Fidelity rule** (`llama/docs/PROTOCOL.md:13`):
  - It compares KL(FP32 ref ‖ arm) and absolute canonical-token NLL, each minus the native HF BF16 error.
  - It passes when the upper bound of a paired prompt-bootstrap 95% interval is ≤ 0.
  - The megakernel does not pass (`llama/docs/RESULTS.md`).

## The race
Every producer → consumer handoff between SMs in the vendored kernel (`llama/megakernel/*.cu`) has the same shape:

```
producer: tma::store_async → store_async_wait (cp.async.bulk.wait_group 0) → atomicAdd(&g.Bar[...])   // relaxed RED
consumer: while (*(volatile int*)&g.Bar[...] < N) __nanosleep(); → TMA / cp.async / ld.global reads
```

- There are 6 live arrive sites and 11 poll sites. The fences at `upgate.cu:114`, `matvec_adds.cu:172`, `rms_matvec_rope_append.cu:158`,
  `attention_reduction.cu:331` and `attention_partial.cu:642` are commented out.
- A relaxed RMW paired with a volatile load does not synchronize under the PTX memory model.

**Reported:**
- **HazyResearch/Megakernels #15 (TanishGudise):** on stock H100, 26/1000 generations had a token more than 1.0 logit off; with the patch, 0/1000.
  The release/acquire patch costs +4.9%, and a deferred release +3.8%.
- **#16 (ShreshthRajan, syncsan):** 7 racing pairs. Release counters plus acquire polls cost +9.2%; full `fence.acq_rel.gpu` costs +15.5%.
- **#17:** a shared-memory WAW race on the `skip_attn_reduction=True` path. Out of scope here.

## Hypotheses (preregistered, `notes/DESIGN_F3_FENCE_COST.md`)
| ID | Prediction | Refuted if |
|---|---|---|
| P1 | release/acquire (R) costs more than 0.69% over stock (U), flipping R vs graphs on H100 | the R−U CI is at or below 0.69%, or R still beats graphs |
| P2 | U produces wrong tokens natively at a low rate; R produces none | U = 0/N with N excluding 1.8%; or R > 0 |
| P3 | R lowers the megakernel's excess KL under the repo rule | the R and U excess-KL CIs overlap |
| P4 | the deferred release (D) costs between U and R | D costs more than R, or less than U |

**Arms:**
- **U:** stock.
- **R:** `third_party/syncsan_patch/patch.py acqrel`, which rewrites the arrives to `red.release.gpu.global.add.s32` and the polls to `ld.acquire.gpu.global.b32`.
- **D:** #15's deferred release.
- **G:** the conventional graphs + PDL arm.

All four arms run under the harness's unchanged runner, with R and D committed on a local branch, so its pins and clean-tree checks hold.

## Method
- **Stages:**
  1. SASS diff U vs R; only the `RED` and `LD` forms at the listed sites may change.
  2. Wrong-token rate and fidelity, with no timing.
  3. An A/A floor F on one UUID-pinned, quiet H100. The speed question proceeds only if F < 0.69%.
  4. Pilot on the 4 development prompts.
  5. Confirm on the 8 reserved prompts, with ≥ 3 fresh processes per prompt, a frozen commit, and TOST against F.
- **Open review item:** whether consumers that read by TMA need `fence.proxy.async` after `ld.acquire`. #15 keeps it; #16 omits it.
- **Stack:** H100 80GB HBM3, nvcc 12.8, host torch 2.6.0+cu124. This differs from the harness's NGC 25.03, but all arms share it.

## Status
Design only. No GPU results yet.

A superseded logit-precision design is kept in `pr_logit_precision_ablation/`. Its premise failed because transformers 4.48.3 returns logits in the model dtype,
so the native BF16 reference also rounds logits to BF16.

## Layout
- `notes/sims/`: toy models, not measurements.
- `third_party/syncsan_patch/`: #16's patch, pinned at syncsan `4e444a8`, Apache-2.0, unmodified.
- `data/`, `tools/`: extracted tables and the scripts that made them.

Numbers carry a file:line source or are labelled INFERRED.

## Credit
- The races and fixes: TanishGudise (#15) and ShreshthRajan (#16, #17).
- The harness and protocol: Mark Saroufim.
- The kernel: HazyResearch.
