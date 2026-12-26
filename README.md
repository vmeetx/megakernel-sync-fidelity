# megakernel-sync-fidelity

Design of an independent study of cross-SM synchronization in the HazyResearch low-latency Llama-3.2-1B megakernel.
It asks two things:

- what correct memory ordering costs;
- whether the missing ordering affects numerical fidelity.

**Status: design only. There are no GPU results.** This repository holds the design, small toy models, extracted tables
and the pinned patch the study would use.

The comparison is against a CUDA Graphs + PDL baseline, using the harness from
[msaroufim/megakernels-vs-cuda-graphs](https://github.com/msaroufim/megakernels-vs-cuda-graphs) @ `2ff7b2f`
(vendored kernel: Hazy `7309cec`). The study is not affiliated with any of these projects.

## Baseline facts (from that repository)

- **Workload:** batch 1, BF16, 32 prompt tokens, 128 output tokens (127 timed decode steps), CUDA Graph replay, KV
  capacity 16384.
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

- There are 6 live arrive sites and 11 poll sites. The fences at `upgate.cu:114`, `matvec_adds.cu:172`,
  `rms_matvec_rope_append.cu:158`, `attention_reduction.cu:331` and `attention_partial.cu:642` are commented out.
- A relaxed RMW paired with a volatile load does not synchronize under the PTX memory model.

Reported in the issues of HazyResearch/Megakernels:

- **#15 (TanishGudise):** on stock H100, 26/1000 generations had a token more than 1.0 logit off; with the patch,
  0/1000. The release/acquire patch costs +4.9%, and a deferred release +3.8%.
- **#16 (ShreshthRajan, syncsan):** 7 racing pairs. Release counters plus acquire polls cost +9.2%; full
  `fence.acq_rel.gpu` costs +15.5%.
- **#17:** a shared-memory WAW race on the `skip_attn_reduction=True` path. Out of scope here.

## Hypotheses

The study has four arms:

- **U:** stock.
- **R:** `third_party/syncsan_patch/patch.py acqrel`, which rewrites the arrives to `red.release.gpu.global.add.s32`
  and the polls to `ld.acquire.gpu.global.b32`.
- **D:** the deferred release from #15.
- **G:** the conventional graphs + PDL arm.

| ID | Prediction | Refuted if |
|---|---|---|
| P1 | release/acquire (R) costs more than 0.69% over stock (U), so the megakernel loses to the graphs arm on H100 | the R−U CI is at or below 0.69%, or R still beats graphs |
| P2 | U produces wrong tokens natively at a low rate; R produces none | U = 0/N with N excluding 1.8%; or R > 0 |
| P3 | R lowers the megakernel's excess KL under the repository's rule | the R and U excess-KL CIs overlap |
| P4 | the deferred release (D) costs between U and R | D costs more than R, or less than U |

## Method

1. SASS diff of U against R. Only the `RED` and `LD` forms at the listed sites may change.
2. Wrong-token rate and fidelity, with no timing.
3. An A/A run on one idle H100 gives the noise floor F. The speed question is answered only if F < 0.69%.
4. Pilot on the 4 development prompts.
5. Confirmation on the 8 reserved prompts, with ≥ 3 fresh processes per prompt and TOST against F.

Open question: whether consumers that read by TMA need `fence.proxy.async` after `ld.acquire`. #15 keeps it; #16 omits it.

## Contents

| Path | Content |
|---|---|
| `sims/design_sims.py` | Toy models of the fidelity test, SM sharing, fence cost and attention split |
| `sims/decode_cost_sims.py` | Toy models of decode cost |
| `sims/logit_rounding_toy.py` | Toy estimate of the KL caused by rounding logits to BF16 |
| `data/fig6_words.tsv` | Words and coordinates from Fig. 6 of the [Together Compiler post](https://www.together.ai/blog/together-compiler), extracted with `tools/fig_words.py` |
| `data/zoo_rounds.tsv` | Per-round decode times from the megakernel-zoo baseline files, made with `tools/zoo_rounds.py` |
| `tools/` | The extraction scripts; `fig_words.py` needs PyMuPDF |
| `third_party/syncsan_patch/` | The patch from #16, pinned at syncsan `4e444a8`, Apache-2.0, unmodified |

The toy models need only the Python standard library. Their outputs are not measurements.

## Credit

- The races and fixes: TanishGudise (#15) and ShreshthRajan (#16, #17).
- The harness and protocol: Mark Saroufim.
- The kernel: HazyResearch.
