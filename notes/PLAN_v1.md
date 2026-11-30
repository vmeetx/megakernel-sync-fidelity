# PLAN v1: hunting for a decisive megakernel win (no GPU runs without GO)

## First candidate: gpt-oss-20b, batch 1, 1x H100 SXM (REGIME_SEARCH rank 1)
- Megakernel arm: zoo track-A engine, engines/gpt-oss-20b_h100/offline-a (mk_kernel at mk.cu:1011; step() api.py:407, generate() api.py:423). Build route = zoo kit's existing engine; MPK and Hazy are not needed for this regime.
- Prediction: megakernel >= 1.15x faster than the strongest baseline (mean in-process µs/token, b1, 64-token prompt, 1024 greedy tokens).
- Refuter: margin < 1.05x, or R3 (the megakernel's phases as separate kernels) within 5% of R4. That would mean "better kernels", not megakernel execution.
- Control regime, same session: Qwen3-8B b1 (engine exists, engines/qwen3-8b_h100/offline-a). Predicted to tie (< 5%) against a tuned baseline. If the control also shows a large margin, suspect the baseline, not the regime.

## Baseline definition (strongest fair)
Best of, measured in the same session: (a) vLLM 0.32.0 recipe flags, (b) SGLang 0.5.23, (c) our graphs+PDL path (contract C1). All arms use on-GPU greedy argmax, the in-process estimand (no HTTP), and the same stream discipline. HTTP numbers kept as a secondary column only.

PROPOSED (A8, not decided): for any claim about megakernel EXECUTION, R3 (C3: the megakernel's own phases launched as separate kernels under graphs+PDL) replaces C1 as the strongest fair baseline. It holds kernel quality fixed, so R4 - R3 isolates execution. C1 is then needed only for a system-level claim ("beats PDL-enabled vLLM"). Cost: C3 is cheaper than C1 (the phase code exists); its risk is that phases written for a persistent kernel may run worse standalone, which biases toward the megakernel. Mitigation: report R3 per-phase spans next to R4's (M3).

## Numeric parity
Both arms must pass the zoo gate: rel-L2 median/p99 <= 2x HF BF16 vs FP64, KL <= 4x, top-1 within 1 pt, hidden set, timed-run logits (kernel_eval.py:74-113, :316-427). Same expert precision: the baseline must not quantize expert inputs if the reference doesn't (check vLLM's gpt-oss path; Inkling precedent README.md:233-235). The Llama-1B/Hazy parity problem (RESULTS.md:47, :53) is avoided by leaving Hazy out of this regime.

## Ladder (same session, ABAB, warmup first, clocks/power logged)
R0 HF eager -> R1 graphs -> R2 graphs+PDL (C1) -> R3 zoo phases as separate kernels under graphs+PDL (C3) -> R4 zoo megakernel step() -> R4' generate() (R-B). Floor = weight bytes read per token / read-only probe BW (C4).

## Confirmation run protocol
After the search: write settings (commits, flags, GPU UUID, clocks, prompts, n, estimand) to REGIME_SEARCH.md and commit BEFORE the run; fresh session and fresh processes; >= 3 processes x ABAB; only these numbers are headline numbers. One script (C5) regenerates every number and graph from the raw timings; sha256 of cuobjdump -sass per binary.

## Boundary
b1 -> b8 with the same arms (the zoo engine caps at 8, README.md:354).

## Contracts for your code
C1 graphs+PDL gpt-oss-20b: input = HF checkpoint (MXFP4 experts as stored), tokens, position. Output = per-step logits + on-GPU argmax, captured as a CUDA graph, every kernel launched with programmatic stream serialization as in megakernels-vs-cuda-graphs/llama/kernels/projection.cu:102 (trigger :118, wait :121). Lands as a new study dir in megakernels-vs-cuda-graphs.
C2 in-process timer for zoo engines: input = Engine(model_dir, max_batch, max_context) (api.py:219). Output = µs/token via CUDA events on engine._stream() (api.py:387), for step() and generate(), plus logits for the gate.
C3 R3 split: input = the phase bodies inside mk_kernel (mk.cu:1011 onward). Output = one __global__ per phase, same arguments, launched in phase order under graph+PDL; same logits.
C4 read-only probe: input = bf16 buffer >= 4x L2. Output = GB/s, %globaltimer per CTA + CUDA events.
C5 summarize: input = raw timings JSON for all arms. Output = REGIME_SEARCH rows, REGIME_TABLE.md, 2 PNGs.

## Ordinal cost
Local 3050 plumbing (low; the zoo engines are sm_90a, so on the 3050 only C1 without PDL, C4 and C5 can run) < H100 search (medium) < C1 build (high) < confirmation (medium).

## Open decisions
1. Build C1 yourself, or accept vLLM/SGLang as the best available baseline (weaker claim).
2. H100 access for a 20B model (memory ~13 GB INFERRED, fits).
