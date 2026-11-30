# Measurement design (light tier)

Estimands, fixed before running: batch 1 = mean per-token decode latency (µs/step, mean of process means, as in the Saroufim repo, RESULTS.md:12). Throughput = tokens/s at a stated batch.

Floor = weight bytes / BW of a READ-ONLY streaming probe (each thread reads and reduces into a register, one store per CTA), same GPU and session, run before and after the ladder. Bytes counted: weights only (primary); weights + KV + activations reported as a second line.

Ladder (same session, ABAB-interleaved, 5 warmups, clocks/power logged per run boundary like H100_PROTOCOL.md:30-31):
R0 eager: matched_final.py --mode native (exists)
R1 graphs, no PDL: candidate.py `pdl=False` (exists, flag at :21)
R2 graphs + PDL: current baseline (exists)
R3 Hazy per-op routines as separate kernels under graphs+PDL: MISSING, needs your code (contract in PLAN_v0)
R4 full Hazy megakernel (exists)

Timing: CUDA events on the timing stream for all rungs (existing harness). Ours (R3, probe): also in-kernel %globaltimer per CTA start/end. Hazy has a timings store (Megakernels/include/controller/timings_store.cuh) for per-instruction attribution.
Bubble attribution: R3/R4 via per-CTA timestamps. R0-R2 cuBLAS/Triton: nsys per-kernel start/end if it works on the cluster, plus a wave-model estimate LABELLED estimate.
Correctness: the existing KL/NLL checker against the HF FP32 reference for every rung, on actual timed outputs (docs/PROTOCOL.md:19). Binary hash: extend tools/source_inventory.py with cuobjdump -sass sha256 per rung.
Reproducibility: one script turns raw timings into REGIME_TABLE + graphs (extend llama/benchmarks/summarize.py).

Alternatives considered, and why not: %clock64 (scales with SM clock, not wall time); nsys as the primary timer (adds overhead, unknown under plain contexts on the cluster); a copy bandwidth probe (counts write traffic, wrong floor for read-only decode); spec bandwidth (unmeasured, Hazy's fault 2); cached-output correctness (can't catch stale replay); building our own harness (duplicates a harness that is already correct and peer-visible, so we extend it as a PR instead).
