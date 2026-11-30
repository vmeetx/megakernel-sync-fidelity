# PLAN v0 (no GPU runs without GO)

Phase 0, local RTX 3050 (cheapest): build the conventional harness with pdl=False (PDL refuses < sm_90, candidate.py:62); run R0/R1 plumbing and the correctness checker on a tiny prompt; build the R3 skeleton and the probe; verify that summarize gives REGIME_TABLE from fake raw timings. Hazy can't run (sm_90a only).

Phase 1, cluster H100 (medium): the full ladder R0-R4 + floor probe, Llama-1B b1, Saroufim protocol (8 prompts x 3 processes, ABAB).
- Prediction: R2/R4 within 5%; R1 -> R4 10-30%; R0 -> R4 >2x (LEVERS.md hypotheses).
- Refuter: R2 -> R4 gap >= 1.3x, or R3 ~ R4 (meaning "better kernels" explains all of it).
- Kill switch: Hazy or any rung fails to build unmodified, or SM count is not 132 (H100_PROTOCOL.md:7-9).
- Settles: 1.5x vs 98% decomposition; main graph = stacked bar R0..R4 + floor.

Phase 2 (medium/high): batch axis 1 -> boundary. BLOCKER: both harnesses are batch-1 only (REPO_AUDIT.md). Options: (a) MPK (mirage) supports batching, so its megakernel vs its own per-op path; (b) generalise conventional kernels to batch b and compare against R4 only at b=1. Model-size axis only if MPK makes it cheap.

Contracts for your code:
C1 R3 runner: input = Hazy instruction stream for one layer (megakernels/demos/latency/instructions.py, scheduler.py) + the same weights/KV as R4. Output = one standalone __global__ per opcode (llama/megakernel/matvec_adds.cu, upgate.cu, rms_matvec_rope_append.cu, attention_partial.cu, attention_reduction.cu, rms_lm_head.cu), launched in order inside a CUDA graph with the PDL attribute as in kernels/projection.cu:102, with the same logits tensor checked by reference/check_execution.py.
C2 probe: input = buffer >= 4x L2, dtype bf16. Output = GB/s read-only, %globaltimer per CTA + events.
C3 sass hash: input = built .so per rung. Output = sha256 of cuobjdump -sass, written into the source inventory.
C4 summarize: input = raw per-step timings JSON from all rungs. Output = REGIME_TABLE.md + 2 PNGs.

Phase 3 optional, rented H100 with profiling (high): DRAM bytes/step to verify the floor bytes. Your decision.

Open decisions: Phase 2 route (a) or (b); rented session yes/no; whether to file the PR before or after Phase 1 data.
