# 2×2 design: logit precision × arm, on Saroufim's accuracy check

> **PREMISE BROKEN: superseded on 2026-11-30.** The native HF BF16 reference also returns BF16 logits (transformers 4.48.3), so logit rounding largely cancels in the rule and cannot explain Hazy's excess. The mistake was our assumption, not anything in the source repos. Full explanation, including why we thought otherwise: `pr_logit_precision_ablation/README.md` (top note). The lead question is now `notes/DESIGN_F3_FENCE_COST.md`. Kept unedited below as a record.

Status: design and contracts only, no GPU run. Written 2026-11-30. Every code location was read in the primary copy (repos/megakernels-vs-cuda-graphs @ 2ff7b2f).

## Question
Does Hazy fail Saroufim's check because it rounds logits to BF16, or because its kernels drift numerically? Does the conventional arm pass only because it keeps FP32 logits?

## Facts the design rests on (primary sources)
- **Hazy, the only BF16 rounding of logits:**
  - The LM head accumulates in FP32 registers: `kittens::rv_fl<16> logits_rv` (`llama/megakernel/rms_lm_head.cu:59`).
  - It then stores into a BF16 shared tile: `sv_bf<16> &logits_smem_bf` (:56) via `warp::store(logits_smem_bf, logits_rv)` (:65).
  - That tile is TMA-stored to `g.logits` (:71-72), whose type is `gl<kittens::bf16, ...>` (`llama.cuh:89`).
- **Conventional arm:**
  - The head writes `prepared["output_logits"]`, allocated FP32 (`kernels/candidate.py:110`), via the `lmhead` projection (:161).
  - Its docstring: "Expose FP32 vocabulary logits; BF16 model weights/activations unchanged" (:178).
  - The protocol says this replaced "the previous final BF16 rounding" (`docs/PROTOCOL.md:31`), so a BF16-output version existed before.
- **The check:**
  - KL(FP32 reference ‖ arm) and absolute canonical-token NLL, each minus native Hugging Face BF16's error.
  - Pass when the upper bound of a paired, prompt-resampled 95% bootstrap interval is ≤ 0 (`PROTOCOL.md:13`).
  - Computed in Python floats (`reference/metrics.py:7-37`).
  - Prompts: 4 development / 8 reserved (`PROTOCOL.md:7`).
  - Reserved results may not guide the same candidate (:11).
- **Current outcome:** the conventional arm (FP32) passes; Hazy (BF16) fails. H100 Hazy excess KL is +1.1e-4 (`docs/RESULTS.md`, fidelity table).

## Cells
| Cell | Arm | Logits | How it's made |
|---|---|---|---|
| C32 | conventional | FP32 | as shipped |
| C16 | conventional | BF16 | C32's output rounded FP32→BF16→FP32 *after* the step, outside the timed graph. The graph and kernels are byte-identical to C32 |
| H16 | Hazy | BF16 | as shipped (7309cec) |
| H32 | Hazy | FP32 | contract: `rms_lm_head.cu:56,65` store into an FP32 tile, `llama.cuh:89` logits type float, and the host allocation of `g.logits` changes to FP32. Nothing else changes |
| K (control) | Hazy | BF16, made by casting H32's FP32 output | must equal H16 **bit for bit** |

**Why K exists:** H32's only legal difference from H16 is the final store. If casting H32 to BF16 doesn't reproduce H16 exactly, the patch changed more than the store, and every H32 result is void.
- C16 needs no such check: the cast happens after the same graph, so it is an emulation by construction.
- One residual assumption: the rounding mode of `warp::store` FP32→BF16 equals PyTorch's `.to(bfloat16)` (round-to-nearest-even). That is unverified. K tests it indirectly: if the modes differ, K fails.

## Estimands
Primary estimand: canonical KL excess, using shared token histories so the cells see identical inputs.
- Logit-precision effect: [(C16 − C32) + (H16 − H32)] / 2.
- Arm effect at FP32: H32 − C32. This is the kernel numerics, free of output rounding.
- Interaction: (H16 − H32) − (C16 − C32). Predicted ≈ 0 if rounding acts the same on both arms.
- Secondary: absolute canonical-token NLL, the same contrasts.
- Descriptive: actual-output (free-generation) checks and greedy agreement. Histories diverge across cells, so these are not used for contrasts.

## Predictions and refuters (written before any run)
| ID | Prediction | Refuted if |
|---|---|---|
| P1 | H32 passes Saroufim's criterion | H32's upper bound > 0. Then Hazy has real kernel drift beyond output rounding, which is news |
| P2 | C16 fails it | C16 passes. Then BF16 rounding alone can't fail the check, and Hazy's miss is elsewhere |
| P3 | the arm effect at FP32 is inside ±(the larger of the two arms' run-to-run spreads) | it lies outside |
| P4 | the interaction is ≈ 0 | its CI excludes 0 |
| P5 | the H32 store costs no speed: TOST within ±F (FP32 logits add about 0.25 MB per step vs about 2.47 GB of weights, INFERENCE; model size from memory) | the CI exits ±F |

Basis: toy rounding model in `notes/sims/hamilton_sims.py` S6. Rounding at BF16-sized steps gives KL of about 3e-5 (rerun 2026-11-30; earlier draft said 5e-5), a large fraction of Hazy's +1.1e-4. The toy is crude, so the predictions are weak, and that is exactly why each one has a refuter.

## Stages (sequential; each passes before the next)
| Stage | Action | Gate | Data |
|---|---|---|---|
| S0 | code read: confirm `rms_lm_head.cu:56-73` is the only point where logits become BF16 (search for other `bf16` writes to `g.logits`); confirm the checker consumes `g.logits` / `output_logits` and upcasts | another rounding point found → redesign | none |
| S1 | build H32 (you compile) | SASS differs from H16 only inside the LM-head instruction; full-hash diff, not one kernel (closes GC gap R6) | compile log |
| S2 | K check on the 4 development prompts, canonical histories | cast(H32) == H16 bit for bit at every step, or stop | pilot |
| S3 | C16 check | C16's graph and SASS hashes == C32's | hashes |
| S4 | pilot: all 4 cells, development prompts, 3 processes each | every cell has finite outputs; determinism (same process, same prompt → same bits) | pilot; guides nothing in S5 except "go / no-go" |
| S5 | confirm: reserved prompts, fresh processes (at least 3 per prompt, as Saroufim does), code + scorer frozen at a commit before the batch | evaluate P1–P4 with Saroufim's unchanged `reference/metrics.py` and criterion | CONFIRM (the only evidence) |
| S6 | speed side-cell H32 vs H16 with the GC gates (tenant watcher, quiet gate, UUID pin, sidecar, A/A control cell |s| ≤ 0.002, two clocks), ABBA | P5 by TOST | CONFIRM, own batch |

## Independence and stochasticity
- Numerics are close to deterministic, so the stochastic part is small. Each cell is still run in fresh processes to catch nondeterminism. If a process disagrees with itself across runs, that is a finding: it violates the protocol's determinism assumption (`PROTOCOL.md:19`).
- Development and reserved prompt sets never mix. Pilot outcomes may only stop the chain, never tune a threshold. The protocol already forbids post-hoc tolerance changes (:13).
- Only S6 is timing, and it uses the GC harness gates. S2–S5 need no timing gates.

## What each outcome means for whom
- **P1 and P2 both hold:** the check measures logit dtype, not scheduling.
  - Hazy can pass with a one-change PR (FP32 store).
  - Saroufim gets an explanation for "Hazy's smaller H100 errors have no established explanation" on the dtype side. His H200 discrepancy stays open, because we have no H200.
- **P1 fails:** Hazy's kernels drift numerically beyond rounding. That is the more interesting result. Next step is a per-layer comparison against the FP32 reference.
- **P2 fails:** the conventional arm would pass even with BF16 logits, so the check is less dtype-sensitive than the toy says, and Hazy's miss has another cause.

## Limits
- H100 only. Saroufim's H200 runs (where Hazy's errors are about 100× larger) are not reproducible by us.
- This measures numerical fidelity, not task accuracy (`docs/RESULTS.md`).
- Issues #15/#16 (missing release/acquire) could also perturb outputs. Run H16, H32 and K on the same fence state, and record it.
