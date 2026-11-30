# Contracts (input → output)

> **PREMISE BROKEN: superseded on 2026-11-30.** The native HF BF16 reference also returns BF16 logits (transformers 4.48.3), so logit rounding largely cancels in the rule and cannot explain Hazy's excess. The mistake was our assumption, not anything in the source repos. Full explanation, including why we thought otherwise: `pr_logit_precision_ablation/README.md` (top note). The lead question is now `notes/DESIGN_F3_FENCE_COST.md`. Kept unedited below as a record.

Locations are paths in msaroufim/megakernels-vs-cuda-graphs @ 2ff7b2f, under `llama/`.
These contracts describe behaviour only. The implementation is written by the experimenter.

## C1. H32: Hazy stores FP32 logits
- **Change:**
  - `megakernel/rms_lm_head.cu:56` and `:65`: store `logits_rv` (FP32, `:59`) into an FP32 shared tile instead of `sv_bf<16>`.
  - `:71-72`: the TMA store target becomes FP32.
  - `megakernel/llama.cuh:89`: `logits_t` element type becomes float.
  - Allocate the host-side `g.logits` buffer as FP32.
  - Shared-memory use of the head instruction doubles for this tile. Check it still fits in the page.
- **Input:** the same weights, prompts, prefix KV and token history as H16.
- **Output:** `g.logits` FP32 [vocab], equal to H16's pre-rounding accumulator.
- **Asserts:**
  - Every other instruction's SASS is byte-identical to H16 (full-binary diff, per function).
  - `output_logits()` dtype == float32.
  - Finite outputs.

## C2. K: bit-identity control
- **Input:** H32 logits for every canonical step on the 4 development prompts, and H16 logits for the same steps.
- **Output:** PASS iff `H32.to(torch.bfloat16)` equals H16 bitwise at every step.
- **Note:** this also tests that the store's FP32→BF16 rounding mode equals PyTorch's (round-to-nearest-even is assumed but unverified).

## C3. C16: conventional arm, BF16-rounded output
- **Input:** C32's `output_logits` after each step (FP32, `kernels/candidate.py:110`).
- **Output:** `x.to(torch.bfloat16).to(torch.float32)`, applied outside the timed graph, then given to the checker.
- **Assert:** graph and SASS hashes are identical to C32's.

## C4. Scoring
- **Input:** each cell's logits for every canonical step, prompt and process.
- **Output:** per cell, the repo's KL and absolute-NLL errors minus native HF BF16's, with paired prompt-bootstrap 95% intervals.
- **Tool:** `reference/metrics.py` and the rule in `docs/PROTOCOL.md:13`, unchanged.
- **Contrasts:**
  - Precision effect = [(C16−C32) + (H16−H32)] / 2.
  - Arm effect = H32 − C32.
  - Interaction = (H16−H32) − (C16−C32).
  - Each contrast is bootstrapped by prompt, with processes averaged within prompt (`PROTOCOL.md:21`).

## C5. Speed side check
- **Input:** H16 and H32 graph replays at the repo's workload (32 in, 128 out, 127 timed steps).
- **Output:** per-step µs for each arm.
- **Statistic:** TOST of the throughput ratio within ±F.
- **Run conditions:** one GPU by UUID, no other process on it, balanced AB/BA order. F comes from an A/A run of H16 against itself.
