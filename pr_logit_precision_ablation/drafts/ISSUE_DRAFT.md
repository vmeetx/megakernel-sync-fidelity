DRAFT issue for msaroufim/megakernels-vs-cuda-graphs. Post only after the local 2×2 has run, and fill in the numbers.

> **PREMISE BROKEN: superseded on 2026-11-30.** The native HF BF16 reference also returns BF16 logits (transformers 4.48.3), so logit rounding largely cancels in the rule and cannot explain Hazy's excess. The mistake was our assumption, not anything in the source repos. Full explanation, including why we thought otherwise: `pr_logit_precision_ablation/README.md` (top note). The lead question is now `notes/DESIGN_F3_FENCE_COST.md`. Kept unedited below as a record.


**Title:** Is Hazy's fidelity miss output rounding? Results at matched logit precision

`docs/RESULTS.md` notes the arms differ in logit precision ("Conventional scratch/logits are FP32; Hazy logits
are BF16, so this is not an identical-arithmetic scheduling ablation"), and that Hazy's smaller H100 errors
have no established explanation. As part of an independent study of megakernels vs graphs, we ran that ablation on one H100 with the repo's unchanged checker and rule
(`reference/metrics.py`, `docs/PROTOCOL.md:13`) on the reserved prompts:

| | FP32 logits | BF16 logits |
|---|---|---|
| conventional | pass (shipped) | ____ |
| Hazy | ____ | miss (shipped) |

- Hazy FP32 was a local patch to the LM-head store plus the runtime buffer dtype. Its output cast to BF16
  reproduced shipped Hazy bit for bit, so only the final store changed.
- Conventional BF16 rounds the head output to BF16 values inside the FP32 buffer.
- Interaction (rounding effect on Hazy minus on conventional): ____.

If useful, we can open a one-change PR adding the conventional-arm option (`bf16_logits`, default off) so the
matched-precision check can be rerun from the repo. The Hazy side needs the runtime buffer dtype, so we left
it out, given AGENTS.md.

Credit: memory-ordering races in this kernel were reported by Shreshth Rajan (HazyResearch/Megakernels #16,
#17). All Hazy cells above ran on the same fence state: ____.
