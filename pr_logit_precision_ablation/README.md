# Logit-precision ablation: is the megakernel's fidelity miss numerics or output rounding?

> **PREMISE BROKEN: superseded on 2026-11-30. Kept as a record of our reasoning.**
>
> **What we assumed.** Hazy's logits are BF16 (`llama/megakernel/llama.cuh:89`) and the conventional arm's are FP32
> (`kernels/candidate.py:110`). We assumed the rule's native Hugging Face BF16 reference had FP32 logits, so BF16 rounding
> would show up only in Hazy's error. On that assumption, our toy model (KL about 2.6e-5 from rounding, against Hazy's +1.1e-4 excess)
> made rounding look like a large share of the miss.
>
> **Why that seemed reasonable.** The repo itself names logit precision as the arms' one known arithmetic difference
> (`llama/docs/RESULTS.md:53-54`). Older Hugging Face versions upcast logits to FP32 inside the model, and we did not
> check the pinned version before designing.
>
> **What broke it.** The pinned version, transformers 4.48.3, returns logits in the model's dtype. `LlamaForCausalLM.forward`
> says "do not upcast them to float" and applies no cast before returning. So the native BF16 reference also rounds logits to
> BF16, the rounding largely cancels when the rule subtracts the native error, and it cannot explain Hazy's excess.
> - We read this in the v4.48.3 source. The runtime dtype is recorded by `reference/generate.py:91` and has not been checked by us yet.
> - The toy rerun is `notes/sims/fronts_sims.py` (F1b).
>
> **The mistake was ours.** Nothing in Saroufim's repo is wrong here; it discloses the precision difference and does not claim
> rounding explains anything.
>
> **What survives.**
> - A one-run check of the recorded native dtype.
> - A neutral observation for the issue: under this rule, an arm that keeps FP32 logits starts slightly ahead of a BF16 reference, which is useful context for reading the fidelity table.
> - The lead question moved to whether the cross-SM races explain part of the miss: `notes/DESIGN_F3_FENCE_COST.md`.
>
> Everything below is the original plan, unedited apart from this note. Do not run it as written.

An independent study with its own question, design and hardware. It is not affiliated with, or funded or
reviewed by, the authors of any repository or post cited here. Their public code is the subject of the
measurement: [msaroufim/megakernels-vs-cuda-graphs](https://github.com/msaroufim/megakernels-vs-cuda-graphs) @ `2ff7b2f`
and the HazyResearch megakernel it benchmarks.
Status: design, contracts and draft patches. Nothing applied, compiled or run.

## Our question
When does a megakernel really beat a tuned CUDA Graphs + PDL baseline, once every confound is named? We test
it on the most carefully controlled public comparison we found:

- The megakernel is +0.69% faster on H100 and +4.59% faster on H200 (`README.md:12-13`).
- The megakernel misses the numerical-fidelity rule (`llama/docs/RESULTS.md`, "Numerical fidelity"), so
  neither result is an accuracy-matched win.
- The repo states the gap itself (`RESULTS.md:53-54`): "Conventional scratch/logits are FP32; Hazy logits are BF16, so this is not
  an identical-arithmetic scheduling ablation. Per-feature speedups need ablations" (`RESULTS.md`).
- It also says "Hazy's smaller H100 errors have no established explanation" (`RESULTS.md:49`).

Our study needs that ablation before any speed result can count as accuracy-matched, so we run it ourselves.
The repo invites this kind of work, describing its code as something "others can run, inspect and extend"
(`README.md:8`). Anything we send upstream is an optional by-product, and it never changes either headline arm.

## Is this the right thing to do? Checks we made before drafting
1. **Is it the question that matters?** Yes. Until the fidelity miss is explained, every speed number in the
   repo carries an asterisk.
2. **Would the obvious PR (Hazy with FP32 logits) be right?** No. Three reasons, all from primary sources:
   - The Hazy logits buffer is allocated by the fetched Hazy Python runtime with its default dtype (Hazy
     `megakernels/demos/latency/scheduler.py:46-47`, `:91`). That code is outside this repo.
   - `llama/AGENTS.md:32` asks contributors to preserve the Globals/schedule interface.
   - The headline is the "original unmodified HazyResearch kernel". Changing its output precision changes
     what that arm is.

   So Hazy-with-FP32 is a **local experiment**, reported in an issue, not a PR.
3. **What can be a clean single-change PR?** An opt-in option on the conventional arm that rounds its head
   output to BF16 values while keeping the FP32 buffer:
   - Only `llama/kernels/` changes, which AGENTS.md allows.
   - The harness and interface stay as they are.
   - The default is off, so no published number moves.
   - It lets anyone rerun the matched-precision check from the repo.
4. **Order:** evidence first, PR second. We run the 2×2 locally, post the results as an issue, and open the
   PR only if the maintainer wants the option. A merged knob without evidence would be clutter.
5. **Neutrality:** the outcome may help either arm.
   - If Hazy passes at FP32, the megakernel gets its first accuracy-matched result.
   - If it still fails, its kernels drift.
   - We report whichever happens.
6. **Confounds we must not hide:** the megakernel has reported memory-ordering races (Shreshth Rajan,
   HazyResearch/Megakernels #16, #17). All Hazy cells run on one recorded fence state, and the issue says so.

## What has to be shown
| ID | Claim | Refuted if |
|---|---|---|
| P1 | Hazy with FP32 logits (H32) passes the repo's rule | upper bound > 0: Hazy drifts beyond output rounding |
| P2 | The conventional arm with BF16-rounded logits (C16) fails it | C16 passes: BF16 rounding alone cannot fail the rule |
| P3 | The arm difference at FP32 (H32 − C32) is small | it exceeds the larger arm's run-to-run spread |
| P4 | Rounding acts alike on both arms (interaction ≈ 0) | the interaction CI excludes 0 |
| P5 | The precision changes cost no measurable time | the TOST interval leaves ±F (A/A floor) |

Control K: H32's output cast to BF16 must equal shipped Hazy bit for bit. Otherwise the patch changed more
than the store, and every H32 number is void.

Basis for the predictions: `toy/logit_rounding_toy.py` puts the KL caused by BF16-sized rounding at about 3e-5.
Hazy's measured H100 excess KL is about 1.1e-4. Rounding could be a large share of the miss but not
obviously all of it, so P1 and P2 are real tests.

## Contents
| File | What |
|---|---|
| `CONTRACTS.md` | input → output contracts for every cell, the control, scoring and the speed check |
| `PREREG.md` | fields to fill and freeze before the confirm run |
| `drafts/01_conventional_bf16_logits_option.patch` | **PR candidate**: `bf16_logits` option (default off), MODE 7 head store |
| `drafts/02_hazy_fp32_logits_LOCAL_ONLY.patch` | the H32 cell, local only (needs the runtime buffer dtype) |
| `drafts/ISSUE_DRAFT.md` | the issue to post once the 2×2 has run |
| `toy/logit_rounding_toy.py` | the rounding toy model (not a measurement) |

## Plan, in order
Each step must pass before the next one runs.
1. Review both draft patches by hand. Diff the SASS: MODE 7 may differ from MODE 5 only in the final store,
   and H32 may differ from H16 only in the LM-head instruction.
2. Control K on the 4 development prompts.
3. Pilot, all four cells, development prompts: go / no-go only.
4. Confirm on the 8 reserved prompts, fresh processes, code and scorer frozen, using the repo's own
   `reference/metrics.py` and rule, unchanged.
5. Speed side check on one H100 with an A/A floor.
6. Post the issue with the numbers. Open the PR only if wanted.

## What stays out of anything we send upstream
Our calibration and validity apparatus, the toy model, and the H32 patch (its results go in the issue, not
the code). The PR carries one change.

## Related, not part of this work
- Hazy's attention split-K exists but is disabled (`num_attention_partitions = 1`, Hazy
  `scheduler.py:277`). That is a separate long-context study.
- Separate-kernel reconstructions with enforced memory ordering: Qiang et al., arXiv:2611.00495.
