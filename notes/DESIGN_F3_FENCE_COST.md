# F3: does the megakernel's H100 win survive correct synchronization?
Independent study. Status: design only, no GPU run. Written 2026-11-30. Code locations read in
repos/megakernels-vs-cuda-graphs @ 2ff7b2f (vendored megakernel) and HazyResearch/Megakernels issues #15-#17 (via gh, 2026-11-30).

## Question
Saroufim's megakernel arm is the stock Hazy kernel, and its H100 win is +0.69% (`README.md:12`). That kernel hands data between
SMs with a relaxed `atomicAdd` and a volatile poll, which the PTX memory model does not order. Two questions follow:
1. **Speed:** with correct release/acquire, is the megakernel still faster than the graphs+PDL arm on H100?
2. **Fidelity:** does the race explain part of Hazy's failed numerical check (+1.1e-4 excess KL, `llama/docs/RESULTS.md`)?

Q2 replaces the old 2×2 premise. HF 4.48.3's native BF16 baseline also returns BF16 logits
(`LlamaForCausalLM.forward`: "do not upcast them to float"; no cast before return, read from the v4.48.3 source on the web), so logit rounding
cancels in the rule and cannot be Hazy's excess (notes/sims/fronts_sims.py F1b).

## Facts (primary sources)
- **The unordered handoffs, in Saroufim's vendored copy:**
  - Arrives: relaxed `atomicAdd(&g.Bar...)` at `attention_partial.cu:658, :664`, `attention_reduction.cu:334`, `matvec_adds.cu:174`,
    `rms_matvec_rope_append.cu:161`, `upgate.cu:117`.
  - Commented-out fences at `upgate.cu:114`, `matvec_adds.cu:172`, `rms_matvec_rope_append.cu:158`, `attention_reduction.cu:331`, `attention_partial.cu:642`.
  - Polls: `(volatile int *)&g.Bar` at `attention_partial.cu:314, :321, :398`, `attention_reduction.cu:184-193`, `matvec_adds.cu:129`,
    `rms_lm_head.cu:32`, `rms_matvec_rope_append.cu:54`, `upgate.cu:36`.
  - #16 counts 7 arrives and 11 polls. The patch's regex (`third_party/syncsan_patch/patch.py:43`) hits 7 `atomicAdd(&g.Bar` sites in the
    vendored copy, but one is inside a comment (`attention_reduction.cu:323`). So there are **6 live release sites**, and the poll regex (`:45`) hits **11**
    (counted 2026-11-30 by reimplementing the two regexes; the script itself was not run).
- **Real wrong outputs (#15, TanishGudise):**
  - Stock 7309cec, no canary, one H100: 26/1,000 generations had a token more than 1.0 logit off the reference (Wilson 95% [1.8%, 3.8%]).
    With their patch: 0/1,000 (Fisher p = 2.5e-8).
  - Their patch cost +4.9% decode at batch 1 (1.0078 → 1.0568 ms/token).
  - A deferred-release variant cost +3.8%. It has no consumer acquire, so it is not formally a release/acquire pair.
  - With the patch, decode is still not reproducible run to run: 16 distinct sequences in 100 runs. That is mostly split-K order.
- **Formal fix (#16, ShreshthRajan):**
  - Counters as `red.release.gpu.global.add` and polls as `ld.acquire.gpu`: 0 pairs reported by syncsan, +9.2% (136.2 vs 124.7 ms per 128 tokens).
  - Full fences instead: +15.5%.
  - The commented fence at `attention_partial.cu:642` sits before `store_async_wait()`, so uncommenting it alone does not order the store.
- **#17:** a shared-memory write-write race on the `skip_attn_reduction=True` path. No wrong output was seen. Out of scope here; record its state.
- **The conventional arm has its ordering at kernel boundaries.** INFERRED from CUDA's PDL semantics (`griddepcontrol.wait` waits for the prerequisite grid's completion and memory flush). Verify in the CUDA programming guide before relying on it.
- **Fork compatibility:**
  - The vendored kernel lives in Saroufim's repo (`llama/megakernel/`) and is overlaid onto the pinned runtime (`upstream/vendor.py`).
  - A fenced variant committed on a local branch of his repo keeps the upstream pins and the clean-tree checks (`reproduce.py:30-38`, `:65`).
  - So both arms can run under his unchanged runner. This is the property the 2×2's H32 cell lacked.

## Arms
| Arm | What | Source of the change |
|---|---|---|
| U | stock megakernel, as Saroufim ships it | none |
| R | release/acquire on the 6 live arrives and 11 polls | #16's patch, `acqrel` mode: `third_party/syncsan_patch/patch.py` (syncsan @ 4e444a8, `reproduce/hazy/patch.py`, Apache-2.0) |
| D (secondary) | #15's deferred release | #15's diff, as posted |
| G | conventional graphs+PDL arm | none |

We don't write our own fence patch. We use the published ones, with credit, so that the result is about their fix, not ours.

## Predictions and refuters (written before any run)
| ID | Prediction | Refuted if |
|---|---|---|
| F3-P1 | R is slower than U by more than 0.69%, so R vs G flips sign on H100 | R−U cost CI lies at or below 0.69%, or R still beats G |
| F3-P2 | U shows wrong tokens natively at a low rate; R shows none | U is 0 out of N with N large enough to exclude #15's 1.8% lower bound; or R > 0 |
| F3-P3 | R reduces Hazy's excess KL under the repo rule | R's excess KL CI overlaps U's: the race is not the fidelity miss |
| F3-P4 | D's cost lies between U and R | D costs more than R, or less than U |

Basis: the toy (`notes/sims/fronts_sims.py` F3) shows any cost above 0.69% flips the sign. The reported costs (4.9%, 9.2%) came from other harnesses,
and may be smaller under Saroufim's graph-replay protocol. That is why P1 is a real test.

## Stages (sequential; each passes before the next)
| Stage | Action | Gate | Data | Needs |
|---|---|---|---|---|
| S0 | read #16's patch script (done 2026-11-30: it only rewrites `*.cu` in the directory it's given, by regex; there is no network or subprocess. Open review item: after `ld.acquire.gpu`, consumers that read by TMA (async proxy) may also need `fence.proxy.async`, which #15 kept. Unverified either way) and #15's diff against the vendored files. Diff the SASS of U vs R: the only differences may be `RED...STRONG` → release forms and `LD` → acquire forms at the listed lines | any other SASS change → stop | none | 3050 or H100 compile, you |
| S1 | build U and R under his runner on a local branch (R committed) | his checks pass for both: clean tree, pins, model hash | build logs | H100 GPU 3 |
| S2 | wrong-token rate: U and R, decode alone, his output check (`reference/check_execution.py`), N fresh generations each | P2 | pilot | H100, no timing |
| S3 | fidelity: U and R on the 4 development prompts under the repo rule (`PROTOCOL.md:13`) | finite outputs; direction of P3 only, no claim | pilot | H100, no timing |
| S4 | A/A floor: U vs U, interleaved, with the GC gates (UUID pin, quiet gate on GPU 3, 100 ms sidecar, tenant watcher incl. the other 7 GPUs' power) | F (half-width) < 0.69%. Otherwise the sign question is unanswerable on this node, so stop and report it | CONFIRM-type | H100 |
| S5 | speed pilot: U, R, G on dev prompts, ABBA, fresh processes | R−U and R−G direction | pilot | H100 |
| S6 | confirm: reserved prompts, fresh processes (≥3 per prompt, `PROTOCOL.md:35`), frozen commit, P1 and P3 by the repo's rule and TOST against F | P1, P3 | CONFIRM | H100 |
| S7 | D as a side cell, same batch design | P4 | CONFIRM | H100 |

**Order logic:**
- Correctness and fidelity (S2-S3) come before timing, because they don't need a quiet node.
- The A/A floor (S4) decides whether this node can answer the speed question at all. That is the cheapest way to fail honestly.

## What this node allows (from the 2026-11-30 checks)
- gpu01 has 8× H100 80GB HBM3. GPU 3 (`GPU-6a002609-...`) was idle; the other 7 had foreign processes.
- No docker, no outbound network, nvcc 12.8, host torch 2.6.0+cu124. His `prepare.py` installs into a venv but takes torch from the host
  (`prepare.py:163-170`), so our stack differs from NGC 25.03. All arms share it; the report says so.
- Everything arrives by scp: the repo clone (with .git), bare mirrors of Hazy and ThunderKittens at the pins, wheels, model.
- Timing caveat: same-GPU tenants are excluded by the UUID pin and quiet gate, but the 7 neighbours share node power, host CPU and PCIe. The
  sidecar records their state, and S4 measures whether that noise fits under 0.69%.

## What each outcome means
- **P1 holds:** on H100, the megakernel's measured win depends on synchronization PTX does not guarantee.
  - Relevant to Saroufim (his arm), Hazy (#15/#16 costs, now under a controlled protocol) and the interference paper (a race that #15 saw worsen under a co-running GEMM).
- **P1 fails:** correct synchronization is cheap under graph replay, and the win survives. That is a clean positive for megakernels.
- **P3 holds:** part of Hazy's fidelity miss is the race, not arithmetic.

## Credit and scope
- The races and both fixes are TanishGudise's (#15) and ShreshthRajan's (#16, #17).
- Our addition is measuring their fixes under Saroufim's matched protocol and fidelity rule, on one H100.
- Nothing here goes upstream until S6. The calibration and validity apparatus stays in this repo.
