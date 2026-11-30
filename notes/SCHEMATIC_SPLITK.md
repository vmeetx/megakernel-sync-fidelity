# Schematic: Hazy split attention vs context length
Status: design only, no GPU run. Written 2026-11-30.

## 0. Has someone already caught this? (checked against primary sources, 2026-11-30)
- **Together post:** no mention of attention partitions or split-KV for the Hazy baseline. Searched all of lit/together_compiler.txt.
  - The sync table names `rms_qkv_rope_append → attention_partial` and `attention_partial → o_proj` (:318-320), but nothing about partitions.
  - "Flash-Decoding for long-context inference" appears only as a related-post link (:628). Together itself published split-KV decoding, but it doesn't apply it to its own baseline. INFERENCE from the link list.
- **TKCC paper:** split-KV appears only as an agent technique on other models (tkcc.txt:1722); nothing about Hazy's configuration.
- **Saroufim repo:** no hit. His workload is 32 in / 128 out, so attention is negligible there.
- **Hazy repo issues and PRs** (via gh, 2026-11-30):
  - No issue or PR asks for partitions > 1.
  - Adjacent findings by a third party, ShreshthRajan:
    - #16: missing release/acquire on cross-SM handoffs. Their fix costs +9%.
    - #17: a shared-memory race in the `skip_attn_reduction=True` path at attention_partial.cu:543/:647. In the split path (skip false), the storer waits on `L_arrived`, so this race is specific to the default.
  - PR #3 (closed, unmerged, 2025) and PR #13 (open): the LSE intermediates buffer behind the partition path has a TMA descriptor size bug. **The split path has a known bug and must be patched first.**
- **Verdict:** not caught by Saroufim, Together or Hazy, within the searched set. It passes, with the PR #13 bug as a stage-0 requirement.

## 1. Rules for the whole schematic
- **R1, one change per stage.** Each stage varies exactly one thing and runs only after the previous stage passes its gate.
- **R2, refuter first.** Each stage writes its prediction and the result that would refute it before it runs.
  - A stage counts only if a refutation was possible.
  - A failed refuter stops the chain. It is reported and never re-tuned until it passes.
- **R3, independent data.**
  - Pilot data guides the next stage and is never reused as evidence.
  - Evidence comes only from a CONFIRM batch: fresh processes, fresh seeds, reserved prompts, a frozen commit, and a scorer frozen before the batch runs.
  - This is the GC paper's PILOT → CONFIRM split, where batches A and B ran at named commits (GCpaper README T2).
- **R4, a control cell in every batch.**
  - An A/A cell (same binary, two labels) runs interleaved with the arms. If |s| > F, or the control drifts, the batch is void.
  - From GC: control cell |s| ≤ 0.002 plus a drift check (README T3).
- **R5, gates imported from GC (README T3):**
  - Tenant watcher with CLEAN / TENANT_IDLE / CONTAMINATED labels (±10 s).
  - Quiet gate before each process.
  - UUID pin.
  - 100 ms power/clock/throttle sidecar.
  - Two-clock agreement (events vs %globaltimer).
  - G7 clock drift.
  - SASS hash.
  - Startup correctness (G3).
  - Global stop if more than 20% of runs crash or hit an assert.
- **R6, close GC's own documented gaps** (README T3 "known gap" column) before reuse:
  - The runner exits 0 on a global stop: make it nonzero.
  - Exit codes are unchecked in the PBS scripts: check them.
  - The SASS diff covers one kernel: compare the full hash.
  - Warm-up settle is recorded but not enforced: enforce a changepoint rule.
  - The study's own processes are unwatched: watch them.
  - The process doesn't check its UUID: assert it in-process.
- **R7, ledger.** Every claim ID maps to a batch, a commit and a scorer commit, as in GC figures/ledger.csv.

## 2. Stages
Variables:
- P = attention partitions per KV head. Hazy hard-codes 1 (scheduler.py:277).
- L = context length (prefix tokens before the timed decode).

| Stage | Change | Prediction | Refuter (stop if) | Data | GPU |
|---|---|---|---|---|---|
| S0 code | read attention_partial.cu, attention_reduction.cu, scheduler.py:270-330, PR #3/#13 | the split path is complete except the LSE buffer padding | a needed piece is missing or stubbed | none | no |
| S1 build | P=1 build: SASS hash must equal the unmodified build | identical | hash differs (the patch leaked into P=1) | compile log | no (you compile) |
| S2 correctness | P ∈ {1,2,4} at L=4096, untimed | P>1 output passes Saroufim's KL/NLL criterion at least as well as P=1 (RESULTS.md fidelity; PROTOCOL.md:13) | any non-finite output, a reduction barrier assert, or P>1 error above P=1 by the CI rule | pilot batch | H100 |
| S3 floor | A/A of P=1 at L=4096 | CI contains 0; half-width = F | the CI excludes 0, or F > 1% | CONFIRM-type, own batch | H100 |
| S4 one cell, pilot | P=1 vs P=4 at L=16384 only (the largest L the existing KV capacity allows, RESULTS.md workload) | P=4 faster | P=4 not faster by more than F | pilot | H100 |
| S5 one cell, confirm | same cell, frozen commit, reserved prompts, new processes | the same sign; magnitude within the pilot CI | sign flips or the CI includes 0 | CONFIRM | H100 |
| S6 dose | L ∈ {256, 1024, 4096, 16384} × P ∈ {1,4}: each L pilot, then confirm | gain rises with L; ~0 at L=256 | the gain doesn't rise with L, or is nonzero at 256 (then it isn't attention) | pilot + CONFIRM per L | H100 |
| S7 mechanism | per-instruction %globaltimer spans at L=16384 | attention span shrinks about 1/P until bandwidth-bound; other spans unchanged | attention span doesn't shrink, or other spans move by more than F | CONFIRM | H100 |
| S8 comparison | the S6 winner vs Saroufim's conventional graphs+PDL arm on the same long-L workload | the gap at long L narrows vs P=1 | it doesn't narrow | CONFIRM | H100 |

**Order logic:**
- S2 before any timing, because a fast wrong kernel is worthless.
- S3 before any comparison, because without F no margin means anything.
- One cell (S4–S5) before the sweep (S6), so a stochastic environment can't hide a null across many cells.
- The mechanism check (S7) only after the effect is confirmed.

## 3. Known limits, stated up front
- Saroufim's workload is fixed at 32 in / 128 out (AGENTS.md:49), so the long-L workload is ours, not a PR to his repo.
- The KV capacity of 16384 caps L unless the harness changes.
- Hazy fails Saroufim's gate with BF16 logits (llama.cuh:89). Speed claims stay labelled "not accuracy-matched".
- Issues #15 and #16: the kernel lacks release/acquire. Fixing it costs +4.9% (#15 author) or +9% (#16 author). Run both P arms on the same fence state.
- B200 results are not reproducible by us. This tests the premise on H100 only.
- The toy model (notes/sims/hamilton_sims.py S4) says 8 KV CTAs need an implausible ~215 GB/s per SM to match TKCC Fig. 6. S6 at L ≤ 16384 may show a small gain. A confirmed null at S5 is a valid result.
