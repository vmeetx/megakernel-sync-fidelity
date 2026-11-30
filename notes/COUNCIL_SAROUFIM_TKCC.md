# Council: Saroufim's perspective, and an honest read on Together Compiler (TKCC)
Written 2026-11-27.

**Kind of council:** one model (Claude Opus 5.5), three stances in one conversation:
- A: adversarial to TKCC.
- B: domain expert / supporter of agents.
- C: the practitioner who must choose.

The stances share one model's blind spots, so their agreement is weak evidence. Numbers were checked against local copies. Statements about people's affiliations or motives that our files don't show are marked `unverified`.

**Correction made this turn:** earlier drafts (AUDIT_LOG.md, COUNCIL_MEGAKERNELS.md) said Saroufim found the megakernel "+0.69% slower". His table says the **megakernel is faster**:
- H100: 972.78 vs 979.51 µs/step, megakernel throughput +0.69% [0.67, 0.72].
- H200: 759.83 vs 794.74 µs/step, megakernel throughput +4.59% [4.50, 4.71].
- Sources: repos/megakernels-vs-cuda-graphs/README.md:1-14; llama/docs/RESULTS.md:5-9.
- Both files are now fixed.

---

## Shared facts

### Saroufim (megakernels-vs-cuda-graphs @ 2ff7b2f)
- Headline: "Llama 1B decode is close between CUDA Graphs + PDL and the original HazyResearch megakernel: measured gaps are 0.7–4.6%" (README.md:3-4).
- Stated purpose: "Megakernel research needs more implementations and baselines that others can run, inspect and extend. We're collecting both approaches" (README.md:6-7).
- He invites PRs that improve *either* arm (README.md:30-33; llama/AGENTS.md).
- Self-limiting language:
  - "These timings do not establish a general advantage or end-to-end serving result" (README.md:16-17).
  - "Both arms must pass for an accuracy-matched speed win; neither study meets that rule" (RESULTS.md, fidelity section).
  - "Conventional scratch/logits are FP32; Hazy logits are BF16, so this is not an identical-arithmetic scheduling ablation."
  - "These runs do not reconstruct the historical vLLM/SGLang blog comparison."
- Method:
  - 8 prompts × 3 fresh processes, AB/BA ordering, hierarchical bootstrap.
  - Fidelity gate vs HF FP32: the conventional arm passes, Hazy misses.
  - Source hashes and pinned commits.
  - The drivers differ between H100 and H200, and he says so.
- Other studies:
  - DSpark, GB300: the megakernel is 3.06% slower, 0/96 pairs won, labelled "exploratory ... not a validated performance result" (README.md:38-45).
  - Evo 2 7B on B300: CUDA graphs *without PDL* are within 0.5% of the Hyperkernel megakernel at 1k context (6.37 vs 6.34 ms). At longer contexts graphs are faster: 6.50 vs 7.53 ms at 8k, 7.38 vs 16.48 ms at 65k. Labelled "one-session example, not a validated result" (experimental/evo2/README.md:1-17).
  - That megakernel's generator source is not public (:28).
- Floor: in his own PR #2 the unchanged megakernel shifted +0.24% [+0.19, +0.28] from separate compilation alone (lit/saroufim_pr2.txt:33-35). That is about a third of the H100 gap.
- Background:
  - He is an author on the PyTorch 2 paper (lit/tkcc.txt:843, reference list). TKCC cites it.
  - Current employer and role: `unverified` (not in our local files).

### Together Compiler (blog together_compiler.txt; paper tkcc.pdf/txt)
- Authors of the blog: Dylan Lim, Reyna Abhyankar, Simran Arora (together_compiler.txt:185-187). The blog says "Last year, we helped release some of the first AI megakernels" (:190). **TKCC's "hand-written megakernel" baseline is the authors' own earlier work.**
- Production story: months of effort, "one Llama 1B megakernel, supporting one batch size (1), one precision (BF16), and one customer" (:277).
- Ablation from Inductor's 669 TPS:
  - The megakernel reaches 990 TPS (:274).
  - Graphs + fine-grained PDL + default Inductor kernels reach 975 TPS = 98% (:191, :334).
  - Memory paging is worth "only 3.3%" (:328).
  - Early preloading at a bandwidth-saturated boundary slows the producer by about 2.2 µs and speeds the consumer by about as much (:332).
- Sync-cost table (H100/B200 ns):
  - cudaLaunchKernelEx 2077/2496.
  - Graph 1051/915.
  - PDL 731/814.
  - In-kernel full grid sync "costing the same as launching an entirely fresh kernel" (table near :300-310).
  - Note: an earlier note (REFEREE T2) cites "577 ns" from :312 for the PDL gap. The two figures may use different definitions; reconcile before quoting either.
- Rigidity argument: one launch envelope, i-cache pressure, and PTX forbidding mixed cta_group modes (KDA vs MLA in Kimi K3) (:337-341).
- TKCC paper claims (tkcc.txt:20-32, :138):
  - An agent loop with a Tiered Persistent Engine and a parallelism cost model.
  - Up to 1.7x over hand-written megakernels on Llama-1B.
  - Up to 2.6x TPS over the best open engines on frontier models (InferenceX).
  - 1111 / 1205 TPS at batch 1.
  - Under 24 h on at most 2 nodes per model.
  - "serves trillions of tokens across our production fleet".
- Our reading of TKCC Fig. 6 (notes/AUDIT.md T4):
  - The 1.7x is B200 (1.77x at output length 16384; 2.48x at 65536 vs Hazy).
  - **The H100 maximum is 1.19x.**
  - Hazy falls *below* torch graph+PDL at output length ≥ 16384 on both GPUs.
- Correctness: bit-exact agreement with references on the tested workloads, checked on H100 (tkcc.txt:1356-1362, Table 5); a suite of verification tests for KV-cache contamination and quality (:268).
- Agent baseline: "TKCC vs Claude Code" deliberately withheld the persistent engine, model adapter and correctness tests from Claude Code (:1321-1326). The authors state they chose this baseline to show what TKCC's design adds over pure prompting.
- Open (notes/AUDIT.md):
  - T5: baseline commits, tuning, precision, TPS definition and timed region are not given (tkcc.txt:648-654, :1132-1139).
  - T13: sync-table methodology not given.

---

## Seat A: adversarial to TKCC
1. **Conflict of baseline.**
   - The headline "beats hand-written megakernels" is measured against the authors' own 2025 megakernel. That kernel has an open memory-ordering race (Hazy issue #15, lit/hazy_issue15_body.txt) and fails Saroufim's fidelity gate (RESULTS.md).
   - Beating a known-flawed, single-configuration, batch-1 prototype is a low bar.
   - On H100 the margin is 1.19x at most, and the 1.7x/2.48x figures are B200 at long output length. There, Hazy's unsplit attention (scheduler.py:277, `num_attention_partitions = 1`) collapses. That is a property of one kernel, not of megakernels.
2. **Unreproducible baselines.**
   - The 2.6x over "best open engines" gives no commits, flags, precision or timed region (T5).
   - The 98% line names no GPU (:334). The sync table has no method (T13).
   - Saroufim publishes every one of these things.
   - Without them, TKCC's numbers are claims, not measurements anyone can check.
3. **Agent comparison is staged.** The Claude Code baseline was denied the engine, adapter and tests that TKCC got (:1321-1326). That measures the scaffold, not the agent.
4. **Statistics absent.**
   - No A/A floor, no CIs reported in the lines we read (`unverified` for the whole paper).
   - Saroufim's own rebuild floor (+0.24%) is a third of the H100 effect, so TKCC's single-number TPS comparisons can't show small effects.
5. **What it actually solves:** a business problem, adapting to Together's traffic and hardware. It does not settle the scientific question of when a megakernel beats a tuned graphs+PDL baseline.

**Position:** TKCC is a strong production system with marketing framing. Its megakernel claims are weak evidence. **Confidence 0.7.**

---

## Seat B: domain expert, in support of agents
1. **The ablation is the real contribution, and it agrees with Saroufim.**
   - Two independent groups, one of which built the megakernel, find tuned graphs+PDL within a few percent on H100 Llama-1B: Together 98%, Saroufim 0.69% for the megakernel.
   - UCSD's separate reconstruction goes further (PDL version 5.7% faster, ucsd_2611_00495.txt:6-20).
   - That convergence is the strongest finding in the field. TKCC's authors deserve credit for publicly deflating their own result.
2. **Agents address the actual bottleneck.**
   - Hand-built megakernels took months for "one model, one batch size, one precision, one customer" (:277).
   - Hazy's own later post says agents made the abstraction unnecessary, though no one can one-shot a megakernel (lit/hazy_retire.txt).
   - Per-workload search over separate kernels gives flexibility a monolithic envelope can't (cta_group, :341).
   - Megakernel-zoo shows agents producing 1.13–1.77x over vLLM/SGLang defaults (notes/REGIME_SEARCH.md:22).
3. **Correctness is taken seriously:** bit-exact checks (Table 5) and KV-contamination tests (:268). That is more than Hazy's original release did.
4. **The engineering idea generalises.** Decoupling engine launch from forward-pass evaluation (the Tiered Persistent Engine) raises agent iteration throughput, which is the binding constraint of agent optimisation.

**Position:** TKCC largely solves "how do we get megakernel-class performance without megakernels, across many models". The numbers need better reporting, but the direction is right. **Confidence 0.65.**

---

## Seat C: practitioner choosing a stack
1. **What Saroufim gives me:** a trustworthy small fact. On H100/H200 Llama-1B b1, a hand-tuned 100-kernel graphs+PDL stack is within 0.7–4.6% of the best public megakernel, and that megakernel fails accuracy. His stance is that of a benchmark maintainer:
   - Make both arms runnable.
   - Gate on numerics.
   - Report the floor.
   - Refuse to generalise.
   - The Evo 2 result (graphs beat the megakernel at long context on B300) extends that caution.
2. **What TKCC gives me:** a recipe I can adopt without their system.
   - Graphs + fine-grained PDL (wait placed just before the first predecessor read).
   - L2 prefetch kernels for lookahead.
   - Separate per-op kernels.
   - Their agent system itself is not open in our files (`unverified`), so I can't run it.
3. **What neither solves:**
   - Batch > 1.
   - Real serving with prefill interference.
   - MoE at scale and multi-GPU communication. That is where megakernels still win clearly (MoK 2.37x, lit/mok_arxiv.txt:22-24).
4. **Decision:** build tuned graphs+PDL first. Use agents to tune kernels against a fixed oracle. Consider a megakernel only for communication-bound or dynamic-MoE paths.

**Position:** TKCC solves most of the single-GPU decode problem in practice. Saroufim's repo is the place to verify it. **Confidence 0.7.**

---

## Judge (seats anonymised as A, B, C)

**Agreements**
- On H100 Llama-1B b1, tuned graphs+PDL ≈ megakernel within a few percent. Verified independently in three places:
  - Together 975/990 (:334, :274).
  - Saroufim: megakernel +0.69% (README.md:12).
  - UCSD: PDL reconstruction 5.7% faster (ucsd:6-20).
- TKCC's 1.7x is not an H100 number. On H100 the maximum is 1.19x (our figure reading).
- The production cost of hand megakernels is real: one model, one batch, one customer (:277).

**Disagreements**
- *Is beating "hand-written megakernels" meaningful?*
  - A: no; it's the authors' own flawed, single-configuration baseline.
  - B: yes as a self-correction, and the ablation is the point.
  - Strongest argument: A's, for the 1.7x headline. B's, for the 98% ablation, which is a different and better claim.
- *Agents:*
  - B: agents solve the authoring bottleneck.
  - A: agent comparisons are staged and unrepeatable.
  - Both are right. Agents raise throughput, but evaluation (oracles, floors, open baselines) has not kept up. Hazy says the same: "We can only retire a layer once we have an oracle that outlives it" (hazy_retire.txt:30).

**Saroufim's perspective (synthesis)**
- He writes as a benchmark steward and PyTorch-ecosystem engineer: PyTorch 2 co-author verified; current role `unverified`.
- His central claim is narrow and defensive: the gap is small, both arms are open, and nothing general follows.
- He tests what TKCC asserts: TKCC claims graphs+PDL recovers the megakernel; Saroufim measures it, with CIs, a fidelity gate and hashes.
- He is also stricter than TKCC on one point: his conventional arm uses hand-written fused kernels, not "default Inductor".
- His results fit TKCC's thesis but don't endorse TKCC's numbers. None of his studies uses TKCC.

**Honest read on TKCC (final):**
- **What it solves:** it shows, and operationalises, that megakernel-class single-GPU decode latency comes from a few primitives (graphs, fine-grained PDL, L2 prefetch, good kernels) that agents can apply per workload. That makes megakernels unnecessary for most of Together's fleet.
- **What it doesn't solve:**
  - Reproducible baselines and statistics.
  - An H100 speedup beyond about 1.2x over the old megakernel.
  - Communication-bound and multi-GPU cases.
  - Independent replication of its frontier-model 2.6x.
- **Confidence 0.7.**

**Needs a human**
- Reconcile the PDL figures: 731 ns in the table vs 577 ns cited earlier from :312.
- Read TKCC fully for any CIs or repeat counts (we searched only parts).
- Check whether any TKCC code is public.
- Check whether Saroufim has publicly commented on TKCC (nothing local).

| seat | position | confidence |
|---|---|---|
| A adversarial | strong production system; its megakernel claims are weak evidence (own baseline, no settings, staged agent baseline) | 0.70 |
| B pro-agents | the ablation is the real result and agrees with Saroufim; agents fix the authoring bottleneck | 0.65 |
| C practitioner | adopt the graphs+PDL recipe; verify in Saroufim's repo; megakernels only for communication/MoE | 0.70 |
| Judge | TKCC solves single-GPU decode in practice, not the science; Saroufim is the verifier, not an endorser | 0.70 |
