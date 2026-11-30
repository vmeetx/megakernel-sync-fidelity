# Council: what megakernels are, who says what, weak ground, reading list, direction
Written 2026-11-27.

**Kind of council:** one model (Claude Opus 5.5) answering in three stances in one conversation. The three seats share one model's blind spots, so their agreement counts for less than agreement between independent models.

**Verification:** every number below was checked against a local copy in lit/ or repos/ (file:line). Anything not checked is marked `unverified`.

**Papers added this turn** (full PDF + text in lit/, hashes in lit/MANIFEST.tsv):
- VDCores (2605.03190)
- Fleet (2604.15379)
- mKernel (2609.13585)
- FIBER, thread-register decoupled (2608.19628)
- Triton-distributed (2504.19442)

---

## 0. What a megakernel is (common ground, all seats)
- A megakernel is **one persistent kernel** that runs a whole forward pass (or a whole MoE layer).
  - It launches about one block per SM, and the block stays resident.
  - Each block reads a task list, so the unit of scheduling shrinks from one operator to one tile of one operator.
  - Synchronization shrinks from a whole-GPU kernel boundary to a counter wait on the exact producers a task depends on.
  - Clean definitions: cohere_megakernels.txt (the "single persistent kernel ... task list" passage near :236); hazy_no_bubbles.txt:10.
- **What it buys** (luminal_megakernels.txt; hazy_no_bubbles.txt:20):
  - No launch or drain between operators.
  - No wave-quantization tails, because SMs that finish early pull the next operator's tiles.
  - The next weights load during the current epilogue.
- **What it costs** (together_compiler.txt:337-339; laine2013.txt:30-34):
  - One launch envelope for every operator: warps, registers, smem, cluster shape.
  - Instruction-cache pressure.
  - Hand-built synchronization, with races and deadlocks.
- **The competitor** is not "eager PyTorch". It is CUDA graphs + programmatic dependent launch (PDL): kernels stay separate, but the next kernel's prologue and weight loads overlap the current kernel's tail.

---

## Seat A: the sceptic (looks for what breaks)

**Position:** the advantage over a *tuned* separate-kernel baseline is small, hardware- and regime-dependent, and often confounded with kernel quality. The big headline numbers are mostly against weak baselines.

Member by member:

**Hazy Research (Stanford; ThunderKittens; first LLM megakernel)**
- Said:
  - vLLM and SGLang use at most 50% of H100 bandwidth on Llama-1B b1 (hazy_no_bubbles.txt:8).
  - The megakernel is "almost 2.5x faster than vLLM and over 1.5x faster than SGLang" on H100 (:57).
  - First 1B+ 16-bit forward pass under 1 ms (:55).
  - CUDA graphs still cost 1.3 µs per dummy kernel vs 2.1 without (:20).
- Why: one fixed cost per kernel times about 100 kernels per step is a big share of a ~1 ms step.
- Tested: end-to-end vs vLLM/SGLang; a dummy-kernel launch cost.
- Didn't test:
  - A tuned graphs+PDL baseline (no versions or PDL state given, :56).
  - A measured bandwidth floor: the "at most 50%" uses spec bandwidth (:23).
  - Correctness under its own synchronization: an open race, issue #15, where the fence is commented out at upgate.cu:114. The issue author measured the fix at +4.9% (hazy_issue15_body.txt:40).
- Later Hazy:
  - Agents now make the megakernel abstraction unnecessary, but "we certainly can't one-shot a megakernel today" (hazy_retire.txt).
  - The lasting asset is the oracle: reference implementations and tolerances (hazy_retire.txt:30).

**Together AI (Together Compiler / TKCC)**
- Said:
  - Graphs + fine-grained PDL reach 975 TPS = 98% of the megakernel's 990 (together_compiler.txt:334, :274).
  - The PDL gap is 577 ns on H100 (:312).
  - Megakernels are rigid: one launch envelope, and i-cache pressure (:337-339).
  - PTX forbids mixing cta_group modes, so Kimi K3's KDA and MLA layers cannot both run at their best in one kernel (:341-343).
  - TKCC beats open megakernels by 1.7x on Llama-1B b1 (together_continual.txt).
- Why: per-workload agent search over separate kernels gets nearly all of the megakernel's benefit and keeps flexibility.
- Tested: the ladder with and without PDL on Llama-1B; the TKCC Fig. 6 sweep over output length on H100 and B200.
- Didn't test:
  - GPU named for the 98% line (:334).
  - Methodology of the sync table (:311).
- Our figure reading: the 1.7x is a **B200** number. The H100 maximum is 1.19x (notes/AUDIT.md T4, read off the Fig. 6 vector labels).

**Mark Saroufim (megakernels-vs-cuda-graphs)**
- Said: on H100, the Hazy megakernel is only +0.69% *faster* (throughput) than a 100-kernel graphs+PDL stack; on H200 +4.59% faster, with drivers differing and Hazy failing his numerical gate (llama/docs/RESULTS.md:5-14, :47-63). Corrected 2026-11-27: an earlier draft said "slower".
- Why: a tuned conventional stack closes the gap.
- Tested: 8 prompts × 3 processes with balanced ordering, a bootstrap CI, and a fidelity gate.
- Didn't test:
  - Matched logit precision: FP32 vs BF16 (RESULTS.md:53).
  - Matched drivers across GPUs (:63).
  - The noise floor shown by his own PR #2: the unchanged binary shifted +0.24% from recompilation (saroufim_pr2.txt:33-35).

**UCSD, "Why Residency Can Mislead" (2611.00495)**
- Said: rebuilding the TK and VDCores megakernels as separate kernels with PDL cuts TK decode latency by 5.7% and matches VDCores, once both enforce the required memory ordering (ucsd_2611_00495.txt:6-20).
- Why: persistent CTAs win on prefetch, but runtime and completion-signal ordering costs outweigh it. Separate kernels lose mainly to *admission*: a successor must acquire its full CTA footprint first.
- Tested: reconstructions using the original operator code on H100.
- Didn't test: B200, MoE at scale, multi-GPU.

**Fish Audio (Drama 3 engine)**
- A census on B300: 1,171 kernels per frame; 830 near-empty kernels took 2.7 ms under graphs+PDL; removing 100 kernels per step gave +4.2% (fish_drama3.txt:617-644; notes/REFEREE.md F1-F3).
- This is evidence that kernel *count* matters even with PDL. It is not a megakernel comparison.

**Sceptic's verdict:** against tuned graphs+PDL on H100, within about ±5% and sometimes negative. The large wins are against vLLM/SGLang defaults, on B200 at long context, or in multi-GPU communication. **Confidence 0.75.**

---

## Seat B: the domain expert (correctness of mechanism and claims)

**Position:** "megakernel" now names three different things. Results transfer only within each:
1. Latency-bound single-GPU decode.
2. Communication-fused multi-GPU kernels.
3. A compiler target and IR.

**Single-GPU decode**
- Cohere: a full serving system (continuous batching, paged attention, ragged lengths). On H100 b1: 292 tok/s = 62% of speed-of-light, 1.58x vLLM decode-only, 1.25–1.41x end to end (cohere_megakernels.txt:231, :236, :486).
  - Baseline is vLLM, not tuned graphs+PDL.
  - Claims porting existing kernels is easy: "a single CUDA file".
- megakernel-zoo (agent-built engines): gpt-oss-20b H100 b1, 1.87 ms vs vLLM 3.31 ms = 1.77x (README.md:214).
  - Our model attributes −7% to +46% of that gap to execution model; the rest is kernel quality (notes/REFEREE.md:71-93).
  - Their own run notes: code that is never executed moves register allocation by +10..+50 µs per step at the 255-register ceiling (runs/s12-oss120-b200-a1/notes/findings.md:66-67). This is a mechanism cost nobody else reports.
- DSpark (Saroufim repo, spec-decode draft loop): megakernel 828.544 vs SGLang graph+PDL 803.968 µs p50, 3.06% slower, GB300 (experimental/dspark/README.md:7-21).

**Communication-fused multi-GPU** (where the clearest wins are)
- Cursor MoK: an MoE training megakernel for GB300 NVL72.
  - Up to 2.37x the strongest public baseline; 1.41x end-to-end on 512 GPUs; fully deterministic (mok_arxiv.txt:22-24; cursor_mok.txt:56).
  - The win comes from eliminating CPU–GPU synchronization (slow Grace CPUs) and from fusing communication at tile granularity, not from launch overhead.
- mKernel (Berkeley): multi-node fused kernels. It splits a persistent kernel's SMs into compute and communication roles, with an on-GPU controller. Up to 1.72x on GEMM+AllReduce and 1.88x on Ring Attention, 16× H200 (multigpu_fused.txt abstract).
  - "Surprisingly", GPUDirect Async (IBGDA) adds little over host-assisted communication.
- Hazy ParallelKittens: tile-granularity communication; off-the-shelf NCCL/NVSHMEM adapt slowly to new hardware (hazy_pk.txt).
- Triton-distributed: compiler-level overlapping kernels (lit/triton_distributed.pdf; not read in depth: `unverified` beyond the title and abstract).

**Compiler and IR**
- MPK (CMU Mirage): first compiler from multi-GPU inference to a megakernel, with an SM-level task graph; 1.0–1.7x vs current serving systems (mpk.txt:31-32, :92).
- Event Tensor (CMU/NVIDIA/TVM): dynamic shapes and data-dependent work. Up to 1.40x on fused GEMM, 1.23x on MoE vs specialized libraries, warm-up overhead cut by up to 3.5x (event_tensor.txt:172-178).
- AutoMegakernel: compiles HF Llama models to one cooperative kernel. "The contribution is the system, not raw speed."
  - A static validator for deadlock and race freedom: zero false-accepts over 7,160 adversarial schedules.
  - Wins up to 1.33x on L4, 1.25–1.27x on L40S, up to 1.08x on A10G (automegakernel.txt:8-40).
- Luminal: automatic megakernel generation in an inference compiler (luminal_megakernels.txt:31).
- TVM TIRx: a low-level DSL designed to serve "megakernel systems" (tvm_tirx.txt).
- VDCores (UCSD/Cornell): decouples memory and compute "virtual cores" connected by dependencies. +24% decode throughput on average, up to 77% under dynamic inputs, on GH200/H100/RTX 6000 Pro (vdcores.txt:40-46).

**Hardware direction**
- Fleet (AMD Research): a chiplet-aware megakernel for MI-class multi-die GPUs. Per-chiplet tasks raise L2 hit rate from 12% to 54% at batch 32; 1.27–1.30x over a chiplet-*unaware* megakernel (fleet.txt:42-46).
- FIBER (SJTU et al.): proposes hardware that decouples threads from private register ownership. It targets the "fixed parallelism" limit that is a megakernel's register envelope (thread_reg_decoupled.txt abstract).

**Historical root:** Laine, Karras, Aila 2013 argued *against* megakernels for path tracing. One register hot spot drives the whole kernel's register usage, and i-caches are small (laine2013.txt:30-34, :218-221). Every 2025–26 critique (Together's envelope, zoo regalloc) restates this.

**Expert's verdict:** single-GPU decode wins are real against untuned engines and roughly neutral against tuned graphs+PDL on H100. Multi-GPU communication fusion and dynamic MoE are where megakernels have a structural advantage that PDL cannot copy. **Confidence 0.7.**

---

## Seat C: the practitioner (has to live with it)

**Position:** whether to adopt depends on deployment shape, not on the headline number.
- Adopt if:
  - small-batch latency serving of a fixed model on fixed hardware, where you own the stack (Cohere's case);
  - MoE training or inference on NVL72-class fabrics, where communication and CPU sync dominate (MoK, mKernel).
- Avoid if:
  - you serve many architectures on mixed hardware (Together's argument: an agent tunes separate kernels per workload, together_continual.txt);
  - layers need incompatible launch modes (together_compiler.txt:341).
- Operational costs nobody benchmarks:
  - Debugging races. Hazy needed months (hazy_retire.txt); issue #15 is still open.
  - Fidelity gates: Hazy misses Saroufim's gate (RESULTS.md:47).
  - Register-allocation chaos: edits move time by 20–80 µs (zoo s11-flint summary.md:143).
  - Every model change is a re-port.
- AutoMegakernel's validator and the TKCC/agent loops are the practical answer to the authoring cost.

**Practitioner's verdict:** a specialist tool, becoming compiler- and agent-generated. Treat it as a later optimization once a tuned graphs+PDL baseline exists. **Confidence 0.65.**

---

## Judge (seats anonymised as A, B, C)

**Agreements**
- Against a tuned graphs+PDL baseline on H100 single-GPU decode, the margin is small or negative:
  - Saroufim: megakernel +0.69% faster on H100 (+4.59% H200), with Hazy failing the fidelity gate.
  - UCSD −5.7% for separate kernels.
  - DSpark −3.06% (GB300).
  - Together 98%.
  - TKCC H100 max 1.19x.
  All verified locally.
- Big wins come from three sources:
  - weak baselines (Hazy, Cohere and the zoo vs vLLM/SGLang);
  - B200 at long context (TKCC);
  - multi-GPU communication fusion (MoK 2.37x, mKernel 1.88x).
- The cost is the one-envelope constraint: registers, i-cache, launch modes. This was known since Laine 2013.

**Disagreements**
- *Is the authoring cost a real barrier?*
  - Cohere says it's easy (one CUDA file).
  - Hazy says months of races; agents help but can't one-shot it.
  - Strongest argument: Hazy's, because the open race in the reference megakernel is evidence, while Cohere's claim is a self-report.
- *Where do the gains come from?*
  - B says structural (cross-op overlap, communication).
  - A says mostly kernel quality.
  - Unresolved: nobody runs the R3 rung (the megakernel's own phases as separate kernels with PDL) except UCSD, and UCSD found the separate version faster.

### 1) Weak ground (ranked)
1. **Baseline weakness.** Most ≥1.5x claims compare against vLLM/SGLang defaults, not tuned graphs+PDL with matched kernels (hazy_no_bubbles.txt:56-57; cohere_megakernels.txt:236; zoo README.md:214).
2. **Kernel quality is confounded with execution model.** Only UCSD separates them, and its result goes against the megakernel.
3. **Correctness of hand-made synchronization.** Issue #15 race; the fix costs +4.9% as measured by the issue author (hazy_issue15_body.txt:40). Memory-ordering costs are often left out of the comparison (UCSD).
4. **Noise floors.** A recompilation shift of +0.24% is about a third of Saroufim's headline. No source reports A/A floors.
5. **Numerics.** BF16 vs FP32 logits; Hazy fails a fidelity gate.
6. **Register allocation and i-cache sensitivity.** Dormant code costs +10..+50 µs per step (zoo) and is unreported in papers.
7. **Hardware transfer.** H100 vs B200 results differ in sign (TKCC Fig. 6: Hazy falls below graph+PDL at long output length on both GPUs).
8. **Launch-mode incompatibility** on Blackwell (cta_group, together_compiler.txt:341).

### 2) Best reading (in order)
| # | Read | Why | Local |
|---|---|---|---|
| 1 | Hazy, "Look Ma, No Bubbles!" | the founding design and claims | lit/hazy_no_bubbles.html |
| 2 | UCSD, "Understanding GPU Megakernels: Why Residency Can Mislead" | the only controlled attribution study | lit/ucsd_2611_00495.pdf |
| 3 | Together Compiler post + TKCC paper | the strongest counter-case; graphs+PDL ladder | lit/together_compiler.txt, lit/tkcc.pdf |
| 4 | Saroufim megakernels-vs-cuda-graphs RESULTS.md | best-controlled public A/B | repos/megakernels-vs-cuda-graphs |
| 5 | MPK (Mirage) | compiler + SM-level task graph | lit/mpk.pdf |
| 6 | Event Tensor | dynamic shapes / MoE in megakernels | lit/event_tensor.pdf |
| 7 | Mixture-of-Kittens (paper + Cursor post) | clearest production win (communication) | lit/mok_arxiv.pdf |
| 8 | Cohere megakernel post | a full serving system; a porting recipe | lit/cohere_megakernels.html |
| 9 | Laine, Karras, Aila 2013 | why megakernels were abandoned once | lit/laine2013.pdf |
| 10 | VDCores; AutoMegakernel; mKernel; Fleet | runtime decoupling, verification, multi-node, chiplets | lit/vdcores.pdf, automegakernel.pdf, multigpu_fused.pdf, fleet.pdf |

### 3) Modern direction (where it is moving)
1. **From hand-written to compiled and agent-generated.**
   - Compilers: MPK, Event Tensor, Luminal, AutoMegakernel, TIRx.
   - Agents: Hazy deleted their abstraction; TKCC; zoo.
   - The bottleneck moves to **oracles and verification** (hazy_retire.txt:30; AutoMegakernel's validator).
2. **From launch overhead to communication.** The strongest results are multi-GPU and multi-node fused kernels with SM role splits (MoK, mKernel, ParallelKittens, Triton-distributed). Scale-up fabrics (NVL72) favour it.
3. **Dynamic workloads:** MoE routing and dynamic shapes (Event Tensor, VDCores up to 77% under dynamic inputs).
4. **Decoupling inside the kernel:** memory and compute virtual cores (VDCores), producer/consumer warp roles, `setmaxnreg`.
   - Hardware proposals attack the fixed register envelope (FIBER), and chiplet-aware scoping (Fleet, AMD).
5. **Counter-trend:** PDL and better graph primitives eat the single-GPU decode advantage (Together, UCSD, Saroufim). Future GPU support for earlier resource reuse across kernels (UCSD's conclusion) would shrink it further.

**Final answer:**
- Megakernels are a real but narrowing win for single-GPU latency decode.
- They are a growing win where communication, CPU sync and dynamic MoE dominate.
- The field is turning them into a compiler and agent target, with verification as the new hard problem.

**Confidence 0.7.**

**Needs a human:**
- Whether TKCC's B200 results and Cohere's numbers reproduce (we have no B200; Cohere uses a vLLM baseline).
- Triton-distributed and mKernel are read only at abstract level.
- No independent replication of MoK exists in our set.

| seat | position | confidence |
|---|---|---|
| A sceptic | small or negative vs tuned graphs+PDL on H100; big wins come from weak baselines | 0.75 |
| B expert | three different "megakernels"; the structural win is in communication and dynamic MoE | 0.70 |
| C practitioner | a specialist tool; adopt for fixed latency serving or NVL72 MoE, after a tuned baseline | 0.65 |
| Judge | narrowing on single-GPU decode, growing in multi-GPU and dynamic; compilers, agents and verification are next | 0.70 |
