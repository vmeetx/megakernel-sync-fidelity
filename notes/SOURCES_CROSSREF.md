# Sources: extraction + contradictions (required set). Copies in lit/, hashes in lit/MANIFEST.tsv.
Line numbers refer to lit/*.txt (HTML extracted by tools/html2txt.py; PDFs by pdftotext -layout).

| Source | HW | Model / batch / prec | Estimand | Baseline | Headline | Not reported |
|---|---|---|---|---|---|---|
| Hazy no-bubbles | H100, B200 (hazy_no_bubbles.txt:55-58) | Llama-1B, batch 1, BF16 (:23, :67) | forward passes/s, i.e. per-token latency (:55); mean vs pct unstated | vLLM, SGLang "use CUDA graphs and torch compilation" (:56) | >1.5x vs SGLang, ~2.5x vs vLLM on H100 (:57) | engine versions, PDL use, tuning, seq len, timing method for the comparison |
| Hazy floor claim | H100 spec 3.35 TB/s / 2.48 GB = ~1350 fwd/s (:23) | | spec, not measured | | 78% of bandwidth used (:10) | measured probe |
| Hazy launch cost | H100 dummy kernel: stream 2.1 µs, graphs 1.3 µs (:20) | | | | | PDL figure |
| Hazy TP-70B | 8xH100 (hazy_tp_main.txt:7) | Llama-70B, batch 1024-8192 (:139-158) | decode TPS | vs vLLM/SGLang (:21) | pipelining worth 2.5-6.6% (:146-158) | different regime: throughput |
| Together compiler | H100 INFERRED (1100 TPS "on H100", together_compiler.txt:191) | Llama-1B, batch 1 (:277) | TPS | own megakernel 990 TPS (:274) | Inductor + graphs + fine-grained PDL = 975 TPS = 98% (:334); graphs ~1 µs launch (:287) | GPU next to the 98% number, timing method, CIs |
| Together kernels team | (production megakernel) | | latency 281 -> 77 ms (together_kernels_team.txt:218) | | | model, baseline config |
| MPK arXiv 2512.22219 | see lit/mpk.txt (not yet extracted in detail) | | | | | |
| Event Tensor 2604.13327 | see lit/event_tensor.txt (not yet extracted in detail) | | | | | |
| Saroufim repo | H100/H200 | Llama-1B b1 BF16 | mean µs/step | conventional graphs+PDL, 100 kernels | +0.69% / +4.59% (REPO_AUDIT.md) | eager/graphs-only rungs, floor, batch>1 |

## Headline contradiction: Hazy ">1.5x" vs Together "98%"
Falsifier written first: if both used the same baseline config (graphs + PDL, comparable kernels) on the same GPU, the two claims really conflict.
- Baseline differs: Hazy's denominator is SGLang with graphs + torch.compile, PDL not mentioned (hazy_no_bubbles.txt:56-57). Together's is Inductor + graphs + fine-grained griddepcontrol.wait placement (together_compiler.txt:330, :334). DIFFERENT, which explains most of it.
- Hardware: both H100 for batch 1 (Together INFERRED). Model: both Llama-1B b1. Estimand: both per-forward rate. Not explanatory.
- Independent check: Saroufim measures a 0.69% gap on H100 against a tuned graphs+PDL baseline (repos/.../RESULTS.md:9), consistent with Together, not with 1.5x.
- Verdict: no real contradiction. 1.5x = megakernel vs a mid-2025 engine without PDL; 98% = vs a tuned graphs+PDL stack. OPEN: how much of the 1.5x is graphs, PDL, or better kernels. That is what the ladder measures.

## Faults (verbatim-line anchored)
1. Hazy's 1.5x baseline has no versions, flags or PDL state (hazy_no_bubbles.txt:56).
2. Hazy's floor uses spec bandwidth, not a measured read probe (hazy_no_bubbles.txt:23).
3. Together's 98% line names no GPU (together_compiler.txt:334).
4. Saroufim arms differ in arithmetic: FP32 vs BF16 logits (RESULTS.md:53).
5. Hazy misses the numerical fidelity gate (RESULTS.md:47).
6. Saroufim H100/H200 drivers differ, which confounds the hardware comparison (RESULTS.md:63).

## megakernel-zoo (critique: claims vs evidence)
Given: the write-up (lit/zoo_writeup.txt), the repo README, the evaluator and baseline JSONs. Not judged: the per-engine CUDA sources and runs/ ledgers (not read).
How it reads: an agent writes a whole-decode-loop megakernel per model, and it beats vLLM/SGLang by 1.13-1.77x at batch 1 on all 8 models, under a strict anti-cheat evaluator.

| Claim | Where | Evidence | Verdict | Fix |
|---|---|---|---|---|
| 1.13-1.77x vs "the fastest general engine" at b1 | zoo_writeup.txt:21, :42 | HTTP timings vs SGLang/vLLM default/recipe flags | overstated | "vs vLLM/SGLang at their default or recipe flags": no PDL-tuned graph baseline (grep 0 hits) |
| One kernel, zero host return between tokens | :20 | engine design | partly | sampling runs outside the kernel in mkserve, costing 1-11% (zoo_writeup.txt:185, README.md:355) |
| Track A = same arithmetic as the general engines | :34 | design rule | partly | for Inkling, the general engines quantize expert inputs and ours don't (README.md:233-235) |
| 88% of the HBM bound on Qwen3-8B | :43 | 15.1 GB / 3.35 TB/s spec | partly | measured bandwidth was 3.0-3.1 TB/s (playbook.md:37); against it, track A is 11% above floor (playbook.md:50) |
| Timed only after passing correctness | :161 | evaluator gates | supported | kernel_eval.py:316-427 |

Faults (zoo):
7. No PDL in any baseline: grep over eval/, baselines/, playbook.md, 0 hits. Baseline = default/recipe flags (zoo_writeup.txt:160).
8. Baselines were measured while "the node was busy with other pods" (eval/baselines_gpt-oss-20b_h100.json:7).
9. Calibre mismatch acknowledged: baseline end-to-end vs engine step-no-sampling, "a speedup here is an upper bound" (eval/baselines_qwen3-8b_h100.json:4-5, "provisional": true). Headline uses HTTP when available (kernel_eval.py:587-588); confirm which figure each README row used.
10. Figures disagree: README gives vLLM 3.31 ms for gpt-oss-20b (README.md:214), the JSON gives 3351 µs (baselines_gpt-oss-20b_h100.json:36).
11. 2-3 rounds, single node, no CIs (README Limitations; zoo_writeup.txt:186).
12. Their own data on launch cost: one launch per step instead of per op = -12.2%, "launch gaps had cost ~0.9 ms" (playbook.md:79). But that is vs the agent's own non-graph path, not vs graphs+PDL.
