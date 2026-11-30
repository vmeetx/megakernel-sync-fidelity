# Referee: source claims vs our counter-free method
Categories: TC = timer-checkable; CO = counter-only (UNVERIFIABLE BY US, never cite as established); RD = raw data available; DV = derived (recomputed).

## 1. Claim inventory
| # | Claim | Number | file:line | How they measured | Cat |
|---|---|---|---|---|---|
| H1 | dummy-kernel launch cost, stream vs graphs | 2.1 µs / 1.3 µs | hazy_no_bubbles.txt:20 | in-kernel start/end timestamps on a sleep kernel | TC |
| H2 | vLLM/SGLang use at most 50% of BW | 50% | hazy_no_bubbles.txt:8 | not stated | CO (bytes need counters or a byte model) |
| H3 | megakernel uses 78% of BW | 78% | hazy_no_bubbles.txt:10 | bytes / spec 3.35 TB/s (:23) | DV, TC against a measured floor |
| H4 | bound ~1350 fwd/s; 5 µs/kernel gives ~770 | 1350 / 770 | hazy_no_bubbles.txt:23 | arithmetic | DV: 3.35e12/2.48e9 = 1351 OK; 1/(1/1351+112*5e-6) = 769 OK |
| H5 | 2.5x vLLM, >1.5x SGLang (H100) | 2.5x / 1.5x | hazy_no_bubbles.txt:57 | not stated (fwd/s) | TC, but the baseline is not reproducible (no versions) |
| H6 | H100 time breakdown: 250 / 200 / 30 / 40 / 80 µs | | hazy_no_bubbles.txt:60-64 | in-kernel timings (megakernel timing store) | TC (we own the source) |
| H7 | async barrier ~60 ns even when passed | 60 ns | hazy_no_bubbles.txt:63 | not stated | TC |
| H8 | TP-70B pipelining +2.5-6.6% | | hazy_tp_main.txt:146-158 | TPS, timing off | TC, needs 8xH100 (out of scope) |
| H9 | timing instrumentation overhead 0.39% mean, 1.07% max | | hazy_tp_main.txt:160 | 32 paired runs | TC |
| T1 | graphs + fine PDL = 975 TPS = 98% of 990 | 98% | together_compiler.txt:334, :274 | TPS, timer unstated | TC |
| T2 | PDL kernel gap | 577 ns (H100), 516 ns (B200) | together_compiler.txt:312 | "end of kernel one to after the sync in kernel two" | TC |
| T3 | ATen dispatch 37 µs for a down-proj | 37 µs | together_compiler.txt:285 | not stated | TC (host-side) |
| T4 | graphs launch overhead ~1 µs | 1 µs | together_compiler.txt:287 | not stated | TC |
| T5 | Inductor Triton 7.4 vs cuBLAS 6.4 µs | 15% | together_compiler.txt:240 | live forward pass | TC |
| T6 | Together Compiler 2118 vs 1649 TPS on B200 | +28% | together_compiler.txt:183 | TPS | TC (B200, not our hardware) |
| S1 | H100 Hazy +0.69% [0.67, 0.72] | 979.51 / 972.78 µs | RESULTS.md:9 | CUDA events in graph mode, hierarchical bootstrap | TC; raw data NOT in Git (RESULTS.md:71) |
| S2 | H200 +4.59% | 794.74 / 759.83 µs | RESULTS.md:10 | same | TC (H200) |
| Z1 | 1.13-1.77x at b1 vs fastest general engine | | zoo README.md:212-220 | HTTP client clock, 3 rounds | RD for baselines only |
| Z2 | Qwen3-8B 88% of HBM bound | 5.13 vs 4.52 ms | zoo_writeup.txt:43 | spec BW | DV: 15.1/3.35 = 4.51 ms OK. A7: vs the Qwen3-8B run's own measured 3.12 TB/s (playbook.md:37) = 4.84 ms -> 94% (DV). Probe type for that run UNKNOWN; the gpt-oss run's 3.05 TB/s probe was read-only (ld.global.nc, runs/s12-oss20-h100-a1/notes/findings.md:4), so comparable in kind to our T0.5 floor |
| Z3 | grid barrier ~2 µs/phase (Qwen3-8B) | | playbook.md:47 | in-kernel timing build | TC |
| Z4 | gpt-oss-20b H100 barriers 5 x ~1.05 µs/layer | | runs/s12-oss20-h100-a1/notes/gap.md:20 | bench/gbar2.cu | TC |
| Z5 | one launch per step instead of per op: -12.2%, gaps ~0.9 ms | | playbook.md:79 | evaluator score | TC (vs non-graph path) |
| Z6 | gpt-oss-20b measured floor 1220 µs at 3.05 TB/s | | gap.md:26 | bench/bw.cu (copy or read: unknown) | TC |
| F1 | 1,171 kernels/frame, 0.09 ms gaps, 830 near-empty kernels took 2.7 ms under graphs+PDL (B300) | | fish_drama3.txt:617-622 | census; tool not stated in the excerpt | TC (method), B300 hardware |
| F2 | fused router kernel 14.5 vs 7.5 µs for the kernels it replaces | | fish_drama3.txt:630-631 | not stated | TC |
| F3 | -100 kernels/step gives +4.2% (B300, c=1) | | fish_drama3.txt:644 | per-stream rate | TC |
| M1 | MPK 1.0-1.7x over SGLang/vLLM | | mpk.txt:92 | not stated in the excerpt | TC (needs their harness) |
DV from F1: 2.7 ms / 830 = ~3.3 µs fixed cost per near-empty kernel under graphs+PDL (B300). That is 5-6x Together's 577 ns gap. They measure different things: F1 includes a kernel's own start/drain, T2 only the gap between kernels.

## 2. Zero-GPU reanalysis (data/zoo_rounds.tsv from tools/zoo_rounds.py)
Raw data available: per-round tok/s for the general-engine baselines in 7 zoo JSONs, 3 rounds each (some 1). NOT available: per-round engine timings (no ledgers in Git for GPU runs), Saroufim raw files (kept outside Git, RESULTS.md:71). With n = 3, a process-level bootstrap is meaningless, so we report the range.
| Their claim | Our reanalysis | Verdict |
|---|---|---|
| gpt-oss-20b H100 b1: 1.77x vs vLLM 3.31 ms | vLLM rounds 3342-3365 µs (spread 0.67%); SGLang 3454-3475. The engine figure is a single value (1.87 ms), so the margin CI can't be computed | not refuted by within-session baseline spread; engine noise unknown |
| gpt-oss-20b H100 b8: 1.45x | SGLang b8 spread 1.71%, first round +1.44% vs the rest (drift; busy node, json:7) | not refuted by within-session baseline spread; the baseline shows drift |
| all b1 baselines | spread 0.00-0.67% across models; the largest is gpt-oss-20b H100 | margins >= 8% not refuted by within-session baseline spread |

Caveat (A6): the arms ran one after another, not interleaved, on a node logged as busy (json:7). Time-dependent bias (drift, co-tenant load, thermal state) shifts a whole arm and is invisible to within-arm spread. The 1.44% first-round drift (gpt-oss-20b H100 SGLang b8) shows such bias exists at the percent level. Three rounds are descriptive only: no bootstrap, no CI.
| Qwen3-32B b200 rounds identical (87.4 tok/s x 3, json:19-21) | stored at 0.1 tok/s resolution (~0.1% at 87 tok/s), so ties are plausible rounding | resolution limits any spread estimate below ~0.1% |
| Saroufim H100 +0.69% | no raw data in Git, so it can't be recomputed; the CI [0.67, 0.72] is narrower than typical session drift | not reanalysable; replicate (M5) |

## 3. Micro-replications (H100, after GO; cheapest first)
| # | Claim | Prediction | Refuter | Cells | n | Estimand |
|---|---|---|---|---|---|---|
| M1 | H1 launch cost | stream 2.1, graph 1.3 µs | 95% CI excludes it by > 0.3 µs | null kernel x {stream, graph, graph+PDL} x {1, 132} CTAs | >= 8 processes x 1000 launches, ABAB | median end(k) -> start(k+1), %globaltimer + events |
| M2 | T2 PDL gap | 577 ns | CI excludes 577 +/- 100 | same chain, PDL with trigger at start vs at end | same | same + the gap to after-sync |
| M3 | Z3/Z4 grid barrier | 1.05 µs (gpt-oss), ~2 (Qwen3-8B) | CI excludes it | mkprof phase timestamps in the zoo engine (mkprof.cuh), b1 | 8 processes x 127 steps | median barrier span |
| M4 | H3 78% of BW | 78% of spec | our floor gives a different % | read-only probe + Hazy step time | 8 | weights bytes / step time / probe BW |
| M5 | S1 +0.69% | 0.69% | our CI excludes it | Saroufim harness, interleaved, both clocks | 8 processes | mean µs/step |
| M6a | launch + ramp floor | none (H100 floor unknown) | n/a: descriptive | chain of K null kernels, K in {1, 10, 100, 1000}, arms stream / graph / graph+PDL | 8 processes, interleaved | slope µs/kernel |
| M6b | F1 fixed cost survives graphs+PDL, with real work | B300 F1 ~3.3 µs/kernel is an upper bound; H100 value unknown | slope CI under graph+PDL includes 0 (no per-boundary cost) | read-only streaming of a fixed total B bytes (B >= 8x L2) split into N kernels, N in {1,2,4,...,256}, grid = SMs x k, k in {1,2,4}; arms stream / graph / graph+PDL / graph+PDL-attr-no-trigger | 8 processes x interleaved reps | slope of T(N) vs N (per-boundary cost incl. drain), bootstrap CI over interleaved reps |
| M0 | kernels per step, vLLM gpt-oss-20b b1 | ESTIMATE ~245 | count differs by > 20% | toy: `nsys profile --trace=cuda` on a one-kernel binary, to check that tracing runs under RmProfilingAdminOnly=1; then the same on vLLM decode for 32 steps | 1 | kernels per decode step (median) |
M1, M2, M6a and M6b are one program with flags; M3 instruments code we own; M0 uses CUPTI activity tracing only (no performance counters).

Why M6a alone cannot decide the model (A3): PDL saves time by letting kernel k+1's prologue and pre-wait work overlap kernel k's tail (partial last wave, drain, trailing stores). A null kernel has no tail: its CTAs finish together almost immediately, so there is nothing to overlap. M6a therefore measures launch + ramp only, and would understate what PDL recovers on a real decode kernel, while overstating per-boundary cost relative to a fused megakernel phase. M6b gives every kernel a memory-bound body with a real drain, so the slope of T(N) is the per-boundary cost PDL can and cannot hide. That slope is the c the gpt-oss model needs.

PDL contract for M2/M6 (A4):
- Producer kernel: trigger = `cudaTriggerProgrammaticLaunchCompletion()` (PTX `griddepcontrol.launch_dependents`), placed after its last global store of data the consumer reads. A variant "trigger at start" (first instruction) measures the maximum overlap.
- Consumer kernel: `cudaGridDependencySynchronize()` (PTX `griddepcontrol.wait`), placed immediately before its first read of producer output. Weight/independent loads may precede it (as in together_compiler.txt:330).
- Launch: `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization = 1` on the consumer, same stream, captured into the graph (pattern: megakernels-vs-cuda-graphs/llama/kernels/projection.cu:102, trigger :118, wait :121).
- Negative-control arm: attribute set, no trigger and no wait in either kernel. Prediction: T equals graphs-only within the T0.1 floor (without a trigger, dependents launch only at implicit completion). If it is faster, the harness or the attribute semantics differ from our model, and the PDL arms are uninterpretable until that's explained.

M3 amended (A5): per CTA, record %globaltimer at its arrival at each grid sync and at its release. Report per sync: span = release - first arrival (commensurate with Fish's start+drain, fish_drama3.txt:612-613), with mean, p50, p99 across syncs and steps, and imbalance share = (last arrival - first arrival) / span. Also report the barrier-only part (release - last arrival) separately, to compare with gap.md:20.

## 4. What graphs + PDL would recover on gpt-oss-20b b1 (MODEL, not evidence)
Assumptions: 24 layers (gap.md:11); K = ~245 kernels/step is an ESTIMATE (~10 per layer + ~5 for the head, unsourced; M0 measures it); baseline boundary cost = K x c; megakernel sync = 5 syncs/layer x s x 24.

A1, the two sync values, both zoo, both H100:
- s = 1.05 µs: gpt-oss-20b, release-add counter barrier only, 5 per layer: "| barriers | 5 x ~1.05 | release-add counter is the fastest variant (bench/gbar2.cu) |" (runs/s12-oss20-h100-a1/notes/gap.md:20).
- s = 2 µs: Qwen3-8B, s2 run, track B, B=1: "grid-barrier latency ~2 us per phase x 5 phases per layer" (autoresearch/skills/megakernel/playbook.md:46-47).
Different model, possibly a different barrier variant, both barrier latency only (no arrival imbalance). M3 measures both definitions on gpt-oss-20b.

Signed execution saving = K x c - 120 x s (µs/step; + = megakernel execution faster):
| c (per boundary) | s = 1.05 (126 µs) | s = 2.0 (240 µs) |
|---|---|---|
| 0.577 µs, PDL gap (together_compiler.txt:312) | +15 µs (+0.8% of 1870) | **-99 µs (-5.3%)**: execution is slower |
| 1.3 µs, graphs without PDL (hazy_no_bubbles.txt:20) | +192 µs (+10.3%) | +78 µs (+4.2%) |
| 3.3 µs, start+drain under graphs+PDL, B300 bound (fish_drama3.txt:617-622, DV) | +682 µs (+36%) | +568 µs (+30%) |
Under the PDL case the sign depends on s: positive at 1.05 µs, negative at 2 µs. The model range is -99 to +682 µs, i.e. -7% to +46% of the observed 1481 µs gap (3351 - 1870, README.md:214; baselines_gpt-oss-20b_h100.json:36).

Three-bin classification of the zoo's 1.77x (gap = 1481 µs, b1, HTTP):
| Bin | Signed range (MODEL) | Narrowed by |
|---|---|---|
| (i) megakernel execution | -99 to +682 µs (-7% to +46%) | M6b (c on H100), M3 (s on this engine), M0 (K); directly by R4 - R3 |
| (ii) kernel quality (MXFP4 decode, fusion, LM head; gap.md:4-7, :40-42) | the remainder: 1481 - (i) - (iii), so roughly +800 to +1580 µs (54% to 107%) | R3 vs C1-style baseline with the same ops; per-phase spans from M3 vs per-kernel spans from M0 |
| (iii) baseline configuration (vLLM recipe flags, not PDL-tuned) | 0 to unknown, >= 0 by construction if tuning only helps; HTTP adds ~6 µs (gap.md:30) | tuning sweep (VALIDITY C2); in-process vs HTTP comparison |
The bins are not identified separately without R3 and the tuning sweep. The upper end of (ii) exceeds 100% when (i) is negative.
