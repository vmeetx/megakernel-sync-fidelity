# Calibration plan (no GPU runs; contracts only)
Order: Tier 0 -> Tier 1 -> win hunt. No win-hunt run is interpretable until Tier 0 passes and the Saroufim and zoo-engine Tier 1 rows are CALIBRATED.
Common to all cells: UUID pin, co-tenancy gate (VALIDITY.md DMON_GATE_REVIEW), per-sample clock/power/throttle log, warm-up by changepoint (E5), randomised counterbalanced order (E2), >= 8 processes unless stated.

## Tier 0: known truth
| ID | Contract (input -> output) | Estimand | n / ordering | Pass |
|---|---|---|---|---|
| T0.1 A/A | binary X, arm labels A and B both pointing at X -> per-rep times for each label, both clocks | A - B difference, 95% CI (paired, process as random effect) | 8 processes x 200 reps, ABBA | CI contains 0. Its half-width = harness resolution floor F. Every later margin must exceed F; otherwise report "tie, unresolvable below F%" |
| T0.2 injected delay | kernel chain + one added delay d per step (__nanosleep(d) or a %globaltimer spin to d), d in {0, 0.5, 1, 2, 5, 20} µs -> per-step times | recovered delta(d) = T(d) - T(0); slope of delta vs d | 8 x 200, d order randomised per process | delta(d) CI contains d at every d AND slope CI contains 1. Spin preferred: __nanosleep is a hint and may undershoot or overshoot |
| T0.3 three clocks | spin kernel of known cycle count (and a %globaltimer-terminated spin) -> start/end from %globaltimer, CUDA events, host CLOCK_MONOTONIC_RAW around a sync | pairwise ratios of durations | 8 x 100 at durations {10 µs, 100 µs, 1 ms, 10 ms} | ratios within 1% above 100 µs; below that, report the offset (host and events include launch) |
| T0.4 granularity | back-to-back reads of each clock -> distinct increments, read cost | minimum nonzero increment; cost per read | 8 x 10^5 reads | recorded, no pass/fail; sets the smallest interpretable span per clock (CUDA events nominally ~0.5 µs, E10) |
| T0.5 read-only floor | ld.global.nc streaming kernel, sizes 64 MB .. 16 GB, grid = SMs x k -> GB/s per size | plateau BW (median over the top sizes) | 8 x 20 per size | plateau flat within 2% over the top 3 sizes; FAIL if any size > 3.35 TB/s (cache-resident, not HBM) |
| T0.6 host sensitivity | M1 launch-cost cell under (a) idle host, (b) `stress-ng --cpu N` on the GPU's NUMA node (N = cores - 1) -> launch cost | difference (b - a), CI | 8 x 1000 each, ABBA | if the CIs separate: host load becomes a mandatory logged covariate and cells over a load threshold are VOID |
| T0.7 analysis check | synthetic timings JSON with a known effect delta, known noise sigma, known autocorrelation rho, process random effect -> analyze.py output | recovered delta, CI coverage | 1000 simulated datasets per (delta, sigma, rho) grid point | bias < 10% of sigma; 95% CI coverage in [93%, 97%] |

## Tier 1: exact reproductions (run with BOTH their harness and ours on identical binaries)
UNKNOWN = not found in lit\ or repos\; never inferred.
| Target | GPU / driver / CUDA / libs | Clocks | Workload | Exact command | Their number |
|---|---|---|---|---|---|
| Saroufim H100 | H100 SXM 132 SM (H100_PROTOCOL.md:7); driver 580.159.04; CUDA 12.8, nvcc 12.8.93; NGC PyTorch 25.03, Torch 2.7.0a0+7c8ec84dab.nv25.03, Triton 3.4.0, Transformers 4.48.3 (RESULTS.md:60-63); Hazy 7309cec, ThunderKittens 664c108 (:65-66) | UNKNOWN (recorded, not published) | b1, 32 in, 128 out, 127 timed steps, KV 16384, 8 prompts x 3 processes, 5 warmups + 10 timed (RESULTS.md:19-26) | `reproduce.py --gpu-type "$GPU_TYPE" --gpu-uuid "$GPU_UUID" --suite full` via `uv run` (llama/README.md:61-63) | 979.51 vs 972.78 µs, +0.69% [0.67, 0.72] (RESULTS.md:9) |
| Saroufim H200 | H200 | | | | RESULTS.md:10: not reproducible by us (no H200) |
| Zoo gpt-oss-20b b1 | H100 80GB HBM3 (baselines_gpt-oss-20b_h100.json:3); driver UNKNOWN; CUDA UNKNOWN for the engine | UNKNOWN | 64-token prompt, 1024 greedy tokens, b1 and b8, HTTP (zoo_writeup.txt:38) | `python eval/kernel_eval.py --workspace engines/gpt-oss-20b_h100/offline-a --out result.json` (README.md:284 pattern); baselines via scripts/compare.sh (json:6) | engine 1.87 ms (README.md:214) |
| Zoo Qwen3-8B b1 | H100 (README.md:212); driver UNKNOWN | UNKNOWN | same | same pattern with engines/qwen3-8b_h100/offline-a | 5.13 ms (README.md:212) |
| Zoo vLLM/SGLang baselines | vLLM 0.32.0 (torch 2.13.0+cu132), SGLang 0.5.23 (torch 2.14.1+cu130) (json:34, :10) | UNKNOWN | as above; 3 server starts x 3 repeats (json:6) | baselines/vllm/serve.sh, baselines/sglang/serve.sh + eval/client.py | gpt-oss-20b H100 b1: vLLM 3351 µs, SGLang 3467 µs (json:36, :12) |
| Hazy Llama-1B | H100 ("single H100", hazy_no_bubbles.txt:23); others UNKNOWN | UNKNOWN | b1 BF16 | UNKNOWN in the post; repo demos/low-latency-llama | ~1350 fwd/s is the spec-bandwidth BOUND and ~770 a hypothetical with 5 µs/kernel (both :23): neither is a measurement. The measured claim is "under one millisecond" on H100 (:55) |

Figure resolution (as asked): 3351 µs (json:36) and "3.31 ms" (README.md:214) are the same row, gpt-oss-20b on H100, vLLM, b1. They disagree by 1.2%, unexplained. 1.87 ms is the zoo track-A engine on that row.
Hazy accuracy: the Hazy megakernel misses Saroufim's fidelity gate (RESULTS.md:47), so it is usable for speed calibration only; fix-or-drop is UNDECIDED.

Decision rule: their harness reproduces and ours doesn't -> harness fault, BLOCK. Neither reproduces -> circumstance difference: compare ratios only. Both -> CALIBRATED.
Tolerance (PROPOSED, awaiting approval): absolutes within +/-3%; margins inside our CI; a margin below the T0.1 floor F is reported only as "tie, unresolvable below F%".

## Tier 2: magnitude tests (circumstances unknown)
Hazy launch costs 2.1 / 1.3 µs (hazy_no_bubbles.txt:20) -> M1. Together 577 ns, no GPU named next to it (together_compiler.txt:312) -> M2. Zoo sync 1.05 / ~2 µs (gap.md:20; playbook.md:46-47) -> M3. Hazy 78% re-based on our floor (hazy_no_bubbles.txt:10) -> M4. Pass = same order of magnitude and sign; numbers reported as "ours vs theirs", never as reproduction.

## Tier 3: not reproducible by us
| Claim | Reason |
|---|---|
| Fish §4.2 census (fish_drama3.txt:617-622) | B300; different model and framework |
| Together +28% (together_compiler.txt:183) | B200 |
| Hazy B200 numbers (hazy_no_bubbles.txt:55, :58) | B200 |
| Hazy "at most 50%" (hazy_no_bubbles.txt:8) | counter-only (bytes need DRAM counters or a byte model they don't publish) |
| zoo HTTP end-to-end numbers as absolutes | depend on server, client, host and network stack we don't replicate exactly; only ratios measured on our host are reportable |
| Saroufim H200 (RESULTS.md:10) | no H200 |
