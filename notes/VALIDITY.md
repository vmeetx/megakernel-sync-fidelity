# Validity ledger
Every objection is answered by an artifact or excluded by a printed scope statement. Status: DONE / PLANNED / MISSING.

| Objection | Defence | Artifact | Status |
|---|---|---|---|
| Weak baseline | strongest fair baseline = R3 for execution claims (PLAN_v1 A8), PDL-tuned C1 for system claims; tuning sweep sent to the baseline's authors | sweep table + message (C2) | PLANNED |
| Different work | fixed decode length, EOS ignored, same prompts/positions/precision, sampling on the same side of the timer, per-step assert | work-equality assert (C1) | MISSING |
| Wrong answers | zoo gate (FP64 ref, rel-L2 / KL vs 2x/4x HF BF16, hidden set, timed-run logits) on every arm | parity report per arm | PLANNED |
| Harness artifact | Tier 0 T0.1-T0.7; both harnesses on identical binaries (Tier 1) | CALIBRATION.md results | PLANNED |
| Noise / luck | process random effect, block bootstrap or paired differences (E1), n >= 8, T0.1 floor, TOST for ties (E8) | analyze.py | MISSING |
| Throttling / co-tenancy | gate (DMON_GATE_REVIEW), per-sample clocks/power/throttle, clocks reported per arm | gate log + sidecar | PLANNED |
| Cherry-picking | REGIME_SEARCH log of every regime tried; confirmation run with PREREG committed first | REGIME_SEARCH.md, PREREG_*.md | DONE (log exists) / PLANNED |
| Better kernels, not megakernel | R3 rung; three-bin classification (REFEREE §4) | R3 runner (PLAN_v1 C3) | MISSING |
| Cache state | fixed L2 policy per regime, identical in both arms (C3) | policy line in PREREG + flush kernel | MISSING |
| Timed-region definition | exact start/stop events (C4) | PREREG field | PLANNED |
| Reproducibility | release bundle (C6) | raw/, analyze.py, ENV.lock, RUN.md | MISSING |
| Single-lab result | gpu01 + gpu02, two days, a third party via RUN.md (C5) | replication log | PLANNED |
| Source misquotation | every cited number has file:line in lit\; verbatim copies + sha256 in MANIFEST.tsv | lit/MANIFEST.tsv, citation check script | DONE (copies) / MISSING (script) |
| Code bugs | planted-failure tests (an injected delay must show; a wrong-answer arm must fail the gate); T0.7 | test suite | MISSING |
| Overgeneralisation | printed scope: model, batch, GPU, context range, precision, framework versions; no claim outside the cells run | scope block in write-up | PLANNED |

## C1. Work equality
Rules: fixed decode length N with EOS ignored; identical prompt token ids and start position; identical context-length range per regime (E11); identical logit precision in both arms (FP32 logits, or BF16 in both; this fixes Saroufim's FP32 vs BF16 split, RESULTS.md:53); sampling (greedy argmax) inside the timed region in both arms, or outside in both.
Contract (MISSING), per-step assert: input = for each arm and step: step index, sequence position, KV length, number of tokens produced, logits dtype. Output = PASS iff the sequences are identical across arms at every step, else FAIL with the first differing step; written into the cell's raw record and checked by analyze.py before any timing is read.

## C2. Baseline tuning sweep
| Knob | Values | Chosen by |
|---|---|---|
| CUDA graphs | on (capture sizes incl. 1 and 8) | fixed |
| PDL | off / on (where the framework supports it) | fastest that passes the gate |
| attention backend | each backend the framework offers for the model | fastest that passes |
| MoE kernel path | each available (fused / grouped / Triton) | fastest that passes |
| torch.compile / Inductor mode | default / max-autotune | fastest that passes |
| on-GPU sampling | on | fixed |
| stream interval / chunking | 1 token per step | fixed (work equality) |
Message template (MISSING send; draft only):
"Hi <name>, we are benchmarking <model> batch <b> decode on 1x H100 SXM, comparing <megakernel> against <your framework>. Before running, we'd like your best configuration. Our current config: <version, flags, env>. Workload: <prompt length>, <N> greedy tokens, EOS ignored, timing <region>. Could you suggest changes, or confirm this is what you'd use? We'll publish your suggested config and credit it."

## C3. L2 policy
Batch-1 decode regimes: warm steady state (weights stream from HBM regardless, since the model exceeds L2; activations and KV warm), in both arms. Microbenchmarks M6b/T0.5: buffer >= 8x L2 so every pass streams from HBM; optional flush kernel (write a 2x L2 buffer) between reps, identical in all arms. The policy is a PREREG field.

## C4. Timed region
Start = a CUDA event recorded on the arm's own compute stream immediately before the first decode-step launch (graph launch or kernel launch). Stop = an event on the same stream after the last step's output (token id) is written. %globaltimer: first CTA start of step 1 to last CTA end of step N. Host clock only as the third clock. Excluded: prefill, capture, compilation, weight upload.

## C5. Replication axes
Confirmation on gpu01 AND gpu02, on two separate days; external rerun by a third party following RUN.md; differences reported, not averaged away.

## C6. Release bundle
raw/ (every per-rep timing, both clocks, gate logs, sidecar); analyze.py (raw -> every headline number and figure); ENV.lock (driver, CUDA, libraries, repo commits, binary + SASS sha256, H100 form factor SXM/PCIe, power limit, ECC, MIG state, persistence mode, MPS daemon state); RUN.md.
Contract (MISSING) for ENV.lock: input = GPU UUID, built binaries. Output = one key=value file from `nvidia-smi -q` (form factor, power limit, ECC, MIG, persistence, clocks), `pgrep nvidia-cuda-mps`, `nvcc --version`, pip freeze, `git rev-parse HEAD` per repo, sha256 of each binary and of `cuobjdump -sass` output.

## C7. Hardware health
Report our T0.5 plateau and M1 launch costs against published H100 values (3.35 TB/s spec; Hazy 2.1/1.3 µs, hazy_no_bubbles.txt:20; zoo 3.05-3.12 TB/s measured, findings.md:4, playbook.md:37) as a deviation %. A deviation > 10% on the floor flags the node.

## C8. Co-tenancy and host
A cell is VOID if any foreign compute process is on our GPU, checked before and after (and watched during; see below). Exclusive GPU mode under PBS: UNKNOWN until `nvidia-smi --query-gpu=compute_mode --format=csv` is run inside a job. Pin to dedicated cores on the GPU's NUMA node (`nvidia-smi topo -m`). Per sample: host load, SM clock, memory clock, power, temperature, throttle reasons.

## DMON_GATE_REVIEW
Source read (read-only). The path given, D:\kernel\interference\formal\h100_verify\, does not exist on this machine. The matching code is D:\Research\kernel\src\h100_verify\ (commit 6b0687d), and its successor gate is documented in D:\Research\GCpaper\_private\roadmap\GATING.md. Both are reviewed.

D1. What the gate checks
- h100_verify, run_gated.sh: `nvidia-smi dmon -s u -d 1 -c 3` on all GPUs; a GPU is clean only if all 3 one-second sm samples are 0 and memory.used <= 1000 MB (run_gated.sh:13-25). Per epoch: 3 dmon samples on our GPU, epoch skipped if max sm > 0 (:46-55). Runs pre/post only: "Gate is pre/post only" (:3). Voids: the epoch.
- h100_verify, run_w50.sh: a per-process watchdog `nvidia-smi pmon -i $GPU_UUID -s u -d 1 -o DT` from 10 s before launch to 10 s after exit (run_w50.sh:143-146, :50, :243-260). Labels: CONTAMINATED if a foreign PID has sm or mem > 0, TENANT_IDLE if a foreign PID is resident but idle, CLEAN otherwise, MPS_ON if any MPS process (attribution blind), +UNWATCHED if fewer than 0.9 of the expected 1 Hz samples (:169-215, :51). Pre/post `nvidia-smi -q -d CLOCK` (:240, :265). rt.sh preflight: UUID resolves; no other processes of ours on the GPU; FAIL if an MPS daemon runs (rt.sh:21-33).
- Successor (GCpaper pairs): NVML watcher `nvmlDeviceGetProcessUtilization` every 100 ms on every exposed GPU, resident PIDs every 1 s, heartbeat gap > 2 s -> UNWATCHED (GATING.md:10); 60 s dmon pick (:11); labels over [start - 10 s, end + 10 s] (:13); a 30 s quiet gate (:14); a 100 ms power/clock/throttle sidecar, record only (:17).
- Historical catches: "Gate caught pid 74267 live" (run_gated.sh:5) has no log in the repo, so UNKNOWN (docs/reports/REPO_REPORT.md:212). F91: foreign PIDs resident but idle on the node, which the presence check could not tell apart from active ones; this motivated pmon (run_w50.sh:136-141). A CONFIRM gpu02 P2 context was voided for foreign memory (GATING.md:29).

D2. Detection model, while our kernels run
| Mode | h100_verify (pmon 1 Hz) | successor (NVML 100 ms) |
|---|---|---|
| foreign process on our GPU | yes: per-PID sm%/mem%, so our load does not mask a tenant; attribution by PID | yes, same attribution, finer |
| foreign work on another GPU of the node | no: only our UUID is watched | recorded (all exposed GPUs) but not a void condition |
| host CPU load | no | no |
| sub-second burst between samples | no at 1 Hz. NVML utilisation is a driver-side average over its own sample window, so bursts much shorter than that window are diluted | partly: 100 ms polling, still a driver average |
| throttling | pre/post clock snapshots only | sidecar records it; never voids |
| MPS daemon active | detected; labelled MPS_ON (pmon blind under MPS); rt.sh aborts | not stated in the excerpt |
Masking: per-process utilisation is attributed per PID, so our own 100% load does not hide a tenant's PID row. But under contention the tenant's measured share may be small; a threshold of > 0 catches it only if the driver reports a nonzero sample for it in the window.

D3. Visibility: yes, at least process names of other users are visible: "nvidia-smi captures name other users" (D:\Research\kernel\README.md:84). One-command check inside a job: `nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv`, then `ps -o user= -p <pid>` per PID.

D4. Transfer
- Interference study: co-execution is the TREATMENT (a controlled aggressor, whose liveness is gated, GATING.md:21). Here, any co-execution is a CONFOUND.
- Transfers unchanged: UUID pin; per-PID foreign-activity label with a ±10 s pad; UNWATCHED on heartbeat gaps; MPS detection -> abort; pre/post clock snapshots; binary/SASS hashes; the clock-agreement gate (GATING.md:23).
- Inverts: the aggressor-liveness gate (must be alive) becomes "no second workload of ours may exist" (own-PID check, rt.sh:23-32).
- Missing for this study: other GPUs of the node as a RECORDED covariate (void only if a passive test shows they move M1; shared PCIe/NVLink/host memory bandwidth and host CPU affect launch costs, T0.6); host CPU load per sample; throttle reasons as a void condition (currently record-only); a GPU-exclusivity check (compute_mode); warm-up by changepoint instead of a clock-settle heuristic (GATING.md:16).

D5. Recommendation: ADOPT WITH ADDITIONS (the successor NVML-watcher design, not the 1 Hz pmon one).
- Rejected: adopt h100_verify as-is. Its 1 Hz pmon is coarse relative to our cells (M1/M2 cells last well under a second; a 1 s sample can straddle several cells), and it watches only our GPU.
- Rejected: replace with nsys/CUPTI-based tenant detection. CUPTI sees only our own process's activity, so it cannot see a foreign tenant.
- Rejected: rely on PBS exclusivity alone. Exclusive compute mode is UNKNOWN on the cluster (C8), and it does not cover host load or neighbouring GPUs.
- Chosen: the 100 ms NVML watcher + ±10 s labels + quiet gate + MPS abort, plus: (a) RECORD (not void) foreign activity on neighbour GPUs sharing our PCIe switch/NUMA node, unless a passive test shows it moves M1; (b) a 100 ms host-load sampler (loadavg plus per-core busy on our NUMA node); (c) void the rep only on external throttle causes (HW slowdown, thermal); SW power-cap throttling is an arm property, recorded per arm, never voided; (d) a compute_mode check logged in ENV.lock.
- Closes: throttling/co-tenancy; part of harness artifact; part of reproducibility.
- Cost per cell: one background watcher process per job (not per cell) plus the ±10 s pad and quiet gate per process. The pad dominates for short cells, so group many cells per process.
- Sampling vs cell duration: 100 ms is coarse for single sub-millisecond reps but fine for cells of >= 1 s. Design cells to last >= 1 s and label at cell level; a driver-averaged utilisation sample still cannot exclude bursts shorter than its window, which is printed as a scope statement.

## Threats (Part E), ranked by how likely a hostile reviewer raises them
| # | Threat | Mechanism | Arm biased, direction | Detect | Cost | Decision |
|---|---|---|---|---|---|---|
| 1 | Kernel quality confounded with execution (E-new) | the megakernel's phases are better tuned than the baseline's kernels | MK, faster | R3 rung (R4 - R3) | high (C3) | ADOPT: without it no execution claim stands |
| 2 | Untuned baseline | default/recipe flags, no PDL (zoo, fault 7) | MK, faster | tuning sweep + author review (C2) | medium | ADOPT |
| 3 | Unequal work / numerics | different logit precision (RESULTS.md:53), sampling outside one arm's timer, EOS stops | either | per-step assert (C1), zoo gate both arms | low | ADOPT |
| 4 | E3 thermal/power carryover and per-arm clocks | full-occupancy MK heats the GPU, the next arm throttles; arms settle at different clocks under the power cap | the arm after MK slower (favours MK if the baseline follows) | per-sample clocks per arm; counterbalanced order; a cooldown gap test | low | ADOPT: report clocks per arm, never "correct" them |
| 5 | E1 autocorrelation | consecutive reps share state (clocks, L2, thermal), so the plain bootstrap understates the CI | neither; overconfidence | lag-1 autocorrelation in T0.1 data | low | ADOPT: paired per-process differences + block bootstrap |
| 6 | E2 carryover/order | ABAB always puts A first in each pair | A or B by a fixed offset | ABBA vs BAAB comparison in T0.1 | low | ADOPT: randomised counterbalanced ABBA/BAAB |
| 7 | E8 tie by failure to reject | a wide CI is reported as "no difference" | toward tie | TOST with preset bounds | low | ADOPT |
| 8 | Co-tenancy / host load | foreign GPU work or CPU load inflates launch costs (T0.6) | the launch-heavy baseline slower (favours MK) | gate D5; host sampler | low | ADOPT |
| 9 | E5 warm-up / first-launch effects | lazy module loading, cudaGraphUpload on first launch, PTX JIT vs native sm_90a SASS | the arm measured cold, slower | changepoint test; check that cuobjdump shows sm_90a SASS (no JIT); upload graphs before timing | low | ADOPT |
| 10 | E11 context-position dependence | decode cost grows with KV length (zoo: +85 µs/step at HTTP contexts, gap.md:36) | the arm run at longer positions slower | fixed position range per regime | low | ADOPT |
| 11 | E4 data-dependent power | random/zero weights draw less power, so clocks are higher | an arm with synthetic weights faster | require real checkpoint weights in every timed arm | low | ADOPT |
| 12 | E7 observer effect | per-CTA timestamps add stores and shift scheduling | the instrumented arm slower (if only MK is instrumented, it is penalised) | with/without instrumentation end-to-end (Hazy measured 0.39% mean, hazy_tp_main.txt:160) | low | ADOPT: headline from uninstrumented builds only |
| 13 | E6 process-level variance | allocation addresses, TLB/page placement differ per process | random | process as random effect; >= 8 processes | low | ADOPT |
| 14 | E12 graph capture/instantiation differences | different instantiate flags (e.g. device launch, upload), different node types | either | log graph flags; same capture code path in all graph arms | low | ADOPT |
| 15 | E9 analyst bias | exclusions chosen after seeing which arm wins | either | opaque labels until analyze.py + exclusions are frozen | low | ADOPT |
| 16 | E10 timer choice and host jitter | CUDA event resolution ~0.5 µs; CPU frequency scaling; NUMA placement | small, either | T0.3/T0.4; performance governor if allowed; NUMA pin | low | ADOPT (governor: only if the cluster permits, else log it) |
| 17 | Tool exits 0 on failure | a profiler wrapper "exits 0 on an empty trace" (GATING.md:42), so a failed M0 looks like success | M0 kernel count wrong (undercount) | assert a nonzero kernel count and a known kernel name in the toy | low | ADOPT |
| 18 | Weight layout favours MK (E-new) | zoo track A may repack weights at load time; the baseline uses the stored layout | MK faster at equal arithmetic | the parity rules allow layout changes; state them; R3 uses the same packed layout | low | ADOPT as a scope statement |
| 19 | Clock locking | locking clocks (nvidia-smi -lgc) removes boost differences but changes the regime | either | report unlocked; lock only as a sensitivity cell, if permitted | low | REJECT locking as primary: users run unlocked, and the cap-induced clock difference is part of the real effect (E3) |
| 20 | Persistence mode / driver state | first context creation after idle reinitialises the GPU | the first arm slower | persistence mode logged in ENV.lock; warm-up | low | ADOPT |
| 21 | ECC / memory page retirement | ECC on lowers effective bandwidth by a fixed amount | neither if identical | log ECC state | none | ADOPT (log only) |
| 22 | Power-capped node | admin power limit below default lowers clocks | absolute numbers only | log power limit | none | ADOPT (log only) |
| 23 | Selective regime reporting across days | rerunning until a good day | MK | REGIME_SEARCH logs every attempt with its date | none | ADOPT |
