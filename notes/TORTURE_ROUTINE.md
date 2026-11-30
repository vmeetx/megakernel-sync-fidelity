# TORTURE_ROUTINE: what does a persistent kernel pay for code it never executes? (contracts only; no GPU run without GO)
Verdict: REDESIGN (confidence MEDIUM). The original framing makes static instruction count the main dial. Prior art points to register allocation as the channel instead (repos/megakernel-zoo/runs/s12-oss120-b200-a1/notes/findings.md:66-67, :118-122; s15-mini-b200-b2/notes/journal.md:76-80). Redesign:
- Dial R (dormant register demand, swept across the ceiling) is primary.
- Dial S (dormant static size at fixed register demand) is a pre-registered NULL with an equivalence bound.
- The hot-loop SASS hash is the declared mediator.
Labels: FACT = sourced; INFERENCE / SPECULATION = mine, with confidence.

## Analytic baseline (written before any run)
- M0 (INFERENCE, high): hot-path time is a function of (hot-loop SASS, registers/thread, spill bytes on the hot path, CTAs/SM) only.
  - Dormant code acts only through those four mediators.
  - Never-fetched lines cost nothing, except at the fetch boundary of adjacent cache lines (SPECULATION, low).
- M1 predictions:
  - (a) Hot SASS identical, regs equal, occupancy equal: Δt = 0 (equivalence).
  - (b) Regs rise but stay under the ceiling, hot SASS identical, 1 CTA/SM: Δt = 0.
  - (c) Over the ceiling, where ptxas spills: Δt ≈ (spill LD/ST executed on the hot path) × (measured L1-hit LDL latency) / ILP. Coefficient fitted on the training configs.
  - (d) Hot SASS changed with no spills: Δt = (Δ hot instruction count) × measured CPI. The sign may be either way, and its residual is the "layout/scheduling" term (expected chaotic, cf. findings.md:81-85, knobs flipping sign).
- Model passes if the held-out configs' measured Δt fall inside the prediction interval. Held out: R at the middle dose and at ceiling+1 step; S at the largest dose.

## Hardware split
- RTX 3050 (sm_86): dials R and S, A/A, and the DCE/inlining controls. These are compiler-side and SASS-checkable, and the 64K-register / 255-reg limits are the same as on H100 (INFERENCE, medium; the source for sm_86 limits in our copies is UNKNOWN because the cuda_c_guide is a TOC stub).
- H100 only:
  - setmaxnreg (sm_90a; the PTX ISA in lit/ptx_isa.txt, line UNKNOWN, not reread).
  - The i-cache knee: B200's knee is ~8000 instr (s15-mini-b200-b2/notes/findings.md:14-16); H100's is UNKNOWN.
  - Transfer of the fitted coefficients.
- Transfer rule: coefficients are refit on H100 and are never carried over. Only the qualitative classification (a)–(d) transfers.

## Experiments (smallest first)
### E0: compile-only SASS census (smallest first experiment; no GPU needed beyond cuobjdump; still needs your compile, which you run)
| field | content |
|---|---|
| question | Do dormant branches survive to SASS, and which mediators move with R and S? |
| prediction | S: hot-loop SASS hash unchanged, total instructions linear in S, regs constant. R: regs step up to 255, then spill bytes > 0; hot-loop hash changes at some R |
| IV | R ∈ {0, 16, 32, 64, 128, 192, 255+32} extra simultaneously live values in the dormant branch. S ∈ {0, 1k, 4k, 16k, 64k} dormant instructions at fixed R=0 |
| held fixed | hot op (one FMA chain over an smem tile; persistent loop; grid = SMs × 1; launch_bounds(T,1)), nvcc version, flags, sm target |
| arms/controls | each IV level × {inline, __noinline__} × {selector opaque (loaded from a __grid_constant__ param), selector constant (must be DCE'd: negative control)} |
| SASS checks | cuobjdump -sass: total instr; BRA to the dormant block present; no predication of the dormant block (no @P-guarded runs > 8 instr); hot-loop region hash (between two marker instructions, e.g. a CS2R of %clock or a named asm label); -Xptxas -v regs/spill |
| observable | table: config → (regs, spill B, total instr, hot hash, CALL present) |
| repeats | compile twice per config: SASS must be byte-identical (determinism A/A) |
| competing explanations | DCE removes the branch (constant-selector arm detects it); ptxas hoists dormant loads into the hot loop |
| failure outputs | E0_census.tsv rows with flag DCE_REMOVED / PREDICATED / NONDETERMINISTIC |
| minimum discriminant | any S level with a changed hot hash refutes "S is inert at SASS level" |
| exit criterion | census complete. If the hot hash never changes and regs never cross the ceiling across R, then E1 for R is predicted null and run as an equivalence test only |
| sources | zoo findings.md:66-67; flint summary.md:19; dspark_v4_kernel.cu:35-50 (outline knob), dspark_batch.h:48-69 (ceiling probe) |

### E1: timed dose-response (needs GO; 3050 first)
| field | content |
|---|---|
| question | Does the hot-path time per iteration move with R and S, and does M1 predict it? |
| prediction | M1 (a)–(d) per E0 class |
| IV | E0 configs, minus the DCE controls, plus layout-perturbed null builds (see controls) |
| held fixed | clocks recorded (locked if permitted, else recorded and gated); same binary loader; UUID; L2 warm |
| arms/controls | A/A: the same binary under two labels (T0.1). Layout null: S-dose built from register-neutral dormant ALU code, which shifts addresses but not regs. Constant-selector builds as the zero point. Order: ABBA per process, seed preregistered |
| SASS checks | the E0 hashes recorded per binary; a binary not in the census = VOID |
| observable | %globaltimer span per K hot iterations inside one persistent launch (in-kernel); CUDA events as a cross-check |
| repeats | ≥ 8 processes × 200 reps (CALIBRATION.md:8 pattern) |
| competing explanations | clock or thermal drift (covariates); co-tenancy (VALIDITY gate); address alignment of the hot loop (layout null arm) |
| failure outputs | per-config Δt CI; residual vs M1; VOID list |
| minimum discriminant | Δt CI excludes ±F for a class (a) config: M0 refuted. Δt inside ±F for a class (c) config: spill channel refuted |
| exit criterion | held-out configs predicted (inside the PI) → GO for E2 on H100; otherwise report the residual and stop |
| sources | CALIBRATION.md:8-10; PREREG_TEMPLATE.md |

### E2: H100 transfer + residency dials (needs GO)
| field | content |
|---|---|
| question | Do classes (a)–(d) hold on H100, and what do setmaxnreg and the ceiling do? |
| prediction | same classes; refit coefficients; setmaxnreg rebalancing changes only the producer/consumer split, not dormant cost (SPECULATION, low) |
| IV | E1 configs subset + launch_bounds ceiling sweep (dspark R15 pattern: 255/204/170/146/128) + setmaxnreg on/off |
| held fixed | as E1, H100 PREREG fields |
| arms/controls | A/A; layout null; T0.2 injected delay as a sensitivity check |
| SASS checks | as E0 (sm_90a) |
| observable | as E1 |
| repeats | as E1 |
| competing explanations | i-cache (record ncu no_instruction share; zoo B200 saw 3.7–4%, s12-oss120 journal.md:697-699) |
| failure outputs | per-config Δt, no_instruction share, refit coefficients |
| minimum discriminant | class (a) non-null on H100 but null on 3050 → architecture-specific front end; report, don't generalize |
| exit criterion | model + held-out check per GPU |
| sources | TORTURE_PRIOR_ART.tsv rows zoo-H100 (s12-oss20 journal.md:250) |

## Related dials (assessed separately, not run in this routine)
- Dispatch cost as task size → 0: covered by M1/M2 in REFEREE.md. Not a dormant-code question.
- One long task (imbalance): covered by the zoo SDYN/HDYN notes (findings.md:124-131). Separate routine.
- Hot-path size / i-cache: executed footprint, not dormant code. Knee per GPU via an icache_gen-style straight-line sweep; zoo's script is absent at HEAD 95e315c.
- Block count vs queue contention: separate routine. Confounds E1 if grid ≠ SMs × 1, hence held fixed.

## Equivalence bound if null
TOST at ±max(F, 0.3%). F is from T0.1 per GPU. 0.3% is INFERENCE: the order of Saroufim's separate-compilation shift, +0.24% (lit/saroufim_pr2.txt:33-35). A null is reported as "|Δt| < bound at R ≤ r_max and S ≤ s_max on <GPU>", never as "free".

## Assert contracts (forward-simulated failures)
- A1: E0 census marks the opaque-selector build as containing the dormant block (instruction count grows with S), or the config is dropped.
- A2: the per-launch selector value read back from device == the value passed; the dormant branch execution counter == 0 at the end (an atomic inside the dormant branch is itself dormant code, so count with a separate build only).
- A3: hot-loop output checksum is identical across all arms.
- A4: SASS sha256 of the run binary == the census row.
- A5: grid == SM count and occupancy calculator CTAs/SM == 1 for every arm, or the arm is labelled OCC and analysed separately.
