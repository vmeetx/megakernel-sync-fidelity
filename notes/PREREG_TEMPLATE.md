# PREREG_<regime>_<date>.md (you commit this file before the run; analyze.py must run on the confirmation data unchanged)

regime:                 <model, batch, GPU form factor, context-position range>
estimand:               <e.g. mean µs per decode step over steps 1..N, per process; arm ratio = geometric mean across processes>
prediction:             <number + direction, with source (REFEREE / LEVERS model)>
refuter:                <the result that would falsify it, e.g. CI of ratio within [0.95, 1.05]>
arms:                   <labels -> binaries (sha256 + SASS sha256), flags; opaque labels during analysis (E9)>
n:                      <processes x reps per arm; power: with T0.1 between-process SD s and target effect d, processes >= 2*(z_0.975 + z_0.8)^2 * s^2 / d^2, rounded up, min 8>
ordering:               <randomised counterbalanced, e.g. ABBA/BAAB blocks, seed = <int>; arm order per process listed>
statistic:              <mean | median | 10% trimmed mean: chosen here, not after>
uncertainty:            <paired per-process differences; process as random effect; block bootstrap with block length <L> over reps, B = 10000, seed <int>>
equivalence bounds:     <for a tie: TOST with +/- <delta>% (E8)>
L2 policy:              <warm steady state | flush per rep (flush kernel sha256)>
timed region:           <start event / stop event, stream; %globaltimer span definition>
warm-up:                <changepoint rule on the per-rep series; minimum reps; first graph launch excluded>
work equality:          <decode length N, EOS ignored, prompt ids file sha256, logits dtype, sampling side of timer; per-step assert ON>
correctness gate:       <zoo gate thresholds; hidden set; timed-run logits>
exclusion rules:        <VOID if: foreign process (gate label != CLEAN), MPS on, external throttle cause (HW slowdown, thermal; SW power cap is recorded per arm, never voided), clock drift > X%, assert fail, correctness fail; voided cells rerun at most <k> times, all voids reported>
covariates logged:      <SM/mem clock, power, temperature, throttle reasons, host load per sample>
analysis command:       python -I analyze.py --prereg PREREG_<...>.md --raw raw/<...> --out results/<...>
tolerance:              <from T0.1 floor F + measured floor movement (accepted Addendum 5; not +/-3%); zoo Tier 1 ratio-only; Saroufim ratio-level unless his stack is matched; margins inside our CI; below T0.1 floor F -> "tie, unresolvable below F%">
hardware:               <gpu01|gpu02, UUID, date>; ENV.lock sha256
