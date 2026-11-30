"""Hamilton pass over the six fronts. Toy models, no GPU, stdlib only.
Every input is either sourced (file:line) or labelled ASSUMED / INFERRED. Outputs are toy numbers, not measurements."""
import random, statistics as st
random.seed(1)

def boot_ub(xs, n=4000):
    m = [st.mean(random.choices(xs, k=len(xs))) for _ in range(n)]
    m.sort(); return m[int(0.975 * n)]

print("== F1 fidelity 2x2: can 8 reserved prompts separate 'rounding explains it' from 'kernel drift'?")
# Hazy H100 excess KL ~1.1e-4 (llama/docs/RESULTS.md fidelity table). Toy rounding KL ~2.6e-5 (toy/logit_rounding_toy.py).
# Between-prompt spread of excess KL: ASSUMED CV 0.5 and 1.0 (unknown; RESULTS.md gives no per-prompt values we read).
for cv in (0.5, 1.0):
    for share in (0.0, 0.25, 1.0):          # share of Hazy's excess that is rounding
        h32_mean = 1.1e-4 * (1 - share)
        passes = 0
        for _ in range(300):
            xs = [random.gauss(h32_mean, cv * 1.1e-4 + 1e-12) for _ in range(8)]
            passes += boot_ub(xs, 600) <= 0
        print(f"  cv {cv} rounding share {share:.2f}: P(H32 passes) {passes/300:.2f}")
print("  (above is WRONG-BASELINE: it assumed the native comparator has FP32 logits)")
print("== F1b corrected: native HF BF16 also returns BF16 logits (transformers v4.48.3 LlamaForCausalLM.forward:")
print("   'do not upcast them to float'; no cast before return; read via web, runtime dtype recorded at generate.py:91)")
r = 2.6e-5                                   # rounding KL, toy (toy/logit_rounding_toy.py)
cells = {"C32": -r, "C16": 0.0, "H16": 1.1e-4, "H32": 1.1e-4 - r}   # excess = arm error - native error; INFERRED additive model
for cv in (0.5, 1.0):
    row = []
    for name, mu in cells.items():
        p = sum(boot_ub([random.gauss(mu, cv * 1.1e-4) for _ in range(8)], 600) <= 0 for _ in range(300)) / 300
        row.append(f"{name} {p:.2f}")
    print(f"  cv {cv}: P(pass) " + "  ".join(row))
print("  -> rounding is in the baseline too, so it cannot explain Hazy's +1.1e-4; FP32-logit arms get a ~-r head start.")

print("== F2 interference: persistent megakernel vs graph kernels when a tenant takes SMs (same GPU, MPS-style)")
N = 132                                      # H100 SMs (prepare.py:149 asserts 132)
for k in (132, 120, 100, 66):                # SMs left to us
    graph = N / k                            # graph kernels re-tile onto k SMs: time scales ~N/k (INFERRED, bandwidth ignored)
    waves = -(-N // k)                       # megakernel grid fixed at N CTAs by schedule (assign_to_sms): ceil(N/k) waves
    mk = "deadlock risk" if k < N else 1.0   # INFERRED: non-resident CTAs that others spin on -> hang; UNVERIFIED for Hazy
    print(f"  {k:3d} SMs: graph x{graph:.2f}  megakernel waves {waves} -> {mk}")
print("  time-slicing (no MPS): whole contexts alternate, both arms lose the same share (INFERRED) -> no contrast.")
print("  -> large contrast only under spatial sharing; first refuter is whether Hazy even runs below 132 SMs.")

print("== F3 races: does the fence fix eat the H100 win?")
gap = 0.69                                   # % megakernel throughput gain, H100 (README.md:12)
for cost in (0.5, 4.9, 9.0):                 # 4.9 (#15 author), 9.0 (#16 author): their workloads, not Saroufim's (notes/SCHEMATIC_SPLITK.md:76)
    print(f"  fence cost {cost:4.1f}% -> gap after fix {gap - cost:+.2f}%")
print("  -> any cost above 0.69% flips the H100 sign. The effect size is large vs noise, so a short A/B can resolve it.")

print("== F4 split-K on Saroufim's workload (32 in / 128 out, AGENTS.md:49)")
layers, kvh, hd = 16, 8, 64                  # Llama-3.2-1B dims: UNVERIFIED (from memory)
kv_tok = 2 * layers * kvh * hd * 2
w = 2.47e9                                   # weights bytes, INFERRED
for L in (160, 16384):
    print(f"  context {L:5d}: KV bytes/step {kv_tok*L/1e6:7.1f} MB = {kv_tok*L/w:.2%} of weight bytes")
print("  -> negligible at his workload; only a long-context study, which needs an exclusive GPU.")

print("== F5 RTX 3050 (sm_86): PDL needs sm_90, Hazy targets sm_90 (prepare.py:148) -> no kernel measurement possible.")

print("== F6 upstream: value = P(result is clear) x P(wanted). Depends entirely on F1/F3; no standalone value.")
