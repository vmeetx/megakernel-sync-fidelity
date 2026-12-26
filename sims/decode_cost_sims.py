"""Toy models of single-stream decode cost: waiting, ablation order, cache reuse, attention, prefetch, logit rounding.
Inputs come from published figures and from assumptions marked in the code. No GPU, stdlib only."""
import random, statistics as st, math, itertools
random.seed(0)

print("== S1: cost of waiting on other SMs (132 SMs, 100 dependent ops)")
def step(work_scale_fast, n_sm=132, n_ops=100, cv=0.25):
    # each op: per-SM work ~ lognormal; next op waits for the slowest producer (full grid dependency)
    t_wall = 0.0; waits = []; works = []
    for _ in range(n_ops):
        w = [random.lognormvariate(0, cv) for _ in range(n_sm)]
        mx = max(w)
        # preloading shortens each SM's work by a fraction, but not the critical tail's memory-bound part
        w2 = [x * work_scale_fast if x < mx else x for x in w]
        mx2 = max(w2)
        t_wall += mx2
        works.append(st.mean(w2)); waits.append(mx2 - st.mean(w2))
    return t_wall, sum(works), sum(waits)
for s in (1.0, 0.9):
    t, wk, wt = step(s)
    print(f"  work scale {s}: wall {t:.1f}  mean work {wk:.1f}  mean wait {wt:.1f}")
print("  -> shortening non-critical work moves time from 'work' to 'wait'; wall unchanged.")

print("== S2: sequential ablation vs order-free attribution (2 interacting features)")
base, A_only, B_only, AB = 864, 895, 920, 975   # B_only is HYPOTHETICAL: unmeasured in the post
print(f"  sequential A then B: A=+{A_only-base}, B=+{AB-A_only}")
print(f"  sequential B then A: B=+{B_only-base}, A=+{AB-B_only}")
shapA = ((A_only-base)+(AB-B_only))/2; shapB = ((B_only-base)+(AB-A_only))/2
print(f"  Shapley: A=+{shapA:.1f}, B=+{shapB:.1f}  (depends on unmeasured B_only)")

print("== S3: effect of input data and L2 state on dense Llama-1B decode")
params = 1.236e9; bytes_w = params*2          # UNVERIFIED model size
hidden = 2048; emb_row = hidden*2
l2 = 50e6                                     # H100 L2 50 MB (UNVERIFIED here)
print(f"  weights/step {bytes_w/1e9:.2f} GB; embedding row {emb_row} B = {emb_row/bytes_w:.1e} of bytes")
print(f"  L2 can hold {l2/bytes_w:.1%} of weights: cross-step L2 reuse <= that share")

print("== S4: unsplit attention as an explanation of Hazy's TPS drop with output length (H100)")
tkcc_hazy = {256: 990, 1024: 971, 4096: 916, 16384: 819, 65536: 629}   # Together Kernel Compiler post, Fig. 6 (data/fig6_words.tsv)
layers, kvh, hd = 16, 8, 64                   # UNVERIFIED Llama-3.2-1B dims
kv_tok = 2*layers*kvh*hd*2                    # bytes per cached token
prompt = 32                                   # UNKNOWN for TKCC; assumed
t0 = 1/990 - (prompt+128)*kv_tok/ (8*60e9)    # rough intercept
def tps(osl, b_sm):
    avg_ctx = prompt + osl/2
    t_att = avg_ctx*kv_tok / (kvh*b_sm)       # only num_kv_heads CTAs stream KV
    return 1/(t0 + t_att)
best = None
for b in [x*1e9 for x in range(10, 401, 5)]:
    err = sum((math.log(tps(o, b)) - math.log(v))**2 for o, v in tkcc_hazy.items())
    if best is None or err < best[0]: best = (err, b)
err, b = best
print(f"  kv bytes/token {kv_tok}; best-fit per-SM KV bandwidth {b/1e9:.0f} GB/s (8 SMs -> {8*b/1e12:.2f} TB/s)")
for o, v in tkcc_hazy.items():
    print(f"   OSL {o:>6}: measured {v}  model {tps(o, b):.0f}")
print(f"  full-GPU alternative (132 SMs at same b): OSL 65536 -> {1/(t0+(prompt+65536/2)*kv_tok/(132*b)):.0f} TPS")

print("== S5: ceiling on bandwidth-aware prefetch")
full_gain = 990-961                           # from the Together Kernel Compiler post
print(f"  all preloading on = {full_gain} TPS ({full_gain/961:.1%}). Selective preloading can only add back the")
print("  boundaries where it was net-negative, so its ceiling is roughly the same few percent (INFERENCE).")

print("== S6: KL caused by rounding logits to BF16")
# toy: logit rounding error from BF16 (8-bit mantissa) vs FP32 output, logits ~N(0, 3)
def kl_rounding(bits):
    z = [random.gauss(0, 3) for _ in range(4096)]
    q = [round(x * 2**bits) / 2**bits if bits else x for x in z]
    def sm(v):
        m = max(v); e = [math.exp(x-m) for x in v]; s = sum(e); return [x/s for x in e]
    p, r = sm(z), sm(q)
    return sum(a*math.log(a/b) for a, b in zip(p, r) if a > 0)
print(f"  KL from rounding logits to ~bf16 step (2^-5 at |logit|~4-8): {kl_rounding(5):.2e}; to 2^-7: {kl_rounding(7):.2e}")
print("  for comparison, excess KL of the megakernel on H100: +1.1e-4 (llama/docs/RESULTS.md)")
