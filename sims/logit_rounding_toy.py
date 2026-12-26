"""Toy estimate: KL(p || q) when logits are rounded to a fixed step, as a stand-in for BF16 output rounding.
Not a measurement. Logits ~ N(0, 3) over a 4096-way vocabulary; BF16 near |x| in [4, 8) has step 2^-5.
Usage: python -I logit_rounding_toy.py
"""
import math, random

def kl_after_rounding(step_bits, vocab=4096, scale=3.0, seed=0):
    rng = random.Random(seed)
    z = [rng.gauss(0, scale) for _ in range(vocab)]
    q = [round(x * 2**step_bits) / 2**step_bits for x in z]
    def softmax(v):
        m = max(v); e = [math.exp(x - m) for x in v]; s = sum(e)
        return [x / s for x in e]
    p, r = softmax(z), softmax(q)
    return math.fsum(a * math.log(a / b) for a, b in zip(p, r) if a > 0)

if __name__ == "__main__":
    for bits in (5, 6, 7):
        print(f"step 2^-{bits}: KL = {kl_after_rounding(bits):.2e}")
    print("Hazy's measured H100 excess KL: about 1.1e-4 (repo llama/docs/RESULTS.md)")
