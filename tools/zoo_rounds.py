"""Reanalyse per-round decode tok/s in megakernel-zoo baseline JSONs.
Usage: python -I zoo_rounds.py <zoo_repo_dir> > out.tsv
Output TSV: file, system, batch, n_rounds, mean_us_per_token, min_us, max_us, spread_pct (max/min - 1), first_vs_rest_pct (order/drift)."""
import json, sys, glob, os

def us(tok_s, b):  # time per token of one stream, as the zoo defines it: 1e6 * B / tok/s
    return 1e6 * b / tok_s

print("file\tsystem\tbatch\tn\tmean_us\tmin_us\tmax_us\tspread_pct\tfirst_vs_rest_pct")
for path in sorted(glob.glob(os.path.join(sys.argv[1], "eval", "baselines_*.json"))):
    d = json.load(open(path, encoding="utf-8"))
    for name, s in d.get("systems", {}).items():
        for bkey, rounds in (s.get("per_round_tok_s") or {}).items():
            b = int(bkey.lstrip("b"))
            t = [us(x, b) for x in rounds]
            rest = t[1:]
            fvr = (t[0] / (sum(rest) / len(rest)) - 1) * 100 if rest else float("nan")
            print(f"{os.path.basename(path)}\t{name}\t{bkey}\t{len(t)}\t{sum(t)/len(t):.1f}\t{min(t):.1f}\t{max(t):.1f}\t{(max(t)/min(t)-1)*100:.2f}\t{fvr:.2f}")
