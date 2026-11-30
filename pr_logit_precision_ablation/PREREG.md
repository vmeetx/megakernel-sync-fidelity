# Preregistration: logit precision × arm (fill the blanks, then freeze before the confirm run)

> **PREMISE BROKEN: superseded on 2026-11-30.** The native HF BF16 reference also returns BF16 logits (transformers 4.48.3), so logit rounding largely cancels in the rule and cannot explain Hazy's excess. The mistake was our assumption, not anything in the source repos. Full explanation, including why we thought otherwise: `pr_logit_precision_ablation/README.md` (top note). The lead question is now `notes/DESIGN_F3_FENCE_COST.md`. Kept unedited below as a record.


| field | value |
|---|---|
| regime | Llama-3.2-1B-Instruct BF16, batch 1, 32 in / 128 out, H100 SXM |
| estimand | per-cell excess canonical KL and absolute NLL vs native HF BF16 (repo rule); contrasts as in CONTRACTS.md C4 |
| predictions | P1–P5 in README.md |
| refuters | as in README.md; any failure is reported, never re-tuned |
| cells | C32, C16, H16, H32, K (control) |
| binaries | sha256 + SASS sha256 per cell: ____ |
| prompts | pilot: 4 development; confirm: 8 reserved (`reference/prompts-v1.json`, named in `docs/PROTOCOL.md:7`; not tracked in git at 2ff7b2f, so record its sha256 here: ____) |
| processes | ≥ 3 fresh per prompt per cell |
| order | randomized per process, seed ____ |
| L2 / warm-up | repo defaults (5 warm-up, 10 timed sequences) |
| exclusions | non-finite output, failed K, SASS mismatch, foreign GPU process: void, reported, rerun at most ____ times |
| floor F (speed only) | from an A/A run of H16 vs H16, measured before the speed check: ____ |
| analysis command | ____ (frozen at commit ____) |
| hardware | GPU UUID ____, driver ____, CUDA ____, date ____ |
