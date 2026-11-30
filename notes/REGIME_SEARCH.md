# Regime search log
Rule: every regime tried goes here, ties and losses included. Search-phase numbers are EXPLORATORY; only confirmation-run numbers are headline numbers.
Strongest fair baseline = tuned CUDA graphs + PDL with on-GPU sampling, or the best non-megakernel alternative for the regime, measured in the same session, passing the same accuracy gate.

## Ranked candidates (written before any run; predictions are INFERRED)
| Rank | Regime | Mechanism | Source line | Predicted margin vs strongest baseline | False if | Test cost |
|---|---|---|---|---|---|---|
| 1 | R-C+R-A: small-active MoE, batch 1, H100 (gpt-oss-20b) | data-dependent routing makes many small, unevenly sized kernels in a short step (1.87 ms); graphs need fixed shapes, so the baseline pads or launches grouped kernels with tails; an in-kernel scheduler sizes work to the routed experts | zoo 1.77x vs vLLM recipe (repos/megakernel-zoo/README.md:214); Event Tensor thesis (lit/event_tensor.txt, not yet line-cited) | 1.1-1.3x | a graphs+PDL baseline with on-GPU argmax gets within 5% | megakernel EXISTS (engines/gpt-oss-20b_h100/offline-a); baseline must be built (high) |
| 2 | R-A: tiny dense model, batch 1 | fixed per-kernel cost becomes a larger share of a shorter step | Hazy H100 1.3 µs/launch under graphs (hazy_no_bubbles.txt:20); Saroufim H100 +0.69% vs H200 +4.59% (RESULTS.md:9-10) | 0-10%: megakernel grid barriers cost ~2 µs per phase (playbook.md:47) vs a PDL gap of 577 ns (together_compiler.txt:312), so the overhead removed is partly paid back | margin at <=0.5B is no larger than at 1B | zoo kit build on a <=0.5B HF model (medium) + baseline (medium) |
| 3 | R-B: whole-reply residency | no per-token host round trip; in-kernel greedy | zoo generate() runs n steps in one launch (engines/gpt-oss-20b_h100/offline-a/engine/api.py:423); zoo HTTP adds ~100 µs/token (playbook.md:48) | ~0-3%: a multi-step CUDA graph with on-GPU argmax also removes the host round trip | a multi-step graph matches it | low: the generate() vs step() pair exists; multi-step graph capture in the Saroufim harness |
| 4 | R-D: cross-layer prefetch | prefetch weights beyond the next op | together_compiler.txt:330-333 ("the benefit is small") | <3% | n/a | inside the ladder (R3 vs R4) |
| 5 | R-E: serving with long prompts | in-kernel chunked prefill avoids decode stalls | zoo SLO 95-97% vs 68-75% (zoo_writeup.txt:84) | large, but confounded by scheduling policy, not megakernel execution | a non-megakernel server with the same chunked-prefill policy matches it | high; deferred |

Batch axis: only as the boundary of the winning regime. The zoo engine supports b1..8 (README.md:354), so b1 -> b8 is cheap; zoo b8 margins shrink (README.md:212-220).

## Tried regimes (ours)
| # | Date | Regime | Variants | Result | Exploratory/confirmed | Raw data |
|---|---|---|---|---|---|---|
| (none yet: no GPU runs without GO) |

## External prior results (not ours, not counted as tried)
Llama-1B b1 H100: MK +0.69% (Saroufim RESULTS.md:9). H200: +4.59% (:10). Zoo b1, 8 models: 1.13-1.77x vs vLLM/SGLang defaults (README.md:212-220). Together: graphs+PDL = 98% of MK (together_compiler.txt:334).
