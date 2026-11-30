# Top levers (direction = effect on megakernel margin over graphs+PDL)

| # | Lever | Mechanism | Direction | Source |
|---|---|---|---|---|
| 1 | PDL on/off in baseline | overlaps next kernel prologue/weight load with tail | PDL shrinks margin a lot | together_compiler.txt:288, :330, :334 |
| 2 | Batch size | step time grows (more compute per weight byte), fixed per-kernel cost becomes a smaller fraction | margin falls with batch | INFERRED; Hazy TP gains only 2.5-6.6% at b>=1024 (hazy_tp_main.txt:146-158) |
| 3 | Kernels per step x fixed per-kernel cost | launch/drain ~1.3 µs graphs (hazy_no_bubbles.txt:20); ~5 µs incl. stragglers (:23); 100 kernels in baseline (README.md:35) | margin rises with count/step time ratio | as cited |
| 4 | Kernel quality (GEMV tuning, fusion) | separate from execution model | can move either way; confounded today | together_compiler.txt:240; RESULTS.md:53-54 |
| 5 | Cross-op lookahead prefetch | megakernel prefetches beyond the next op; PDL only the next | small megakernel win | together_compiler.txt:330-333 |
| 6 | GPU (bandwidth/SM) | faster memory = shorter step, so fixed cost weighs more | margin rises with bandwidth | Saroufim H100 0.69% vs H200 4.59% (RESULTS.md:9-10); driver confound (:63) |

First-order MODEL (not evidence): T_step = W/BW_read + K*c_fixed + T_sync, where the megakernel removes part of K*c_fixed and adds T_sync. Margin ~ (K*c_removed - T_sync_added)/T_step. Assumes memory-bound decode, constant c per kernel, no kernel-quality difference.

## Regime HYPOTHESIS table (written before any run)
| Regime | Expect | Why |
|---|---|---|
| b1 Llama-1B vs eager | big MK win (>2x) | launch cost dominates |
| b1 vs graphs only | MK win ~10-30% | stragglers + 1.3 µs x 100 per ~1 ms step |
| b1 vs graphs+PDL | tie (<5%) | matches Together/Saroufim |
| MK routines separate + graphs+PDL vs full MK | isolates execution vs kernels; expect most remaining gap here to be small | lever 4 vs 5 |
| batch rising | tie earlier, then loss/tie | lever 2 |
| H200 / B200 | slightly larger MK win | lever 6 |
