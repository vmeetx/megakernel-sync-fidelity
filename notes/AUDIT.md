# Open-thread audit (Addendum 5). No GPU, no compile, no commit.
Local copies: lit/ (MANIFEST.tsv). Repos fetched 2026-11-25: Saroufim origin/HEAD 2ff7b2f (10 commits); Hazy main 7309cec (HEAD as of 2026-11-10 and today are the same commit, last change 2025-06-02); Hazy throughput 91eaff2 (same both dates); mirage ed771bd; vdcores cloned; fork Pranshu-Bahadur at d1194f1 with no commits absent from upstream (`git log origin/HEAD --not up/main` empty).

## Status table
| # | Thread | Status | Evidence |
|---|---|---|---|
| T1 | Hazy misses Saroufim's numerical criteria | OPEN | Primary statement: RESULTS.md:46-49 ("Hazy misses them"). Code unchanged at HEAD: Saroufim's vendored upgate.cu and matvec_adds.cu are byte-identical to Hazy 7309cec (diff -q). No issue in Saroufim's repo (gh issue list: none); no PR addressing it (PRs #1-#6, lit/saroufim_pr2.txt). Open Hazy issue #15 reports a memory-ordering race in exactly this code (lit/hazy_issue15_body.txt:17-38) |
| T2 | Logit precision differs between arms | OPEN | Still stated at HEAD: "Conventional scratch/logits are FP32; Hazy logits are BF16" (RESULTS.md:53). Cause of T1 not established: "Hazy's smaller H100 errors have no established explanation" (:49); "not an identical-arithmetic scheduling ablation" (:53-54) |
| T3 | DSpark logit/confidence differences | UNRESOLVABLE BY US | Still open at HEAD: experimental/dspark/README.md:3-4, :30-32 (head/base-logit rel-L2 4.1622% / 3.4438%, confidence up to 0.03929). Needs GB300 and "unavailable external replay artifacts" (README.md:45) |
| T4 | Where TKCC's "up to 1.7x" occurs | CLOSED (figure-label reading) | Fig. 6 is a vector PDF (lit/tkcc_src/Figures/5_1_llama_results_pdf.pdf); label x-positions (data/fig6_words.tsv, tools/fig_words.py) map to bars in legend order. Table below |
| T5 | TKCC baseline commits, tuning, precision, TPS definition, timed region | UNRESOLVABLE BY US | A.2 gives repo URLs only (tkcc.txt:1132-1139); §5.1 gives no settings (tkcc.txt:648-654). Searched tkcc.txt, tkcc_html.txt, tkcc_src/Sections/appendix. Resolved only by the authors stating commits, flags, precision, TPS definition, timed region |
| T6 | Hazy "<1 ms" vs Together 990 TPS (1.010 ms) | OPEN | Hazy measured 32-token prompt, 128 generated (hazy_no_bubbles.txt:9). Together's 990 (together_compiler.txt:274) states no OSL. TKCC Fig. 6 shows Hazy H100 990 at OSL 256 and 971 at OSL 1024 (data/fig6_words.tsv), i.e. TPS falls with OSL. No source states which OSL the post's 990 used |
| T7 | Hazy attention: split-K? | CLOSED | Code read, below |
| T8 | Zoo 1.05 µs vs Together 646 ns comparable? | OPEN | Together defines cost as end of kernel one to after the end of the sync in kernel two (together_compiler.txt:311). Zoo: "release-add counter ... (bench/gbar2.cu)" (runs/s12-oss20-h100-a1/notes/gap.md:20), "1 counter 1.05 us ... per barrier; contention is not the cost (round-trip latency is)" (journal.md:365). bench/gbar2.cu is not in the repo (git ls-files: no match), so the zoo's interval is undefined |
| T9 | Inductor fusion defaults at the pinned torch | CLOSED | Code read, below |
| T10 | Agent megakernels vs agent multi-kernels at comparable budget | CLOSED | TKCC Fig. 5b: ensembles of naive agents vs agents with a distinct strategy, one being "Megakernel: grow a single persistent kernel..." (tkcc.txt:1596-1622); setting MiniMax-M3 layer 3, B200 TP4 (tkcc.txt:510); "On AMD GLM 5.3, we saw the megakernel agent spend 24-hours, only to come up with 0.22% faster performance" (:1635-1636). Not Llama-1B, not H100 |
| T11 | "Evo 2 B300 study" in Saroufim's repo | CLOSED: exists | commit 7d05130 (2026-11-05) "Add Evo 2 CUDA Graph baseline versus Hyperkernel", merged as PR #6; listed in the current README (repos/megakernels-vs-cuda-graphs/README.md:25: "Evo 2 7B decode on B300") |
| T12a | Megakernel vs graphs for a spec-decode draft loop, batch 1 | CLOSED | DSpark: one request, five draft tokens, megakernel 828.544 vs SGLang graph+PDL 803.968 µs p50, MK 3.06% slower, 0/96 pairs, GB300 (experimental/dspark/README.md:7-21) |
| T12b | Same, including target verification, on H100, vs conditional nodes / device graph launch | OPEN | DSpark excludes target verification (dspark/README.md:25-27); its device-graph runtime (dspark_device_graph_runtime_kernel.cu:282, :316) is not the timed baseline in the README table. Zoo track C is B200 only and compares with vLLM/SGLang spec decoding (zoo README.md track C section). TKCC: no such comparison (tkcc.txt searched for "speculat", "draft") |
| T13 | Together sync-table methodology | UNRESOLVABLE BY US | Post gives the cost definition only (together_compiler.txt:311); no kernel bodies, grids or n in the post or the paper (tkcc.txt searched for "grid.sync", "sync"). Resolved by the authors; our M1/M2 measure our own version |
| T14 | Saroufim competition rules | CLOSED | Reading, below |
| T15 (new) | Hazy issue #15: down-projection reads stale silu_out (no release/acquire) | OPEN | Open issue, 0 comments (lit/hazy_issue15_body.txt:2, :5). Verified in code: fence commented out at upgate.cu:114 between the TMA store wait (:111) and the relaxed atomicAdd (:117); consumer polls with a volatile load then reads with ordinary loads (matvec_adds.cu:129-146). Same code in Saroufim's copy |
| T16 (new) | Saroufim PR #2 SIGSEGV cause | OPEN (minor) | "The crash did not reproduce; its cause is unresolved" (lit/saroufim_pr2.txt:17) |

## Answers for CLOSED threads settled by reading
- T4 (TKCC Fig. 6, TPS, bars in legend order TKCC / Hazy MK / graph+PDL / graph / Mirage / VDCores):
  H100: OSL 256: 1137 / 990 / 931 / 865 / 659 / 823; 1024: 1127 / 971 / 940 / 844 / 616 / 590; 4096: 1079 / 916 / 889 / 841 / 489 / 222; 16384: 971 / 819 / 825 / 755 / 265 / 65; 65536: 731 / 629 / 637 / 601 / 93 / 17.
  B200 (no VDCores label): 256: 2118 / 1649 / 1249 / 1161 / 675; 1024: 2011 / 1569 / 1230 / 1160 / 633; 4096: 1945 / 1414 / 1268 / 1124 / 504; 16384: 1871 / 1058 / 1123 / 1010 / 276; 65536: 1482 / 598 / 892 / 841 / 98.
  TKCC / Hazy: H100 max 1.19x (OSL 16384); B200 1.28x, 1.28x, 1.38x, 1.77x (16384), 2.48x (65536). TKCC / graph+PDL on B200 at 65536 = 1.66x. So "up to 1.7x" (tkcc.txt:26, :133-134, :588-591) does NOT occur on H100. It matches B200 at OSL 16384 vs Hazy (1.77x), or B200 at 65536 vs graph+PDL (1.66x); the B200 65536 ratio vs Hazy (2.48x) exceeds it. Which comparison the text means is not stated.
  Also: Hazy MK falls BELOW torch graph+PDL at OSL >= 16384 on both GPUs (H100 819 < 825, 629 < 637; B200 1058 < 1123, 598 < 892).
- T7: no split-K. The latency scheduler hard-codes `num_attention_partitions = 1` (Megakernels/megakernels/demos/latency/scheduler.py:277) and asserts `skip_attn_reduction` (:276). One PartialAttention instruction per KV head (loop :302-309), so attention runs on num_kv_heads CTAs and each scans the whole context. `pick_num_attention_partitions` (:21-35, chunks of 256, capped at 24 with "TODO limitation until we have a better reduction tree") has no caller (grep). Max supported context: not found in the scheduler; Saroufim ran KV capacity 16,384 (RESULTS.md:19).
- T9 (torch 7c8ec84dab, Saroufim's pin, RESULTS.md:61; lit/torch_inductor_*_7c8ec84.py): combo_kernels = False ("combine data-independent kernels ... (Experimental)", config.py:549-551), so independent work is not co-scheduled by default; aggressive_fusion = False ("fuse even in cases without common reads", :477-478); epilogue_fusion = True (:164); max_fusion_size = 64 (:509); score_fusion_memory_threshold = 10 (:498); benchmark_fusion off unless env (:483); freezing off unless env (:805); max_autotune off unless env (:334). The no-shared-data veto: `if shared_data_score == 0 and (not config.aggressive_fusion or ...reduction): ... return False` (choices.py:219-245). Caveat: Saroufim's conventional arm is hand-written kernels + Triton attention, not Inductor (README.md:34-37); Together's torch version is UNKNOWN.
- T14 (llama/AGENTS.md, llama/README.md): edit kernels/ (candidate.py, projection.cu, attention.py) or megakernel/ (AGENTS.md:8-11); keep each baseline's changes separate (:14); preserve prepare/build/output_logits (:18-23) and the mk_llama binding (:32); model, prompts, harness, references and numerical rules fixed; layouts may be precomputed, not prompt-dependent activations or outputs; no specialising, bypassing work or relaxing checks; run timing without other workloads; report numerical fidelity separately from speed (:49-53); PR includes mechanism, benchmark comment, numerical tradeoff; no weights/binaries in Git; merge is manual (:3-4, :55-56). CI: one Modal H100, three alternating process pairs, 5 warmups + 10 timed 127-step sequences on one prompt, paired t intervals and independent numerical checks (llama/README.md:81-84); the full evaluation remains the 8-prompt protocol (RESULTS.md:24-29). Numerical criterion: upper paired-prompt bootstrap 95% bound of each error delta (vs native HF BF16) <= 0, KL and absolute NLL (RESULTS.md:44-46).

## OPEN threads: Step 3
T1. Open: whether Hazy's miss of the KL/NLL criterion (H100 deltas: canonical KL +0.00010668, NLL +0.00016063; timed KL +0.00010127, NLL +0.00058635; RESULTS.md:39-42) is caused by the issue #15 race, by BF16 logits (T2), or both.
- Smallest action: run Saroufim's full numerical evaluation on (a) stock Hazy, (b) Hazy + the issue #15 patch, same session. GPU: Y (H100; Hazy builds only for sm_90a). RTX 3050: N.
- Who: either.
- Changes: if the patch makes Hazy pass, the +0.69% "win" was measured on an incorrect kernel. Feeds REGIME_TABLE row 1, P2, P3.
- PR candidate: see T15.

T2. Open: whether matching logit precision (FP32 logits in Hazy, or BF16 in both) changes the pass/fail and the timing.
- Smallest action: one variant of the Hazy LM-head store writing FP32 logits, run through the full evaluation. GPU: Y (H100). RTX 3050: N.
- Who: either.
- Changes: separates numerics from execution in the 0.69% (feeds the R4 rung's parity and P2).
- PR candidate: a single change to rms_lm_head.cu output dtype. Evidence: full numerical evaluation + CI timing. Predicted timing: SLOWER for Hazy (more bytes written: 128,256 vocab x 4 B vs 2 B per step, INFERRED small, sub-µs to a few µs).

T6. Open: which OSL Together's 990 TPS used.
- Smallest action: ask Together (P3 letter); or time stock Hazy at OSL 128 and 256 in one session. GPU for the second: Y. RTX 3050: N.
- Who: the authors (cheapest) or us.
- Changes: reconciles Hazy's blog, Saroufim (972.78 µs at 128 out) and Together's 990; no hypothesis depends on it strongly; feeds P3's neutral questions.

T8. Open: what interval the zoo's 1.05 µs measures.
- Smallest action: M3 (REFEREE §3, per-CTA arrival-to-release and barrier-only spans) on the zoo gpt-oss-20b engine; or ask the zoo author for bench/gbar2.cu. GPU: Y (sm_90a engine). RTX 3050: N.
- Who: either.
- Changes: fixes s in the gpt-oss model (REFEREE §4), whose PDL-case sign flips between 1.05 and 2 µs; feeds H-e (small-active MoE) and PLAN_v1.

T12b. Open: megakernel vs graphs (with device launch or conditional nodes) for a full draft-verify loop at batch 1 on H100.
- Smallest action: none cheap: needs a spec-decode megakernel on H100 (none found locally) plus a conditional-node graph baseline. GPU: Y. RTX 3050: correctness of the graph side only (conditional nodes need CUDA 12.4+, sm >= 5.0; INFERRED from the CUDA docs, not in lit\).
- Who: us (build) or the zoo (track C engine is B200).
- Changes: the direct test of H-e's first regime; feeds REGIME_SEARCH rank-1/R-C.

T15. Open: Hazy issue #15 race.
- Smallest action: apply the issue's patch (consumer acquire fence after the poll; matvec_adds.cu, lit/hazy_issue15_body.txt:40-50+) and rerun the canary test + Saroufim's numerical evaluation. GPU: Y. RTX 3050: N.
- Who: either (Hazy maintainers for upstream; us for Saroufim's vendored copy).
- Changes: corrects the megakernel arm before any execution claim; supports H-a (execution parity) if the fixed megakernel loses to graphs+PDL.
- PR candidate (llama/AGENTS.md: one change, megakernel/ only, numerical tradeoff stated): the single change is the issue's release/acquire fence pair in llama/megakernel/upgate.cu:114 + matvec_adds.cu consumer. Evidence needed: the canary failure rate before/after (issue method), the full numerical evaluation, the CI timing comment. Predicted timing: SLOWER. The issue measured +4.9% decode at batch 1 (1.0078 -> 1.0568 ms/token, lit/hazy_issue15_body.txt:40). Applied to RESULTS.md:9 (972.78 µs) that is ~1020 µs vs 979.51 µs for graphs+PDL, i.e. the megakernel would turn ~4% slower (INFERRED; different harness).

T16. Open: cause of the PR #2 SIGSEGV. Smallest action: the maintainers rerun with compute-sanitizer. GPU: Y. Who: the authors. Changes: nothing in H-a..H-e; harness robustness only.

## Findings that bear on Section 3 hypotheses
- H-c REFUTED as stated: TKCC did run agent strategies including a dedicated megakernel agent against other strategies under the same trial budget (tkcc.txt:1596-1639; Fig. 5, MiniMax-M3 layer 3, B200 TP4, :510). It did NOT run that test on Llama-1B or H100.
- H-b SUPPORTED by local evidence: Hazy's attention is unsplit (T7), and in TKCC's own Fig. 6 Hazy falls below torch graph+PDL from OSL 16384 on both GPUs. But the 1.7x is not an H100 number at all (max 1.19x on H100).
- H-a partly SUPPORTED: TKCC §5.1 says paging was worth "only 3.1%" and PDL, graphs and L2 prefetch "recover the benefits of a single persistent kernel" (tkcc.txt:652-654). (The addendum's "3.3% (990 -> 961)" is not in the post or paper text: not verified.)
- Not an inconsistency: "98%" (together_compiler.txt:191) vs 975/990 = 98.5% (:334, :274).
- Harness floor in Saroufim's own CI: the unchanged megakernel shifted +0.24% [+0.19%, +0.28%] just from being compiled separately per side (lit/saroufim_pr2.txt:33-35). That is about a third of the 0.69% headline, which is direct evidence for T0.1's purpose.
- Not verified (no local text found): Together ladder values 864 and 953; prefetch 990 -> 961; 20-warp 1.2-1.5x; Inductor 39-58% L2 effect, 2.1x zero-ID, 4-21% MoE, 49% freezing; MoE counter-evidence 5-19%, 6.9%, +17%. Of these, only qualitative statements were found at together_compiler.txt:208, :215-216, :331, :338, :343-344. The continual-compilation blog post URL guessed (together.ai/blog/together-compiler) returned 404; its content is covered by arXiv 2611.14681.
