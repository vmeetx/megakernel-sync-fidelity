# megakernel-zoo harness
Clone: repos/megakernel-zoo @ 95e315c808a7d935c10ef924a8fc0d901bfc3b89. Write-up: lit/zoo_writeup.txt (bilingual; line numbers of that file). X post: lit/zoo_xpost.html fetched, but it is a JS shell with no post text (meta check), so treat it as UNAVAILABLE for content.

## Agent loop
- Driver: `start.py` builds a workspace + prompt; agent runs `claude -p "$(cat ../PROMPT.md)" --dangerously-skip-permissions` (README.md:309-313).
- Prompt: goal >= 1.10x the fastest general engine at b1 and b8 (autoresearch/prompts/first_A.md:5-7); editable scope = `engine/` (:9); rules: function unchanged, interface fixed, one card, "The evaluator is not yours" (:21-27); stop = hours used up (:32-33; mk.py:43-44).
- Tool: `mk submit` runs eval/kernel_eval.py in a subprocess with a timeout (mk.py:52-65) and logs hypothesis + score (mk.py:68).
- Skill/playbook: autoresearch/skills/megakernel/SKILL.md, playbook.md (prior runs' measured wins/dead ends).

## Correctness
- Reference: model in FP64 (FP32 if it doesn't fit) (zoo_writeup.txt:87).
- Tolerance: rel-L2 median and p99 <= 2x HF BF16's own error (kernel_eval.py:74, :316-321); KL median/p99 <= 4x (kernel_eval.py:104-113); top-1 within 1 pt (zoo_writeup.txt:101).
- Hidden set: natural text/code/math to position 2000, pass/fail only (kernel_eval.py:394-427; zoo_writeup.txt:88).
- As it runs: logits from the timed run checked; slot-order reversal must be bit-identical (kernel_eval.py:362; zoo_writeup.txt:89).
- Per-step (teacher-forced logits) AND whole-reply (own greedy loop) checks (zoo_writeup.txt:107-110).

## Speed
- Estimand: time per token over HTTP, 64-token prompt, 1024 greedy tokens, b1 and b8 (zoo_writeup.txt:38); headline metric `http_step_us_b1` (kernel_eval.py:30).
- Baselines: SGLang 0.5.23 default flags, vLLM 0.32.0 recipe flags (eval/baselines_gpt-oss-20b_h100.json:10, :34); CUDA graphs yes, PDL never configured (grep for pdl/griddep/programmatic across eval, baselines and playbook: 0 hits).
- Protocol: same GPU, same job, 3 rounds, servers restarted, rotating first system (zoo_writeup.txt:156-158). 3 server starts x 3 repeats (baselines json :6).
- In-process timing: "step, no sampling, host-driven, wall clock around N steps with a final synchronize" (kernel_eval.py:34-35); CUPTI trace of launches and idle gaps (kernel_eval.py:36-38).

## Anti-reward-hacking
Evaluator outside the agent's scope (first_A.md:27); hidden set; timed-run logits checked; slot reversal; independent audit agent (zoo_writeup.txt:119-121, :125); audit findings table (:126-154). Wrong-stream timing named as a known attack (:86). Not seen: a binary hash per submission (source tgz is archived instead: runs-mac/*/src/s*.tgz).

## Kit: point it at a new model
Input: an HF checkpoint (or a hand-written reference for non-transformers models, README.md:331-333), a card, hours. Output: engine dir (CUDA + build.sh + api.py) that passes the suite. Needs: `scripts/eval_selftest.sh MODEL` then start.py (README.md:310-311); baselines json for the card.

## Their practice | our light tier | decision
| Practice | Ours | Decision |
|---|---|---|
| FP64 reference + 2x-HF-BF16 rel-L2 + 4x KL, median/p99 | Saroufim KL/NLL bootstrap gate | ADOPT theirs as the parity gate for both arms: same check, model-agnostic, already calibrated |
| Hidden set, timed-logit check, slot reversal | timed-output check | ADOPT |
| HTTP end-to-end estimand | in-process µs/step | REJECT as primary: adds server/tokenizer/SSE overhead that is not megakernel execution; keep as a secondary column |
| vLLM/SGLang default/recipe flags as the baseline | tuned graphs + PDL | REJECT: not the strongest fair baseline |
| 3 rounds, rotating order | ABAB, >= 3 processes | ADAPT: keep rotation, add ABAB within process |
| Audit agent | none | ADAPT: one read-only audit pass before the confirmation run |
| mkprof phase timer, CUPTI idle trace | per-CTA %globaltimer | ADOPT mkprof for the megakernel's phases |
| Source tgz per submission | binary hash | ADAPT: add sha256 of cuobjdump -sass |
