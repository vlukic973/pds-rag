# Sweep summary: sweep1

Generated 2026-12-17 02:45 UTC from `eval/results/`. 20 questions (16 answerable), questions file sha256 `9e4971a79b9e`. Baseline: k=4, chunks 800/120, nomic-embed-text, llama3.2. Latest run per setting; every row links to its result file.

## Stage 1: retrieval only (no LLM)

| Change | k | Chunk/overlap | Embedding | Hit@k | ci95 | MRR | Context chars | vs baseline | p | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | 4 | 800/120 | nomic-embed-text | 56% (9/16) | 33%-77% | 0.49 | 2427 |  |  | 7.6 |
| chunk_overlap=0 | 4 | 800/0 | nomic-embed-text | 62% (10/16) | 39%-82% | 0.531 | 2560 | +1 / -0 | 1.00 | 10.2 |
| chunk_overlap=200 | 4 | 800/200 | nomic-embed-text | 69% (11/16) | 44%-86% | 0.609 | 2632 | +2 / -0 | 0.50 | 7.4 |
| chunk_overlap=60 | 4 | 800/60 | nomic-embed-text | 69% (11/16) | 44%-86% | 0.615 | 2331 | +2 / -0 | 0.50 | 8.2 |
| chunk_size=1000 | 4 | 1000/120 | nomic-embed-text | 56% (9/16) | 33%-77% | 0.531 | 2651 | +0 / -0 |  | 8.4 |
| chunk_size=1200 | 4 | 1200/120 | nomic-embed-text | 69% (11/16) | 44%-86% | 0.479 | 3508 | +2 / -0 | 0.50 | 9.4 |
| chunk_size=400 | 4 | 400/120 | nomic-embed-text | 81% (13/16) | 57%-93% | 0.62 | 1378 | +4 / -0 | 0.12 | 8.0 |
| chunk_size=600 | 4 | 600/120 | nomic-embed-text | 69% (11/16) | 44%-86% | 0.656 | 1986 | +2 / -0 | 0.50 | 10.5 |
| k=2 | 2 | 800/120 | nomic-embed-text | 50% (8/16) | 28%-72% | 0.469 | 1257 | +0 / -1 | 1.00 | 7.3 |
| k=3 | 3 | 800/120 | nomic-embed-text | 56% (9/16) | 33%-77% | 0.49 | 1848 | +0 / -0 |  | 7.2 |
| k=6 | 6 | 800/120 | nomic-embed-text | 75% (12/16) | 51%-90% | 0.523 | 3755 | +3 / -0 | 0.25 | 7.0 |
| k=8 | 8 | 800/120 | nomic-embed-text | 81% (13/16) | 57%-93% | 0.532 | 5055 (over budget) | +4 / -0 | 0.12 | 7.1 |

## Full runs (retrieval + LLM answers)

| Change | LLM | Hit@k | Correct | ci95 | Cites expected page | Citation check | Refusal acc. | False refusals | Context chars | vs baseline | p | Seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **baseline** | llama3.2 | 56% (9/16) | 62% (10/16) | 39%-82% | 36% (5/14) | 50% (7/14) | 100% (4/4) | 12% (2/16) | 2427 |  |  | 2372.9 |
| k=6 | llama3.2 | 69% (11/16) | 69% (11/16) | 44%-86% | 47% (7/15) | 53% (8/15) | 100% (4/4) | 6% (1/16) | 3755 | +1 / -0 | 1.00 | 3605.2 |

**Reading this table.** The set has 16 answerable questions, so one question moves a rate by 6 points, and the 95% interval (ci95, Wilson) on each rate is wide. *vs baseline* counts questions this run gets right that the baseline gets wrong (+) and the reverse (-). Only those changed questions carry information, and *p* is the exact sign test on them: the chance of a split at least this uneven if the change made no difference. With so few questions, p will rarely drop below 0.05, so treat a gain of one or two questions as a lead to confirm (more questions, a second document), not a result. Reruns don't reduce this noise: at temperature 0 the same settings give the same answers, so the uncertainty comes from the small question set, not from the model.

Retrieval rows score hit rate@k, which almost always rises with k and with chunk size because more text is retrieved; *context chars* (average characters sent to the LLM per question) shows that cost. Runs over the 5000 character budget in sweep.json are not picked for full runs.

