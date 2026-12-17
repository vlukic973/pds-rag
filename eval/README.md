# Evaluation set

`questions.jsonl` holds 20 questions about the PDS: 16 the document answers and 4 it doesn't. `python eval.py` (in the project root) runs them through the same `rag.ask()` the app uses and scores the answers.

## How the questions were made

The ground truth comes from the PDF, not from the model being tested:

1. **Drafted from the text.** The PDF was split into pages with `pypdf` (the same extraction the pipeline uses). Questions were written from specific passages, with the answer, the key facts that must appear in a correct answer, and every PDF page where the fact appears (found by searching the extracted text).
2. **Checked by a person.** Every item starts as `"verified": false`. You check each one against the page it cites (see below) and flip it to `true`. A draft is only ground truth once a human has confirmed it.
3. **Scored by rules, not by another model.** Key facts are matched as text, so every score can be traced to a string in the answer.

The mix is deliberate:

| Type | Questions | What it tests |
|---|---|---|
| Numbers and amounts | q01, q05, q08, q13, q14 | Exact figures survive retrieval and generation |
| Dates | q02, q03, q04 | Easily confused dates (2021 vs 2026) |
| Defined terms | q07, q11, q12 | Explaining PDS concepts faithfully |
| Exact lookups | q06, q09, q10, q15 | Names and codes (WBC010 is hard for embedding search) |
| Spread over pages | q16 | Facts repeated in several sections |
| Unanswerable | u01 to u04 | Refusing instead of guessing, including two traps |

## Two kinds of page number

The PDF file contains page labels, so viewers such as Preview show the numbers printed on the PDS pages: the cover is i, the inside cover ii, and printed page 1 is the third page of the file. The pipeline (`pypdf`) counts pages by their position in the file, so the app cites file page 10 for what your viewer calls page 8. Each question lists both.

## Fields

| Field | Meaning |
|---|---|
| `id` | `q..` answerable, `u..` unanswerable |
| `question` | Asked exactly as written |
| `expected_answer` | Reference answer for a human reader (not used in scoring) |
| `key_facts` | Each must appear in the answer. A list inside the list means "any of these" (e.g. `["1 september 2026", "september 1, 2026"]`) |
| `also_accept` | Unanswerable only: an answer containing these also counts as correct (u01: "the Margin will be determined after the Bookbuild") |
| `must_not_contain` | Regular expressions the answer must never match, checked after normalisation (u01: any percentage, since the real Margin isn't in the document) |
| `expected_pages` | Page positions in the PDF file (1 to 56) where the answer is. This is what the app cites and what scoring uses |
| `printed_pages` | The same pages as numbered in the PDS itself, and as your PDF viewer labels them (for checking only) |
| `source_quote` | The sentence the answer comes from, to make checking fast |
| `verified` | `true` once a person has checked it |

Matching ignores case, currency signs, thousands separators and `[p. N]` citations, so "NZ$5,000" matches `5,000` and `5000`.

## How to check the questions (about 20 minutes)

Open `data/Product_Disclosure_Statement.pdf` and `questions.jsonl` side by side. For each line:

1. **Go to the first page in `printed_pages`** and find the `source_quote`. Does the page say what `expected_answer` says? If not, fix the answer and key facts.
2. **Check the key facts are fair.** Would a correct answer always contain them? Too strict (e.g. demanding a phrase the model could reasonably reword) makes the score look worse than it is. Add alternatives as a list if needed.
3. **Check the pages.** Remove a page that doesn't contain the answer. Add one if you notice the fact elsewhere: printed page N is file page N + 2 (the cover and inside cover come first), and the two application form pages after printed page 48 are file pages 51 and 52 (labelled a and b). Edit `expected_pages` and `printed_pages` together. Pages only need to be the right ones, not all of them: retrieval counts as a hit if any expected page is retrieved.
4. **For u01 to u04, confirm the document really doesn't answer it.** Search the PDF (Cmd+F) for the main words.
5. **Set `"verified": true`.** Edit and save; keep one JSON object per line.

Then run `python -m unittest tests.test_eval`: it checks the file is valid, pages are between 1 and 56, and each `expected_answer` passes its own key facts (which catches typos).

Things worth a second look while checking:

- **q04**: "quarterly" alone counts as correct, since it implies the four dates; listing the dates also counts.
- **q12** needs both "written off" and a loss word ("lose", "nothing further" or "terminated").
- **u01**: the actual Margin was announced after this PDS was printed, so any percentage in the answer is invented and marked wrong, even alongside "will be determined after the Bookbuild".
- **u03**: printed page 19 (file page 21) has a worked example with a hypothetical share price of A$30.00. An answer quoting it is wrong.

## Running it

```bash
python eval.py --retrieval-only    # seconds: retrieval hit rate only, no LLM
python eval.py                     # full run, about 20 LLM calls
python eval.py --verified-only     # only checked questions
python eval.py --k 6 --label k6    # an experiment, saved as ..._k6.json
```

What the numbers mean:

| Metric | Question it answers |
|---|---|
| Retrieval hit rate@k | For answerable questions, did any of the top k chunks come from an expected page? |
| Retrieval MRR | How high the first good chunk ranks (1.0 = always first) |
| Answer correctness | Not refused, and every key fact present |
| Key fact recall | Share of all key facts found (partial credit) |
| Citation check pass | Answers whose cited pages were all retrieved (`rag.check_citations`) |
| Cites an expected page | Answers that cite at least one page where the answer really is |
| Refusal accuracy | Unanswerable questions refused (or answered with `also_accept`) |
| False refusals | Answerable questions refused by mistake |

Each run saves `eval/results/<timestamp>_<label>.json` with the settings, scores and every answer, and appends an `eval_run` record to the audit log with the trace id of each question. Commit the results file of the baseline run, so later experiments can be compared with it.

## Parameter sweep

`sweep.py` tries one change at a time from a baseline and compares each with it. The settings live in [sweep.json](sweep.json): the baseline, lists of values for k, chunk size, chunk overlap and embedding model, the LLMs to try, and how many settings go forward to full runs.

```bash
python sweep.py --dry-run          # the plan, nothing runs
python sweep.py                    # stage 1: retrieval only, every setting (minutes)
python sweep.py --stage full       # stage 2: full runs for the baseline + best 2 settings
python sweep.py --stage llm        # stage 3: the best setting with each other LLM
python sweep.py --summary          # rebuild the comparison table
```

It runs cheapest first, because chunking, overlap, k and the embedding model only change retrieval:

1. **Retrieval** runs every setting without the LLM (seconds each). Settings that change chunking or the embedding model need their own index, built once and cached in `index/sweep/` (rebuilt automatically if the PDF changes).
2. **Full** runs the LLM evaluation for the baseline and the top `full_top_n` retrieval settings, ranked by hit rate, then MRR, then less context. Settings that send the LLM more than `max_context_chars` per question are not picked: more retrieved text almost always raises hit rate, but it slows answers, can bury the answer in noise, and can overflow Ollama's default context window.
3. **LLM** swaps the answering model on the best stage 2 setting. The LLM doesn't change retrieval, so it is tested last.

A full run is skipped when `eval/results/` already has one with identical settings and questions, so earlier `eval.py` runs count (use `--fresh` to rerun). Models that aren't installed are skipped with the `ollama pull` command to get them. Each result file records the complete configuration, the Ollama model digests, the PDF hash and the index file, and each run is logged as an `eval_run` in the audit log.

The summary (`eval/sweep_summary.md` and `.csv`) shows every metric, a 95% interval, and **vs baseline**: questions this run gets right that the baseline gets wrong (+), and the reverse (-), with an exact sign test p. With 16 answerable questions, a change needs to win about six questions and lose none before p falls below 0.05, so read small gains as leads, not findings. Rerunning the same settings doesn't help: at temperature 0 the answers repeat. More questions do.

## Limits

- Text matching can mark a correct but reworded answer wrong (or, rarely, a wrong answer right). Read the per-question output, not just the totals.
- 20 questions is small: one question is 5 to 6 points. Treat differences of one or two questions between runs as noise.
- The questions were drafted by the same person (with AI help) who built the system. An independent reviewer writing a few questions would make it stronger.
