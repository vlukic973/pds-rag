# PDS Question Answering: a local, cited RAG demo

Ask plain-English questions about a financial **Product Disclosure Statement (PDS)** and get short answers that cite the PDF pages they came from. Everything runs on your own laptop: no API keys, no cloud calls, and the document never leaves the machine.

The demo document is the 56-page PDS for the **Westpac NZD Subordinated Notes** (2016), a complex regulated financial product. That makes it a good test of whether a retrieval system stays faithful to the source.

> **Status: v0.3-eval.** The v0.2-audit pipeline plus a 20-question evaluation set and a scoring script, so every later change can be measured against the baseline. Next: retrieval experiments.

![Screenshot of the app](docs/screenshot.png)
<!-- TODO: add docs/screenshot.png -->

## What it does

- Splits the PDS into overlapping chunks, each tagged with its PDF page number.
- Embeds the chunks locally and retrieves the passages most similar to a question.
- Asks a local LLM to answer **only** from those passages, citing pages like `[p. 12]`.
- Shows the retrieved passages beside every answer, so a reader can check the claim against the source.
- Is instructed to reply "I don't know. The document does not cover this." when the passages don't contain the answer, and not to give personal financial advice.
- Checks that every page the answer cites was actually retrieved, and warns when it wasn't.
- Writes a hash-chained audit record for every question, including failures.

## Architecture

```
 PDF (56 pages)
   │  pypdf: extract text page by page
   ▼
 Chunks (800 chars, 120 overlap, tagged with page + chunk id)
   │  Ollama: nomic-embed-text
   ▼
 InMemoryVectorStore  ──saved to──▶  index/pds_index.json
   │  top-k similarity search (k = 4 by default)
   ▼
 Prompt: rules + numbered passages + question
   │  Ollama: llama3.2 (temperature 0)
   ▼
 Answer with [p. N] citations  +  the source passages
```

| Piece | Choice | Why |
|---|---|---|
| PDF parsing | `pypdf` | Pure Python, keeps page numbers |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | Simple, well understood baseline |
| Embeddings | `nomic-embed-text` via Ollama | Local, no PyTorch needed |
| Vector store | LangChain `InMemoryVectorStore`, saved as JSON | A few hundred chunks don't need a database; no heavy native dependencies |
| LLM | `llama3.2` (3B) via Ollama | Runs on a laptop CPU |
| UI | Streamlit | Chat interface with expandable sources |

All settings (models, chunk size, overlap, top-k, prompt version) live at the top of [`rag.py`](rag.py).

## Setup

You need Python 3.10+ and [Ollama](https://ollama.com/download).

```bash
git clone https://github.com/vlukic973/pds-rag.git
cd pds-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Get the models (once)
ollama pull llama3.2
ollama pull nomic-embed-text
```

Download the PDS and save it as `data/Product_Disclosure_Statement.pdf`. The PDF is not in this repo; [data/README.md](data/README.md) says where to get it.

Keep Ollama running in a separate terminal tab (skip this if the Ollama desktop app is already running):

```bash
ollama serve
```

## Run it

**Command line**

```bash
python rag.py "What is the minimum amount I can apply for?"
```

**Streamlit app**

```bash
streamlit run app.py
```

Then open http://localhost:8501.

**Audit log**

```bash
python audit.py verify     # recompute the hash chain; exit code 1 if anything was changed
python audit.py tail       # show the last 5 records
python audit.py head       # print the latest hash (to anchor it somewhere else)
```

The app also has a **Verify audit log** button in the sidebar.

**Evaluation**

```bash
python eval.py --retrieval-only   # retrieval hit rate only, no LLM (seconds)
python eval.py                    # full run: correctness, citations, refusals
```

Scores 20 questions in [eval/questions.jsonl](eval/questions.jsonl) (16 answerable, 4 the document can't answer) on retrieval hit rate@k, answer correctness (key facts present), citation accuracy and refusal accuracy. Results are saved to `eval/results/` and each run is recorded in the audit log. How the questions were made and checked: [eval/README.md](eval/README.md).

**Parameter sweep**

```bash
python sweep.py                   # retrieval-only sweep of k, chunking, embedding model (minutes)
python sweep.py --stage full      # full LLM runs for the baseline and the best settings
```

Changes one setting at a time from the baseline, as listed in [eval/sweep.json](eval/sweep.json), testing retrieval first because it is fast, and comparing each run with the baseline question by question. See [eval/README.md](eval/README.md#parameter-sweep).

**Tests** (no Ollama needed; they use a fake model and retriever)

```bash
python -m unittest -v
```

The first run embeds the whole PDF (a minute or two on a laptop CPU) and saves the index to `index/`. The first question after that can also take a while, because Ollama loads `llama3.2` into memory. Later questions are faster.

Example questions:

- What is the interest rate on the Notes?
- What is the minimum amount I can apply for?
- When can the Notes be converted into shares?
- What are the main risks of this investment?
- What is the capital of France? *(should be refused)*

## Governance, risk and compliance (GRCE) by design

This project treats a financial document assistant as something that has to be trustworthy, not just fluent.

- **Citations on every answer.** Each sentence should carry a `[p. N]` page reference, and the exact retrieved passages are shown in the UI and printed by the CLI. Nothing has to be taken on trust.
- **Fully local.** The document, embeddings, index and model all stay on the machine. No data goes to a third-party API, which matters for confidential or client documents.
- **Refuses when the answer isn't there.** The prompt tells the model to say "I don't know" instead of guessing or falling back on outside knowledge.
- **No financial advice.** The prompt limits the model to describing what the document says, and the UI states that the demo is not financial advice.
- **Reproducible settings.** Temperature 0, pinned model names and a versioned prompt (`PROMPT_VERSION`) shown in the UI, so a result can be traced back to the configuration that produced it.
- **Citation check.** Cited pages are compared with the retrieved pages. Answers citing a page that wasn't retrieved, or citing nothing, are flagged in the UI and the log.
- **Tamper-evident audit log.** One JSONL record per question with the trace id, git commit, model, temperature, prompt version, embedding model, index fingerprint, retrieved chunk ids and scores, cited pages, citation check, refusal flag, latency and errors. Questions are redacted (numbers, emails, phone numbers masked) and answers are stored only as a SHA-256 hash. Records are hash-chained, so `python audit.py verify` detects any edit, deletion or reordering. Logging fails closed: no record, no answer. Details and limits in [docs/AUDIT_LOG.md](docs/AUDIT_LOG.md).

See [RISK_ASSESSMENT.md](RISK_ASSESSMENT.md) for the risks, current controls and remaining gaps.

## Known limitations

- **Small evaluation set.** 20 questions, scored by matching key facts as text. Good enough to compare versions, too small for precise accuracy claims; see [eval/README.md](eval/README.md#limits).
- **Guardrails are prompt-based.** The refusal and no-advice rules depend on the model following instructions. A 3B model can still hallucinate, miscite a page or answer from general knowledge.
- **The citation check is page-level.** It confirms a cited page was retrieved, not that the page supports the sentence (that needs a faithfulness check, planned with the eval set).
- **Tables and layout are lost.** `pypdf` flattens tables and multi-column text, so questions about tabular figures may retrieve garbled text.
- **Dense retrieval only.** Exact terms (dates, defined terms, clause names) can be missed by similarity search.
- **The index doesn't notice a changed PDF.** If you replace the PDF, click **Rebuild index** or delete `index/`.
- **The audit log is tamper-evident, not tamper-proof.** Someone with write access could rewrite the whole file, or cut records off the end, unless the latest hash is anchored elsewhere. Redaction is regex-based and won't catch names.
- **Single document, single user.** No authentication; intended to run on localhost.
- **Citations use the page's position in the PDF file**, which is 2 more than the number printed on the PDS page (and shown by most PDF viewers): `[p. 10]` is printed page 8. Planned fix: cite the printed page labels.

## Roadmap

1. ~~**Evaluation set:** 15 to 20 questions with expected answers and pages, including unanswerable ones, scored for correctness, citation accuracy and refusal.~~ Done in v0.3-eval (`eval.py`, `eval/questions.jsonl`).
2. ~~**Audit log:** append-only JSONL record of each question.~~ Done in v0.2-audit (hash-chained, with verify).
3. **Retrieval experiments:** chunk size, overlap and top-k, compared against this baseline on the eval set.
4. **Hybrid search:** BM25 keyword search combined with embeddings.
5. **Reranker:** a cross-encoder to reorder retrieved passages.
6. **Table-aware parsing** of the PDF.
7. ~~**Citation check:** flag answers that cite pages that weren't retrieved.~~ Done in v0.2-audit. Next: sentence-level faithfulness.

## Project layout

```
pds-rag/
├── rag.py              # pipeline: load, chunk, embed, retrieve, answer
├── app.py              # Streamlit chat UI
├── audit.py            # hash-chained JSONL audit log + verify CLI
├── eval.py             # scores the pipeline on the evaluation set
├── sweep.py            # one-change-at-a-time parameter sweep over eval.py
├── eval/               # questions.jsonl, sweep.json, checking guide, results/
├── tests/              # unit tests (fake model, no Ollama needed)
├── logs/audit.jsonl    # created on first question (git-ignored)
├── requirements.txt
├── data/README.md      # where to download the PDS (PDF not committed)
├── docs/               # screenshot, AUDIT_LOG.md
├── RISK_ASSESSMENT.md
└── LICENSE
```

## Disclaimer

This is a technical demo, not financial advice. Answers can be wrong; always check the cited pages of the original document. The PDS belongs to Westpac Banking Corporation and is not distributed with this repository.

## License

MIT, see [LICENSE](LICENSE). The licence covers the code only, not the PDS.
