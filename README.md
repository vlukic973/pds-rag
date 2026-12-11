# PDS Question Answering: a local, cited RAG demo

Ask plain-English questions about a financial **Product Disclosure Statement (PDS)** and get short answers that cite the PDF pages they came from. Everything runs on your own laptop: no API keys, no cloud calls, and the document never leaves the machine.

The demo document is the 56-page PDS for the **Westpac NZD Subordinated Notes** (2016), a complex regulated financial product. That makes it a good test of whether a retrieval system stays faithful to the source.

> **Status: v0.1-baseline.** A working, deliberately simple pipeline. It is the baseline that later versions (evaluation set, audit log, retrieval experiments) will be measured against.

![Screenshot of the app](docs/screenshot.png)
<!-- TODO: add docs/screenshot.png -->

## What it does

- Splits the PDS into overlapping chunks, each tagged with its PDF page number.
- Embeds the chunks locally and retrieves the passages most similar to a question.
- Asks a local LLM to answer **only** from those passages, citing pages like `[p. 12]`.
- Shows the retrieved passages beside every answer, so a reader can check the claim against the source.
- Is instructed to reply "I don't know. The document does not cover this." when the passages don't contain the answer, and not to give personal financial advice.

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

See [RISK_ASSESSMENT.md](RISK_ASSESSMENT.md) for the risks, current controls and remaining gaps.

## Known limitations

- **Not yet evaluated.** There is no test set yet, so accuracy, citation correctness and refusal rate are unmeasured.
- **Guardrails are prompt-based.** The refusal and no-advice rules depend on the model following instructions. A 3B model can still hallucinate, miscite a page or answer from general knowledge.
- **Citations aren't checked.** The app doesn't verify that a cited page was among the retrieved passages.
- **Tables and layout are lost.** `pypdf` flattens tables and multi-column text, so questions about tabular figures may retrieve garbled text.
- **Dense retrieval only.** Exact terms (dates, defined terms, clause names) can be missed by similarity search.
- **The index doesn't notice a changed PDF.** If you replace the PDF, click **Rebuild index** or delete `index/`.
- **No audit log yet.** Questions and answers are kept only for the browser session.
- **Single document, single user.** No authentication; intended to run on localhost.
- **Page numbers are PDF page numbers**, which differ from the numbers printed on the PDS pages.

## Roadmap

1. **Evaluation set:** 15 to 20 questions with expected answers and pages, including unanswerable ones, scored for correctness, citation accuracy and refusal.
2. **Audit log:** append-only JSONL record of each question, retrieved chunk ids, model, prompt version and answer.
3. **Retrieval experiments:** chunk size, overlap and top-k, compared against this baseline on the eval set.
4. **Hybrid search:** BM25 keyword search combined with embeddings.
5. **Reranker:** a cross-encoder to reorder retrieved passages.
6. **Table-aware parsing** of the PDF.
7. **Citation check:** flag answers that cite pages that weren't retrieved.

## Project layout

```
pds-rag/
├── rag.py              # pipeline: load, chunk, embed, retrieve, answer
├── app.py              # Streamlit chat UI
├── requirements.txt
├── data/README.md      # where to download the PDS (PDF not committed)
├── docs/               # screenshot
├── RISK_ASSESSMENT.md
└── LICENSE
```

## Disclaimer

This is a technical demo, not financial advice. Answers can be wrong; always check the cited pages of the original document. The PDS belongs to Westpac Banking Corporation and is not distributed with this repository.

## License

MIT, see [LICENSE](LICENSE). The licence covers the code only, not the PDS.
