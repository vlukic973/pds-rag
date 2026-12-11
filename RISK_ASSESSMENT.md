# Risk assessment: PDS Question Answering (v0.1-baseline)

**Scope:** a local, single-user demo that answers questions about one Product Disclosure Statement (Westpac NZD Subordinated Notes, 2016) using retrieval-augmented generation. Not deployed, not used for real investment decisions.

**Date:** 11 December 2026 · **Version assessed:** v0.1-baseline (prompt `v1`, `llama3.2`, `nomic-embed-text`, chunk 800/120, top-k 4)

Ratings are likelihood × impact for this demo setting (L = low, M = medium, H = high).

| # | Risk | Likelihood | Impact | Current controls | Gaps and next steps |
|---|---|---|---|---|---|
| 1 | **Hallucinated or wrong answer** (e.g. wrong interest rate or date) | M | H | Answer only from retrieved passages; temperature 0; sources shown for every answer | No measured accuracy. Build an eval set (roadmap 1) and track results per version |
| 2 | **Wrong or missing citation** | M | M | Prompt requires `[p. N]` after each sentence; retrieved pages listed under the answer | No automatic check that cited pages were retrieved (roadmap 7) |
| 3 | **Answers from outside knowledge instead of refusing** | M | M | Exact refusal string in the prompt | Prompt-only control; measure refusal rate with unanswerable questions in the eval set |
| 4 | **Reads as personal financial advice** | L | H | Prompt forbids advice; UI and README disclaimers | Add an output check for advice-style wording ("you should invest...") |
| 5 | **Relevant passage not retrieved** (answer exists but is missed) | M | M | Overlapping chunks; adjustable top-k in UI | Dense search only; test hybrid search and a reranker (roadmap 3 to 5) |
| 6 | **Tables and figures garbled by text extraction** | H | M | None beyond showing raw passages | Table-aware parsing (roadmap 6) |
| 7 | **Out-of-date or changed source document** | L | M | Manual **Rebuild index** button; PDS date stated in docs | Store a PDF hash with the index and rebuild automatically when it changes |
| 8 | **No record of what was asked and answered** | H | M | Model, prompt version and settings shown in UI | Append-only JSONL audit log (roadmap 2) |
| 9 | **Data leaving the machine** | L | H | All models run through local Ollama; no external API calls; index and logs git-ignored | Re-check if a hosted model is ever added |
| 10 | **Prompt injection via document text** | L | M | Single trusted, published regulatory document | Treat document text as untrusted if other PDFs are allowed |
| 11 | **Copyright / redistribution of the PDS** | L | M | PDF and index (which contains its text) are not committed; users download from the official source | None needed for the demo |
| 12 | **Unauthorised access** | L | L | Runs on localhost only | Add authentication before any shared or hosted deployment |

## Overall

Acceptable for a local portfolio demo with the disclaimers in place. **Not suitable** for customer-facing or advisory use until risks 1 to 3 are measured with an evaluation set and risk 8 is closed with an audit log. Those are the next two milestones.

## Review

Re-assess at each tagged release, and whenever the model, prompt, chunking or source document changes.
