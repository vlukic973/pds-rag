# The audit log: how it works and why

Every question asked through the CLI or the Streamlit app leaves one record in `logs/audit.jsonl`. The log answers the questions a reviewer, auditor or incident investigator would ask later:

- **What happened?** Which passages were retrieved, which pages the answer cited, whether those citations checked out, whether the model refused, and whether anything failed.
- **With what?** The exact code version, model, temperature, prompt version, embedding model, chunking and index that produced the answer.
- **Can I trust the record?** Each record is chained to the one before it with SHA-256, so an edit, deletion or reordering can be detected.

The code is in [`audit.py`](../audit.py) (standard library only) and the `ask()` function in [`rag.py`](../rag.py).

## One record

```json
{
  "schema": 1,
  "seq": 3,
  "ts": "2026-12-14T01:48:38.675+00:00",
  "trace_id": "a395c4d97ff54d7a906906075ca0d8bb",
  "event": "question_answered",
  "app_version": "6b7d9b6",
  "llm_model": "llama3.2",
  "temperature": 0,
  "prompt_version": "v1",
  "embedding_model": "nomic-embed-text",
  "chunking": "800/120",
  "index_fingerprint": "9f2c…",
  "k": 4,
  "question_redacted": "I'm [NUM] with $[NUM]. What is the interest rate?",
  "question_chars": 48,
  "retrieved": [{"chunk_id": "p12-c31", "page": 12, "score": 0.83}, "…"],
  "answer_sha256": "71b1…",
  "answer_chars": 35,
  "cited_pages": [40],
  "citation_check": "fail",
  "refused": false,
  "latency_ms": 2140,
  "error": null,
  "prev_hash": "d3f6…",
  "record_hash": "7b9a…"
}
```

| Field | Why it's there |
|---|---|
| `ts`, `trace_id` | When, and a unique id shown in the UI under each answer, so a user's complaint can be matched to its record |
| `app_version` | Git commit of the code (`-dirty` if there were uncommitted changes) |
| `llm_model`, `temperature`, `prompt_version`, `embedding_model`, `chunking`, `k` | The full configuration, so the answer can be reproduced or explained |
| `index_fingerprint` | SHA-256 of the saved index file. If the PDF or chunking changed, this changes |
| `question_redacted`, `question_chars` | What was asked, with numbers, emails and phone numbers masked |
| `retrieved` | Chunk ids, pages and similarity scores: what the model was shown |
| `answer_sha256`, `answer_chars` | A fingerprint of the answer, not the text. Anyone holding a copy of the answer can prove it matches |
| `cited_pages`, `citation_check` | Pages cited in the answer, and whether they were all among the retrieved pages (`pass`, `fail`, `missing`, `not_applicable` when refused) |
| `refused` | Whether the model gave the "I don't know" answer |
| `latency_ms`, `error`, `event` | Performance and failures. Failed questions are logged too, with a short, redacted error |
| `seq`, `prev_hash`, `record_hash` | The hash chain (below) |

**Evaluation runs** (`python eval.py`) add one more record type, `"event": "eval_run"`, after the per-question records: the same configuration fields, the SHA-256 of `eval/questions.jsonl`, the scores, the results file name and the `trace_ids` of the questions in the run. A score can then be traced back to the exact settings, question set and individual answers that produced it. The eval answer text is kept in `eval/results/` rather than in the log, since the eval questions are fixed and contain no personal data.

**Deliberately not logged:** the raw question, the answer text, the retrieved passage text (it's in the index already), credentials, and the model's reasoning. The log records *actions and settings*, not chain-of-thought.

## The hash chain

```
record 1  prev_hash = 000…000          record_hash = SHA-256(record 1)
record 2  prev_hash = record_hash(1)   record_hash = SHA-256(record 2)
record 3  prev_hash = record_hash(2)   record_hash = SHA-256(record 3)
```

`record_hash` is SHA-256 over the record's **canonical JSON**: keys sorted, no extra spaces, with `record_hash` itself left out. Canonical form matters because `{"a":1,"b":2}` and `{"b":2,"a":1}` are the same data but different text, and would otherwise hash differently.

`python audit.py verify` walks the file and, for each line, checks:

1. it is valid JSON;
2. recomputing the hash gives the stored `record_hash` → catches **edits**;
3. `prev_hash` equals the previous line's `record_hash` → catches **deletions, insertions and reordering**;
4. `seq` goes up by one.

Try it:

```bash
python audit.py verify          # OK: 12 records, chain intact.
# change "refused":false to "refused":true on one line in logs/audit.jsonl, then:
python audit.py verify          # FAILED: line 5 (seq 5): contents changed, record_hash does not match
```

If someone edits a record *and* recomputes its `record_hash`, the next record's `prev_hash` no longer matches, so the break still shows. To hide an edit they would have to rewrite every record after it.

## What the chain does not protect against

Be ready to say this in an interview. It shows you know the limits of the control.

- **Rewriting the whole file.** Anyone who can write the file can recompute every hash from the edit onwards. The chain makes tampering *evident*, not *impossible*.
- **Cutting records off the end.** A shorter chain is still a valid chain.

The fix for both is **anchoring**: copy the latest hash (`python audit.py head`) somewhere the log writer can't change, such as a daily git commit, a ticket, an email, or a write-once (WORM) store like S3 Object Lock. Later, verify that the chain still passes through that hash. Production systems also sign records (HMAC or a digital signature) so only the app's key can produce valid hashes.

## Design choices and trade-offs

- **Fail closed.** If the record can't be written, `ask()` raises `AuditLogError` and the app shows no answer. In a regulated setting an unlogged answer is worse than no answer. The trade-off is availability: a full disk stops the app.
- **Refuse to extend a broken chain.** If the last line is corrupt, new records are refused rather than appended after it, so damage can't be buried.
- **Redaction is regex-based.** It masks all numbers, emails and phone-like strings. It's simple and predictable, but it can't catch names or addresses. A real system would add named-entity recognition (for example Microsoft Presidio) and a retention policy.
- **Hash, not text, for answers.** Keeps the log small and free of content, but you can't read past answers from the log alone. If reviewers needed the text, it would go in a separate, access-controlled store keyed by `trace_id`.
- **Single writer.** A thread lock covers Streamlit reruns in one process. Several processes writing one file would need a file lock or a proper log service.
- **JSONL.** One record per line: append-only, easy to `grep`, `tail` and load into pandas, and a broken line doesn't spoil the rest.

## In an interview, in one breath

> "Every query writes a JSONL record with the trace id, code commit, model, prompt version, index fingerprint, retrieved chunk ids with scores, cited pages and an automatic citation check, refusal flag, latency and errors. The question is redacted and the answer is stored as a hash. Records are SHA-256 hash-chained, and a verify command recomputes the chain and points to the exact line that was edited, deleted or moved. It's tamper-evident, not tamper-proof: to close that gap you anchor the head hash externally or sign records. And it fails closed: no log record, no answer."
