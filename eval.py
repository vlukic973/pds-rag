"""Evaluate the PDS question answering pipeline against a fixed question set.

Runs every question in ``eval/questions.jsonl`` through ``rag.ask()`` (the same
code path as the app, so every question is also written to the audit log) and
reports four numbers:

    retrieval hit rate@k  did any retrieved chunk come from an expected page?
    answer correctness    does the answer contain every key fact?
    citation accuracy     are the cited pages retrieved (citation check), and
                          does the answer cite at least one expected page?
    refusal accuracy      are unanswerable questions refused, and how often
                          are answerable ones refused by mistake?

Scoring is deliberately simple and transparent: key facts are matched as text
after light normalisation (lower case, "NZ$5,000" -> "5000", page citations
removed). No second model judges the answers, so a score can always be traced
back to a string in the answer. The trade-off: a correct answer phrased in an
unexpected way can be marked wrong, so read the per-question output.

Usage:
    python eval.py                     # full run with the settings in rag.py
    python eval.py --k 6               # try a different top-k
    python eval.py --retrieval-only    # no LLM: hit rate only, takes seconds
    python eval.py --ids q01,q10,u03   # a few questions
    python eval.py --verified-only     # only questions marked "verified": true
    python eval.py --label chunk500    # name the results file

Results are saved to ``eval/results/<timestamp>_<label>.json`` and a summary
record (event ``eval_run``) is appended to the audit log, listing the trace id
of every question so the run can be matched to its per-question records.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import audit
import rag

EVAL_DIR = rag.BASE_DIR / "eval"
QUESTIONS_PATH = EVAL_DIR / "questions.jsonl"
RESULTS_DIR = EVAL_DIR / "results"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    items = []
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{path} line {lineno}: not valid JSON ({exc})") from exc
            for key in ("id", "question", "answerable", "expected_pages"):
                if key not in item:
                    raise ValueError(f"{path} line {lineno}: missing '{key}'")
            if item["answerable"] and not item.get("key_facts"):
                raise ValueError(f"{path} line {lineno}: answerable question needs key_facts")
            items.append(item)
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate question ids")
    return items


# ---------------------------------------------------------------------------
# Scoring (pure functions, easy to test)
# ---------------------------------------------------------------------------
def normalise(text: str) -> str:
    """Lower case, drop citations and currency signs, '5,000' -> '5000'."""
    text = rag._CITATION.sub(" ", text)
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-")
    text = text.lower()
    text = re.sub(r"\b(nz|a|au|us)\$", "", text)
    text = text.replace("$", "")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def fact_found(fact: str | list[str], answer: str) -> bool:
    """A fact is a string, or a list of acceptable alternatives."""
    options = [fact] if isinstance(fact, str) else fact
    norm = normalise(answer)
    return any(normalise(option) in norm for option in options)


def first_hit_rank(retrieved_pages: list[int], expected_pages: list[int]) -> int | None:
    """1-based rank of the first retrieved chunk from an expected page."""
    for rank, page in enumerate(retrieved_pages, 1):
        if page in expected_pages:
            return rank
    return None


@dataclass
class ItemResult:
    id: str
    question: str
    answerable: bool
    verified: bool
    expected_pages: list[int]
    retrieved_pages: list[int]
    hit_rank: int | None = None  # None = no expected page retrieved
    answer: str | None = None
    refused: bool | None = None
    cited_pages: list[int] = field(default_factory=list)
    citation_check: str | None = None
    facts_found: int = 0
    facts_total: int = 0
    correct: bool | None = None
    cites_expected_page: bool | None = None
    trace_id: str | None = None
    latency_ms: int | None = None
    error: str | None = None
    forbidden_matched: list[str] = field(default_factory=list)


def score_item(
    item: dict,
    retrieved_pages: list[int],
    answer: str | None = None,
    refused: bool | None = None,
    cited: list[int] | None = None,
    citation_check: str | None = None,
) -> ItemResult:
    """Score one question. With answer=None only retrieval is scored."""
    expected = item["expected_pages"]
    result = ItemResult(
        id=item["id"],
        question=item["question"],
        answerable=item["answerable"],
        verified=bool(item.get("verified")),
        expected_pages=expected,
        retrieved_pages=retrieved_pages,
        hit_rank=first_hit_rank(retrieved_pages, expected) if expected else None,
        answer=answer,
        refused=refused,
        cited_pages=cited or [],
        citation_check=citation_check,
    )
    if answer is None:
        return result

    if item["answerable"]:
        facts = item.get("key_facts", [])
        result.facts_total = len(facts)
        result.facts_found = sum(fact_found(f, answer) for f in facts)
        result.correct = (not refused) and result.facts_found == result.facts_total
        if not refused:
            result.cites_expected_page = bool(set(result.cited_pages) & set(expected))
    else:
        # Unanswerable: correct if refused, or if it says what the document
        # does say (e.g. "the Margin will be set after the Bookbuild").
        accept = item.get("also_accept", [])
        result.correct = bool(refused) or (bool(accept) and all(fact_found(f, answer) for f in accept))

    # Anything the answer must never say (e.g. an invented percentage) makes it wrong.
    forbidden = [p for p in item.get("must_not_contain", []) if re.search(p, normalise(answer))]
    if forbidden and not refused:
        result.correct = False
        result.forbidden_matched = forbidden
    return result


def _rate(numerator: int, denominator: int) -> dict:
    return {
        "n": denominator,
        "correct": numerator,
        "rate": round(numerator / denominator, 3) if denominator else None,
    }


def summarise(results: list[ItemResult]) -> dict:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    scored = [r for r in answerable if r.answer is not None]
    answered = [r for r in results if r.answer is not None and not r.refused and r.error is None]

    ranks = [r.hit_rank for r in answerable]
    summary = {
        "questions": len(results),
        "verified": sum(r.verified for r in results),
        "errors": sum(r.error is not None for r in results),
        "retrieval_hit_rate": _rate(sum(x is not None for x in ranks), len(answerable)),
        "retrieval_mrr": round(sum(1 / x for x in ranks if x) / len(ranks), 3) if ranks else None,
    }
    if scored:
        summary.update({
            "answer_correctness": _rate(sum(bool(r.correct) for r in scored), len(scored)),
            "key_fact_recall": round(
                sum(r.facts_found for r in scored) / max(1, sum(r.facts_total for r in scored)), 3
            ),
            "citation_check_pass": _rate(sum(r.citation_check == "pass" for r in answered), len(answered)),
            "cites_expected_page": _rate(
                sum(bool(r.cites_expected_page) for r in scored if not r.refused),
                sum(1 for r in scored if not r.refused),
            ),
            "refusal_accuracy": _rate(
                sum(bool(r.correct) for r in unanswerable if r.answer is not None),
                sum(1 for r in unanswerable if r.answer is not None),
            ),
            "false_refusals": _rate(sum(bool(r.refused) for r in scored), len(scored)),
        })
    return summary


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def run_eval(
    items: list[dict],
    store,
    llm=None,
    k: int = rag.TOP_K,
    retrieval_only: bool = False,
    audit_log: audit.AuditLog | None = None,
    progress=None,
) -> list[ItemResult]:
    results = []
    for n, item in enumerate(items, 1):
        if progress:
            progress(n, len(items), item)
        if retrieval_only:
            sources = rag.retrieve(store, item["question"], k)
            results.append(score_item(item, [s.page for s in sources]))
            continue
        try:
            ans = rag.ask(item["question"], store, llm=llm, k=k, audit_log=audit_log)
        except audit.AuditLogError:
            raise  # fail closed, as in the app
        except Exception as exc:
            res = score_item(item, [])
            res.error = f"{type(exc).__name__}: {exc}"[:300]
            results.append(res)
            continue
        res = score_item(
            item,
            [s.page for s in ans.sources],
            answer=ans.answer,
            refused=ans.refused,
            cited=ans.cited_pages,
            citation_check=ans.citation_check,
        )
        res.trace_id, res.latency_ms = ans.trace_id, ans.latency_ms
        results.append(res)
    return results


def settings(k: int, retrieval_only: bool) -> dict:
    return {
        "app_version": rag.app_version(),
        "llm_model": None if retrieval_only else rag.LLM_MODEL,
        "temperature": rag.TEMPERATURE,
        "prompt_version": rag.PROMPT_VERSION,
        "embedding_model": rag.EMBEDDING_MODEL,
        "chunking": f"{rag.CHUNK_SIZE}/{rag.CHUNK_OVERLAP}",
        "index_fingerprint": rag.index_fingerprint(),
        "k": k,
        "mode": "retrieval_only" if retrieval_only else "full",
    }


def log_run(audit_log: audit.AuditLog, run_id: str, config: dict, questions_sha: str,
            summary: dict, results: list[ItemResult], results_file: str) -> dict:
    """One eval_run record in the audit log: settings, scores and trace ids."""
    return audit_log.append({
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "event": "eval_run",
        "run_id": run_id,
        **config,
        "questions_sha256": questions_sha,
        "summary": summary,
        "trace_ids": [r.trace_id for r in results if r.trace_id],
        "results_file": results_file,
    })


def _fmt(metric: dict | None) -> str:
    if not metric or metric["rate"] is None:
        return "n/a"
    return f"{metric['rate']:.0%}  ({metric['correct']}/{metric['n']})"


def print_report(summary: dict, results: list[ItemResult], config: dict) -> None:
    print(f"\nSettings: k={config['k']}, chunks {config['chunking']}, "
          f"{config['embedding_model']}, {config['llm_model'] or 'no LLM'}, prompt {config['prompt_version']}")
    print(f"Questions: {summary['questions']} ({summary['verified']} verified)"
          + (f", {summary['errors']} errors" if summary["errors"] else ""))
    if summary["verified"] < summary["questions"]:
        print("Note: some questions are not yet verified against the PDF, so scores are provisional.")
    print()
    rows = [("Retrieval hit rate@k", _fmt(summary["retrieval_hit_rate"])),
            ("Retrieval MRR", str(summary["retrieval_mrr"]))]
    if "answer_correctness" in summary:
        rows += [
            ("Answer correctness", _fmt(summary["answer_correctness"])),
            ("Key fact recall", f"{summary['key_fact_recall']:.0%}"),
            ("Citation check pass", _fmt(summary["citation_check_pass"])),
            ("Cites an expected page", _fmt(summary["cites_expected_page"])),
            ("Refusal accuracy", _fmt(summary["refusal_accuracy"])),
            ("False refusals", _fmt(summary["false_refusals"])),
        ]
    width = max(len(name) for name, _ in rows)
    for name, value in rows:
        print(f"  {name:<{width}}  {value}")

    print("\nPer question:")
    for r in results:
        hit = f"hit@{r.hit_rank}" if r.hit_rank else ("miss" if r.expected_pages else "-")
        if r.error:
            verdict = f"ERROR {r.error}"
        elif r.answer is None:
            verdict = ""
        elif r.answerable:
            verdict = ("refused" if r.refused else f"facts {r.facts_found}/{r.facts_total}") + \
                      f"  cites {r.cited_pages or '-'}  {r.citation_check}"
        else:
            verdict = "refused" if r.refused else "ANSWERED"
        mark = "" if r.correct is None else ("ok  " if r.correct else "XX  ")
        print(f"  {mark}{r.id:<4} {hit:<7} expected {r.expected_pages or '-'}  got {r.retrieved_pages}  {verdict}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--questions", type=Path, default=QUESTIONS_PATH)
    parser.add_argument("--k", type=int, default=rag.TOP_K)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--ids", help="comma-separated question ids")
    parser.add_argument("--verified-only", action="store_true")
    parser.add_argument("--label", default="", help="added to the results file name")
    parser.add_argument("--no-save", action="store_true", help="don't write a results file")
    args = parser.parse_args(argv)

    items = load_questions(args.questions)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        items = [i for i in items if i["id"] in wanted]
    if args.verified_only:
        items = [i for i in items if i.get("verified")]
    if not items:
        print("No questions selected.")
        return 2

    store = rag.get_vector_store()
    llm = None if args.retrieval_only else rag.get_llm()
    config = settings(args.k, args.retrieval_only)

    started = time.perf_counter()
    results = run_eval(
        items, store, llm, k=args.k, retrieval_only=args.retrieval_only, audit_log=rag.AUDIT_LOG,
        progress=lambda n, total, item: print(f"[{n}/{total}] {item['id']}: {item['question']}", flush=True),
    )
    summary = summarise(results)
    summary["seconds"] = round(time.perf_counter() - started, 1)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = stamp + (f"_{args.label}" if args.label else "")
    results_file = ""
    if not args.no_save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / f"{run_id}.json"
        path.write_text(json.dumps({
            "run_id": run_id,
            "settings": config,
            "questions_file": str(args.questions.relative_to(rag.BASE_DIR)
                                  if args.questions.is_relative_to(rag.BASE_DIR) else args.questions),
            "questions_sha256": rag.file_sha256(args.questions),
            "summary": summary,
            "results": [asdict(r) for r in results],
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        results_file = str(path.relative_to(rag.BASE_DIR))

    log_run(rag.AUDIT_LOG, run_id, config, rag.file_sha256(args.questions), summary, results, results_file)
    print_report(summary, results, config)
    if results_file:
        print(f"\nSaved {results_file}  ·  audit log: eval_run {run_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
