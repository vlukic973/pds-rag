"""Tests for the audit log and the answer checks.

They use a fake vector store and a fake LLM, so they run without Ollama:

    python -m unittest -v
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

import audit
import rag


class FakeStore:
    """Stands in for InMemoryVectorStore: always returns the same passages."""

    def __init__(self, pages=(12, 14)):
        self.pages = pages

    def similarity_search_with_score(self, question, k=4):
        return [
            (Document(page_content=f"text of page {p}", metadata={"page": p, "chunk_id": f"p{p}-c{i}"}), 0.9 - i / 10)
            for i, p in enumerate(self.pages[:k])
        ]


class FakeLLM:
    def __init__(self, reply="The interest rate is 5% [p. 12].", fail=False):
        self.reply, self.fail = reply, fail

    def invoke(self, messages):
        if self.fail:
            raise ConnectionError("Ollama is not running")
        return self.reply


class TempLogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "audit.jsonl"
        self.log = audit.AuditLog(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def lines(self):
        return self.path.read_text(encoding="utf-8").splitlines()

    def write_lines(self, lines):
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class HashChainTests(TempLogTest):
    def fill(self, n=3):
        for i in range(n):
            self.log.append({"event": "test", "n": i})

    def test_empty_log_verifies(self):
        result = audit.verify_log(self.path)
        self.assertTrue(result.ok)
        self.assertEqual(result.records, 0)

    def test_records_are_chained(self):
        self.fill(3)
        recs = [json.loads(l) for l in self.lines()]
        self.assertEqual(recs[0]["prev_hash"], audit.GENESIS_HASH)
        self.assertEqual(recs[1]["prev_hash"], recs[0]["record_hash"])
        self.assertEqual(recs[2]["prev_hash"], recs[1]["record_hash"])
        self.assertEqual([r["seq"] for r in recs], [1, 2, 3])
        result = audit.verify_log(self.path)
        self.assertTrue(result.ok, result.problems)
        self.assertEqual(result.head, recs[2]["record_hash"])

    def test_chain_continues_after_restart(self):
        self.fill(2)
        audit.AuditLog(self.path).append({"event": "after restart"})
        self.assertTrue(audit.verify_log(self.path).ok)

    def test_edited_record_is_detected(self):
        self.fill(3)
        lines = self.lines()
        rec = json.loads(lines[1])
        rec["n"] = 99  # quietly change a value
        lines[1] = audit.canonical_json(rec)
        self.write_lines(lines)
        result = audit.verify_log(self.path)
        self.assertFalse(result.ok)
        self.assertIn("line 2", result.problems[0])
        self.assertIn("contents changed", result.problems[0])

    def test_edit_with_recomputed_hash_breaks_next_link(self):
        # A smarter tamperer fixes record_hash too; the next record still points at the old hash.
        self.fill(3)
        lines = self.lines()
        rec = json.loads(lines[1])
        rec["n"] = 99
        rec["record_hash"] = audit.compute_hash(rec)
        lines[1] = audit.canonical_json(rec)
        self.write_lines(lines)
        result = audit.verify_log(self.path)
        self.assertFalse(result.ok)
        self.assertTrue(any("line 3" in p and "prev_hash" in p for p in result.problems))

    def test_deleted_record_is_detected(self):
        self.fill(3)
        lines = self.lines()
        del lines[1]
        self.write_lines(lines)
        result = audit.verify_log(self.path)
        self.assertFalse(result.ok)
        self.assertTrue(any("prev_hash" in p for p in result.problems))

    def test_reordered_records_are_detected(self):
        self.fill(3)
        lines = self.lines()
        lines[0], lines[1] = lines[1], lines[0]
        self.write_lines(lines)
        self.assertFalse(audit.verify_log(self.path).ok)

    def test_corrupt_last_line_blocks_new_records(self):
        self.fill(1)
        with self.path.open("a") as f:
            f.write("{not json\n")
        with self.assertRaises(audit.AuditLogError):
            self.log.append({"event": "should not be written"})
        self.assertIn("not valid JSON", audit.verify_log(self.path).problems[0])

    def test_hash_ignores_key_order(self):
        self.assertEqual(audit.compute_hash({"a": 1, "b": 2}), audit.compute_hash({"b": 2, "a": 1}))

    def test_cli_exit_codes(self):
        self.fill(2)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(audit._main(["verify", str(self.path)]), 0)
            self.write_lines(self.lines()[1:])
            self.assertEqual(audit._main(["verify", str(self.path)]), 1)


class RedactionTests(unittest.TestCase):
    def test_numbers_are_masked(self):
        self.assertEqual(
            audit.redact("I'm 67 with $250,000.50 to invest"),
            "I'm [NUM] with $[NUM] to invest",
        )

    def test_email_and_phone_are_masked(self):
        out = audit.redact("Email jo.smith@example.co.nz or call +64 21 555 0199")
        self.assertEqual(out, "Email [EMAIL] or call [PHONE]")

    def test_plain_question_is_unchanged(self):
        q = "What is the minimum amount I can apply for?"
        self.assertEqual(audit.redact(q), q)


class CitationTests(unittest.TestCase):
    sources = [rag.Source(page=12, chunk_id="a", text=""), rag.Source(page=14, chunk_id="b", text="")]

    def test_parses_citation_formats(self):
        self.assertEqual(rag.cited_pages("A [p. 12]. B [p.14]. C [pp. 3, 5]. D [p. 7-9]."), [3, 5, 7, 8, 9, 12, 14])

    def test_pass_fail_missing_refused(self):
        self.assertEqual(rag.check_citations([12, 14], self.sources, refused=False), "pass")
        self.assertEqual(rag.check_citations([12, 30], self.sources, refused=False), "fail")
        self.assertEqual(rag.check_citations([], self.sources, refused=False), "missing")
        self.assertEqual(rag.check_citations([], self.sources, refused=True), "not_applicable")

    def test_refusal_detection(self):
        self.assertTrue(rag.is_refusal(rag.NO_ANSWER))
        self.assertTrue(rag.is_refusal("I don’t know. The document does not cover this."))
        self.assertFalse(rag.is_refusal("The rate is 5% [p. 12]."))


class AskLogsEveryQuestionTests(TempLogTest):
    def test_answer_is_logged_with_q8_fields(self):
        ans = rag.ask("I'm 67, what is the rate?", FakeStore(), llm=FakeLLM(), k=2, audit_log=self.log)
        rec = json.loads(self.lines()[0])
        for key in [
            "ts", "trace_id", "app_version", "llm_model", "temperature", "prompt_version",
            "embedding_model", "index_fingerprint", "k", "retrieved", "cited_pages",
            "citation_check", "refused", "latency_ms", "error", "prev_hash", "record_hash",
        ]:
            self.assertIn(key, rec)
        self.assertEqual(rec["trace_id"], ans.trace_id)
        self.assertEqual(rec["question_redacted"], "I'm [NUM], what is the rate?")
        self.assertEqual([r["chunk_id"] for r in rec["retrieved"]], ["p12-c0", "p14-c1"])
        self.assertEqual(rec["citation_check"], "pass")
        self.assertEqual(rec["answer_sha256"], audit.sha256_text(ans.answer))
        self.assertNotIn("The interest rate is 5%", self.path.read_text())  # answer text not stored
        self.assertTrue(audit.verify_log(self.path).ok)

    def test_wrong_page_citation_is_flagged(self):
        ans = rag.ask("rate?", FakeStore(), llm=FakeLLM("It is 5% [p. 40]."), audit_log=self.log)
        self.assertEqual(ans.citation_check, "fail")

    def test_refusal_is_logged(self):
        rag.ask("Capital of France?", FakeStore(), llm=FakeLLM(rag.NO_ANSWER), audit_log=self.log)
        rec = json.loads(self.lines()[0])
        self.assertTrue(rec["refused"])
        self.assertEqual(rec["citation_check"], "not_applicable")

    def test_failure_is_logged_then_raised(self):
        with self.assertRaises(ConnectionError):
            rag.ask("rate?", FakeStore(), llm=FakeLLM(fail=True), audit_log=self.log)
        rec = json.loads(self.lines()[0])
        self.assertEqual(rec["event"], "question_failed")
        self.assertIn("ConnectionError", rec["error"])

    def test_fails_closed_when_log_cannot_be_written(self):
        blocker = Path(self.tmp.name) / "not_a_dir"
        blocker.write_text("x")
        bad_log = audit.AuditLog(blocker / "audit.jsonl")  # parent is a file, so writing fails
        with self.assertRaises(audit.AuditLogError):
            rag.ask("rate?", FakeStore(), llm=FakeLLM(), audit_log=bad_log)


if __name__ == "__main__":
    unittest.main()
