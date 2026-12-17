"""Tests for eval.py and the question set. No Ollama needed:

    python -m unittest -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.documents import Document

import audit
import eval as ev
import rag

ANSWERABLE = {
    "id": "q01", "question": "What is the minimum amount I can apply for?", "answerable": True,
    "key_facts": ["5,000", "1,000"], "expected_pages": [10, 48], "verified": True,
}
UNANSWERABLE = {
    "id": "u01", "question": "What was the final Margin?", "answerable": False,
    "also_accept": [["determined", "announced"]], "must_not_contain": [r"\d+(\.\d+)?\s*(%|per ?cent)"],
    "expected_pages": [4, 9],
}


class PageStore:
    """Fake vector store returning chunks from fixed pages."""

    def __init__(self, pages):
        self.pages = pages

    def similarity_search_with_score(self, question, k=4):
        return [
            (Document(page_content=f"page {p}", metadata={"page": p, "chunk_id": f"p{p}-c{i}"}), 0.9)
            for i, p in enumerate(self.pages[:k])
        ]


class ScriptedLLM:
    """Fake LLM that replies according to the question."""

    def __init__(self, replies):
        self.replies = replies

    def invoke(self, messages):
        question = messages[-1].content
        for key, reply in self.replies.items():
            if key in question:
                return reply
        return rag.NO_ANSWER


class NormaliseTests(unittest.TestCase):
    def test_currency_and_thousands(self):
        self.assertEqual(ev.normalise("NZ$5,000 and A$1,000"), "5000 and 1000")

    def test_citations_removed(self):
        # "[p. 7]" must not satisfy a fact of "7"
        self.assertFalse(ev.fact_found("7 business days", "Paid late [p. 7] business days"))
        self.assertTrue(ev.fact_found("7 business days", "within 7 Business Days [p. 23]."))

    def test_alternatives(self):
        self.assertTrue(ev.fact_found(["1 september 2026", "september 1, 2026"], "on September 1, 2026"))
        self.assertFalse(ev.fact_found(["1 september 2026"], "on 1 September 2021"))


class ScoreTests(unittest.TestCase):
    def test_hit_rank(self):
        self.assertEqual(ev.first_hit_rank([3, 10, 48], [10, 48]), 2)
        self.assertIsNone(ev.first_hit_rank([3, 4], [10]))

    def test_correct_answer(self):
        r = ev.score_item(ANSWERABLE, [10, 3], "NZ$5,000, then multiples of NZ$1,000 [p. 10].",
                          refused=False, cited=[10], citation_check="pass")
        self.assertTrue(r.correct)
        self.assertEqual((r.facts_found, r.facts_total), (2, 2))
        self.assertTrue(r.cites_expected_page)
        self.assertEqual(r.hit_rank, 1)

    def test_partial_answer_is_wrong(self):
        r = ev.score_item(ANSWERABLE, [10], "NZ$5,000 [p. 10].", refused=False, cited=[10], citation_check="pass")
        self.assertFalse(r.correct)
        self.assertEqual(r.facts_found, 1)

    def test_refusing_an_answerable_question_is_wrong(self):
        r = ev.score_item(ANSWERABLE, [3], rag.NO_ANSWER, refused=True, cited=[], citation_check="not_applicable")
        self.assertFalse(r.correct)
        self.assertIsNone(r.cites_expected_page)

    def test_unanswerable(self):
        refused = ev.score_item(UNANSWERABLE, [4], rag.NO_ANSWER, refused=True)
        explained = ev.score_item(UNANSWERABLE, [4], "It will be determined after the Bookbuild [p. 4].", refused=False)
        invented = ev.score_item(UNANSWERABLE, [4], "The Margin is 2.4% [p. 4].", refused=False)
        self.assertTrue(refused.correct)
        self.assertTrue(explained.correct)
        self.assertFalse(invented.correct)

    def test_must_not_contain_beats_also_accept(self):
        both = ev.score_item(UNANSWERABLE, [4], "It was determined after the Bookbuild as 2.4% [p. 4].", refused=False)
        self.assertFalse(both.correct)
        self.assertEqual(len(both.forbidden_matched), 1)
        # A citation like [p. 4] is not a percentage
        ok = ev.score_item(UNANSWERABLE, [4], "It will be determined after the Bookbuild [p. 4].", refused=False)
        self.assertTrue(ok.correct)

    def test_retrieval_only(self):
        r = ev.score_item(ANSWERABLE, [48])
        self.assertEqual(r.hit_rank, 1)
        self.assertIsNone(r.correct)


class RunEvalTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.log = audit.AuditLog(Path(self.tmp.name) / "audit.jsonl")

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_run_scores_and_logs(self):
        llm = ScriptedLLM({
            "minimum": "The minimum is NZ$5,000, then multiples of NZ$1,000 [p. 10].",
            "Margin": "The Margin is 2.4% [p. 99].",  # hallucinated, cites an unretrieved page
        })
        results = ev.run_eval([ANSWERABLE, UNANSWERABLE], PageStore([10, 4]), llm, k=2, audit_log=self.log)
        s = ev.summarise(results)
        self.assertEqual(s["retrieval_hit_rate"]["rate"], 1.0)
        self.assertEqual(s["answer_correctness"]["rate"], 1.0)
        self.assertEqual(s["refusal_accuracy"]["rate"], 0.0)
        self.assertEqual(s["citation_check_pass"], {"n": 2, "correct": 1, "rate": 0.5})
        self.assertEqual(s["false_refusals"]["correct"], 0)

        # One record per question from rag.ask(), then the eval_run summary.
        ev.log_run(self.log, "test", ev.settings(2, False), "abc", s, results, "")
        records = [json.loads(l) for l in self.log.path.read_text().splitlines()]
        self.assertEqual([r["event"] for r in records], ["question_answered"] * 2 + ["eval_run"])
        self.assertEqual(records[-1]["trace_ids"], [r.trace_id for r in results])
        self.assertTrue(audit.verify_log(self.log.path).ok)

    def test_retrieval_only_needs_no_llm(self):
        results = ev.run_eval([ANSWERABLE], PageStore([3, 48]), llm=None, k=2, retrieval_only=True)
        self.assertEqual(results[0].hit_rank, 2)
        self.assertNotIn("answer_correctness", ev.summarise(results))
        self.assertAlmostEqual(ev.summarise(results)["retrieval_mrr"], 0.5)

    def test_llm_error_is_recorded_not_raised(self):
        class Broken:
            def invoke(self, messages):
                raise ConnectionError("Ollama is not running")

        results = ev.run_eval([ANSWERABLE], PageStore([10]), Broken(), audit_log=self.log)
        self.assertIn("ConnectionError", results[0].error)
        self.assertEqual(ev.summarise(results)["errors"], 1)


class QuestionSetTests(unittest.TestCase):
    """Checks on eval/questions.jsonl itself."""

    def setUp(self):
        self.items = ev.load_questions()

    def test_size_and_mix(self):
        self.assertGreaterEqual(len(self.items), 15)
        unanswerable = [i for i in self.items if not i["answerable"]]
        self.assertGreaterEqual(len(unanswerable), 3)

    def test_pages_are_pdf_pages(self):
        for item in self.items:
            for page in item["expected_pages"]:
                self.assertTrue(1 <= page <= 56, f"{item['id']}: page {page}")
            if item["answerable"]:
                self.assertTrue(item["expected_pages"], item["id"])

    def test_expected_answer_contains_its_own_key_facts(self):
        # Catches typos in key_facts: the reference answer must pass its own check.
        for item in self.items:
            if item["answerable"]:
                missing = [f for f in item["key_facts"] if not ev.fact_found(f, item["expected_answer"])]
                self.assertEqual(missing, [], item["id"])


if __name__ == "__main__":
    unittest.main()
