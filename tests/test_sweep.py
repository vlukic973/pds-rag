"""Tests for sweep.py. No Ollama needed: stores, LLMs and the model list are stubs.

    python -m unittest tests.test_sweep -v
"""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

import audit
import rag
import sweep

QUESTIONS = [
    {"id": "q01", "question": "What is the minimum amount?", "answerable": True,
     "key_facts": ["5,000"], "expected_pages": [10], "verified": True},
    {"id": "q02", "question": "When do the Notes mature?", "answerable": True,
     "key_facts": ["2026"], "expected_pages": [20], "verified": True},
    {"id": "u01", "question": "What was the final Margin?", "answerable": False,
     "expected_pages": [], "verified": True},
]

CONFIG = {
    "name": "t",
    "baseline": {"k": 2, "chunk_size": 800, "chunk_overlap": 120,
                 "embedding_model": "emb-a", "llm_model": "llm-a"},
    "retrieval_variations": {"k": [1, 4], "chunk_size": [400], "embedding_model": ["emb-b", "emb-missing"]},
    "selection": {"full_top_n": 1, "max_context_chars": 300},
    "llm_variations": ["llm-b"],
}


class ConfigStore:
    """Fake vector store: which pages come back depends on the settings."""

    def __init__(self, config):
        # emb-b finds both answers, chunk 400 finds one, everything else finds q01 only at rank 2.
        if config["embedding_model"] == "emb-b":
            self.pages = {"minimum": [10, 3, 4, 5], "mature": [20, 3, 4, 5]}
        elif config["chunk_size"] == 400:
            self.pages = {"minimum": [10, 3, 4, 5], "mature": [3, 4, 5, 6]}
        else:
            self.pages = {"minimum": [3, 10, 4, 5], "mature": [3, 4, 5, 6]}
        self.text = "x" * (config["chunk_size"] // 10)

    def similarity_search_with_score(self, question, k=4):
        key = next((w for w in self.pages if w in question), "minimum")
        return [(Document(page_content=self.text, metadata={"page": p, "chunk_id": f"p{p}-c{i}"}), 0.5)
                for i, p in enumerate(self.pages[key][:k])]


class GoodLLM:
    def invoke(self, messages):
        q = messages[-1].content
        if "minimum" in q:
            return "NZ$5,000 [p. 10]."
        if "mature" in q:
            return "1 September 2026 [p. 20]."
        return rag.NO_ANSWER


class SweepTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        qpath = root / "questions.jsonl"
        qpath.write_text("\n".join(json.dumps(q) for q in QUESTIONS) + "\n")
        self.cfg_path = root / "sweep.json"
        self.cfg_path.write_text(json.dumps(CONFIG))
        self.cfg = sweep.load_config(self.cfg_path)
        self.llm_calls = []
        self.hooks = sweep.Hooks(
            get_store=ConfigStore,
            get_llm=lambda c: self.llm_calls.append(c["llm_model"]) or GoodLLM(),
            models=lambda: {"emb-a:latest": "sha256:a", "emb-b:latest": "sha256:b",
                            "llm-a:latest": "sha256:la", "llm-b": "sha256:lb"},
            results_dir=root / "results", summary_dir=root,
            audit_log=audit.AuditLog(root / "audit.jsonl"), questions_path=qpath, progress=False,
        )
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def run_sweep(self, stage, **kw):
        out = StringIO()
        with redirect_stdout(out):
            sweep.run_sweep(self.cfg, stage, self.hooks, **kw)
        return out.getvalue()

    def result_files(self):
        return sorted((self.root / "results").glob("*.json"))


class PlanTests(SweepTestCase):
    def test_one_change_at_a_time(self):
        plan = sweep.retrieval_plan(self.cfg)
        self.assertEqual([p["change"] for p in plan],
                         ["baseline", "k=1", "k=4", "chunk_size=400", "embedding_model=emb-b",
                          "embedding_model=emb-missing"])
        for p in plan[1:]:
            diffs = [f for f in sweep.FIELDS if p["config"][f] != self.cfg["baseline"][f]]
            self.assertEqual(len(diffs), 1)

    def test_overlap_must_be_smaller_than_chunk(self):
        bad = dict(CONFIG, retrieval_variations={"chunk_size": [100]})
        self.cfg_path.write_text(json.dumps(bad))
        with self.assertRaises(ValueError):
            sweep.load_config(self.cfg_path)

    def test_applied_restores_rag_settings(self):
        before = (rag.CHUNK_SIZE, rag.EMBEDDING_MODEL, rag.LLM_MODEL, rag.INDEX_PATH)
        with sweep.applied({"k": 3, "chunk_size": 500, "chunk_overlap": 50,
                            "embedding_model": "mxbai-embed-large", "llm_model": "qwen2.5:3b"}):
            self.assertEqual(rag.CHUNK_SIZE, 500)
            self.assertEqual(rag.LLM_MODEL, "qwen2.5:3b")
            self.assertEqual(rag.INDEX_PATH.name, "mxbai-embed-large__500_50.json")
        self.assertEqual((rag.CHUNK_SIZE, rag.EMBEDDING_MODEL, rag.LLM_MODEL, rag.INDEX_PATH), before)

    def test_model_names_match_latest_tag(self):
        models = {"llama3.2:latest": "d1", "qwen2.5:3b": "d2"}
        self.assertEqual(sweep.find_model("llama3.2", models), "d1")
        self.assertEqual(sweep.find_model("qwen2.5:3b", models), "d2")
        self.assertIsNone(sweep.find_model("qwen2.5", models))


class StatsTests(unittest.TestCase):
    def test_sign_test(self):
        self.assertEqual(sweep.sign_test(1, 0), 1.0)
        self.assertAlmostEqual(sweep.sign_test(6, 0), 2 / 64)
        self.assertIsNone(sweep.sign_test(0, 0))

    def test_wilson_interval_is_wide_for_small_n(self):
        low, high = sweep.wilson(11, 16)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.8)


class RunTests(SweepTestCase):
    def test_retrieval_stage(self):
        out = self.run_sweep("retrieval")
        self.assertIn("ollama pull emb-missing", out)
        files = self.result_files()
        self.assertEqual(len(files), 5)  # 6 planned, 1 skipped for a missing model
        self.assertEqual(self.llm_calls, [])
        data = json.loads(next(f for f in files if "embemb-b" in f.name).read_text())
        self.assertEqual(data["sweep"]["config"]["embedding_model"], "emb-b")
        self.assertEqual(data["settings"]["mode"], "retrieval_only")
        self.assertEqual(data["settings"]["model_digests"], {"emb-b": "sha256:b"})
        self.assertEqual(data["summary"]["retrieval_hit_rate"]["rate"], 1.0)
        self.assertIn("avg_context_chars", data["summary"])
        # rag settings are back to normal afterwards
        self.assertEqual(rag.EMBEDDING_MODEL, "nomic-embed-text")

        # Every run is in the audit log, and the chain verifies.
        records = [json.loads(l) for l in self.hooks.audit_log.path.read_text().splitlines()]
        self.assertEqual([r["event"] for r in records], ["eval_run"] * 5)
        self.assertTrue(audit.verify_log(self.hooks.audit_log.path).ok)

        # A second run reuses everything.
        self.run_sweep("retrieval")
        self.assertEqual(len(self.result_files()), 5)
        self.run_sweep("retrieval", fresh=True)
        self.assertEqual(len(self.result_files()), 10)

    def test_full_stage_picks_best_within_budget(self):
        out = self.run_sweep("full")
        # emb-b has the best hit rate; k=4 would tie on hits but uses more context (over 300 chars).
        self.assertIn("Stage 2: full runs for baseline, embedding_model=emb-b", out)
        full = [json.loads(f.read_text()) for f in self.result_files() if "-F-" in f.name]
        self.assertEqual(sorted(d["sweep"]["change"] for d in full), ["baseline", "embedding_model=emb-b"])
        self.assertEqual(self.llm_calls, ["llm-a", "llm-a"])

        summary = (self.root / "sweep_summary.md").read_text()
        self.assertIn("| embedding_model=emb-b | llm-a |", summary)
        self.assertIn("(over budget)", summary)
        self.assertTrue((self.root / "sweep_summary.csv").exists())

    def test_llm_stage_uses_best_full_setting(self):
        self.run_sweep("full")
        out = self.run_sweep("llm")
        self.assertIn("best setting so far: embedding_model=emb-b", out)
        llm_runs = [json.loads(f.read_text()) for f in self.result_files() if "llm-b" in f.name]
        self.assertEqual(len(llm_runs), 1)
        self.assertEqual(llm_runs[0]["sweep"]["config"]["embedding_model"], "emb-b")
        self.assertEqual(llm_runs[0]["settings"]["llm_model"], "llm-b")

    def test_reuses_full_runs_made_by_eval_py(self):
        # An earlier `python eval.py` baseline run (old settings format) counts.
        self.run_sweep("retrieval")
        sha = rag.file_sha256(self.hooks.questions_path)
        old = {"run_id": "20200101T000000Z", "questions_sha256": sha,
               "settings": {"llm_model": "llm-a", "embedding_model": "emb-a", "chunking": "800/120",
                            "k": 2, "mode": "full", "prompt_version": rag.PROMPT_VERSION},
               "summary": {"answer_correctness": {"n": 2, "correct": 0, "rate": 0.0},
                           "retrieval_hit_rate": {"n": 2, "correct": 1, "rate": 0.5}, "retrieval_mrr": 0.25},
               "results": [{"id": q["id"], "answerable": q["answerable"], "hit_rank": None, "correct": False}
                           for q in QUESTIONS]}
        (self.root / "results" / "20200101T000000Z.json").write_text(json.dumps(old))
        out = self.run_sweep("full")
        self.assertIn("reuse  baseline", out)
        self.assertEqual(self.llm_calls, ["llm-a"])  # only emb-b ran
        summary = (self.root / "sweep_summary.md").read_text()
        self.assertIn("+3 / -0", summary)  # emb-b gets all three right, the old baseline none

    def test_dry_run_runs_nothing(self):
        out = self.run_sweep("all", dry_run=True)
        self.assertIn("run    k=1", out)
        self.assertEqual(self.result_files(), [])

    def test_one_failing_setting_does_not_stop_the_sweep(self):
        def store(config):
            if config["k"] == 1:
                raise RuntimeError("boom")
            return ConfigStore(config)

        self.hooks.get_store = store
        out = self.run_sweep("retrieval")
        self.assertIn("FAILED: RuntimeError: boom", out)
        self.assertEqual(len(self.result_files()), 4)


class IndexCacheTests(unittest.TestCase):
    def test_index_built_once_per_setting_and_rebuilt_when_pdf_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            pages = [Document(page_content=f"page {i} " * 50, metadata={"page": i}) for i in range(3)]
            fake_pdf = tmp / "doc.pdf"
            fake_pdf.write_bytes(b"v1")
            config = {"k": 2, "chunk_size": 200, "chunk_overlap": 20, "embedding_model": "fake", "llm_model": "x"}
            builds = []
            real_load = rag.load_chunks

            def load_chunks(pdf_path=None):
                builds.append(1)
                with mock.patch.object(rag, "PdfReader") as reader:
                    reader.return_value.pages = [mock.Mock(extract_text=lambda d=d: d.page_content) for d in pages]
                    return real_load(fake_pdf)

            with mock.patch.object(sweep, "SWEEP_INDEX_DIR", tmp / "idx"), \
                    mock.patch.object(rag, "PDF_PATH", fake_pdf), \
                    mock.patch.object(rag, "load_chunks", load_chunks), \
                    mock.patch.object(rag, "_embeddings", lambda: DeterministicFakeEmbedding(size=16)), \
                    redirect_stdout(StringIO()):
                for _ in range(2):
                    with sweep.applied(config):
                        store = sweep.ollama_store(config)
                self.assertEqual(len(builds), 1)
                self.assertTrue((tmp / "idx" / "fake__200_20.json").exists())
                self.assertEqual(len(rag.retrieve(store, "page 1", 2)), 2)

                fake_pdf.write_bytes(b"v2")  # new PDF: the cached index is stale
                with sweep.applied(config):
                    sweep.ollama_store(config)
                self.assertEqual(len(builds), 2)


if __name__ == "__main__":
    unittest.main()
