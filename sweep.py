"""Parameter sweep: change one setting at a time and compare against the baseline.

Reads ``eval/sweep.json`` and runs in three stages, cheapest first:

    1. retrieval   every k, chunk size, chunk overlap and embedding model in the
                   config, scored on retrieval only (no LLM). Seconds per run,
                   plus a one-off index build per chunking/embedding setting.
    2. full        the full LLM evaluation for the baseline and the best few
                   retrieval settings (40 to 60 minutes each on an Intel Mac).
    3. llm         the best stage 2 setting with each alternative LLM.

Every result file records the complete configuration (and the Ollama model
digests), and every run is written to the audit log, exactly like eval.py.
The summary table compares each run with the baseline question by question.

Usage:
    python sweep.py --dry-run               # show the plan, run nothing
    python sweep.py --stage retrieval       # stage 1 only (minutes)
    python sweep.py --stage full            # stages 1 and 2 (stage 1 is reused)
    python sweep.py --stage llm             # stage 3
    python sweep.py --stage all             # everything (several hours)
    python sweep.py --summary               # rebuild the summary table only

Options: --config FILE, --fresh (ignore earlier runs), --top-n N,
--verified-only, --ids q01,q02.

Indexes are cached in index/sweep/, one per chunking and embedding setting,
and rebuilt automatically if the PDF changes. Results go to eval/results/
(names contain "_sweep-"), the table to eval/sweep_summary.md and .csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import eval as ev
import rag

CONFIG_PATH = ev.EVAL_DIR / "sweep.json"
SWEEP_INDEX_DIR = rag.BASE_DIR / "index" / "sweep"
SUMMARY_MD = ev.EVAL_DIR / "sweep_summary.md"
SUMMARY_CSV = ev.EVAL_DIR / "sweep_summary.csv"

RETRIEVAL_FIELDS = ("k", "chunk_size", "chunk_overlap", "embedding_model")
FIELDS = RETRIEVAL_FIELDS + ("llm_model",)
SHORT = {"k": "k", "chunk_size": "chunk", "chunk_overlap": "overlap",
         "embedding_model": "emb", "llm_model": "llm"}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(path: Path = CONFIG_PATH) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    base = cfg.get("baseline", {})
    missing = [f for f in FIELDS if f not in base]
    if missing:
        raise ValueError(f"{path}: baseline is missing {missing}")
    for name in cfg.get("retrieval_variations", {}):
        if name not in RETRIEVAL_FIELDS:
            raise ValueError(f"{path}: unknown retrieval setting '{name}' (use one of {RETRIEVAL_FIELDS})")
    cfg.setdefault("name", "sweep")
    cfg.setdefault("retrieval_variations", {})
    cfg.setdefault("llm_variations", [])
    cfg.setdefault("selection", {})
    cfg["selection"].setdefault("full_top_n", 2)
    cfg["selection"].setdefault("max_context_chars", None)
    cfg.setdefault("reuse_existing_runs", True)
    cfg.setdefault("verified_only", False)
    for variant in retrieval_plan(cfg):
        c = variant["config"]
        if c["chunk_overlap"] >= c["chunk_size"]:
            raise ValueError(f"{path}: {variant['change']}: overlap must be smaller than chunk size")
    return cfg


def _variant(base: dict, field_name: str | None = None, value=None) -> dict:
    config = dict(base)
    if field_name is None:
        return {"change": "baseline", "config": config}
    config[field_name] = value
    return {"change": f"{field_name}={value}", "config": config}


def retrieval_plan(cfg: dict) -> list[dict]:
    """Baseline plus one variant per value: one change at a time."""
    base = {f: cfg["baseline"][f] for f in FIELDS}
    plan = [_variant(base)]
    for name, values in cfg.get("retrieval_variations", {}).items():
        for value in values or []:
            if value != base[name]:
                plan.append(_variant(base, name, value))
    return plan


def describe(config: dict, base: dict) -> str:
    """'baseline', or the settings that differ from it."""
    diffs = [f"{f}={config[f]}" for f in FIELDS if config.get(f) != base.get(f) and config.get(f) is not None]
    return ", ".join(diffs) or "baseline"


def slug(text: str) -> str:
    for name, short in SHORT.items():
        text = text.replace(f"{name}=", short)
    return re.sub(r"[^A-Za-z0-9.]+", "-", text).strip("-") or "baseline"


# ---------------------------------------------------------------------------
# Applying a configuration to rag.py
# ---------------------------------------------------------------------------
def index_path_for(config: dict) -> Path:
    name = f"{slug(config['embedding_model'])}__{config['chunk_size']}_{config['chunk_overlap']}.json"
    return SWEEP_INDEX_DIR / name


@contextmanager
def applied(config: dict):
    """Temporarily set rag.py's module settings (restored afterwards)."""
    names = {"CHUNK_SIZE": config["chunk_size"], "CHUNK_OVERLAP": config["chunk_overlap"],
             "EMBEDDING_MODEL": config["embedding_model"], "LLM_MODEL": config["llm_model"],
             "INDEX_PATH": index_path_for(config)}
    saved = {n: getattr(rag, n) for n in names}
    try:
        for n, v in names.items():
            setattr(rag, n, v)
        yield
    finally:
        for n, v in saved.items():
            setattr(rag, n, v)


def ollama_store(config: dict):
    """Load the cached index for this config, building it if needed (call inside applied())."""
    path = rag.INDEX_PATH
    meta_path = path.with_suffix(".meta.json")
    meta = {"pdf_sha256": rag.file_sha256(rag.PDF_PATH), "embedding_model": config["embedding_model"],
            "chunk_size": config["chunk_size"], "chunk_overlap": config["chunk_overlap"]}
    stale = not path.exists() or not meta_path.exists() or json.loads(meta_path.read_text()) != meta
    if stale:
        print(f"  building index {path.name} (one-off) ...", flush=True)
    store = rag.get_vector_store(rebuild=stale)
    if stale:
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return store


def ollama_models() -> dict[str, str] | None:
    """Installed Ollama models {name: digest}, or None if Ollama can't be reached."""
    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    if not host.startswith("http"):
        host = "http://" + host
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=5) as resp:
            data = json.load(resp)
    except OSError:
        return None
    return {m["name"]: m.get("digest", "") for m in data.get("models", [])}


def find_model(name: str, models: dict[str, str]) -> str | None:
    """Digest of an installed model ('llama3.2' matches 'llama3.2:latest')."""
    for candidate in (name, f"{name}:latest"):
        if candidate in models:
            return models[candidate] or "installed"
    return None


@dataclass
class Hooks:
    """What the sweep talks to. Tests replace these with stubs."""
    get_store: Callable[[dict], object] = ollama_store
    get_llm: Callable[[dict], object] = lambda config: rag.get_llm(config["llm_model"])
    models: Callable[[], dict | None] = ollama_models
    results_dir: Path = ev.RESULTS_DIR
    summary_dir: Path = ev.EVAL_DIR
    audit_log: object = None
    questions_path: Path = ev.QUESTIONS_PATH
    progress: bool = True


# ---------------------------------------------------------------------------
# Reading result files (from eval.py or from this script)
# ---------------------------------------------------------------------------
@dataclass
class Row:
    file: str
    run_id: str
    mode: str
    config: dict
    prompt_version: str
    questions_sha256: str
    question_ids: tuple
    summary: dict
    per_question: dict = field(default_factory=dict)  # id -> {"hit": bool, "correct": bool|None}
    sweep: dict | None = None
    app_version: str = ""

    @property
    def key(self) -> tuple:
        llm = self.config["llm_model"] if self.mode == "full" else None
        return (self.mode, *(self.config[f] for f in RETRIEVAL_FIELDS), llm,
                self.prompt_version if self.mode == "full" else None,
                self.questions_sha256, self.question_ids)

    @property
    def retrieval_key(self) -> tuple:
        return (*(self.config[f] for f in RETRIEVAL_FIELDS), self.questions_sha256, self.question_ids)


def row_from_file(path: Path) -> Row | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        s = data["settings"]
        if "chunk_size" in s:
            size, overlap = s["chunk_size"], s["chunk_overlap"]
        else:
            size, overlap = (int(x) for x in s["chunking"].split("/"))
        config = {"k": s["k"], "chunk_size": size, "chunk_overlap": overlap,
                  "embedding_model": s["embedding_model"], "llm_model": s.get("llm_model")}
        results = data.get("results", [])
        per_q = {r["id"]: {"hit": r.get("hit_rank") is not None, "correct": r.get("correct"),
                           "answerable": r.get("answerable")} for r in results}
        return Row(file=path.name, run_id=data.get("run_id", path.stem), mode=s.get("mode", "full"),
                   config=config, prompt_version=s.get("prompt_version", ""),
                   questions_sha256=data.get("questions_sha256", ""),
                   question_ids=tuple(sorted(per_q)), summary=data.get("summary", {}),
                   per_question=per_q, sweep=data.get("sweep"), app_version=s.get("app_version", ""))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"  (skipping {path.name}: {type(exc).__name__}: {exc})")
        return None


def load_rows(results_dir: Path) -> list[Row]:
    """Every result file, oldest first (file names start with a UTC timestamp)."""
    rows = [row_from_file(p) for p in sorted(Path(results_dir).glob("*.json"))]
    return [r for r in rows if r]


def latest_by_key(rows: list[Row]) -> dict[tuple, Row]:
    out: dict[tuple, Row] = {}
    for row in rows:  # oldest first, so later runs win
        out[row.key] = row
    return out


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------
def select_items(hooks: Hooks, verified_only: bool, ids: str | None) -> list[dict]:
    items = ev.load_questions(hooks.questions_path)
    if ids:
        wanted = {i.strip() for i in ids.split(",")}
        items = [i for i in items if i["id"] in wanted]
    if verified_only:
        items = [i for i in items if i.get("verified")]
    if not items:
        raise SystemExit("No questions selected.")
    return items


def expected_key(mode: str, config: dict, questions_sha: str, ids: tuple) -> tuple:
    llm = config["llm_model"] if mode == "full" else None
    return (mode, *(config[f] for f in RETRIEVAL_FIELDS), llm,
            rag.PROMPT_VERSION if mode == "full" else None, questions_sha, ids)


def run_one(mode: str, variant: dict, stage: str, cfg: dict, items: list[dict], hooks: Hooks,
            digests: dict) -> Row:
    """Run one configuration, save its result file and log it to the audit log."""
    config = variant["config"]
    audit_log = hooks.audit_log or rag.AUDIT_LOG
    retrieval_only = mode == "retrieval_only"
    with applied(config):
        store = hooks.get_store(config)
        started = time.perf_counter()
        context_chars: list[int] = []
        if retrieval_only:
            results = []
            for item in items:
                sources = rag.retrieve(store, item["question"], config["k"])
                context_chars.append(sum(len(s.text) for s in sources))
                results.append(ev.score_item(item, [s.page for s in sources]))
        else:
            llm = hooks.get_llm(config)
            progress = (lambda n, total, item: print(f"    [{n}/{total}] {item['id']}", flush=True)) \
                if hooks.progress else None
            results = ev.run_eval(items, store, llm, k=config["k"], audit_log=audit_log, progress=progress)
        summary = ev.summarise(results)
        summary["seconds"] = round(time.perf_counter() - started, 1)
        if context_chars:
            summary["avg_context_chars"] = round(sum(context_chars) / len(context_chars))

        settings = ev.settings(config["k"], retrieval_only)
        settings.update({"chunk_size": config["chunk_size"], "chunk_overlap": config["chunk_overlap"],
                         "index_file": str(rag.INDEX_PATH.relative_to(rag.BASE_DIR))
                         if rag.INDEX_PATH.is_relative_to(rag.BASE_DIR) else str(rag.INDEX_PATH),
                         "pdf_sha256": rag.file_sha256(rag.PDF_PATH) if rag.PDF_PATH.exists() else None,
                         "model_digests": {m: digests.get(m) for m in
                                           [config["embedding_model"]] + ([] if retrieval_only else [config["llm_model"]])}})

    questions_sha = rag.file_sha256(hooks.questions_path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}_sweep-{cfg['name']}-{'R' if retrieval_only else 'F'}-{slug(variant['change'])}"
    sweep_info = {"name": cfg["name"], "stage": stage, "change": variant["change"],
                  "config": config, "baseline": cfg["baseline"]}
    hooks.results_dir.mkdir(parents=True, exist_ok=True)
    path = hooks.results_dir / f"{run_id}.json"
    n = 1
    while path.exists():  # same setting rerun within one second: never overwrite a result
        n += 1
        path = hooks.results_dir / f"{run_id}-{n}.json"
    run_id = path.stem
    path.write_text(json.dumps({
        "run_id": run_id,
        "settings": settings,
        "sweep": sweep_info,
        "questions_file": str(hooks.questions_path.relative_to(rag.BASE_DIR)
                              if hooks.questions_path.is_relative_to(rag.BASE_DIR) else hooks.questions_path),
        "questions_sha256": questions_sha,
        "summary": summary,
        "results": [asdict(r) for r in results],
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    try:
        results_file = str(path.relative_to(rag.BASE_DIR))
    except ValueError:
        results_file = str(path)
    ev.log_run(audit_log, run_id, {**settings, "sweep": sweep_info}, questions_sha, summary, results, results_file)
    return row_from_file(path)


def check_models(variants: list[dict], mode: str, hooks: Hooks) -> tuple[list[dict], dict]:
    """Drop variants whose Ollama models aren't installed, and say how to get them."""
    models = hooks.models()
    if models is None:
        raise SystemExit("Can't reach Ollama. Start it with `ollama serve` (or open the Ollama app) and try again.")
    needed = lambda c: [c["embedding_model"]] + ([c["llm_model"]] if mode == "full" else [])
    missing = sorted({m for v in variants for m in needed(v["config"]) if not find_model(m, models)})
    if missing:
        print("Skipping runs that need models you haven't pulled. To include them:")
        for m in missing:
            print(f"    ollama pull {m}")
    keep = [v for v in variants if all(find_model(m, models) for m in needed(v["config"]))]
    digests = {m: find_model(m, models) for v in keep for m in needed(v["config"])}
    return keep, digests


def run_variants(mode: str, stage: str, variants: list[dict], cfg: dict, items: list[dict],
                 hooks: Hooks, fresh: bool, dry_run: bool = False) -> list[Row]:
    """Run each variant unless an identical earlier run can be reused."""
    questions_sha = rag.file_sha256(hooks.questions_path)
    ids = tuple(sorted(i["id"] for i in items))
    existing = latest_by_key(load_rows(hooks.results_dir))
    reuse = cfg["reuse_existing_runs"] and not fresh
    todo, rows = [], []
    for v in variants:
        row = existing.get(expected_key(mode, v["config"], questions_sha, ids))
        # Retrieval runs are cheap: reuse only the sweep's own (they record context size).
        if row and reuse and (mode == "full" or row.sweep):
            print(f"  reuse  {v['change']:<34} {row.file}")
            rows.append(row)
        else:
            todo.append(v)
    if dry_run:
        for v in todo:
            print(f"  run    {v['change']}")
        return rows
    if not todo:
        return rows
    todo, digests = check_models(todo, mode, hooks)
    for n, v in enumerate(todo, 1):
        print(f"  [{n}/{len(todo)}] {stage}: {v['change']}", flush=True)
        try:
            row = run_one(mode, v, stage, cfg, items, hooks, digests)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # one bad setting shouldn't stop a long sweep
            if type(exc).__name__ == "AuditLogError":
                raise
            print(f"    FAILED: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        s = row.summary
        line = f"    hit {s['retrieval_hit_rate']['rate']:.0%}  MRR {s['retrieval_mrr']}"
        if "answer_correctness" in s:
            line += f"  correct {s['answer_correctness']['rate']:.0%}"
        print(line + f"  ({s['seconds']}s)", flush=True)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Choosing what goes forward
# ---------------------------------------------------------------------------
def _rate(summary: dict, name: str) -> float:
    metric = summary.get(name) or {}
    return metric.get("rate") or 0.0


def rank_retrieval(rows: list[Row], max_context_chars: int | None) -> list[Row]:
    """Best first: hit rate, then MRR, then less context. Over-budget runs are left out."""
    ok = [r for r in rows if max_context_chars is None
          or (r.summary.get("avg_context_chars") or 0) <= max_context_chars]
    return sorted(ok, key=lambda r: (-_rate(r.summary, "retrieval_hit_rate"),
                                     -(r.summary.get("retrieval_mrr") or 0),
                                     r.summary.get("avg_context_chars") or 0))


def rank_full(rows: list[Row]) -> list[Row]:
    """Best first: correctness, then cites an expected page, then citation check, then speed."""
    return sorted(rows, key=lambda r: (-_rate(r.summary, "answer_correctness"),
                                       -_rate(r.summary, "cites_expected_page"),
                                       -_rate(r.summary, "citation_check_pass"),
                                       r.summary.get("seconds") or 0))


def full_candidates(cfg: dict, retrieval_rows: list[Row], top_n: int) -> list[dict]:
    plan = retrieval_plan(cfg)
    by_key = {r.retrieval_key[:4]: r for r in retrieval_rows}
    baseline = plan[0]
    others = [r for r in rank_retrieval([by_key[k] for k in by_key], cfg["selection"]["max_context_chars"])
              if r.retrieval_key[:4] != tuple(baseline["config"][f] for f in RETRIEVAL_FIELDS)]
    chosen = [baseline]
    for row in others[:top_n]:
        config = {**row.config, "llm_model": cfg["baseline"]["llm_model"]}
        chosen.append({"change": describe(config, cfg["baseline"]), "config": config})
    return chosen


def llm_candidates(cfg: dict, full_rows: list[Row]) -> list[dict]:
    base_llm = cfg["baseline"]["llm_model"]
    pool = [r for r in full_rows if r.config["llm_model"] == base_llm]
    best = rank_full(pool)[0].config if pool else dict(cfg["baseline"])
    print(f"  best setting so far: {describe(best, cfg['baseline'])}")
    out = []
    for model in cfg["llm_variations"]:
        if model != base_llm:
            config = {**best, "llm_model": model}
            out.append({"change": describe(config, cfg["baseline"]), "config": config})
    return out


# ---------------------------------------------------------------------------
# Summary table
# ---------------------------------------------------------------------------
def wilson(correct: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """95% confidence interval for a proportion (Wilson score)."""
    if not n:
        return None
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def sign_test(wins: int, losses: int) -> float | None:
    """Two-sided exact sign test: how likely is a split this uneven by chance alone?"""
    n = wins + losses
    if not n:
        return None
    tail = sum(math.comb(n, i) for i in range(0, min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired(row: Row, base: Row | None) -> tuple[int, int] | None:
    """Questions this run gets right that the baseline got wrong, and the reverse."""
    if base is None or row is base:
        return None
    measure = "hit" if row.mode == "retrieval_only" else "correct"
    wins = losses = 0
    for qid, res in row.per_question.items():
        other = base.per_question.get(qid)
        if other is None or (measure == "hit" and not res.get("answerable")):
            continue
        a, b = bool(res.get(measure)), bool(other.get(measure))
        wins += a and not b
        losses += b and not a
    return wins, losses


def _pct(metric: dict | None) -> str:
    if not metric or metric.get("rate") is None:
        return ""
    return f"{metric['rate']:.0%} ({metric['correct']}/{metric['n']})"


def summary_rows(cfg: dict, rows: list[Row], questions_sha: str, ids: tuple) -> list[dict]:
    current = [r for r in latest_by_key(rows).values()
               if r.questions_sha256 == questions_sha and r.question_ids == ids]
    base_cfg = cfg["baseline"]
    retrieval_by_key = {r.retrieval_key: r for r in current if r.mode == "retrieval_only"}

    def find_base(mode: str) -> Row | None:
        for r in current:
            if r.mode == mode and all(r.config[f] == base_cfg[f] for f in RETRIEVAL_FIELDS) and \
                    (mode != "full" or r.config["llm_model"] == base_cfg["llm_model"]):
                return r
        return None

    bases = {"retrieval_only": find_base("retrieval_only"), "full": find_base("full")}
    out = []
    order = {"retrieval_only": 0, "full": 1}
    for r in sorted(current, key=lambda r: (order.get(r.mode, 2), describe(r.config, base_cfg) != "baseline",
                                            describe(r.config, base_cfg))):
        s = r.summary
        ctx = s.get("avg_context_chars")
        if ctx is None and r.retrieval_key in retrieval_by_key:  # full runs: same retrieval as stage 1
            ctx = retrieval_by_key[r.retrieval_key].summary.get("avg_context_chars")
        base = bases.get(r.mode)
        pair = paired(r, base)
        ci = None
        if r.mode == "full" and s.get("answer_correctness"):
            ci = wilson(s["answer_correctness"]["correct"], s["answer_correctness"]["n"])
        elif s.get("retrieval_hit_rate"):
            ci = wilson(s["retrieval_hit_rate"]["correct"], s["retrieval_hit_rate"]["n"])
        out.append({
            "stage": "retrieval" if r.mode == "retrieval_only" else "full",
            "change": describe(r.config if r.mode == "full" else {**r.config, "llm_model": base_cfg["llm_model"]},
                               base_cfg),
            "k": r.config["k"], "chunk": f"{r.config['chunk_size']}/{r.config['chunk_overlap']}",
            "embedding": r.config["embedding_model"], "llm": r.config["llm_model"] or "",
            "hit_rate": _pct(s.get("retrieval_hit_rate")), "mrr": s.get("retrieval_mrr"),
            "context_chars": ctx or "",
            "over_budget": bool(ctx and cfg["selection"].get("max_context_chars")
                                and ctx > cfg["selection"]["max_context_chars"]),
            "correct": _pct(s.get("answer_correctness")),
            "ci95": f"{ci[0]:.0%}-{ci[1]:.0%}" if ci else "",
            "cites_expected_page": _pct(s.get("cites_expected_page")),
            "citation_check": _pct(s.get("citation_check_pass")),
            "refusal_accuracy": _pct(s.get("refusal_accuracy")),
            "false_refusals": _pct(s.get("false_refusals")),
            "vs_baseline": f"+{pair[0]} / -{pair[1]}" if pair else ("" if base is r else "no baseline"),
            "sign_test_p": f"{sign_test(*pair):.2f}" if pair and sum(pair) else "",
            "seconds": s.get("seconds", ""),
            "file": r.file,
        })
    return out


NOISE_NOTE = """\
**Reading this table.** The set has {n_ans} answerable questions, so one question moves a \
rate by {step:.0f} points, and the 95% interval (ci95, Wilson) on each rate is wide. \
*vs baseline* counts questions this run gets right that the baseline gets wrong (+) and the \
reverse (-). Only those changed questions carry information, and *p* is the exact sign test on \
them: the chance of a split at least this uneven if the change made no difference. With so few \
questions, p will rarely drop below 0.05, so treat a gain of one or two questions as a lead to \
confirm (more questions, a second document), not a result. Reruns don't reduce this noise: at \
temperature 0 the same settings give the same answers, so the uncertainty comes from the small \
question set, not from the model.

Retrieval rows score hit rate@k, which almost always rises with k and with chunk size because \
more text is retrieved; *context chars* (average characters sent to the LLM per question) shows \
that cost. Runs over the {budget} character budget in sweep.json are not picked for full runs.
"""


def write_summary(cfg: dict, hooks: Hooks, items: list[dict]) -> list[dict]:
    questions_sha = rag.file_sha256(hooks.questions_path)
    ids = tuple(sorted(i["id"] for i in items))
    table = summary_rows(cfg, load_rows(hooks.results_dir), questions_sha, ids)
    if not table:
        print("No results yet for this question set.")
        return table

    n_ans = sum(1 for i in items if i["answerable"])
    columns = {
        "retrieval": [("change", "Change"), ("k", "k"), ("chunk", "Chunk/overlap"), ("embedding", "Embedding"),
                      ("hit_rate", "Hit@k"), ("ci95", "ci95"), ("mrr", "MRR"), ("context_chars", "Context chars"),
                      ("vs_baseline", "vs baseline"), ("sign_test_p", "p"), ("seconds", "Seconds")],
        "full": [("change", "Change"), ("llm", "LLM"), ("hit_rate", "Hit@k"), ("correct", "Correct"),
                 ("ci95", "ci95"), ("cites_expected_page", "Cites expected page"),
                 ("citation_check", "Citation check"), ("refusal_accuracy", "Refusal acc."),
                 ("false_refusals", "False refusals"), ("context_chars", "Context chars"),
                 ("vs_baseline", "vs baseline"), ("sign_test_p", "p"), ("seconds", "Seconds")],
    }
    lines = [f"# Sweep summary: {cfg['name']}", "",
             f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC from `eval/results/`. "
             f"{len(items)} questions ({n_ans} answerable), questions file sha256 `{questions_sha[:12]}`. "
             f"Baseline: k={cfg['baseline']['k']}, chunks {cfg['baseline']['chunk_size']}/"
             f"{cfg['baseline']['chunk_overlap']}, {cfg['baseline']['embedding_model']}, "
             f"{cfg['baseline']['llm_model']}. Latest run per setting; every row links to its result file.", ""]
    titles = {"retrieval": "Stage 1: retrieval only (no LLM)", "full": "Full runs (retrieval + LLM answers)"}
    for stage in ("retrieval", "full"):
        rows = [r for r in table if r["stage"] == stage]
        if not rows:
            continue
        cols = columns[stage]
        lines += [f"## {titles[stage]}", "", "| " + " | ".join(t for _, t in cols) + " |",
                  "|" + "---|" * len(cols)]
        for r in rows:
            cells = []
            for key, _ in cols:
                value = str(r[key])
                if key == "change":
                    value = f"**{value}**" if value == "baseline" else value
                if key == "context_chars" and r["over_budget"]:
                    value += " (over budget)"
                cells.append(value)
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines += [NOISE_NOTE.format(n_ans=n_ans, step=100 / max(1, n_ans),
                                budget=cfg["selection"].get("max_context_chars") or "no"), ""]
    (hooks.summary_dir / SUMMARY_MD.name).write_text("\n".join(lines), encoding="utf-8")
    with (hooks.summary_dir / SUMMARY_CSV.name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print("\n" + "\n".join(lines))
    return table


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_sweep(cfg: dict, stage: str, hooks: Hooks, fresh: bool = False, dry_run: bool = False,
              verified_only: bool = False, ids: str | None = None, top_n: int | None = None) -> None:
    items = select_items(hooks, verified_only or cfg["verified_only"], ids)
    top_n = cfg["selection"]["full_top_n"] if top_n is None else top_n
    started = time.perf_counter()

    print(f"Sweep '{cfg['name']}': {len(items)} questions\n\nStage 1: retrieval only")
    retrieval_rows = run_variants("retrieval_only", "retrieval", retrieval_plan(cfg), cfg, items, hooks,
                                  fresh, dry_run)
    if stage in ("full", "llm", "all"):
        if dry_run and not retrieval_rows:
            print("\nStage 2 and 3 depend on stage 1 results; run stage 1 first to see their plan.")
            return
        full_rows: list[Row] = []
        if stage in ("full", "all"):
            candidates = full_candidates(cfg, retrieval_rows, top_n)
            print(f"\nStage 2: full runs for {', '.join(c['change'] for c in candidates)}")
            full_rows = run_variants("full", "full", candidates, cfg, items, hooks, fresh, dry_run)
        if stage in ("llm", "all"):
            if not full_rows:  # stage 3 alone: use the full runs already on disk
                ids_key = tuple(sorted(i["id"] for i in items))
                sha = rag.file_sha256(hooks.questions_path)
                full_rows = [r for r in latest_by_key(load_rows(hooks.results_dir)).values()
                             if r.mode == "full" and r.questions_sha256 == sha and r.question_ids == ids_key]
            print("\nStage 3: other LLMs")
            candidates = llm_candidates(cfg, full_rows)
            run_variants("full", "llm", candidates, cfg, items, hooks, fresh, dry_run)
    if not dry_run:
        print(f"\nSweep time: {time.perf_counter() - started:.0f}s")
        write_summary(cfg, hooks, items)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--stage", choices=["retrieval", "full", "llm", "all"], default="retrieval")
    parser.add_argument("--summary", action="store_true", help="only rebuild the summary table")
    parser.add_argument("--dry-run", action="store_true", help="show what would run")
    parser.add_argument("--fresh", action="store_true", help="rerun even if an identical run exists")
    parser.add_argument("--top-n", type=int, help="how many retrieval settings get full runs")
    parser.add_argument("--verified-only", action="store_true")
    parser.add_argument("--ids", help="comma-separated question ids")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    hooks = Hooks()
    if args.summary:
        write_summary(cfg, hooks, select_items(hooks, args.verified_only or cfg["verified_only"], args.ids))
        return 0
    run_sweep(cfg, args.stage, hooks, fresh=args.fresh, dry_run=args.dry_run,
              verified_only=args.verified_only, ids=args.ids, top_n=args.top_n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
