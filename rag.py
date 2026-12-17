"""Core retrieval-augmented generation (RAG) pipeline for one financial PDF.

Everything runs locally: Ollama serves both the embedding model
(nomic-embed-text) and the answering model (Llama 3.2), and the vector index
is saved to disk as JSON. Every answer comes back with the PDF pages it was
based on, so a reader can check it against the source, and every question
leaves a record in the hash-chained audit log (see audit.py).
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

import audit

# ---------------------------------------------------------------------------
# Settings (change these in one place)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
PDF_PATH = BASE_DIR / "data" / "Product_Disclosure_Statement.pdf"
INDEX_PATH = BASE_DIR / "index" / "pds_index.json"

EMBEDDING_MODEL = "nomic-embed-text"  # served by Ollama, no PyTorch needed
LLM_MODEL = "llama3.2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
TOP_K = 4
TEMPERATURE = 0
PROMPT_VERSION = "v1"

AUDIT_LOG = audit.AuditLog()  # logs/audit.jsonl

NO_ANSWER = "I don't know. The document does not cover this."

SYSTEM_PROMPT = """You answer questions about a single financial document, a \
Product Disclosure Statement (PDS).

Rules:
1. Use ONLY the numbered context passages below. Do not use outside knowledge.
2. After every sentence, cite the page(s) it came from like this: [p. 12].
3. If the passages do not contain the answer, reply exactly: "{no_answer}"
4. Do not give personal financial advice or recommendations. Describe what \
the document says.
5. Keep the answer under five sentences.

Context passages:
{context}"""

PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", "{question}")]
)


@dataclass
class Source:
    page: int  # 1-based page number of the PDF file
    chunk_id: str
    text: str
    score: float | None = None  # cosine similarity to the question (higher = closer)


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    model: str = LLM_MODEL
    prompt_version: str = PROMPT_VERSION
    trace_id: str = ""
    cited_pages: list[int] = field(default_factory=list)
    citation_check: str = ""  # pass | fail | missing | not_applicable
    refused: bool = False
    latency_ms: int = 0


# ---------------------------------------------------------------------------
# Indexing
# ---------------------------------------------------------------------------
def _embeddings():
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_chunks(pdf_path: Path = PDF_PATH) -> list[Document]:
    """Split the PDF into overlapping chunks, each tagged with its page."""
    reader = PdfReader(str(pdf_path))
    pages = [
        Document(page_content=page.extract_text() or "", metadata={"page": i})
        for i, page in enumerate(reader.pages)
    ]
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
    )
    chunks = splitter.split_documents(pages)
    for i, chunk in enumerate(chunks):
        page = int(chunk.metadata.get("page", 0)) + 1  # PyPDF counts from 0
        chunk.metadata = {
            "page": page,
            "chunk_id": f"p{page}-c{i}",
            "source": pdf_path.name,
        }
    return [c for c in chunks if c.page_content.strip()]


def get_vector_store(rebuild: bool = False) -> InMemoryVectorStore:
    """Load the saved index, building it the first time (or when asked).

    A 56 page PDF is only a few hundred chunks, so a simple in-memory store
    saved as JSON is fast enough and avoids heavy database dependencies.
    """
    embeddings = _embeddings()
    if INDEX_PATH.exists() and not rebuild:
        return InMemoryVectorStore.load(str(INDEX_PATH), embeddings)
    store = InMemoryVectorStore(embeddings)
    chunks = load_chunks()
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    store.dump(str(INDEX_PATH))
    return store


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------
def retrieve(store: InMemoryVectorStore, question: str, k: int = TOP_K) -> list[Source]:
    hits = store.similarity_search_with_score(question, k=k)
    return [
        Source(
            page=d.metadata["page"],
            chunk_id=d.metadata["chunk_id"],
            text=d.page_content,
            score=round(float(score), 4),
        )
        for d, score in hits
    ]


def format_context(sources: list[Source]) -> str:
    return "\n\n".join(
        f"[{i}] (page {s.page})\n{s.text}" for i, s in enumerate(sources, 1)
    )


def get_llm(model: str | None = None):
    from langchain_ollama import OllamaLLM

    # Read the setting at call time, so a sweep can change LLM_MODEL.
    return OllamaLLM(model=model or LLM_MODEL, temperature=TEMPERATURE)


# ---------------------------------------------------------------------------
# Checks on the answer
# ---------------------------------------------------------------------------
# Matches [p. 12], [p.12], [pp. 3, 5], [p. 4-6]
_CITATION = re.compile(r"\[\s*pp?\.\s*([\d\s,\u2013-]+)\]")


def cited_pages(text: str) -> list[int]:
    """Every page number the answer cites, sorted, ranges expanded."""
    pages: set[int] = set()
    for group in _CITATION.findall(text):
        for part in group.split(","):
            bounds = [int(n) for n in re.split(r"[\u2013-]", part) if n.strip().isdigit()]
            if len(bounds) == 2 and bounds[0] <= bounds[1] <= bounds[0] + 20:
                pages.update(range(bounds[0], bounds[1] + 1))
            else:
                pages.update(bounds)
    return sorted(pages)


def is_refusal(text: str) -> bool:
    return text.strip().replace("\u2019", "'").startswith("I don't know")


def check_citations(cited: list[int], sources: list[Source], refused: bool) -> str:
    """Are the cited pages among the pages that were actually retrieved?

    pass            every cited page was retrieved
    fail            at least one cited page was not retrieved (possible hallucination)
    missing         an answer with no citations at all
    not_applicable  the model refused, so there is nothing to cite
    """
    if refused:
        return "not_applicable"
    if not cited:
        return "missing"
    retrieved = {s.page for s in sources}
    return "pass" if set(cited) <= retrieved else "fail"


# ---------------------------------------------------------------------------
# Version information for the audit log
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def app_version() -> str:
    """The git commit of this code, with "-dirty" if there are uncommitted changes."""
    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=BASE_DIR, capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()

    try:
        commit = run("rev-parse", "--short", "HEAD")
        dirty = run("status", "--porcelain", "--untracked-files=no")
        return commit + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


_fingerprint_cache: dict[tuple, str] = {}


def index_fingerprint(path: Path | None = None) -> str:
    """SHA-256 of the saved index file: changes whenever the index is rebuilt differently."""
    path = path or INDEX_PATH  # read at call time, so a sweep can point at another index
    if not path.exists():
        return "none"
    stat = path.stat()
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if key not in _fingerprint_cache:
        _fingerprint_cache[key] = file_sha256(path)
    return _fingerprint_cache[key]


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------
def _audit_record(trace_id: str, question: str, k: int, started: float, **result) -> dict:
    """The fields logged for one question. Actions and settings only."""
    return {
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "trace_id": trace_id,
        "event": "question_answered" if result.get("error") is None else "question_failed",
        "app_version": app_version(),
        "llm_model": LLM_MODEL,
        "temperature": TEMPERATURE,
        "prompt_version": PROMPT_VERSION,
        "embedding_model": EMBEDDING_MODEL,
        "chunking": f"{CHUNK_SIZE}/{CHUNK_OVERLAP}",
        "index_fingerprint": index_fingerprint(),
        "k": k,
        "question_redacted": audit.redact(question),
        "question_chars": len(question),
        "retrieved": [
            {"chunk_id": s.chunk_id, "page": s.page, "score": s.score}
            for s in result.get("sources", [])
        ],
        "answer_sha256": audit.sha256_text(result["answer"]) if result.get("answer") else None,
        "answer_chars": len(result.get("answer") or ""),
        "cited_pages": result.get("cited_pages", []),
        "citation_check": result.get("citation_check"),
        "refused": result.get("refused"),
        "latency_ms": round((time.perf_counter() - started) * 1000),
        "error": result.get("error"),
    }


def ask(
    question: str,
    store: InMemoryVectorStore,
    llm=None,
    k: int = TOP_K,
    audit_log: audit.AuditLog | None = None,
) -> Answer:
    """Retrieve relevant passages, generate a cited answer, and log it.

    Fails closed: if the audit record can't be written, AuditLogError is raised
    and no answer is returned.
    """
    audit_log = audit_log or AUDIT_LOG
    trace_id = uuid.uuid4().hex
    started = time.perf_counter()
    sources: list[Source] = []
    try:
        llm = llm or get_llm()
        sources = retrieve(store, question, k)
        messages = PROMPT.format_messages(
            context=format_context(sources), question=question, no_answer=NO_ANSWER
        )
        text = llm.invoke(messages)
        text = getattr(text, "content", text).strip()  # chat models return a message
    except Exception as exc:
        # Log the failure (redacted, short), then let the caller see the error.
        error = audit.redact(f"{type(exc).__name__}: {exc}")[:300]
        audit_log.append(_audit_record(trace_id, question, k, started, sources=sources, error=error))
        raise

    refused = is_refusal(text)
    cited = cited_pages(text)
    answer = Answer(
        question=question,
        answer=text,
        sources=sources,
        trace_id=trace_id,
        cited_pages=cited,
        citation_check=check_citations(cited, sources, refused),
        refused=refused,
    )
    record = _audit_record(
        trace_id, question, k, started,
        sources=sources, answer=text, cited_pages=cited,
        citation_check=answer.citation_check, refused=refused,
    )
    answer.latency_ms = record["latency_ms"]
    audit_log.append(record)
    return answer


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is the interest rate on the Notes?"
    result = ask(q, get_vector_store())
    print(f"Q: {result.question}\n\nA: {result.answer}\n\nSources:")
    for s in result.sources:
        print(f"  page {s.page} ({s.chunk_id}, score {s.score})")
    print(f"\nCitation check: {result.citation_check}  ·  refused: {result.refused}")
    print(f"Audit trace id: {result.trace_id}  ({AUDIT_LOG.path})")
