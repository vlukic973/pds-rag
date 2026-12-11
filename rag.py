"""Core retrieval-augmented generation (RAG) pipeline for one financial PDF.

Everything runs locally: Ollama serves both the embedding model
(nomic-embed-text) and the answering model (Llama 3.2), and the vector index
is saved to disk as JSON. Every answer comes back with the PDF pages it was
based on, so a reader can check it against the source.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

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
PROMPT_VERSION = "v1"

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


@dataclass
class Answer:
    question: str
    answer: str
    sources: list[Source] = field(default_factory=list)
    model: str = LLM_MODEL
    prompt_version: str = PROMPT_VERSION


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
    docs = store.similarity_search(question, k=k)
    return [
        Source(page=d.metadata["page"], chunk_id=d.metadata["chunk_id"], text=d.page_content)
        for d in docs
    ]


def format_context(sources: list[Source]) -> str:
    return "\n\n".join(
        f"[{i}] (page {s.page})\n{s.text}" for i, s in enumerate(sources, 1)
    )


def get_llm(model: str = LLM_MODEL):
    from langchain_ollama import OllamaLLM

    return OllamaLLM(model=model, temperature=0)


def ask(question: str, store: InMemoryVectorStore, llm=None, k: int = TOP_K) -> Answer:
    """Retrieve relevant passages and generate a cited answer."""
    llm = llm or get_llm()
    sources = retrieve(store, question, k)
    messages = PROMPT.format_messages(
        context=format_context(sources), question=question, no_answer=NO_ANSWER
    )
    text = llm.invoke(messages)
    text = getattr(text, "content", text).strip()  # chat models return a message
    return Answer(question=question, answer=text, sources=sources)


if __name__ == "__main__":
    import sys

    q = " ".join(sys.argv[1:]) or "What is the interest rate on the Notes?"
    result = ask(q, get_vector_store())
    print(f"Q: {result.question}\n\nA: {result.answer}\n\nSources:")
    for s in result.sources:
        print(f"  page {s.page} ({s.chunk_id})")
