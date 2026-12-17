"""Streamlit interface: ask questions about the PDS and see cited sources.

Run with:  streamlit run app.py
"""

import streamlit as st

import audit
import rag

st.set_page_config(page_title="PDS Question Answering", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading the document index...")
def load_store():
    return rag.get_vector_store()


@st.cache_resource(show_spinner=False)
def load_llm():
    return rag.get_llm()


st.title("📄 Ask the Product Disclosure Statement")
st.caption(
    f"Local RAG over **{rag.PDF_PATH.name}**. Model: `{rag.LLM_MODEL}` · "
    f"Embeddings: `{rag.EMBEDDING_MODEL}` · Prompt `{rag.PROMPT_VERSION}`"
)
st.info(
    "Answers come only from this document and cite the PDF page they used. "
    "This is a demo, not financial advice.",
    icon="ℹ️",
)

with st.sidebar:
    st.header("Settings")
    k = st.slider("Passages to retrieve", 2, 8, rag.TOP_K)
    if st.button("Rebuild index"):
        load_store.clear()
        rag.get_vector_store(rebuild=True)
        st.success("Index rebuilt.")
    st.header("Audit log")
    st.caption(f"Every question is logged to `{audit.LOG_PATH.relative_to(rag.BASE_DIR)}`.")
    if st.button("Verify audit log"):
        check = audit.verify_log()
        if check.ok:
            st.success(f"Chain intact: {check.records} records.")
            st.code(check.head, language=None)
        else:
            st.error(f"Chain broken: {len(check.problems)} problem(s).")
            for p in check.problems:
                st.markdown(f"- {p}")
    st.markdown("**Try asking**")
    st.markdown(
        "- What is the interest rate on the Notes?\n"
        "- What is the minimum amount I can apply for?\n"
        "- When can the Notes be converted into shares?\n"
        "- What are the main risks of this investment?"
    )

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item.question)
    with st.chat_message("assistant"):
        st.write(item.answer)
        if item.citation_check == "fail":
            st.warning(
                f"Cites page(s) {item.cited_pages} but only pages "
                f"{sorted({s.page for s in item.sources})} were retrieved. Check carefully.",
                icon="⚠️",
            )
        elif item.citation_check == "missing":
            st.warning("This answer has no page citations.", icon="⚠️")
        st.caption(f"Trace `{item.trace_id}` · {item.latency_ms} ms · citations: {item.citation_check}")
        with st.expander(f"Sources ({len(item.sources)} passages)"):
            for s in item.sources:
                st.markdown(f"**Page {s.page}** · `{s.chunk_id}` · score {s.score}")
                st.text(s.text)

question = st.chat_input("Ask a question about the document")
if question:
    with st.spinner("Searching the document and writing an answer..."):
        try:
            result = rag.ask(question, load_store(), llm=load_llm(), k=k)
        except audit.AuditLogError as exc:  # fail closed: no record, no answer
            st.error(
                f"The audit log could not be written, so no answer is shown: {exc}\n\n"
                "Run `python audit.py verify` to find the problem."
            )
            st.stop()
        except Exception as exc:  # most often: Ollama is not running
            st.error(
                f"Could not get an answer: {exc}\n\n"
                "Check that Ollama is running (`ollama serve`) and the model is "
                f"pulled (`ollama pull {rag.LLM_MODEL}`)."
            )
            st.stop()
    st.session_state.history.append(result)
    st.rerun()
