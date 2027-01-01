import hashlib
import os
from pathlib import Path

import streamlit as st

from config import DEFAULT_SOURCE_DIR, EMBEDDING_MODEL, MODEL
from rag_engine import discover_sources, split_documents, embed_chunks, answer_question
from evaluation import historical_results, METRIC_DESCRIPTIONS

st.set_page_config(page_title="Amazon AI Research Assistant", page_icon="🔎", layout="wide")
st.markdown("""
<style>
.block-container{max-width:1240px;padding-top:2.2rem;padding-bottom:2.5rem;}
h1{letter-spacing:-0.04em;}
[data-testid="stMetric"]{border:1px solid rgba(100,115,135,.2);border-radius:12px;padding:16px;}
[data-testid="stSidebar"]{border-right:1px solid rgba(100,115,135,.16);}
.stButton button{border-radius:8px;font-weight:600;}
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Amazon research")
page = st.sidebar.radio("Workspace", ["Ask documents", "Compare RAG methods", "Evaluation", "Document library"],
                        label_visibility="collapsed")
st.sidebar.divider()
st.sidebar.subheader("Document collection")
folder = st.sidebar.text_input("Existing document folder", value=str(DEFAULT_SOURCE_DIR))
uploads = st.sidebar.file_uploader("Or upload Amazon text files", type=["txt"], accept_multiple_files=True)
try:
    sources = (tuple((f.name, f.getvalue().decode("utf-8-sig", errors="replace").strip())
                     for f in uploads if 0 < len(f.getvalue()) <= 5_000_000)
               if uploads else discover_sources(folder))
    sources = tuple((n, t) for n, t in sources if t)
except Exception as exc:
    sources = ()
    st.sidebar.error(f"Unable to read documents: {exc}")
st.sidebar.caption(f"{len(sources)} text documents found")
st.sidebar.divider()
st.sidebar.subheader("Retrieval")
k = st.sidebar.slider("Retrieved passages", 3, 8, 5)
embedding_name = st.sidebar.text_input("Cached embedding model", value=EMBEDDING_MODEL)
use_cohere = st.sidebar.checkbox("Use Cohere reranking", value=False,
                                  help="Optional API request with your existing Cohere key. Local reranking is used if unavailable.")
st.sidebar.caption(f"Answer model: {MODEL}\n\nLocal learning prototype. Only upload documents you are allowed to share with the selected APIs.")

@st.cache_resource(show_spinner=False)
def load_embedding_model(name):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(name, local_files_only=True)

@st.cache_data(show_spinner=False)
def get_index(source_tuple, model_name):
    chunks = split_documents(source_tuple)
    vectors = embed_chunks(load_embedding_model(model_name), chunks)
    return chunks, vectors

fingerprint = hashlib.sha256(repr((sources, embedding_name)).encode("utf-8")).hexdigest()
if st.session_state.get("fingerprint") != fingerprint:
    for key in ("answer", "comparison"):
        st.session_state.pop(key, None)
    st.session_state["fingerprint"] = fingerprint

def get_answer(question, mode):
    if not sources:
        raise ValueError("No source documents found. Upload the three Amazon .txt files from your RAG project.")
    chunks, vectors = get_index(sources, embedding_name)
    return answer_question(question, chunks, vectors, load_embedding_model(embedding_name),
                           mode=mode, k=k, use_cohere=use_cohere)

def show_answer(result, key):
    st.subheader(result["mode"])
    st.markdown(result["answer"])
    a, b = st.columns(2)
    a.metric("Retrieved passages", len(result["sources"]))
    b.metric("Response time", f'{result["seconds"]:.1f} s')
    for notice in result["details"]["notices"]:
        st.warning(notice)
    with st.expander("Retrieval details"):
        st.write("Question:", result["question"])
        st.write("Search queries:", result["details"]["queries"])
        st.write("Source filters:", result["details"]["source_filters"] or "None")
        st.write("Candidates:", result["details"]["candidates"])
        st.write("Ranking method:", result["details"]["reranker"])
    st.markdown("#### Source evidence")
    for i, item in enumerate(result["sources"], 1):
        with st.expander(f"[{i}] {item['source']} · passage {item['chunk']}"):
            st.write(item["text"])
            st.caption(f"Vector cosine similarity: {item['similarity']:.3f}")
    st.download_button("Download answer", (result["question"] + "\n\n" + result["answer"] + "\n\n" +
                       "\n".join(f"[{i}] {s['source']} – passage {s['chunk']}" for i, s in enumerate(result["sources"], 1))),
                       "amazon_research_answer.txt", key=f"download_{key}")

def question_input(key):
    options = ["Write your own question", "What was Amazon's annual revenue in 2025?",
               "What was Amazon's fourth-quarter revenue in 2025?",
               "What is the purpose of Amazon's Blue Jay robotics system?",
               "Compare Amazon's 2025 financial results and its robotics innovations.",
               "What was Amazon's total revenue in 2050?"]
    example = st.selectbox("Example questions", options, key=f"{key}_example")
    return st.text_area("Research question", value="" if example == options[0] else example,
                        height=115, key=f"{key}_question_{options.index(example)}").strip()

st.title("Amazon AI Research Assistant")

if page == "Ask documents":
    st.caption("Ask business questions using your existing Amazon documents, with traceable evidence.")
    if not sources:
        st.info("No documents found yet. Use the sidebar to upload your existing Amazon text files or select their folder.")
    mode = st.radio("Retrieval method", ["Basic RAG", "Advanced RAG"], horizontal=True)
    question = question_input("ask")
    if st.button("Generate research answer", type="primary", disabled=not (question and sources)):
        st.session_state.pop("answer", None)
        try:
            with st.spinner("Searching documents and generating an answer…"):
                st.session_state["answer"] = get_answer(question, mode)
        except Exception as exc:
            st.error(f"Research request failed: {exc}")
    if "answer" in st.session_state:
        show_answer(st.session_state["answer"], "ask")

elif page == "Compare RAG methods":
    st.caption("Run both methods against the same question and documents.")
    question = question_input("compare")
    if st.button("Compare Basic and Advanced RAG", type="primary", disabled=not (question and sources)):
        st.session_state.pop("comparison", None)
        results = {}
        for mode in ("Basic RAG", "Advanced RAG"):
            try:
                with st.spinner(f"Running {mode}…"):
                    results[mode] = get_answer(question, mode)
            except Exception as exc:
                st.error(f"{mode} failed: {exc}")
        st.session_state["comparison"] = results
    if "comparison" in st.session_state:
        cols = st.columns(2, gap="large")
        for col, mode in zip(cols, ("Basic RAG", "Advanced RAG")):
            with col:
                if mode in st.session_state["comparison"]:
                    show_answer(st.session_state["comparison"][mode], mode)
                else:
                    st.info(f"No {mode} result is available.")
        st.caption("Response time and passage count are live diagnostics, not accuracy or RAGAS scores.")

elif page == "Evaluation":
    st.caption("Historical RAGAS evaluation from your completed Amazon learning projects.")
    st.info("These are the previously reported results, not a live evaluation of this new Streamlit implementation.")
    a, b, c = st.columns(3)
    a.metric("Test cases per method", "3")
    b.metric("Metric evaluations per method", "12")
    c.metric("Faithfulness (both)", "1.0000")
    df = historical_results()
    st.dataframe(df.style.format({"Basic RAG": "{:.4f}", "Advanced RAG": "{:.4f}", "Difference": "{:+.4f}"}),
                 use_container_width=True, hide_index=True)
    st.bar_chart(df.set_index("Metric")[["Basic RAG", "Advanced RAG"]])
    st.markdown("#### Interpretation")
    st.write("Basic RAG scored higher on answer relevancy, context precision and context recall in the three earlier test cases. Faithfulness was tied. A more complicated retrieval pipeline does not automatically improve quality.")
    st.caption("The test set was small. Re-evaluate the current system on a larger representative test set before claiming production performance.")
    with st.expander("What do the metrics measure?"):
        for label, description in METRIC_DESCRIPTIONS.items():
            st.markdown(f"**{label}:** {description}")
    st.download_button("Download historical results", df.to_csv(index=False), "historical_ragas_results.csv", "text/csv")

else:
    st.caption("Review the text collection used for retrieval.")
    if not sources:
        st.info("Upload your three Amazon source text files using the sidebar.")
    else:
        chunks = split_documents(sources)
        a, b = st.columns(2)
        a.metric("Documents", len(sources))
        b.metric("Generated passages", len(chunks))
        st.caption("Passages are built from your existing text files. Counts may differ from your earlier chunking settings.")
        for name, content in sources:
            with st.expander(f"{name} · {len(content):,} characters"):
                st.write(content[:1500])
                st.caption("Preview: first 1,500 characters")
