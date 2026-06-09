"""
app.py – Scientific RAG Interactive Application
================================================
Streamlit interface for the RAG on Scientific Corpus project.

Features:
  Sidebar   : corpus loading, model selection, reranker toggle, top-k config
  Main UI   : question input, answer generation
  Source panel : retrieved chunks with paper metadata and scores
  Eval panel   : latency breakdown
  Comparison mode : LLM-only vs RAG vs RAG+Reranker side-by-side
"""

import sys, os
sys.path.insert(0, ".")

import streamlit as st
import time
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Scientific RAG – AIMS Sénégal",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Session state helpers
# ──────────────────────────────────────────────────────────────────────────────
def _init_state():
    defaults = dict(
        embedder=None, store=None, llm=None, reranker=None,
        papers_loaded=0, last_result=None, comparison=None,
    )
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()

# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Configuration")
    st.divider()

    # ── Corpus ──
    st.subheader("📚 Corpus")
    corpus_source = st.radio("Source", ["Load from disk", "Upload PDFs"], index=0)

    if corpus_source == "Upload PDFs":
        uploaded_files = st.file_uploader("Upload scientific PDFs", type="pdf", accept_multiple_files=True)
    else:
        papers_dir = st.text_input("Papers directory", value="data/papers")
        metadata_file = st.text_input("Metadata file", value="data/metadata.jsonl")

    chroma_dir = st.text_input("Chroma persist dir", value="data/chroma_scientific")
    chunking_strategy = st.selectbox("Chunking strategy", ["section_aware", "fixed_size"])
    chunk_size = st.slider("Chunk size (chars)", 300, 1000, 600, 50)

    if st.button("🔄 Build / Load Index", use_container_width=True):
        with st.spinner("Ingesting corpus and building index…"):
            try:
                from src.retrieval.embedder import Embedder
                from src.retrieval.vector_store import ScientificChromaStore
                from src.ingestion.scientific_ingestor import ingest_paper
                from src.ingestion.scientific_chunker import chunk_corpus
                import tempfile, shutil
                from pathlib import Path

                emb_key = st.session_state.get("_emb_key", "multilingual-e5-small")
                embedder = Embedder(emb_key)
                store = ScientificChromaStore(persist_dir=chroma_dir)

                # ── Mode Upload PDFs ──────────────────────────────────────
                if corpus_source == "Upload PDFs":
                    if not uploaded_files:
                        st.warning("⚠️ Uploade au moins un PDF d'abord.")
                    else:
                        # Save uploaded files to a temp dir and ingest
                        tmp_dir = Path(tempfile.mkdtemp())
                        papers = []
                        for uf in uploaded_files:
                            dest = tmp_dir / uf.name
                            dest.write_bytes(uf.read())
                            try:
                                paper = ingest_paper(str(dest))
                                # Use filename as fallback title if extraction fails
                                if not paper.title or len(paper.title) > 200:
                                    paper.title = uf.name.replace(".pdf", "")
                                paper.arxiv_id = uf.name.replace(".pdf", "")
                                papers.append(paper)
                            except Exception as e:
                                st.warning(f"Erreur sur {uf.name}: {e}")
                        shutil.rmtree(tmp_dir, ignore_errors=True)

                        if papers:
                            chunks = chunk_corpus(papers, strategy=chunking_strategy, chunk_size=chunk_size)
                            texts = [c.text for c in chunks]
                            embeddings = embedder.encode(texts)
                            store.index_chunks(chunks, embeddings)
                            st.session_state.embedder = embedder
                            st.session_state.store = store
                            st.session_state.papers_loaded = len(papers)
                            st.success(f"✅ Indexé {len(chunks)} chunks depuis {len(papers)} PDF(s)")

                # ── Mode Load from disk ───────────────────────────────────
                else:
                    if store.count() > 0:
                        st.session_state.embedder = embedder
                        st.session_state.store = store
                        st.session_state.papers_loaded = len(store.list_papers())
                        st.success(f"✅ Index existant chargé : {store.count()} chunks, {st.session_state.papers_loaded} papiers")
                    else:
                        from src.ingestion.scientific_ingestor import ingest_corpus
                        papers = ingest_corpus(
                            papers_dir=papers_dir,
                            metadata_file=metadata_file,
                        )
                        chunks = chunk_corpus(papers, strategy=chunking_strategy, chunk_size=chunk_size)
                        texts = [c.text for c in chunks]
                        embeddings = embedder.encode(texts)
                        store.index_chunks(chunks, embeddings)
                        st.session_state.embedder = embedder
                        st.session_state.store = store
                        st.session_state.papers_loaded = len(papers)
                        st.success(f"✅ Indexé {len(chunks)} chunks depuis {len(papers)} papiers")

            except Exception as e:
                import traceback
                st.error(f"Error: {e}")
                st.code(traceback.format_exc())

    if st.session_state.store:
        st.caption(f"📊 {st.session_state.store.count()} chunks | {st.session_state.papers_loaded} papers")

    st.divider()

    # ── Models ──
    st.subheader("🤖 Models")
    emb_model = st.selectbox(
        "Embedding model",
        ["multilingual-e5-small", "bge-small-en", "minilm-l6"],
        help="multilingual-e5-small: best for FR/EN/Wolof. bge-small-en: faster for English-only.",
    )
    st.session_state["_emb_key"] = emb_model

    llm_choice = st.selectbox(
        "LLM Backend",
        ["groq (llama-3.1-8b)", "Qwen/Qwen3-0.6B (HF)", "gemma4-e2b-it (LiteRT)", "claude-haiku (API)"],
    )

    if st.button("Load LLM", use_container_width=True):
        with st.spinner("Loading LLM…"):
            try:
                from src.generation.llm_backend import make_llm, ClaudeHaikuBackend, GroqBackend
                if "groq" in llm_choice.lower():
                    llm = GroqBackend()
                elif "claude" in llm_choice.lower():
                    llm = ClaudeHaikuBackend()
                elif "gemma" in llm_choice.lower():
                    llm = make_llm(model_path="data/gemma4-e2b-it.task", fallback_hf="Qwen/Qwen3-0.6B")
                else:
                    llm = make_llm(fallback_hf="Qwen/Qwen3-0.6B")
                st.session_state.llm = llm
                st.success("✅ LLM loaded")
            except Exception as e:
                st.error(f"LLM error: {e}")

    st.divider()

    # ── Retrieval ──
    st.subheader("🔍 Retrieval")
    top_k = st.slider("Top-k chunks", 1, 20, 5)
    use_reranker = st.checkbox("Enable Cross-Encoder Reranker", value=False,
                                help="BAAI/bge-reranker-v2-m3. Adds ~1–2s latency but improves quality.")
    reranker_k = st.slider("First-stage retrieval k (for reranker)", 5, 50, 20,
                            disabled=not use_reranker)

    if use_reranker and st.session_state.reranker is None:
        if st.button("Load Reranker", use_container_width=True):
            with st.spinner("Loading reranker…"):
                try:
                    from src.retrieval.reranker import CrossEncoderReranker
                    st.session_state.reranker = CrossEncoderReranker()
                    st.success("✅ Reranker loaded")
                except Exception as e:
                    st.error(f"Reranker error: {e}")
    elif not use_reranker:
        st.session_state.reranker = None

    st.divider()

    # ── Metadata filters ──
    st.subheader("🏷️ Filters (optional)")
    year_min = st.text_input("Min publication year", placeholder="e.g. 2022")
    section_filter = st.multiselect(
        "Restrict to sections",
        ["abstract", "introduction", "methodology", "experiments", "conclusion"],
    )

    st.divider()
    st.caption("RAG on Scientific Corpus • AIMS Sénégal GAAI")

# ──────────────────────────────────────────────────────────────────────────────
# Main area
# ──────────────────────────────────────────────────────────────────────────────
st.title("🔬 RAG on Scientific Corpus")
st.caption("Retrieval-Augmented Generation over NLP / LLM / RAG literature")

tabs = st.tabs(["💬 Q&A", "⚖️ Comparison Mode", "📊 Corpus Overview"])

# ──────────────────────────────────────────────────────────────────────────────
# Tab 1: Q&A
# ──────────────────────────────────────────────────────────────────────────────
with tabs[0]:
    question = st.text_area("Your question", height=80,
                             placeholder="e.g. How does RAG reduce hallucination in large language models?")

    col_run, col_mode = st.columns([3, 1])
    with col_mode:
        rag_mode = st.selectbox("Mode", ["RAG", "RAG + Reranker", "LLM Only"])
    with col_run:
        run_btn = st.button("🚀 Generate Answer", use_container_width=True, type="primary")

    if run_btn and question:
        embedder = st.session_state.embedder
        store = st.session_state.store
        llm = st.session_state.llm
        reranker = st.session_state.reranker

        if not llm:
            st.warning("⚠️ Please load an LLM in the sidebar first.")
        elif rag_mode != "LLM Only" and not store:
            st.warning("⚠️ Please build or load the index first.")
        else:
            with st.spinner("Thinking…"):
                try:
                    from src.generation.rag_pipeline import answer_with_rag, answer_without_rag

                    meta_filter = {}
                    if year_min:
                        meta_filter["year"] = {"$gte": year_min}
                    if section_filter:
                        meta_filter["section"] = {"$in": section_filter}

                    if rag_mode == "LLM Only":
                        t0 = time.time()
                        answer_text = answer_without_rag(question, llm)
                        result = {"answer": answer_text, "sources": [],
                                  "latency": {"total_s": round(time.time() - t0, 2)}}
                    else:
                        use_rer = (rag_mode == "RAG + Reranker") and reranker
                        result = answer_with_rag(
                            question, embedder, store, llm,
                            k=top_k, reranker=use_rer and reranker,
                            reranker_k=reranker_k,
                            metadata_filter=meta_filter or None,
                        )
                    st.session_state.last_result = result
                except Exception as e:
                    st.error(f"Pipeline error: {e}")
                    import traceback; st.code(traceback.format_exc())

    # Display result
    result = st.session_state.last_result
    if result:
        st.divider()
        st.subheader("📝 Answer")
        st.markdown(result["answer"])

        if result.get("sources"):
            st.divider()
            st.subheader("📚 Sources")
            for src in result["sources"]:
                with st.expander(f"[{src['rank']}] {src['title'][:70]} ({src['year']}) — score: {src['score']}"):
                    st.caption(f"**Authors:** {src['authors']}  |  **Section:** {src.get('section', '—')}")
                    st.markdown(f"> {src.get('chunk_preview', '')}")

        if result.get("latency"):
            st.divider()
            st.subheader("⏱️ Latency")
            lat = result["latency"]
            cols = st.columns(len(lat))
            for col, (k, v) in zip(cols, lat.items()):
                col.metric(k.replace("_", " ").title(), f"{v}s")

# ──────────────────────────────────────────────────────────────────────────────
# Tab 2: Comparison Mode
# ──────────────────────────────────────────────────────────────────────────────
with tabs[1]:
    st.subheader("⚖️ Compare: LLM Only vs RAG vs RAG + Reranker")
    cmp_question = st.text_area("Question for comparison", height=70,
                                 placeholder="Ask a question to compare all three conditions…", key="cmp_q")
    if st.button("▶️ Run Comparison", use_container_width=True):
        llm = st.session_state.llm
        store = st.session_state.store
        embedder = st.session_state.embedder
        reranker = st.session_state.reranker

        if not llm:
            st.warning("Load an LLM first.")
        elif not store:
            st.warning("Build the index first.")
        else:
            with st.spinner("Running 3 conditions…"):
                try:
                    from src.generation.rag_pipeline import run_comparison
                    cmp = run_comparison(cmp_question, embedder, store, llm,
                                        reranker=reranker, k=top_k)
                    st.session_state.comparison = cmp
                except Exception as e:
                    st.error(f"Error: {e}")

    cmp = st.session_state.comparison
    if cmp:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("#### 🤖 LLM Only")
            st.info(cmp.get("no_rag", "—")[:600])
        with c2:
            st.markdown("#### 🔍 RAG")
            rag_r = cmp.get("rag", {})
            st.success(rag_r.get("answer", "—")[:600])
            if rag_r.get("latency"):
                st.caption(f"Total: {rag_r['latency'].get('total_s', '?')}s")
        with c3:
            st.markdown("#### 🎯 RAG + Reranker")
            rr = cmp.get("rag_reranker")
            if rr:
                st.success(rr.get("answer", "—")[:600])
                if rr.get("latency"):
                    st.caption(f"Total: {rr['latency'].get('total_s', '?')}s")
            else:
                st.caption("Load a reranker and rerun.")

# ──────────────────────────────────────────────────────────────────────────────
# Tab 3: Corpus Overview
# ──────────────────────────────────────────────────────────────────────────────
with tabs[2]:
    st.subheader("📊 Indexed Corpus")
    store = st.session_state.store
    if store:
        papers = store.list_papers()
        st.metric("Total chunks", store.count())
        st.metric("Unique papers", len(papers))
        if papers:
            import pandas as pd
            df = pd.DataFrame(papers)
            st.dataframe(df, use_container_width=True)
    else:
        st.info("Build or load an index to see corpus stats.")