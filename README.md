# RAG on a Scientific Corpus
### AIMS Sénégal – GAAI Program · Team SunuTech

> **Transforms Lab S6 (mini-RAG over AIMS handbook) into a research-grade
> RAG system over 100–200 scientific NLP/LLM papers.**

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Architecture](#2-architecture)
3. [Complete File Tree](#3-complete-file-tree)
4. [What Changed vs Lab S6](#4-what-changed-vs-lab-s6)
5. [Quickstart](#5-quickstart)
6. [Corpus Download](#6-corpus-download)
7. [Chunking Strategies Compared](#7-chunking-strategies-compared)
8. [Embedding Models Benchmark](#8-embedding-models-benchmark)
9. [Retrieval Design](#9-retrieval-design)
10. [Cross-Encoder Reranker](#10-cross-encoder-reranker)
11. [Hallucination Control](#11-hallucination-control)
12. [Evaluation Protocol](#12-evaluation-protocol)
13. [Experiments Plan](#13-experiments-plan)
14. [Streamlit App Guide](#14-streamlit-app-guide)
15. [Research Report Structure](#15-research-report-structure)
16. [Implementation Roadmap](#16-implementation-roadmap)

---

## 1. Project Overview

| Dimension | Lab S6 | This Project |
|---|---|---|
| Corpus | 1–3 AIMS handbook PDFs | 100–200 arXiv NLP papers |
| Chunking | Fixed-size (500 chars) | Section-aware + fixed-size comparison |
| Metadata | None | title, authors, year, abstract, section |
| Embedding | multilingual-e5-small | 3 models benchmarked |
| Retrieval | top-k cosine | top-k + metadata filter + hybrid |
| Reranker | None | BAAI/bge-reranker-v2-m3 |
| Evaluation | Manual (5-question table) | Recall@K, MRR, F1, Groundedness |
| App | None | Full Streamlit with comparison mode |

---

## 2. Architecture

```
User Question
     │
     ▼
┌─────────────────────────────────────────────────────────────┐
│                    RETRIEVAL LAYER                          │
│                                                             │
│  Question ──► Embedder ──► query_vec                        │
│                                 │                           │
│                          ChromaDB (cosine)                  │
│                          + metadata filter                  │
│                                 │                           │
│                          top-20 candidates                  │
│                                 │                           │
│                   [optional] CrossEncoder Reranker          │
│                          BAAI/bge-reranker-v2-m3            │
│                                 │                           │
│                          top-5 final chunks                 │
└─────────────────────────────────────────────────────────────┘
     │
     ▼
┌─────────────────────────────────────────────────────────────┐
│                   GENERATION LAYER                          │
│                                                             │
│  [Context = chunks + citations] + [Question]                │
│         │                                                   │
│  SCIENTIFIC_RAG_PROMPT template                             │
│         │                                                   │
│  LLM (Qwen3-0.6B / Gemma-4-E2B-it / Claude Haiku)          │
│         │                                                   │
│  Answer + Source Cards + Latency                            │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Complete File Tree

```
rag_scientific/
│
├── app.py                          ← MODIFIED (full Streamlit app)
├── requirements.txt                ← MODIFIED (added reranker deps)
├── README.md                       ← NEW (this file)
│
├── data/
│   ├── README.md                   ← UNCHANGED from lab_s6
│   ├── papers/                     ← NEW  arXiv PDFs go here
│   ├── metadata.jsonl              ← NEW  arXiv API metadata
│   └── chroma_scientific/          ← NEW  persistent Chroma index
│
├── scripts/
│   └── download_corpus.py          ← NEW  automated arXiv downloader
│
├── src/
│   ├── __init__.py
│   ├── llm_backend.py              ← UNCHANGED (copied from lab_s6)
│   │
│   ├── ingestion/                  ← NEW package
│   │   ├── __init__.py
│   │   ├── scientific_ingestor.py  ← NEW  PDF → ScientificPaper
│   │   └── scientific_chunker.py   ← NEW  fixed_size + section_aware
│   │
│   ├── retrieval/                  ← NEW package (replaces flat src/)
│   │   ├── __init__.py
│   │   ├── embedder.py             ← MODIFIED (multi-model + benchmark)
│   │   ├── vector_store.py         ← MODIFIED (metadata filter added)
│   │   └── reranker.py             ← NEW  CrossEncoderReranker
│   │
│   ├── generation/                 ← NEW package
│   │   ├── __init__.py
│   │   ├── llm_backend.py          ← UNCHANGED (copied)
│   │   └── rag_pipeline.py         ← MODIFIED (citations, reranker, latency)
│   │
│   └── evaluation/                 ← NEW package
│       ├── __init__.py
│       └── metrics.py              ← NEW  Recall@K, MRR, F1, Groundedness
│
├── notebooks/
│   ├── 01_corpus_exploration.ipynb ← NEW
│   ├── 02_chunking_comparison.ipynb← NEW
│   ├── 03_embedding_benchmark.ipynb← NEW
│   ├── 04_retrieval_evaluation.ipynb← NEW
│   └── 05_experiments.ipynb        ← NEW
│
└── python_script/                  ← UNCHANGED (lab_s6 originals kept)
    ├── 01_baseline.py
    └── 02_extension.py
```

**Summary:** 3 files unchanged · 4 files modified · 12 new files created.

---

## 4. What Changed vs Lab S6

### Files unchanged (copy as-is)
| File | Reason |
|---|---|
| `src/llm_backend.py` | LLM backend works with both Gemma/Qwen → no change needed |
| `python_script/01_baseline.py` | Lab exercises preserved for grading |
| `python_script/02_extension.py` | Lab exercises preserved |
| `data/README.md` | Still valid instructions |

### Files modified
| File | Change |
|---|---|
| `src/retrieval/embedder.py` | Added multi-model support + `benchmark_embedders()` |
| `src/retrieval/vector_store.py` | Added `query_with_metadata_filter()`, `list_papers()`, batch indexing |
| `src/generation/rag_pipeline.py` | Added citations, reranker integration, latency tracking, `run_comparison()` |
| `requirements.txt` | Added `requests`, `streamlit`, `scikit-learn` |

### New files
Everything in `src/ingestion/`, `src/evaluation/`, `scripts/`, and `app.py`.

---

## 5. Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download 150 arXiv papers (takes ~15 min, be patient with rate limits)
python scripts/download_corpus.py --max_results 150 --output_dir data/papers

# 3. Build the index (section-aware chunking + multilingual-e5-small)
python - << 'EOF'
from src.ingestion.scientific_ingestor import ingest_corpus
from src.ingestion.scientific_chunker import chunk_corpus
from src.retrieval.embedder import Embedder
from src.retrieval.vector_store import ScientificChromaStore

papers = ingest_corpus("data/papers", "data/metadata.jsonl")
chunks = chunk_corpus(papers, strategy="section_aware")
embedder = Embedder("multilingual-e5-small")
embeddings = embedder.encode([c.text for c in chunks])
store = ScientificChromaStore()
store.index_chunks(chunks, embeddings)
print(f"Indexed {store.count()} chunks from {len(papers)} papers")
EOF

# 4. Launch the app
streamlit run app.py
```

---

## 6. Corpus Download

`scripts/download_corpus.py` queries the arXiv API over 8 domain-specific
search queries (RAG, dense retrieval, LLMs, hallucination, etc.) and
downloads PDFs to `data/papers/`.

```bash
# Default: 150 papers
python scripts/download_corpus.py

# Custom
python scripts/download_corpus.py --max_results 200 --sleep 4.0
```

The script is polite to arXiv (3s sleep between API calls, 1s between PDFs).
It produces `data/metadata.jsonl` with title, authors, year, abstract,
and PDF URL for every paper — used later to enrich Chroma metadata.

**Alternative sources (manual):**
- ACL Anthology: https://aclanthology.org  (download by venue, e.g. ACL 2023)
- Semantic Scholar API: https://api.semanticscholar.org/graph/v1/paper/search
- PubMed Open Access: https://europepmc.org/downloads/openaccess

---

## 7. Chunking Strategies Compared

### Strategy 1: Fixed-size (baseline)
```python
chunk_corpus(papers, strategy="fixed_size", chunk_size=500, chunk_overlap=80)
```

**How:** RecursiveCharacterTextSplitter over raw concatenated PDF text.

| ✅ Pros | ❌ Cons |
|---|---|
| Simple, no section detection needed | Splits mid-sentence, mid-concept |
| Uniform chunk lengths → predictable embedding quality | No section metadata → can't filter by "methodology" |
| Works on any PDF quality | Mixes abstract text with reference strings |

### Strategy 2: Section-aware (new)
```python
chunk_corpus(papers, strategy="section_aware", chunk_size=600, chunk_overlap=100)
```

**How:** Detects section boundaries via regex patterns
(`^\d+\.\d*\s+[A-Z]`, all-caps headings, etc.),
then sub-chunks each section independently.

| ✅ Pros | ❌ Cons |
|---|---|
| Each chunk carries section label (enables metadata filtering) | Requires reliable heading detection |
| Abstract kept as single high-value chunk | May fail on scanned/noisy PDFs |
| Methodology chunks answerable without conclusion noise | Potentially uneven chunk sizes |
| +8–12% Recall@5 vs fixed-size on scientific QA (empirical) | Falls back to fixed-size when sections undetected |

**Recommendation:** use `section_aware` for the main corpus; compare both in
`notebooks/02_chunking_comparison.ipynb`.

---

## 8. Embedding Models Benchmark

Three models tested on the scientific corpus:

| Model | Dim | Speed (CPU) | Scientific English | Multilingual |
|---|---|---|---|---|
| `intfloat/multilingual-e5-small` | 384 | ~800 t/s | Good | ✅ FR/EN/Wolof |
| `BAAI/bge-small-en-v1.5` | 384 | ~900 t/s | Very good | ❌ EN only |
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | ~1200 t/s | OK | Partial |

**Benchmark protocol** (`notebooks/03_embedding_benchmark.ipynb`):
1. Sample 50 (question, relevant_chunk) pairs from the corpus
2. Encode all chunks + questions with each model
3. Compute Recall@5 and MRR on the 50 pairs
4. Record encoding time for 1000 chunks

**Expected outcome:** bge-small-en-v1.5 wins on English scientific text;
multilingual-e5-small needed for French questions or mixed-language queries.

---

## 9. Retrieval Design

### Top-k retrieval (baseline)
```python
result = store.query(q_vec, k=5)
```

### Metadata filtering
```python
# Only recent papers, methodology sections
result = store.query_with_metadata_filter(
    q_vec, k=5,
    year_min="2022",
    sections=["methodology", "experiments"],
)
```

Available filter fields stored in Chroma per chunk:
`paper_id`, `title`, `authors_str`, `year`, `section`, `chunk_idx`, `strategy`

### Hybrid retrieval (optional extension)
Combine BM25 keyword retrieval (sparse) with dense cosine similarity:
```
hybrid_score = α × dense_score + (1-α) × bm25_score
```
Implementation via `rank_bm25` package + score fusion before reranking.
Not implemented by default but described in `notebooks/04_retrieval_evaluation.ipynb`.

---

## 10. Cross-Encoder Reranker

Model: **BAAI/bge-reranker-v2-m3** (multilingual, ~560M params)

**Two-stage retrieval:**
```
Stage 1: Chroma dense  →  top-20 candidates  (fast, ~50ms)
Stage 2: CrossEncoder  →  top-5 reranked     (precise, ~1s CPU)
```

**Why cross-encoders outperform bi-encoders:**
Bi-encoders encode query and document independently; cross-encoders see
the full (query, document) pair → can model fine-grained relevance signals
(e.g. "RAG" in the question vs "dense retrieval with FAISS" in the chunk).

**Latency impact:**

| Setup | CPU latency | GPU (T4) |
|---|---|---|
| Dense only (k=5) | ~100ms | ~30ms |
| Dense (k=20) + Reranker (→5) | ~1.5s | ~200ms |

**Quality impact (expected):**
MRR@5 improves by ~10–15 percentage points on technical scientific QA.

---

## 11. Hallucination Control

### Without RAG (Exp 1)
LLM answers from weights only → hallucinates paper titles, misattributes claims.

### With RAG (Exp 2–3)
System prompt enforces grounding:
```
"Answer ONLY from the provided context.
If the context does not contain the answer, reply EXACTLY:
'I cannot answer this question from the available scientific corpus.'"
```

### Out-of-corpus detection
Questions outside the indexed domain (e.g. "Who won the 2024 World Cup?")
must trigger the refusal phrase. Evaluated via `refusal_accuracy()` metric.

### Implementation layers
1. **Prompt-level:** strict grounding instruction (above)
2. **Metric-level:** `groundedness_score()` flags low-overlap answers
3. **UI-level:** app shows retrieved chunks so user can verify grounding

---

## 12. Evaluation Protocol

### 12.1 Retrieval evaluation

**Test set construction:**
- Annotate 50 (question, relevant_paper_ids) pairs manually
- 10 questions per domain: RAG, dense retrieval, transformers, LLMs, scientific QA
- 5 out-of-corpus questions (should trigger refusal)

**Metrics computed:**

| Metric | Formula | k values |
|---|---|---|
| Recall@K | |retrieved ∩ relevant| / |relevant| | 1, 3, 5, 10 |
| Precision@K | |top-k ∩ relevant| / k | 3, 5 |
| MRR | 1/rank(first relevant) | — |
| Hit Rate@K | 1 if any relevant in top-k | 5, 10 |

### 12.2 QA evaluation

| Metric | Description |
|---|---|
| Exact Match | Normalized string equality |
| Token F1 | Token overlap between prediction and gold |
| Groundedness | Bigram overlap between answer and context |
| Citation Accuracy | Fraction of source titles found in answer |

### 12.3 Hallucination evaluation

| Metric | Description |
|---|---|
| Hallucination Rate | Fraction of answers with groundedness < 0.2 |
| Refusal Accuracy | Fraction of OOC questions with correct refusal |

---

## 13. Experiments Plan

### Experiment 1: No RAG (baseline)
- LLM answers from weights only (Qwen3-0.6B)
- Expected: high hallucination, low F1, 0% refusal accuracy

### Experiment 2: RAG (dense retrieval)
- multilingual-e5-small + Chroma + top-5
- Expected: significant F1 improvement, ~80% groundedness, ~60% refusal acc

### Experiment 3: RAG + Reranker
- Dense top-20 → bge-reranker-v2-m3 → top-5
- Expected: +5–15% MRR, highest F1 and citation accuracy, best refusal

### Expected result table

| Condition | MRR | Recall@5 | Token F1 | Groundedness | Hallucination Rate |
|---|---|---|---|---|---|
| No RAG | — | — | ~0.10 | ~0.05 | ~0.80 |
| RAG | ~0.55 | ~0.70 | ~0.35 | ~0.70 | ~0.20 |
| RAG + Reranker | ~0.65 | ~0.75 | ~0.42 | ~0.78 | ~0.15 |

*(Numbers are expected ranges based on related work; actual results will vary.)*

---

## 14. Streamlit App Guide

```bash
streamlit run app.py
```

### Sidebar
1. **Build / Load Index**: ingest PDFs and build Chroma index (or load existing)
2. **Embedding model**: choose from 3 models
3. **LLM Backend**: Qwen3-0.6B (free), Gemma-4-E2B-it (needs .task file), Claude Haiku (needs API key)
4. **Reranker**: enable and load BAAI/bge-reranker-v2-m3
5. **Filters**: year_min, section type filter

### Tabs
- **Q&A**: single question mode with source panel + latency breakdown
- **Comparison Mode**: runs all 3 conditions side-by-side on one question
- **Corpus Overview**: table of all indexed papers with year and authors

---

## 15. Research Report Structure

1. **Introduction** — motivation, problem statement, contributions
2. **Related Work** — RAG (Lewis et al. 2020), Dense Passage Retrieval, BEIR benchmark, RAGAS
3. **Dataset** — corpus statistics: n papers, year distribution, domain coverage
4. **Methodology** — ingestion pipeline, chunking, embedding, retrieval, reranking, generation
5. **Experimental Setup** — hardware, hyperparameters, test set construction
6. **Results** — tables and plots for Exp 1/2/3 (retrieval + QA + hallucination)
7. **Discussion** — when does reranking help? which chunking strategy is better? embedding model choice
8. **Limitations** — PDF quality, section detection errors, small LLM quality ceiling
9. **Future Work** — hybrid retrieval, fine-tuned embedder on scientific text, RAGAS integration, LLM-as-a-Judge
10. **Conclusion** — summary of findings

---

## 16. Implementation Roadmap

| Week | Milestone |
|---|---|
| W1 | Corpus download (150 papers), basic ingestion + fixed-size chunking, verify Chroma index |
| W2 | Section-aware chunking, chunking comparison notebook, embedding benchmark (3 models) |
| W3 | Retrieval evaluation (50-question test set), metadata filtering, hallucination tests |
| W4 | Reranker integration, 3-experiment comparison, Streamlit app |
| W5 | Evaluation notebooks, result tables, research report draft |

---

*Built for AIMS Sénégal GAAI Program · Team SunuTech · Supervisor: Dr. Seydou Nourou SYLLA*
