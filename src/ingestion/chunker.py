"""Scientific paper chunking strategies.

Two strategies compared:
1. Fixed-size chunking (baseline, from lab_s6)
2. Section-aware chunking (new, preserves semantic units)

Each chunk carries rich metadata for Chroma storage.
"""

from typing import List, Dict, Optional
from dataclasses import dataclass, asdict


@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""
    text: str
    chunk_id: str
    doc_id: str               # arxiv_id
    title: str                # paper title
    authors: str              # comma-joined author list
    year: str
    section_title: str
    section_type: str         # abstract/introduction/methodology/results/conclusion/other
    chunk_index: int          # position within the section
    strategy: str             # "fixed" or "section_aware"

    def to_dict(self) -> Dict:
        d = asdict(self)
        d.pop("text")  # stored separately in Chroma documents field
        return d


# ---------------------------------------------------------------------------
# Strategy 1: Fixed-size (preserved from lab_s6 for compatibility)
# ---------------------------------------------------------------------------

def chunk_fixed(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> List[str]:
    """Recursive character splitter — identical to lab_s6 chunk_text."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


# ---------------------------------------------------------------------------
# Strategy 2: Section-aware chunking (new)
# ---------------------------------------------------------------------------

def _split_section(
    text: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> List[str]:
    """Split a single section body into overlapping chunks."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text) if len(text) > chunk_size else [text]


def chunk_by_section(
    doc: Dict,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    include_sections: List[str] = None,
) -> List[Chunk]:
    """
    Section-aware chunking. Each section body is split with overlap.

    Args:
        doc: parsed metadata dict from parser.py (has 'sections', 'title', etc.)
        chunk_size: max chars per chunk within a section
        chunk_overlap: overlap between consecutive chunks
        include_sections: if set, only process these section types
                          e.g. ["abstract","introduction","methodology","results","conclusion"]

    Returns: list of Chunk objects
    """
    doc_id = doc.get("arxiv_id", doc.get("pdf_path", "unknown"))
    title = doc.get("title", "")
    authors = ", ".join(doc.get("authors", [])[:5])
    year = doc.get("year", "")
    sections = doc.get("sections", [])

    # Always include abstract as a special first chunk (not split)
    chunks: List[Chunk] = []
    abstract = doc.get("abstract", "")
    if abstract:
        chunks.append(Chunk(
            text=f"[Abstract] {title}\n\n{abstract}",
            chunk_id=f"{doc_id}_abstract_0",
            doc_id=doc_id,
            title=title,
            authors=authors,
            year=year,
            section_title="Abstract",
            section_type="abstract",
            chunk_index=0,
            strategy="section_aware",
        ))

    for section in sections:
        sec_type = section.get("type", "other")
        if include_sections and sec_type not in include_sections:
            continue
        if sec_type in ("references",):
            continue  # skip references section

        sec_title = section.get("title", "")
        body = section.get("body", "").strip()
        if not body or len(body) < 50:
            continue

        sub_chunks = _split_section(body, chunk_size, chunk_overlap)
        for idx, text in enumerate(sub_chunks):
            if len(text.strip()) < 30:
                continue
            chunks.append(Chunk(
                text=f"[{sec_type.capitalize()}] {sec_title}\n\n{text}",
                chunk_id=f"{doc_id}_{sec_type}_{idx}",
                doc_id=doc_id,
                title=title,
                authors=authors,
                year=year,
                section_title=sec_title,
                section_type=sec_type,
                chunk_index=idx,
                strategy="section_aware",
            ))

    return chunks


# ---------------------------------------------------------------------------
# Main ScientificChunker class (unified API)
# ---------------------------------------------------------------------------

class ScientificChunker:
    """
    Unified chunker for the RAG pipeline.

    strategy="fixed"  → lab_s6-compatible fixed-size chunks (plain strings)
    strategy="section_aware" → section-level chunks with metadata (Chunk objects)
    """

    def __init__(
        self,
        strategy: str = "section_aware",
        chunk_size: int = 600,
        chunk_overlap: int = 100,
    ):
        assert strategy in ("fixed", "section_aware"), \
            f"Unknown strategy: {strategy}. Choose 'fixed' or 'section_aware'."
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: Dict) -> List[Chunk]:
        """Chunk one parsed document. Always returns List[Chunk]."""
        if self.strategy == "fixed":
            full_text = doc.get("full_text", "")
            raw = chunk_fixed(full_text, self.chunk_size, self.chunk_overlap)
            doc_id = doc.get("arxiv_id", "unknown")
            return [
                Chunk(
                    text=t,
                    chunk_id=f"{doc_id}_fixed_{i}",
                    doc_id=doc_id,
                    title=doc.get("title", ""),
                    authors=", ".join(doc.get("authors", [])[:5]),
                    year=doc.get("year", ""),
                    section_title="",
                    section_type="other",
                    chunk_index=i,
                    strategy="fixed",
                )
                for i, t in enumerate(raw)
            ]
        else:
            return chunk_by_section(doc, self.chunk_size, self.chunk_overlap)

    def chunk_corpus(self, docs: List[Dict]) -> List[Chunk]:
        """Chunk an entire corpus. Returns flat list of Chunk objects."""
        all_chunks = []
        for i, doc in enumerate(docs):
            chunks = self.chunk_document(doc)
            all_chunks.extend(chunks)
            if (i + 1) % 10 == 0:
                print(f"  Chunked {i+1}/{len(docs)} papers, {len(all_chunks)} chunks so far")
        print(f"Total: {len(all_chunks)} chunks from {len(docs)} papers")
        return all_chunks


# ---------------------------------------------------------------------------
# Comparison helper (for notebooks)
# ---------------------------------------------------------------------------

def compare_chunking_strategies(doc: Dict) -> Dict:
    """
    Run both strategies on one document and return comparison stats.
    Useful for the analysis notebook.
    """
    fixed_chunker = ScientificChunker(strategy="fixed", chunk_size=500, chunk_overlap=80)
    section_chunker = ScientificChunker(strategy="section_aware", chunk_size=600, chunk_overlap=100)

    fixed_chunks = fixed_chunker.chunk_document(doc)
    section_chunks = section_chunker.chunk_document(doc)

    fixed_lengths = [len(c.text) for c in fixed_chunks]
    section_lengths = [len(c.text) for c in section_chunks]

    return {
        "title": doc.get("title", ""),
        "fixed": {
            "num_chunks": len(fixed_chunks),
            "avg_len": sum(fixed_lengths) / max(len(fixed_lengths), 1),
            "min_len": min(fixed_lengths) if fixed_lengths else 0,
            "max_len": max(fixed_lengths) if fixed_lengths else 0,
        },
        "section_aware": {
            "num_chunks": len(section_chunks),
            "avg_len": sum(section_lengths) / max(len(section_lengths), 1),
            "min_len": min(section_lengths) if section_lengths else 0,
            "max_len": max(section_lengths) if section_lengths else 0,
            "section_types": list({c.section_type for c in section_chunks}),
        },
    }
