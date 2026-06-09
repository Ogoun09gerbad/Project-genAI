"""
src/ingestion/scientific_chunker.py
-------------------------------------
Two chunking strategies compared side-by-side:
  1. fixed_size   – original lab approach (RecursiveCharacterTextSplitter)
  2. section_aware – splits by detected paper sections, then sub-chunks each

Each chunk carries a metadata dict so the vector store can filter by
section type, paper id, authors, year, etc.
"""

from typing import Literal
from dataclasses import dataclass

from src.ingestion.scientific_ingestor import ScientificPaper


@dataclass
class Chunk:
    text: str
    metadata: dict   # paper_id, title, authors_str, year, section, chunk_idx


# ---------------------------------------------------------------------------
# Strategy 1: Fixed-size chunking (baseline, identical to lab_s6)
# ---------------------------------------------------------------------------

def fixed_size_chunks(
    paper: ScientificPaper,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Chunk]:
    """
    Classic RecursiveCharacterTextSplitter over full_text.
    Pros:  simple, uniform lengths, no section detection needed.
    Cons:  splits mid-sentence, loses section context, mixes abstract
           with methodology text.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    texts = splitter.split_text(paper.full_text)
    return [
        Chunk(
            text=t,
            metadata={
                "paper_id": paper.arxiv_id,
                "title": paper.title,
                "authors_str": ", ".join(paper.authors[:3]),
                "year": paper.year,
                "section": "unknown",
                "chunk_idx": i,
                "strategy": "fixed_size",
            },
        )
        for i, t in enumerate(texts)
    ]


# ---------------------------------------------------------------------------
# Strategy 2: Section-aware chunking (new, research-grade)
# ---------------------------------------------------------------------------

SECTION_PRIORITY = [
    "abstract",
    "introduction",
    "related_work",
    "methodology",
    "experiments",
    "conclusion",
]


def section_aware_chunks(
    paper: ScientificPaper,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    include_abstract_as_single: bool = True,
) -> list[Chunk]:
    """
    Section-aware chunking for scientific papers.

    Advantages over fixed-size:
    - Each chunk knows which section it belongs to (enables metadata filtering).
    - Abstract is kept as a single high-quality chunk (dense summary).
    - Methodology / Results are sub-chunked independently → no leakage.
    - Retrieval can be boosted by section type (e.g. prefer 'methodology'
      chunks for 'how does X work?' questions).

    Disadvantages:
    - Requires reliable section detection (can fail on noisy PDFs).
    - May produce uneven chunk sizes.
    - Papers without clear headings fall back to fixed-size.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks: list[Chunk] = []
    idx = 0

    base_meta = {
        "paper_id": paper.arxiv_id,
        "title": paper.title,
        "authors_str": ", ".join(paper.authors[:3]),
        "year": paper.year,
        "strategy": "section_aware",
    }

    # If no sections detected, fall back to fixed-size
    if not paper.sections:
        return fixed_size_chunks(paper, chunk_size, chunk_overlap)

    # Always include abstract as a single privileged chunk
    if paper.abstract and include_abstract_as_single:
        chunks.append(Chunk(
            text=f"Abstract: {paper.abstract}",
            metadata={**base_meta, "section": "abstract", "chunk_idx": idx},
        ))
        idx += 1

    # Process each detected section
    processed_keys = {"references"}  # skip raw references section
    for section_key, section_text in paper.sections.items():
        if section_key in processed_keys:
            continue
        if not section_text.strip():
            continue

        # Skip if this is just the abstract header line
        if section_key == "abstract" and include_abstract_as_single:
            continue

        sub_texts = splitter.split_text(section_text)
        for sub in sub_texts:
            if len(sub.strip()) < 50:
                continue
            chunks.append(Chunk(
                text=sub,
                metadata={**base_meta, "section": section_key, "chunk_idx": idx},
            ))
            idx += 1

    return chunks


# ---------------------------------------------------------------------------
# Corpus-level chunking
# ---------------------------------------------------------------------------

def chunk_corpus(
    papers: list[ScientificPaper],
    strategy: Literal["fixed_size", "section_aware"] = "section_aware",
    chunk_size: int = 600,
    chunk_overlap: int = 100,
) -> list[Chunk]:
    """
    Chunk a full list of ScientificPaper objects.

    Returns flat list of Chunk objects ready for embedding.
    """
    fn = section_aware_chunks if strategy == "section_aware" else fixed_size_chunks
    all_chunks: list[Chunk] = []
    for paper in papers:
        try:
            c = fn(paper, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            all_chunks.extend(c)
        except Exception as e:
            print(f"  Chunking error for {paper.arxiv_id}: {e}")
    print(f"✅ {len(all_chunks)} chunks from {len(papers)} papers (strategy={strategy})")
    return all_chunks


def compare_strategies(paper: ScientificPaper) -> dict:
    """
    Run both strategies on one paper and return comparison stats.
    Useful for the analysis notebook.
    """
    fixed = fixed_size_chunks(paper)
    aware = section_aware_chunks(paper)
    sections_found = list({c.metadata["section"] for c in aware})
    return {
        "paper_id": paper.arxiv_id,
        "title": paper.title[:60],
        "fixed_size_n_chunks": len(fixed),
        "section_aware_n_chunks": len(aware),
        "sections_detected": sections_found,
        "fixed_avg_len": sum(len(c.text) for c in fixed) / max(len(fixed), 1),
        "aware_avg_len": sum(len(c.text) for c in aware) / max(len(aware), 1),
    }
