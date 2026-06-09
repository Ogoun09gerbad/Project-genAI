"""
src/ingestion/scientific_ingestor.py
-------------------------------------
Ingestion pipeline for scientific PDFs.
Extracts structured metadata: title, authors, year, abstract,
section titles, and references from arXiv-style papers.
"""

import re
import json
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field, asdict


@dataclass
class ScientificPaper:
    """Structured representation of an extracted scientific paper."""
    arxiv_id: str = ""
    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: str = ""
    abstract: str = ""
    sections: dict[str, str] = field(default_factory=dict)   # section_title -> text
    references: list[str] = field(default_factory=list)
    full_text: str = ""
    local_path: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Section header detection
# ---------------------------------------------------------------------------

SECTION_PATTERNS = [
    # numbered: "1 Introduction", "2.1 Related Work"
    re.compile(r"^(\d+(?:\.\d+)*)\s+([A-Z][^\n]{3,60})$", re.MULTILINE),
    # all-caps: "INTRODUCTION", "RELATED WORK"
    re.compile(r"^([A-Z][A-Z\s]{4,40})$", re.MULTILINE),
    # Title-case with colon: "Introduction:"
    re.compile(r"^([A-Z][a-zA-Z\s]{4,40}):?\s*$", re.MULTILINE),
]

KNOWN_SECTIONS = {
    "abstract": ["abstract"],
    "introduction": ["introduction", "1 introduction", "i. introduction"],
    "related_work": ["related work", "background", "prior work", "literature review"],
    "methodology": ["method", "methodology", "approach", "model", "system", "architecture", "proposed"],
    "experiments": ["experiment", "evaluation", "results", "dataset", "setup", "implementation"],
    "conclusion": ["conclusion", "summary", "future work", "discussion"],
    "references": ["references", "bibliography"],
}


def _normalize_section_key(title: str) -> str:
    t = title.strip().lower()
    for key, variants in KNOWN_SECTIONS.items():
        for v in variants:
            if v in t:
                return key
    return "other_" + re.sub(r"\W+", "_", t)[:30]


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from PDF using pypdf."""
    from pypdf import PdfReader
    reader = PdfReader(pdf_path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return "\n".join(pages)


def extract_abstract(text: str) -> str:
    """Heuristic abstract extraction."""
    # Try explicit "Abstract" header
    m = re.search(r"\bAbstract\b[\s\n]+(.{100,2000}?)(?=\n\n|\n[A-Z1-9])", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip().replace("\n", " ")
    # Fallback: first 800 chars after stripping title area
    lines = text.split("\n")
    body_start = next((i for i, l in enumerate(lines) if len(l.strip()) > 60), 0)
    return " ".join(lines[body_start:body_start+15]).strip()[:800]


def extract_sections(text: str) -> dict[str, str]:
    """Split paper into named sections."""
    # Find all potential section boundaries
    boundaries: list[tuple[int, str]] = []
    for pattern in SECTION_PATTERNS:
        for m in pattern.finditer(text):
            header = m.group(0).strip()
            if 3 < len(header) < 80:
                boundaries.append((m.start(), header))

    # Sort by position and deduplicate nearby matches
    boundaries.sort(key=lambda x: x[0])
    filtered: list[tuple[int, str]] = []
    last_pos = -200
    for pos, hdr in boundaries:
        if pos - last_pos > 100:
            filtered.append((pos, hdr))
            last_pos = pos

    sections: dict[str, str] = {}
    for i, (pos, hdr) in enumerate(filtered):
        end = filtered[i + 1][0] if i + 1 < len(filtered) else len(text)
        section_text = text[pos:end].strip()
        key = _normalize_section_key(hdr)
        # Merge duplicate section types (keep first)
        if key not in sections:
            sections[key] = section_text
        else:
            sections[key] += "\n\n" + section_text

    return sections


def extract_references(text: str) -> list[str]:
    """Extract reference strings from the References section."""
    ref_match = re.search(
        r"\b(?:References|Bibliography)\b[\s\n]+(.*?)(?:\Z)",
        text, re.DOTALL | re.IGNORECASE,
    )
    if not ref_match:
        return []
    ref_block = ref_match.group(1)
    # Split by numbered refs [1] or [Author, Year]
    refs = re.split(r"\n(?=\[\d+\]|\[\w[\w\s]+,\s*\d{4}\])", ref_block)
    return [r.strip().replace("\n", " ") for r in refs if len(r.strip()) > 20][:80]


def extract_title_from_text(text: str) -> str:
    """Best-effort title extraction from first lines."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    # Likely title: first line with 10–150 chars, mostly alphabetic
    for line in lines[:10]:
        if 10 < len(line) < 150 and sum(c.isalpha() or c.isspace() for c in line) / len(line) > 0.7:
            return line
    return lines[0] if lines else ""


def ingest_paper(
    pdf_path: str,
    metadata_override: Optional[dict] = None,
) -> ScientificPaper:
    """
    Full ingestion of one scientific PDF.

    Parameters
    ----------
    pdf_path : str
        Path to the PDF file.
    metadata_override : dict, optional
        Pre-computed metadata from arXiv API (title, authors, year, abstract, arxiv_id).
        If provided, replaces text-extracted equivalents.
    """
    text = extract_text_from_pdf(pdf_path)
    meta = metadata_override or {}

    paper = ScientificPaper(
        arxiv_id=meta.get("arxiv_id", Path(pdf_path).stem),
        title=meta.get("title") or extract_title_from_text(text),
        authors=meta.get("authors", []),
        year=meta.get("year", ""),
        abstract=meta.get("abstract") or extract_abstract(text),
        sections=extract_sections(text),
        references=extract_references(text),
        full_text=text,
        local_path=str(pdf_path),
    )
    return paper


def load_metadata_jsonl(path: str) -> dict[str, dict]:
    """Load arXiv metadata index from download_corpus.py output."""
    meta_by_id: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            if obj.get("arxiv_id"):
                safe_id = obj["arxiv_id"].replace("/", "_").replace(".", "_")
                meta_by_id[safe_id] = obj
    return meta_by_id


def ingest_corpus(
    papers_dir: str = "data/papers",
    metadata_file: str = "data/metadata.jsonl",
    max_papers: Optional[int] = None,
) -> list[ScientificPaper]:
    """
    Ingest all PDFs in papers_dir, enriched with API metadata when available.

    Returns list of ScientificPaper objects.
    """
    papers_path = Path(papers_dir)
    pdf_files = sorted(papers_path.glob("*.pdf"))
    if max_papers:
        pdf_files = pdf_files[:max_papers]

    # Load pre-downloaded metadata index
    meta_index: dict[str, dict] = {}
    if Path(metadata_file).exists():
        meta_index = load_metadata_jsonl(metadata_file)

    papers: list[ScientificPaper] = []
    for i, pdf_path in enumerate(pdf_files):
        stem = pdf_path.stem
        meta_override = meta_index.get(stem)
        print(f"  [{i+1}/{len(pdf_files)}] Ingesting {stem[:50]}...")
        try:
            paper = ingest_paper(str(pdf_path), metadata_override=meta_override)
            papers.append(paper)
        except Exception as e:
            print(f"    ✗ Error: {e}")

    print(f"\n✅ Ingested {len(papers)} papers.")
    return papers
