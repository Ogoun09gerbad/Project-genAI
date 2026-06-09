"""Automatic download of scientific papers from arXiv.

Usage:
    python -m src.ingestion.downloader --query "RAG retrieval augmented generation" --max 50

Papers are saved to data/papers/ as PDFs.
Metadata is saved to data/metadata.jsonl.
"""

import argparse
import json
import time
from pathlib import Path
from typing import List, Dict


# ---------------------------------------------------------------------------
# arXiv fetcher (no API key required)
# ---------------------------------------------------------------------------

ARXIV_QUERIES = [
    "retrieval augmented generation LLM",
    "large language model transformer NLP",
    "dense retrieval passage retrieval",
    "question answering reading comprehension",
    "text embeddings semantic search",
]

SEARCH_URL = "https://export.arxiv.org/api/query"


def search_arxiv(query: str, max_results: int = 50, start: int = 0) -> List[Dict]:
    """Search arXiv and return list of paper metadata dicts."""
    import urllib.request
    import urllib.parse
    import xml.etree.ElementTree as ET

    params = urllib.parse.urlencode({
        "search_query": f"all:{query}",
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    })
    url = f"{SEARCH_URL}?{params}"

    with urllib.request.urlopen(url, timeout=30) as resp:
        xml_data = resp.read()

    root = ET.fromstring(xml_data)
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    papers = []
    for entry in root.findall("atom:entry", ns):
        arxiv_id_raw = entry.find("atom:id", ns).text.strip()
        arxiv_id = arxiv_id_raw.split("/abs/")[-1].replace("/", "_")
        title = entry.find("atom:title", ns).text.strip().replace("\n", " ")
        abstract = entry.find("atom:summary", ns).text.strip().replace("\n", " ")
        published = entry.find("atom:published", ns).text[:10]
        authors = [
            a.find("atom:name", ns).text
            for a in entry.findall("atom:author", ns)
        ]
        pdf_url = next(
            (l.get("href") for l in entry.findall("atom:link", ns)
             if l.get("type") == "application/pdf"),
            arxiv_id_raw.replace("/abs/", "/pdf/") + ".pdf"
        )
        papers.append({
            "arxiv_id": arxiv_id,
            "title": title,
            "authors": authors,
            "year": published[:4],
            "published": published,
            "abstract": abstract,
            "pdf_url": pdf_url,
            "source": "arxiv",
        })
    return papers


def download_paper(paper: Dict, out_dir: Path, delay: float = 1.5) -> Path | None:
    """Download a single PDF. Returns path on success, None on failure."""
    import urllib.request

    pdf_path = out_dir / f"{paper['arxiv_id']}.pdf"
    if pdf_path.exists():
        return pdf_path

    try:
        url = paper["pdf_url"]
        if not url.endswith(".pdf"):
            url += ".pdf"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            pdf_path.write_bytes(resp.read())
        time.sleep(delay)
        return pdf_path
    except Exception as e:
        print(f"  [warn] failed to download {paper['arxiv_id']}: {e}")
        return None


def download_arxiv_papers(
    queries: List[str] = None,
    max_per_query: int = 30,
    out_dir: str = "data/papers",
    metadata_file: str = "data/metadata.jsonl",
    delay: float = 1.5,
) -> List[Dict]:
    """
    Main entry point: search arXiv for each query, download PDFs.
    Returns list of metadata dicts for successfully downloaded papers.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    meta_path = Path(metadata_file)

    if queries is None:
        queries = ARXIV_QUERIES

    # Load existing metadata to avoid re-downloading
    existing_ids = set()
    downloaded: List[Dict] = []
    if meta_path.exists():
        with meta_path.open() as f:
            for line in f:
                rec = json.loads(line)
                existing_ids.add(rec["arxiv_id"])
                downloaded.append(rec)

    print(f"Already have {len(existing_ids)} papers. Searching for more...")

    seen_in_session = set()
    with meta_path.open("a") as meta_f:
        for query in queries:
            print(f"\nSearching: '{query}'")
            try:
                papers = search_arxiv(query, max_results=max_per_query)
            except Exception as e:
                print(f"  [error] search failed: {e}")
                continue

            for p in papers:
                aid = p["arxiv_id"]
                if aid in existing_ids or aid in seen_in_session:
                    continue
                seen_in_session.add(aid)

                print(f"  Downloading: {p['title'][:60]}...")
                pdf_path = download_paper(p, out_path, delay=delay)
                if pdf_path:
                    p["pdf_path"] = str(pdf_path)
                    meta_f.write(json.dumps(p, ensure_ascii=False) + "\n")
                    meta_f.flush()
                    downloaded.append(p)
                    existing_ids.add(aid)

    print(f"\nDone. Total papers in corpus: {len(downloaded)}")
    return downloaded


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download arXiv papers for RAG corpus")
    parser.add_argument("--query", nargs="+", default=None,
                        help="Search queries (defaults to built-in NLP/RAG queries)")
    parser.add_argument("--max", type=int, default=30,
                        help="Max results per query (default 30)")
    parser.add_argument("--out-dir", default="data/papers",
                        help="Output directory for PDFs")
    parser.add_argument("--delay", type=float, default=1.5,
                        help="Delay between downloads in seconds (be polite!)")
    args = parser.parse_args()

    download_arxiv_papers(
        queries=args.query,
        max_per_query=args.max,
        out_dir=args.out_dir,
        delay=args.delay,
    )
