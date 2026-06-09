"""Scientific paper ingestion: download, parse, chunk."""
from .downloader import download_arxiv_papers
from .parser import parse_pdf, extract_metadata
from .chunker import chunk_fixed, chunk_by_section, ScientificChunker
