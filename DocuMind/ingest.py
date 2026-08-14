"""
ingest.py
Handles parsing of mixed-format documents (PDF, DOCX, TXT) and splitting
them into overlapping text chunks with metadata, ready for indexing by
search_engine.py.
"""

import os
import re
from dataclasses import dataclass, field

import pypdf
from docx import Document as DocxDocument


@dataclass
class Chunk:
    text: str
    doc_name: str
    doc_type: str
    chunk_id: int
    location: str  # e.g. "page 3" or "paragraph 12"


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_pdf(path: str):
    """Yields (text, location) pairs, one per page."""
    reader = pypdf.PdfReader(path)
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            yield _clean(text), f"page {i + 1}"


def extract_docx(path: str):
    """Yields (text, location) pairs, grouping paragraphs into blocks of ~10."""
    doc = DocxDocument(path)
    paras = [p.text for p in doc.paragraphs if p.text.strip()]
    block_size = 10
    for i in range(0, len(paras), block_size):
        block = paras[i : i + block_size]
        text = _clean(" ".join(block))
        if text:
            yield text, f"paragraphs {i + 1}-{i + len(block)}"


def extract_txt(path: str):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    paragraphs = [p for p in content.split("\n\n") if p.strip()]
    for i, p in enumerate(paragraphs):
        yield _clean(p), f"section {i + 1}"


EXTRACTORS = {".pdf": extract_pdf, ".docx": extract_docx, ".txt": extract_txt}


def chunk_text(text: str, max_words: int = 150, overlap: int = 30):
    """Splits a block of text into overlapping word-window chunks."""
    words = text.split()
    if len(words) <= max_words:
        yield text
        return
    step = max_words - overlap
    for start in range(0, len(words), step):
        window = words[start : start + max_words]
        if not window:
            continue
        yield " ".join(window)
        if start + max_words >= len(words):
            break


def ingest_file(path: str) -> list[Chunk]:
    """Parses a single file into a list of Chunk objects."""
    ext = os.path.splitext(path)[1].lower()
    extractor = EXTRACTORS.get(ext)
    if extractor is None:
        raise ValueError(f"Unsupported file type: {ext}")

    doc_name = os.path.basename(path)
    chunks = []
    chunk_id = 0
    for block_text, location in extractor(path):
        for sub_chunk in chunk_text(block_text):
            chunks.append(
                Chunk(
                    text=sub_chunk,
                    doc_name=doc_name,
                    doc_type=ext.lstrip("."),
                    chunk_id=chunk_id,
                    location=location,
                )
            )
            chunk_id += 1
    return chunks


def ingest_directory(dir_path: str) -> list[Chunk]:
    all_chunks = []
    for fname in sorted(os.listdir(dir_path)):
        ext = os.path.splitext(fname)[1].lower()
        if ext in EXTRACTORS:
            all_chunks.extend(ingest_file(os.path.join(dir_path, fname)))
    return all_chunks
