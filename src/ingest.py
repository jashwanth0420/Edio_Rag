"""PDF extraction, cleaning, and section-aware chunking into data/chunks.jsonl."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterator

import pymupdf

from src.config import (
    BASE_DIR,
    BOOKS,
    CHUNK_MAX_WORDS,
    CHUNK_OVERLAP_WORDS,
    CHUNK_TARGET_WORDS,
    CHUNKS_PATH,
    DATA_DIR,
    MIN_CHUNK_WORDS,
)

SECTION_RE = re.compile(r"^(\d+\.\d+\s+[A-Z][A-Za-z0-9 ,:\-\(\)/&’']+)$")
CHAPTER_RE = re.compile(r"^(\d+)\s+\1\s+([A-Z][A-Za-z0-9 ,:\-\(\)/&’']+)$")
SPECIAL_SECTION_RE = re.compile(r"^(Summary|Exercises|Review Questions|Preface|Acknowledgements)$")


def clean_page_lines(raw_text: str, filename: str) -> list[str]:
    """Normalize whitespace and remove duplicate consecutive heading lines."""
    lines: list[str] = []
    prev_line = ""
    for raw_line in raw_text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        # Skip repetitive header/footer in Electronics Reference Pack
        if filename == "Electronics_Reference_Pack.pdf" and (
            line in {"Electronics Reference Pack", "ELECTRONICS REFERENCE PACK"}
            or re.fullmatch(r"\d+\s*/\s*\d+", line)
        ):
            continue
        # Skip standalone page numbers at start/end of Fiore pages
        if re.fullmatch(r"\d{1,3}", line):
            continue
        # Deduplicate consecutive identical lines (Fiore PDF bold/shadow artifact)
        if line == prev_line:
            continue
        lines.append(line)
        prev_line = line
    return lines


def detect_heading(line: str, filename: str, line_idx: int) -> str | None:
    """Detect chapter or section headings from a cleaned line."""
    if filename == "Electronics_Reference_Pack.pdf" and line_idx == 0:
        return line
    chap_match = CHAPTER_RE.match(line)
    if chap_match:
        return f"Chapter {chap_match.group(1)}: {chap_match.group(2)}"
    sec_match = SECTION_RE.match(line)
    if sec_match and len(line.split()) <= 12:
        return sec_match.group(1)
    if SPECIAL_SECTION_RE.match(line):
        return line
    return None


def split_into_chunks(
    text: str,
    target_words: int = CHUNK_TARGET_WORDS,
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> list[str]:
    """Split section text into word-bounded overlapping chunks."""
    words = text.split()
    if len(words) <= max_words:
        return [text] if len(words) >= MIN_CHUNK_WORDS else []

    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(start + target_words, len(words))
        # Try to snap to a sentence boundary near target_words
        if end < len(words):
            window = " ".join(words[start : min(start + max_words, len(words))])
            last_period = window.rfind(". ")
            if last_period > len(window) * 0.55:
                snapped = window[: last_period + 1].strip()
                snapped_len = len(snapped.split())
                if snapped_len >= MIN_CHUNK_WORDS:
                    chunks.append(snapped)
                    start += max(1, snapped_len - overlap_words)
                    continue

        chunk_text = " ".join(words[start:end]).strip()
        if len(chunk_text.split()) >= MIN_CHUNK_WORDS:
            chunks.append(chunk_text)
        if end >= len(words):
            break
        start = max(start + 1, end - overlap_words)
    return chunks


def extract_book_chunks(book: dict[str, str], pdf_dir: Path) -> Iterator[dict]:
    """Extract and yield section-aware chunks with page metadata for a single PDF."""
    pdf_path = pdf_dir / book["filename"]
    if not pdf_path.exists():
        raise FileNotFoundError(f"Missing PDF: {pdf_path}")

    doc = pymupdf.open(pdf_path)
    current_section = "Front Matter"
    chunk_counter = 0

    for page_idx in range(len(doc)):
        page_num = page_idx + 1
        raw_text = doc[page_idx].get_text("text")
        lines = clean_page_lines(raw_text, book["filename"])
        if not lines:
            continue

        # Group lines on this page by section transitions
        segments: list[tuple[str, list[str]]] = []
        active_lines: list[str] = []

        for idx, line in enumerate(lines):
            heading = detect_heading(line, book["filename"], idx)
            if heading:
                if active_lines:
                    segments.append((current_section, active_lines))
                    active_lines = []
                current_section = heading
            active_lines.append(line)

        if active_lines:
            segments.append((current_section, active_lines))

        for section_name, seg_lines in segments:
            seg_text = " ".join(seg_lines).strip()
            for piece in split_into_chunks(seg_text):
                chunk_counter += 1
                yield {
                    "chunk_id": f"{book['short_title'].lower().replace(' ', '_')}_{page_num}_{chunk_counter}",
                    "document": book["title"],
                    "short_title": book["short_title"],
                    "filename": book["filename"],
                    "page": page_num,
                    "section": section_name,
                    "text": piece,
                }


def build_chunks_jsonl(pdf_dir: Path = BASE_DIR, out_path: Path = CHUNKS_PATH) -> int:
    """Process all configured PDFs and write chunks.jsonl."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for book in BOOKS:
            book_count = 0
            for chunk in extract_book_chunks(book, pdf_dir):
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                book_count += 1
                total += 1
            print(f"Extracted {book_count} chunks from {book['filename']}")
    print(f"Saved {total} total chunks to {out_path}")
    return total


if __name__ == "__main__":
    build_chunks_jsonl()
