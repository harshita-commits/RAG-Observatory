"""Extracted content and how it is split into citable chunks."""

import math
import re
from dataclasses import dataclass, field
from datetime import datetime

from .references import CLAIM_SECTION

CHUNK_CHARACTERS = 1000
CLAIM_CHUNK_CHARACTERS = 3000
OVERLAP_CHARACTERS = 150
TABLE_ROWS_PER_CHUNK = 20
CLAIM_START = re.compile(r"(?m)^[ \t]*(\d+)\.\s+(?:An?|The)\s", re.I)


@dataclass
class Element:
    """One piece of extracted content, before chunking."""

    kind: str  # "text", "table" or "image"
    source: str
    location: str  # for example "page 3" or "sheet Sales"
    text: str = ""
    header: list = field(default_factory=list)
    rows: list = field(default_factory=list)


def clean_text(text):
    text = re.sub(r"[ \t\x00]+", " ", text or "")
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def format_cell(value):
    # NaT and NaN are the only values that differ from themselves.
    if value is None or value != value:
        return ""
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        value = int(value)
    if isinstance(value, datetime) and (value.hour, value.minute, value.second) == (0, 0, 0):
        value = value.date()
    return " ".join(str(value).replace("\x00", " ").split()).replace("|", "/")


def table_to_markdown(header, rows):
    width = max(len(header), *(len(row) for row in rows)) if rows else len(header)
    names = [format_cell(h) for h in header] + [""] * (width - len(header))
    lines = ["| " + " | ".join(name or f"col_{i}" for i, name in enumerate(names, 1)) + " |", "|" + "---|" * width]
    for row in rows:
        cells = [format_cell(v) for v in row] + [""] * (width - len(row))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def split_text(text, size=CHUNK_CHARACTERS, overlap=OVERLAP_CHARACTERS):
    units = [u for u in re.split(r"(?<=[.!?])\s+|\n+", text) if u.strip()]
    units = [u[i : i + size] for u in units for i in range(0, len(u), size)]
    chunks, current = [], ""
    for unit in units:
        if current and len(current) + len(unit) + 1 > size:
            chunks.append(current)
            # Start the overlap at a word boundary.
            current = current[-overlap:].split(" ", 1)[-1]
        current = f"{current} {unit}".strip()
    if current:
        chunks.append(current)
    return chunks


def _text_chunks(text):
    section = re.search(CLAIM_SECTION, text, re.I)
    if not section:
        return split_text(text)
    claims = list(CLAIM_START.finditer(text, section.end()))
    if not claims or claims[0].group(1) != "1":
        return split_text(text)
    boundaries = [section.start(), *(claim.start() for claim in claims[1:]), len(text)]
    return split_text(text[: section.start()]) + [
        chunk
        for start, end in zip(boundaries, boundaries[1:])
        for chunk in split_text(text[start:end], size=CLAIM_CHUNK_CHARACTERS)
    ]


def _pieces(element):
    label = f"{element.source} | {element.location}" if element.location else element.source
    if element.kind != "table":
        citation = label + (" | image" if element.kind == "image" else "")
        parts = _text_chunks(element.text) if element.kind == "text" else split_text(element.text)
        return [(citation, part) for part in parts]
    return [
        (
            f"{label} | table rows {start + 1}-{min(start + TABLE_ROWS_PER_CHUNK, len(element.rows))}",
            table_to_markdown(element.header, element.rows[start : start + TABLE_ROWS_PER_CHUNK]),
        )
        for start in range(0, len(element.rows), TABLE_ROWS_PER_CHUNK)
    ]


def make_chunks(elements):
    """Prefix each chunk with its citation so file, page and sheet names are searchable."""
    return [
        {"kind": element.kind, "citation": citation, "text": f"[{citation}]\n{body}"}
        for element in elements
        for citation, body in _pieces(element)
    ]
