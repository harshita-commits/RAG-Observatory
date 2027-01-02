"""Local, text-oriented parsers. No fetching URLs, executing macros, or OCR."""

import csv
import hashlib
import io
import json
import zipfile
from html.parser import HTMLParser
from pathlib import Path

from ..limits import (
    MAX_ARCHIVE_BYTES,
    MAX_ARCHIVE_ENTRIES,
    MAX_CHUNKS,
    MAX_FILE_BYTES,
    MAX_FILE_MIB,
    MAX_FILES,
    MAX_UPLOAD_BYTES,
    MAX_UPLOAD_MIB,
)

OFFICE_FORMATS = {".docx", ".xlsx", ".xlsm", ".pptx"}


class TextHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self.hidden = [], 0

    def handle_starttag(self, tag, _):
        if tag in {"script", "style"}:
            self.hidden += 1

    def handle_endtag(self, tag):
        if tag in {"script", "style"}:
            self.hidden = max(self.hidden - 1, 0)

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def _join_cells(rows):
    return "\n".join(" | ".join(cell.text for cell in row.cells) for row in rows)


def _parse_text(content):
    yield content.decode("utf-8-sig"), {}


def _parse_html(content):
    parser = TextHTMLParser()
    parser.feed(content.decode("utf-8-sig"))
    yield " ".join(parser.parts), {}


def _parse_delimited(content, delimiter):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")), delimiter=delimiter)
    for number, row in enumerate(reader, 2):
        yield "; ".join(f"{key}: {value}" for key, value in row.items()), {"row": number}


def _parse_json(content):
    yield json.dumps(json.loads(content.decode("utf-8-sig")), ensure_ascii=False), {"item": 1}


def _parse_jsonl(content):
    lines = [line for line in content.decode("utf-8-sig").splitlines() if line.strip()]
    for number, line in enumerate(lines, 1):
        yield json.dumps(json.loads(line), ensure_ascii=False), {"item": number}


def _parse_pdf(content):
    import pymupdf

    with pymupdf.open(stream=content, filetype="pdf") as pdf:
        if pdf.needs_pass:
            raise ValueError("Encrypted PDFs must be decrypted before import")
        pages = [page.get_text() for page in pdf]
    # No silent partial ingestion of scanned/mixed evidence.
    empty = [number for number, text in enumerate(pages, 1) if not text.strip()]
    if empty:
        raise ValueError(
            f"PDF has pages without extractable text: {empty[:10]}. "
            "Benchmark imports do not run OCR; upload scans to a document chat collection instead."
        )
    for number, text in enumerate(pages, 1):
        yield text, {"page": number}


def _parse_docx(content):
    from docx import Document
    from docx.table import Table

    for block in Document(io.BytesIO(content)).iter_inner_content():
        yield _join_cells(block.rows) if isinstance(block, Table) else block.text, {}


def _parse_pptx(content):
    from pptx import Presentation

    for number, slide in enumerate(Presentation(io.BytesIO(content)).slides, 1):
        text = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text.append(shape.text_frame.text)
            if shape.has_table:
                text.append(_join_cells(shape.table.rows))
        yield "\n".join(text), {"slide": number}


def _format_row(headers, values):
    def label(index):
        named = index < len(headers) and headers[index] is not None
        return headers[index] if named else f"column {index + 1}"

    return "; ".join(f"{label(i)}: {value}" for i, value in enumerate(values) if value is not None)


def _parse_xlsx(content):
    from openpyxl import load_workbook

    workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in workbook:
            rows = sheet.iter_rows(values_only=True)
            headers = next(rows, ())
            for number, values in enumerate(rows, 2):
                yield _format_row(headers, values), {"sheet": sheet.title, "row": number}
    finally:
        workbook.close()


PARSERS = {
    ".txt": _parse_text,
    ".md": _parse_text,
    ".html": _parse_html,
    ".htm": _parse_html,
    ".csv": lambda content: _parse_delimited(content, ","),
    ".tsv": lambda content: _parse_delimited(content, "\t"),
    ".json": _parse_json,
    ".jsonl": _parse_jsonl,
    ".pdf": _parse_pdf,
    ".docx": _parse_docx,
    ".pptx": _parse_pptx,
    ".xlsx": _parse_xlsx,
}
FORMATS = set(PARSERS)


def check_archive(content):
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        entries = archive.infolist()
        if len(entries) > MAX_ARCHIVE_ENTRIES or sum(i.file_size for i in entries) > MAX_ARCHIVE_BYTES:
            raise ValueError("Office archive exceeds the local decompression limit")


def validate_upload_bytes(suffix, content):
    if len(content) > MAX_FILE_BYTES:
        raise ValueError(f"Each file must be at most {MAX_FILE_MIB} MiB")
    if suffix in OFFICE_FORMATS:
        check_archive(content)


def extract(name, content):
    suffix = Path(name).suffix.lower()
    if suffix not in PARSERS:
        raise ValueError(f"Unsupported format {suffix or '(none)'}. Supported: {', '.join(sorted(FORMATS))}")
    validate_upload_bytes(suffix, content)
    try:
        sections = [
            {"text": text.strip(), **location} for text, location in PARSERS[suffix](content) if text and text.strip()
        ]
    except ImportError as exc:
        raise ValueError(
            "This format needs optional parsers. Install: python -m pip install -r requirements.txt"
        ) from exc
    if not sections:
        raise ValueError(f"No extractable text in {name}. Images, scanned content and empty files need preprocessing.")
    return sections


def _chunk_section(source, file_hash, index, section, chunk_words, overlap_words):
    words = section["text"].split()
    location = {k: v for k, v in section.items() if k != "text"}
    for start in range(0, len(words), chunk_words - overlap_words):
        end = min(start + chunk_words, len(words))
        yield {
            "id": f"doc-{file_hash}-s{index}-{start:06d}",
            "topic": "custom",
            "source": source,
            "word_start": start,
            "word_end": end,
            "section": index,
            "location": location,
            "text": " ".join(words[start:end]),
        }
        if end == len(words):
            break


def chunks_from_files(files, name, chunk_words=300, overlap_words=50):
    if (
        not isinstance(chunk_words, int)
        or not isinstance(overlap_words, int)
        or chunk_words < 1
        or not 0 <= overlap_words < chunk_words
    ):
        raise ValueError("Require chunk_words > overlap_words >= 0")
    if not files or len(files) > MAX_FILES:
        raise ValueError(f"Import between 1 and {MAX_FILES} files per batch")
    if sum(len(content) for _, content in files) > MAX_UPLOAD_BYTES:
        raise ValueError(f"Total file content must be at most {MAX_UPLOAD_MIB} MiB")
    documents, names = [], set()
    for source, content in files:
        source = source.replace("\\", "/")
        if source in names:
            raise ValueError(f"Duplicate filename: {source}")
        names.add(source)
        file_hash = hashlib.sha256(source.encode()).hexdigest()[:12]
        for index, section in enumerate(extract(source, content)):
            for chunk in _chunk_section(source, file_hash, index, section, chunk_words, overlap_words):
                documents.append(chunk)
                if len(documents) > MAX_CHUNKS:
                    raise ValueError(f"Local benchmark limit: {MAX_CHUNKS:,} chunks")
    ingestion = {
        "chunk_words": chunk_words,
        "overlap_words": overlap_words,
        "formats": sorted({Path(f).suffix.lower() for f, _ in files}),
    }
    return {"name": name, "ingestion": ingestion, "documents": documents, "cases": []}
