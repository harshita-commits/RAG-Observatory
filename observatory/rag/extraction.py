"""Structure-aware extraction for document chat: text, tables, scans and images."""

import logging
from itertools import groupby
from pathlib import Path

from . import documents, vision
from .chunking import Element, clean_text, format_cell

logger = logging.getLogger(__name__)

SPREADSHEETS = {".xlsx", ".xlsm", ".xls", ".csv", ".tsv"}
FORMATS = documents.FORMATS | SPREADSHEETS
MIN_IMAGE_SIDE = 80  # skips icons and logos
RENDER_DPI = 200


def extract_elements(path, name, use_vision=False, progress=None):
    """Extract a stored file; `name` is what citations show."""
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        elements = _extract_pdf(path, name, use_vision, progress)
    elif suffix in SPREADSHEETS:
        elements = _extract_spreadsheet(path, name, suffix, use_vision)
    else:
        elements = _extract_text(path, name)
    if not elements:
        raise ValueError(f"No extractable content in {name}")
    return elements


def _extract_text(path, name):
    def location(section):
        return ", ".join(f"{key} {value}" for key, value in section.items() if key != "text")

    return [
        Element("text", name, place, text=clean_text("\n".join(section["text"] for section in sections)))
        for place, sections in groupby(documents.extract(name, path.read_bytes()), key=location)
    ]


def _extract_pdf(path, name, use_vision, progress):
    import pymupdf

    elements, seen_images = [], set()
    with pymupdf.open(path) as pdf:
        if pdf.needs_pass:
            raise ValueError("Encrypted PDFs must be decrypted before upload")
        for number, page in enumerate(pdf, 1):
            location = f"page {number}"
            if page.get_text().strip():
                elements += _digital_page(pdf, page, name, location, use_vision, seen_images)
            else:
                elements += _scanned_page(page, name, location, use_vision)
            if progress:
                progress(number, len(pdf) + 1)
    return elements


def _render(page):
    return page.get_pixmap(dpi=RENDER_DPI, alpha=False).tobytes("png")


def _description(image, ocr_text, name, location):
    text = vision.describe(image, ocr_text)
    return [Element("image", name, location, text=f"Visual description:\n{text}")] if text else []


def _scanned_page(page, name, location, use_vision):
    image = _render(page)
    text, rotation = vision.read_text(image)
    if rotation:
        image = vision.rotate(image, rotation)
        text = vision.read_text(image)[0] or text
    elements = [Element("text", name, location, text=text)] if text else []
    if not text:
        logger.warning("No text recognized on %s", location)
    if use_vision:
        table = vision.read_table(image, text, name, location)
        elements += ([table] if table else []) + _description(image, text, name, location)
    return elements


def _digital_page(pdf, page, name, location, use_vision, seen_images):
    import pymupdf

    elements, table_areas = _tables(page, name, location)
    blocks = [
        block[4]
        for block in page.get_text("blocks", sort=True)
        if block[6] == 0 and _overlap(pymupdf.Rect(block[:4]), table_areas) < 0.5
    ]
    text = clean_text("\n\n".join(blocks))
    if text:
        elements.append(Element("text", name, location, text=text))
    for reference, *_ in page.get_images(full=True):
        if reference not in seen_images:
            seen_images.add(reference)
            elements += _embedded_image(pdf, reference, name, location, use_vision)
    if use_vision:
        elements += _description(_render(page), "", name, location)
    return elements


def _overlap(area, others):
    """Largest fraction of `area` covered by any one of `others`; keeps table text from repeating as prose."""
    size = area.get_area()
    return (
        max(((area & other).get_area() / size for other in others if area.intersects(other)), default=0) if size else 0
    )


def _tables(page, name, location):
    import pymupdf

    elements, areas = [], []
    for table in page.find_tables().tables:
        rows = [row for row in table.extract() if any(format_cell(cell) for cell in row)]
        header = table.header.names if table.header.external else rows[0] if rows else []
        body = rows if table.header.external else rows[1:]
        if body:
            areas.append(pymupdf.Rect(table.bbox))
            elements.append(Element("table", name, location, header=header, rows=body))
    return elements, areas


def _embedded_image(pdf, reference, name, location, use_vision):
    import pymupdf

    pixels = pymupdf.Pixmap(pdf, reference)
    if min(pixels.width, pixels.height) < MIN_IMAGE_SIDE:
        return []
    if pixels.alpha:
        pixels = pymupdf.Pixmap(pixels, 0)
    if pixels.n > 3:  # CMYK and similar cannot be saved as PNG
        pixels = pymupdf.Pixmap(pymupdf.csRGB, pixels)
    image = pixels.tobytes("png")
    text, _ = vision.read_text(image)
    elements = [Element("image", name, location, text=f"Text in image:\n{text}")] if text else []
    table = vision.read_table(image, text, name, location) if use_vision else None
    return elements + ([table] if table else [])


def _extract_spreadsheet(path, name, suffix, use_vision):
    import pandas as pd

    elements, image_elements = [], []
    if suffix in {".csv", ".tsv"}:
        separator = "\t" if suffix == ".tsv" else ","
        sheets = {"": pd.read_csv(path, header=None, sep=separator, encoding_errors="replace")}
    elif suffix in {".xlsx", ".xlsm"}:
        from openpyxl import load_workbook

        workbook = load_workbook(path, data_only=True, keep_links=False)
        try:
            sheets = {sheet.title: pd.DataFrame(list(sheet.values)) for sheet in workbook.worksheets}
            image_elements = _workbook_images(workbook, name, use_vision)
        finally:
            workbook.close()
    else:
        sheets = pd.read_excel(path, sheet_name=None, header=None)
    for sheet, frame in sheets.items():
        frame = frame.dropna(how="all").dropna(axis=1, how="all")
        if not frame.empty:
            elements += _sheet_elements(frame, name, f"sheet {sheet}" if sheet else "")
    return elements + image_elements


def _sheet_elements(frame, name, location):
    """The header is the first row at least half full; anything above it is title text."""
    rows = frame.values.tolist()
    filled = frame.notna().mean(axis=1).tolist()
    start = next((i for i, share in enumerate(filled) if share >= 0.5), 0)
    title = "\n".join(" ".join(filter(None, map(format_cell, row))) for row in rows[:start])
    elements = [Element("text", name, location, text=title)] if title else []
    header, body = rows[start], rows[start + 1 :]
    # A lone row is content, not a header without data.
    return elements + [Element("table", name, location, header=header if body else [], rows=body or [header])]


def _workbook_images(workbook, name, use_vision):
    elements = []
    for sheet in workbook.worksheets:
        for picture in getattr(sheet, "_images", []):
            image, location = picture._data(), f"sheet {sheet.title}, near row {picture.anchor._from.row + 1}"
            text, _ = vision.read_text(image)
            if text:
                elements.append(Element("image", name, location, text=f"Text in image:\n{text}"))
            if use_vision:
                elements += _description(image, text, name, location)
    return elements
