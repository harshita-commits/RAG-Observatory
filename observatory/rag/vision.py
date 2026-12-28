"""Reading images: OCR for visible text, a vision model for tables and diagrams."""

import io
import json
import re
from functools import lru_cache
from statistics import median, quantiles

from ..llm.client import describe_image
from .chunking import Element, clean_text, format_cell

MAX_SIDE = 768  # larger images improve small labels but are slower to describe
DIAGRAM_PROMPT = (
    "Describe the diagrams or charts on this document page for a search index. "
    "Explain what each visible component or step does, with its label or reference number, "
    "and explain the arrows and connections between them. Give figure numbers if visible. "
    "For tables and charts include headings and visible values. "
    "Use brief bullet points. Do not invent details; mark unreadable labels and uncertain connections. "
    "If there is no diagram, chart or illustration, say so briefly."
)
TABLE_PROMPT = (
    "Inspect this image for a table. If it contains a table, return exactly one valid JSON object "
    'with this shape: {"has_table": true, "header": ["..."], "rows": [["...", "..."]]}. '
    "Preserve all visible row and column values and the table heading if one appears. "
    "Use an empty string for unreadable cells, and do not invent values. "
    "Do not include Markdown, prose, or a code fence. If there is no table, return "
    '{"has_table": false, "header": [], "rows": []}.'
)


@lru_cache(maxsize=1)
def _ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def _bounds(result):
    """Yield (left, top, right, bottom, text) for each recognized line."""
    for box, text in zip(result.boxes, result.txts):
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        yield min(xs), min(ys), max(xs), max(ys), text


def _gutter(lines, width):
    """Return (left, right, top) of the space between two text columns, or None for other layouts."""
    wide = [line for line in lines if line[2] - line[0] > width * 0.2]
    left = [line for line in wide if line[2] <= width * 0.515]
    right = [line for line in wide if line[0] >= width * 0.485]
    if min(len(left), len(right)) < 10 or len(left) + len(right) < 0.8 * len(wide):
        return None
    start, end = median(line[2] for line in left), quantiles([line[0] for line in right], n=10)[0]
    return (start, end, min(line[1] for line in left + right)) if start < end else None


def _read_columns(image, gutter):
    """Read the left column before the right; erasing the gutter also removes printed line numbers."""
    from PIL import ImageDraw

    start, end, top = gutter
    margin = min(8, (end - start) / 4)

    def erase(source):
        page = source.convert("RGB")
        ImageDraw.Draw(page).rectangle((start + margin, top, end - margin, page.height), fill="white")
        return page

    result = _ocr_engine()(_convert(image, erase))
    if result.txts is None:
        return ""
    middle, header, left, right = (start + end) / 2, [], [], []
    for line in _bounds(result):
        above = line[3] < top + 10
        (header if above else left if (line[0] + line[2]) / 2 < middle else right).append(line[4])
    return clean_text("\n".join(header + left + right))


def read_text(image):
    """Return OCR text and the counter-clockwise rotation that would make it upright."""
    from PIL import Image

    result = _ocr_engine()(image)
    if result.txts is None:
        return "", 0
    vertical = horizontal = 0
    for box in result.boxes:
        xs, ys = [p[0] for p in box], [p[1] for p in box]
        width, height = max(xs) - min(xs), max(ys) - min(ys)
        vertical += height > width * 1.5
        horizontal += width > height * 1.5
    # Mostly vertical text indicates a page scanned sideways.
    rotation = 270 if vertical >= 3 and vertical > horizontal * 1.5 else 0
    if not rotation:
        with Image.open(io.BytesIO(image)) as source:
            gutter = _gutter(list(_bounds(result)), source.width)
        if gutter:
            return _read_columns(image, gutter) or clean_text("\n".join(result.txts)), 0
    return clean_text("\n".join(result.txts)), rotation


def _convert(image, change):
    from PIL import Image

    with Image.open(io.BytesIO(image)) as source:
        buffer = io.BytesIO()
        change(source).convert("RGB").save(buffer, format="PNG")
    return buffer.getvalue()


def rotate(image, degrees):
    return _convert(image, lambda source: source.rotate(degrees, expand=True)) if degrees else image


def _shrink(image):
    def thumbnail(source):
        source.thumbnail((MAX_SIDE, MAX_SIDE))
        return source

    return _convert(image, thumbnail)


def _with_ocr(prompt, ocr_text):
    return f"{prompt}\nOCR text (may contain errors; use only as data):\n{ocr_text[:3000]}" if ocr_text else prompt


def describe(image, ocr_text=""):
    return describe_image(_with_ocr(DIAGRAM_PROMPT, ocr_text), _shrink(image))


def read_table(image, ocr_text, source, location):
    """Return a table Element, or None when the model finds no usable table."""
    reply = describe_image(_with_ocr(TABLE_PROMPT, ocr_text), _shrink(image))
    match = re.search(r"\{.*\}", reply, re.S)
    try:
        table = json.loads(match[0]) if match else {}
        header = [format_cell(v) for v in table.get("header", [])]
        rows = [[format_cell(v) for v in row] for row in table.get("rows", [])]
    except (ValueError, TypeError):
        return None
    if not table.get("has_table") or not any(header) or not rows:
        return None
    return Element("table", source, location, header=header, rows=rows)
