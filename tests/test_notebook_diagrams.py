import base64
import importlib.util
import io
import json
import re
import tempfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace


HAS_DEPS = all(importlib.util.find_spec(name) for name in ("numpy", "pymupdf", "PIL"))


@unittest.skipUnless(HAS_DEPS, "notebook PDF dependencies are not installed")
class NotebookDiagramTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import pymupdf
        from PIL import Image

        notebook = json.loads((Path(__file__).resolve().parents[1] / "rag.ipynb").read_text(encoding="utf-8"))
        cells = {cell["id"]: "".join(cell["source"]) for cell in notebook["cells"]}
        self.ns = dict(
            dataclass=dataclass, field=field, np=np, re=re, io=io, base64=base64,
            Image=Image, pymupdf=pymupdf, VISION_MODEL="test-model",
            PDF_VISION_PAGES={}, PDF_PAGE_ROTATIONS={}, OCR_DPI=72, MIN_IMAGE_SIDE=80,
            CHUNK_SIZE=1000, CHUNK_OVERLAP=150, TABLE_ROWS_PER_CHUNK=20,
        )
        exec(cells["rag007"].replace("OCR = load_ocr()", "OCR = None"), self.ns)
        exec(cells["rag009"], self.ns)
        exec(cells["rag016"].split("chunks = make_chunks(elements)")[0], self.ns)
        self.pymupdf = pymupdf
        self.Image = Image

    def test_scanned_and_vector_pages_have_citable_visual_descriptions(self):
        vertical_boxes = [[[10, 10], [20, 10], [20, 80], [10, 80]]] * 4
        self.ns["OCR"] = lambda _: SimpleNamespace(txts=["diagram label"], boxes=vertical_boxes)
        images = []

        def describe(image_bytes, ocr_text=""):
            with self.Image.open(io.BytesIO(image_bytes)) as image:
                images.append((image.size, ocr_text))
            return "A box connects to another box."

        self.ns["describe_image"] = describe
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            document = self.pymupdf.open()
            scan = document.new_page(width=200, height=300)
            image = self.Image.new("RGB", (200, 300), "white")
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            scan.insert_image(scan.rect, stream=buffer.getvalue())
            vector = document.new_page(width=200, height=300)
            vector.insert_text((20, 20), "Figure 2")
            vector.draw_rect(self.pymupdf.Rect(20, 40, 100, 80))
            document.save(path)
            document.close()
            elements = self.ns["extract_pdf"](path)

            visuals = [element for element in elements if element.meta.get("page_visual")]
            self.assertEqual([element.location for element in visuals], ["page 1", "page 2"])
            self.assertEqual([element.meta["rotation"] for element in visuals], [270, 0])
            self.assertEqual(images[0], ((300, 200), "diagram label"))
            self.assertTrue(any(element.meta.get("ocr") for element in elements))
            chunks = self.ns["make_chunks"](elements)
            self.assertTrue(any("page 2" in c["citation"] and "box connects" in c["text"] for c in chunks))

            self.ns["PDF_VISION_PAGES"] = {path.name: [2]}
            selected = self.ns["extract_pdf"](path)
            self.assertEqual([e.location for e in selected if e.meta.get("page_visual")], ["page 2"])
            self.assertTrue(any(e.meta.get("ocr") for e in selected))
            self.ns["PDF_VISION_PAGES"] = {path.name: [3]}
            with self.assertRaisesRegex(ValueError, "Invalid vision page"):
                self.ns["extract_pdf"](path)


if __name__ == "__main__":
    unittest.main()
