import hashlib
import io
import re
import tempfile
import time
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from observatory.client import ObservatoryAPIError
from observatory.errors import UnavailableError
from observatory.llm import client as models
from observatory.llm.providers import settings
from observatory.rag import vision
from observatory.rag.chunking import Element, make_chunks, split_text
from observatory.rag.extraction import extract_elements
from observatory.rag.references import find_references, reference_boost
from observatory.storage.database import Database
from tests.support import ServerCase


def fake_embed(texts, _):
    """Word-overlap embeddings: shared words give similar vectors."""
    vectors = []
    for text in texts:
        vector = [0.001] * models.EMBEDDING_DIMENSIONS
        for word in re.findall(r"\w+", text.lower()):
            vector[zlib.crc32(word.encode()) % len(vector)] += 1
        vectors.append(vector)
    return vectors


class ChunkingTests(unittest.TestCase):
    def test_text_chunks_respect_size_and_overlap(self):
        chunks = split_text(" ".join(f"Sentence number {n} ends." for n in range(100)), size=200, overlap=50)
        self.assertTrue(all(len(chunk) <= 250 for chunk in chunks))
        self.assertIn(chunks[0][-20:], chunks[1])

    def test_tables_repeat_their_header_and_cite_row_ranges(self):
        table = Element("table", "a.xlsx", "sheet Sales", header=["Region", None], rows=[["EU", n] for n in range(25)])
        first, second = make_chunks([table])
        self.assertEqual(second["citation"], "a.xlsx | sheet Sales | table rows 21-25")
        for chunk in (first, second):
            self.assertIn("| Region | col_2 |", chunk["text"])

    def test_patent_claims_stay_together_when_they_fit(self):
        first = "1. A device comprising:\n" + "a sensor that measures heat;\n" * 50 + "and a final latch."
        second = "2. The device of claim 1 with a screen."
        text = f"Background text.\nWhat is claimed is:\n{first}\n{second}"
        chunks = make_chunks([Element("text", "patent.pdf", "page 32", text=text)])
        self.assertEqual(len(chunks), 3)
        self.assertIn("Background text.", chunks[0]["text"])
        self.assertIn("What is claimed is: 1. A device", chunks[1]["text"])
        self.assertIn("final latch", chunks[1]["text"])
        self.assertNotIn("2. The device", chunks[1]["text"])
        self.assertIn("2. The device", chunks[2]["text"])


class ReferenceTests(unittest.TestCase):
    def test_questions_name_figures_tables_and_claims(self):
        for question, expected in (
            ("Can you explain figure 9?", {("fig", 9)}),
            ("Compare Fig. 4 with table 2", {("fig", 4), ("table", 2)}),
            ("What is the main claim of this patent?", {("claim", 1)}),
            ("What is the claim of this patent?", {("claim_section", 0)}),
            ("What are the claims of the patent?", {("claim_section", 0)}),
            ("Explain claim 2 of this patent", {("claim", 2)}),
            ("What is the insurance claim?", set()),
            ("Which config 9 settings apply?", set()),
        ):
            with self.subTest(question=question):
                self.assertEqual(find_references(question), expected)

    def test_matches_are_exact_and_stated_claims_outrank_citations(self):
        figure, claim = {("fig", 9)}, {("claim", 1)}
        self.assertGreater(reference_boost("[a.pdf | page 1]\nFIG. 9 shows a device.", figure), 0)
        for body in ("FIG. 90 shows a device.", "Config 9 is used.", "Figure 7 has 9 parts."):
            with self.subTest(body=body):
                self.assertEqual(reference_boost(f"[a.pdf | page 1]\n{body}", figure), 0)
        stated = reference_boost("[a.pdf | page 1]\nWhat is claimed is: 1. A device comprising:", claim)
        self.assertGreater(stated, reference_boost("[a.pdf | page 1]\n2. The device of claim 1.", claim))
        section = {("claim_section", 0)}
        self.assertGreater(reference_boost("[a.pdf | page 1]\nWhat is claimed is: 1. A device.", section), 0)
        self.assertEqual(reference_boost("[a.pdf | page 1]\nThe patent mentions claims.", section), 0)
        self.assertEqual(reference_boost("[a.pdf | page 1]\n1. A different numbered list.", section), 0)


class ColumnOrderTests(unittest.TestCase):
    @staticmethod
    def read(first, second):
        from PIL import Image

        def result(lines):
            boxes = [[(x0, y), (x1, y), (x1, y + 20), (x0, y + 20)] for x0, x1, y, _ in lines]
            return SimpleNamespace(boxes=boxes, txts=[line[3] for line in lines])

        image = io.BytesIO()
        Image.new("RGB", (1000, 1000), "white").save(image, format="PNG")
        engine = Mock(side_effect=[result(first), result(second)])
        with patch.object(vision, "_ocr_engine", return_value=engine):
            return vision.read_text(image.getvalue())[0].split("\n"), engine.call_count

    def test_two_column_pages_read_left_then_right(self):
        rows = [
            line for n in range(12) for line in ((50, 480, 100 + n * 30, f"L{n}"), (520, 950, 100 + n * 30, f"R{n}"))
        ]
        header = (400, 600, 20, "Header")
        text, calls = self.read([header, *rows, (490, 510, 220, "5")], [header, *rows])
        self.assertEqual(text, ["Header", *(f"L{n}" for n in range(12)), *(f"R{n}" for n in range(12))])
        self.assertEqual(calls, 2)

    def test_single_column_pages_are_read_once(self):
        rows = [(50, 950, 100 + n * 30, f"Line {n}") for n in range(20)]
        text, calls = self.read(rows, rows)
        self.assertEqual((text[0], len(text), calls), ("Line 0", 20, 1))


class ExtractionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "file"

    def test_scans_are_rotated_and_vision_is_optional(self):
        import pymupdf
        from PIL import Image

        image = io.BytesIO()
        Image.new("RGB", (200, 300), "white").save(image, format="PNG")
        with pymupdf.open() as pdf:
            scan = pdf.new_page(width=200, height=300)
            scan.insert_image(scan.rect, stream=image.getvalue())
            pdf.new_page(width=200, height=300).insert_text((20, 20), "Figure 2")
            pdf.save(self.path)
        sizes, progress = [], []

        def describe(image, _=""):
            with Image.open(io.BytesIO(image)) as picture:
                sizes.append(picture.width > picture.height)
            return "A box connects to another box."

        with (
            patch.object(vision, "read_text", return_value=("diagram label", 270)),
            patch.object(vision, "describe", side_effect=describe),
            patch.object(vision, "read_table", return_value=None),
        ):
            plain = extract_elements(self.path, "sample.pdf", progress=lambda *step: progress.append(step))
            self.assertEqual(
                [(e.kind, e.location, e.text) for e in plain],
                [("text", "page 1", "diagram label"), ("text", "page 2", "Figure 2")],
            )
            self.assertEqual(sizes, [])
            described = extract_elements(self.path, "sample.pdf", use_vision=True)
        self.assertEqual([e.location for e in described if e.kind == "image"], ["page 1", "page 2"])
        self.assertEqual(sizes, [True, False])
        self.assertEqual(progress, [(1, 3), (2, 3)])

    def test_vision_tables_need_valid_json_with_rows(self):
        replies = {
            '```json\n{"has_table": true, "header": ["a"], "rows": [["1"]]}\n```': [["1"]],
            '{"has_table": false, "header": [], "rows": []}': None,
            "no table here": None,
            '{"has_table": tru': None,
        }
        for reply, rows in replies.items():
            with (
                self.subTest(reply=reply),
                patch.object(vision, "describe_image", return_value=reply),
                patch.object(vision, "_shrink", return_value=b""),
            ):
                table = vision.read_table(b"", "", "a.pdf", "page 1")
                self.assertEqual(table.rows if table else None, rows)

    def test_spreadsheet_title_is_separated_from_its_table(self):
        self.path.write_text("Leave report,,\n,,\nPolicy,Days,Notes\nAnnual,24,\nSick,10,paid\n")
        title, table = extract_elements(self.path, "leave.csv")
        self.assertEqual(title.text, "Leave report")
        self.assertIn("| Policy | Days | Notes |\n|---|---|---|\n| Annual | 24 |  |", make_chunks([table])[0]["text"])


class ModelClientTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict("os.environ", {"LLM_PROVIDER": "ollama"})
        environment.start()
        self.addCleanup(environment.stop)

    def test_query_and_document_embeddings_use_their_prefixes(self):
        with patch.object(models, "ollama_request", return_value={"embeddings": [[0.0] * 768]}) as request:
            models.embed(["leave"], "query")
        self.assertEqual(request.call_args.args[1]["input"], ["search_query: leave"])
        with (
            patch.object(models, "ollama_request", return_value={"embeddings": [[0.0] * 3]}),
            self.assertRaises(ValueError),
        ):
            models.embed(["leave"], "document")

    def test_answers_stream_and_model_failures_hide_details(self):
        parts = [
            {"message": {"content": "24"}, "done": False},
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 9, "eval_count": 1, "done_reason": "stop"},
        ]
        usage = {}
        with patch.object(models, "ollama_stream", return_value=iter(parts)):
            self.assertEqual(list(models.stream_chat([], usage)), ["24"])
        self.assertEqual((usage["input_tokens"], usage["finish_reason"]), (9, "stop"))
        with (
            patch.object(models, "ollama_stream", side_effect=OSError("private")),
            self.assertRaises(UnavailableError) as error,
        ):
            list(models.stream_chat([], {}))
        self.assertNotIn("private", str(error.exception))


class DatabaseDownTests(unittest.TestCase):
    def test_connection_failure_is_reported_without_credentials(self):
        with (
            self.assertRaises(UnavailableError) as error,
            Database("postgresql://me:secret@127.0.0.1:1/none").connect(),
        ):
            pass
        self.assertNotIn("secret", str(error.exception))


class DocumentChatTests(ServerCase):
    def setUp(self):
        super().setUp()
        for target in ("observatory.services.ingestion.embed", "observatory.services.chat.embed"):
            replacement = patch(target, side_effect=fake_embed)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.collection = self.client.create_collection("Policies")

    def upload(self, name="leave policy.csv", content=b"Policy,Days\nAnnual leave,24\n", vision=False):
        path = Path(self.tmp.name) / name
        path.write_bytes(content)
        return self.client.upload_document(self.collection, path, vision=vision)

    def test_scanned_visual_content_is_inspectable_after_ingestion(self):
        import pymupdf
        from PIL import Image

        image = io.BytesIO()
        Image.new("RGB", (200, 300), "white").save(image, format="PNG")
        with pymupdf.open() as pdf:
            page = pdf.new_page(width=200, height=300)
            page.insert_image(page.rect, stream=image.getvalue())
            content = pdf.tobytes()
        table = Element("table", "diagram.pdf", "page 1", header=["Sensor", "Limit"], rows=[["A", "24"]])
        with (
            patch("observatory.services.ingestion.capabilities", return_value={"vision_ready": True}),
            patch.object(vision, "read_text", return_value=("Figure 9. Sensor A", 0)),
            patch.object(vision, "read_table", return_value=table),
            patch.object(vision, "describe", return_value="Figure 9: Sensor A sends measurements to controller B."),
        ):
            document = self.upload("diagram.pdf", content, vision=True)
            self.worker.process_one()
        stored = self.client.document(document["id"])
        self.assertEqual(stored["sha256"], hashlib.sha256(content).hexdigest())
        self.assertTrue(stored["vision"])
        self.assertEqual((stored["status"], stored["chunks"]), ("READY", 3))

        first = self.client.document_chunks(document["id"], limit=2)
        second = self.client.document_chunks(document["id"], limit=2, offset=2)
        chunks = first + second
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c["id"] for c in chunks], sorted({c["id"] for c in chunks}))
        self.assertEqual({c["kind"] for c in chunks}, {"text", "table", "image"})
        self.assertIn("| A | 24 |", next(c["text"] for c in chunks if c["kind"] == "table"))
        self.assertIn("controller B", next(c["text"] for c in chunks if c["kind"] == "image"))
        self.assertTrue(all(c["citation"].startswith("diagram.pdf | page 1") for c in chunks))
        self.assertTrue(all("embedding" not in c for c in chunks))
        self.assertEqual(self.client.document_chunks(document["id"], offset=3), [])
        self.assertEqual(self.client.document_chunks(document["id"], limit=0), [])
        for parameters in ({"limit": 201}, {"offset": -1}):
            with self.assertRaises(ObservatoryAPIError) as error:
                self.client.document_chunks(document["id"], **parameters)
            self.assertEqual(error.exception.status, 400)
        with self.assertRaises(ObservatoryAPIError) as error:
            self.client.document_chunks("missing")
        self.assertEqual(error.exception.status, 404)

    def test_named_references_outrank_similar_text(self):
        claim = (
            "What is claimed is: 1. A device comprising: " + "a sensor that measures heat; " * 45 + "and a final latch."
        )
        texts = [
            "Figure figure explain explain diagram.",
            "FIG. 9 is a schematic of the controller.",
            "2. The device of claim 1, wherein the main claim patent is main.",
            claim,
        ]
        for number, text in enumerate(texts):
            self.upload(f"part{number}.txt", text.encode())
            self.worker.process_one()

        def top(question, limit):
            vector = fake_embed([question], "query")[0]
            model = settings()["embedding_model"]
            return self.documents.search(self.collection, vector, model, limit, find_references(question))

        self.assertIn("schematic", top("explain figure 9", 1)[0]["text"])
        stated, rest = top("What is the main claim of this patent?", 2)
        self.assertIn("1. A device", stated["text"])
        self.assertIn("final latch", rest["text"])
        self.assertEqual(len(top("explain figure 42", 3)), 3)

    def test_generic_patent_claims_retrieve_section_and_ordered_continuations(self):
        body = (
            "What is claimed is: 1. A device comprising: "
            + "a sensor that measures heat; " * 120
            + "and a final latch. 2. The device of claim 1 with a screen."
        )
        document = self.upload("patent.txt", body.encode())
        self.worker.process_one()
        self.upload("other.txt", b"The patent claims are discussed in this document.")
        self.worker.process_one()
        with self.documents.connect() as db:
            later = [
                row["id"]
                for row in db.execute(
                    "SELECT id FROM chunks WHERE document_id = %s AND id > "
                    "(SELECT min(id) FROM chunks WHERE document_id = %s)",
                    (document["id"], document["id"]),
                ).fetchall()
            ]
            db.execute(
                "INSERT INTO chunks (id, document_id, kind, citation, text, embedding_model, embedding) "
                "OVERRIDING SYSTEM VALUE SELECT id + 10000, document_id, kind, citation, text, embedding_model, "
                "embedding FROM chunks WHERE id = ANY(%s)",
                (later,),
            )
            db.execute(
                "DELETE FROM chunks WHERE id = ANY(%s)",
                (later,),
            )

        def answer(messages, usage):
            self.assertIn("claims heading", messages[0]["content"])
            usage.update(provider="ollama", model="m", input_tokens=1, output_tokens=1)
            yield "The claim describes a device. [1]"

        with patch("observatory.services.chat.stream_chat", side_effect=answer):
            result = self.client.ask(self.collection, "What is the claim of this patent?", top_k=5)

        sources = result["sources"]
        self.assertEqual(sources[0]["document_id"], document["id"])
        self.assertIn("What is claimed is:", sources[0]["text"])
        self.assertIn("a final latch", " ".join(source["text"] for source in sources))
        ids = [source["id"] for source in sources if source["document_id"] == document["id"]]
        self.assertEqual(ids, sorted(ids))
        self.assertGreater(ids[1] - ids[0], 1)

    def test_uploaded_file_answers_with_citations_and_a_trace(self):
        self.upload("pets.txt", b"Dogs are welcome on Fridays.")
        document = self.upload()
        self.assertEqual(document["status"], "QUEUED")
        self.worker.process_one(), self.worker.process_one()
        self.assertEqual(self.client.job(document["job_id"])["status"], "COMPLETE")
        self.assertEqual({d["status"] for d in self.client.documents(self.collection)}, {"READY"})

        def reply(messages, usage):
            usage.update(provider="ollama", model="m", input_tokens=5, output_tokens=2)
            self.assertIn("Annual leave", messages[-1]["content"])
            time.sleep(0.05)
            yield "24 days "
            time.sleep(0.05)
            yield "[1] [9]"

        streamed = []
        with patch("observatory.services.chat.stream_chat", side_effect=reply):
            result = self.client.ask(self.collection, "annual leave days?", on_text=streamed.append)
        self.assertEqual(streamed, ["24 days ", "[1] [9]"])
        self.assertEqual(result["cited"], [1])
        self.assertEqual(result["sources"][0]["citation"], "leave policy.csv | table rows 1-1")
        trace = self.store.application_trace(result["trace_id"], self.user)
        self.assertEqual(trace["content"]["answer"], "24 days [1] [9]")
        self.assertEqual(trace["model_attempts"][0]["input_tokens"], 5)
        [attempt] = trace["model_attempts"]
        self.assertGreaterEqual(attempt["ttft_ms"], 50)
        self.assertLess(attempt["ttft_ms"], attempt["latency_ms"])

    def test_follow_ups_search_with_the_previous_question(self):
        self.upload()
        self.worker.process_one()
        history = [{"role": "user", "content": "annual leave?"}, {"role": "assistant", "content": "24 days"}]
        with (
            patch("observatory.services.chat.embed", side_effect=fake_embed) as embed,
            patch("observatory.services.chat.stream_chat", side_effect=lambda *_: iter(())) as stream,
        ):
            with self.assertRaises(RuntimeError):
                self.client.ask(self.collection, "why?", history)
        self.assertEqual(embed.call_args.args[0], ["annual leave?\nwhy?"])
        self.assertEqual(stream.call_args.args[0][1:3], history)

    def test_failures_before_and_during_an_answer(self):
        with self.assertRaisesRegex(ValueError, "no ready documents"):
            self.client.ask(self.collection, "leave?")
        self.upload()
        self.worker.process_one()

        def broken(*_):
            yield "24"
            raise RuntimeError("private")

        with patch("observatory.services.chat.stream_chat", side_effect=broken):
            with self.assertRaisesRegex(RuntimeError, "^The answer could not be completed$"):
                self.client.ask(self.collection, "leave?")
        self.assertEqual(self.store.application_traces(self.user)[0]["status"], "ERROR")

    def test_duplicates_failures_and_deletion(self):
        broken = self.upload("broken.pdf", b"not a pdf")
        self.worker.process_one()
        self.assertEqual(self.client.job(broken["job_id"])["status"], "FAILED")
        self.assertIn("while reading the file", self.client.document(broken["id"])["error"])
        retried = self.upload("broken.pdf", b"not a pdf")
        document = self.upload()
        with self.assertRaisesRegex(ValueError, "already in the collection"):
            self.upload()
        with self.assertRaisesRegex(ValueError, "Unsupported format"):
            self.upload("a.exe")
        with self.assertRaisesRegex(ValueError, "at most 10 MiB"):
            self.upload("huge.txt", b"x" * (10 * 1024 * 1024 + 1))
        self.assertEqual(len(self.client.documents(self.collection)), 2)
        self.client.delete_document(retried["id"])
        self.assertEqual(len(self.client.documents(self.collection)), 1)
        self.assertEqual(self.client.get_or_create_collection("Policies"), self.collection)
        self.assertTrue(self.documents.path(document).exists())
        self.client.delete_collection(self.collection)
        self.assertFalse(self.documents.path(document).exists())
        self.assertEqual(self.client.collections(), [])

    def test_cancelled_ingestion_can_be_retried_or_replaced(self):
        document = self.upload()
        self.client.cancel_job(document["job_id"])
        self.assertEqual(self.client.document(document["id"])["status"], "FAILED")
        self.client.retry_job(document["job_id"])
        self.worker.process_one()
        ready = self.client.document(document["id"])
        self.assertEqual((ready["status"], ready["error"], ready["chunks"]), ("READY", None, 1))

    def test_an_interrupted_ingestion_restarts_without_duplicate_chunks(self):
        document = self.upload()
        with (
            patch.object(self.store, "finish_job", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.worker.process_one()
        self.store.recover_jobs()
        self.worker.process_one()
        self.assertEqual(self.client.job(document["job_id"])["status"], "COMPLETE")
        self.assertEqual(self.client.document(document["id"])["chunks"], 1)

    def test_a_full_queue_leaves_no_document_behind(self):
        for _ in range(8):
            self.store.enqueue({})
        with self.assertRaisesRegex(ValueError, "queue is full"):
            self.upload()
        self.assertEqual(self.client.documents(self.collection), [])
        self.assertEqual(list(self.documents.files.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
