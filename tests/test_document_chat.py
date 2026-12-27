import io
import os
import re
import tempfile
import unittest
import uuid
import zlib
from pathlib import Path
from unittest.mock import patch

from observatory.client import ObservatoryAPIError
from observatory.errors import UnavailableError
from observatory.llm import client as models
from observatory.rag import vision
from observatory.rag.chunking import Element, make_chunks, split_text
from observatory.rag.extraction import extract_elements
from observatory.storage.documents import LOCAL_DSN, DocumentStore
from tests.support import ServerCase

DSN = os.environ.get("DATABASE_URL", LOCAL_DSN)


def postgres_available():
    try:
        import psycopg

        psycopg.connect(DSN, connect_timeout=2).close()
        return True
    except Exception:
        return False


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


class DatabaseDownTests(ServerCase):
    documents = DocumentStore("postgresql://nobody@127.0.0.1:1/none", "unused")

    def test_only_document_chat_is_unavailable(self):
        with self.assertRaises(ObservatoryAPIError) as error:
            self.client.collections()
        self.assertEqual(error.exception.status, 503)
        self.assertEqual(self.client.runs(), [])


@unittest.skipUnless(postgres_available(), "PostgreSQL with pgvector is not running")
class DocumentChatTests(ServerCase):
    def setUp(self):
        import psycopg

        schema = f"test_{uuid.uuid4().hex}"
        with psycopg.connect(DSN, autocommit=True) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute(f"CREATE SCHEMA {schema}")
        self.addCleanup(self.drop_schema, schema)
        files = tempfile.TemporaryDirectory()
        self.addCleanup(files.cleanup)
        separator = "&" if "?" in DSN else "?"
        self.documents = DocumentStore(f"{DSN}{separator}options=-csearch_path%3D{schema}%2Cpublic", files.name)
        super().setUp()
        for target in ("observatory.services.ingestion.embed", "observatory.services.chat.embed"):
            replacement = patch(target, side_effect=fake_embed)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.collection = self.client.create_collection("Policies")

    @staticmethod
    def drop_schema(schema):
        import psycopg

        with psycopg.connect(DSN, autocommit=True) as db:
            db.execute(f"DROP SCHEMA {schema} CASCADE")

    def upload(self, name="leave policy.csv", content=b"Policy,Days\nAnnual leave,24\n"):
        path = Path(self.tmp.name) / name
        path.write_bytes(content)
        return self.client.upload_document(self.collection, path)

    def test_uploaded_file_answers_with_citations_and_a_trace(self):
        self.upload("pets.txt", b"Dogs are welcome on Fridays.")
        document = self.upload()
        self.assertEqual(document["status"], "QUEUED")
        self.jobs.process_one(), self.jobs.process_one()
        self.assertEqual(self.client.job(document["job_id"])["status"], "COMPLETE")
        self.assertEqual({d["status"] for d in self.client.documents(self.collection)}, {"READY"})

        def reply(messages, usage):
            usage.update(provider="ollama", model="m", input_tokens=5, output_tokens=2)
            self.assertIn("Annual leave", messages[-1]["content"])
            yield from ("24 days ", "[1] [9]")

        streamed = []
        with patch("observatory.services.chat.stream_chat", side_effect=reply):
            result = self.client.ask(self.collection, "annual leave days?", on_text=streamed.append)
        self.assertEqual(streamed, ["24 days ", "[1] [9]"])
        self.assertEqual(result["cited"], [1])
        self.assertEqual(result["sources"][0]["citation"], "leave policy.csv | table rows 1-1")
        trace = self.store.application_trace(result["trace_id"])
        self.assertEqual(trace["content"]["answer"], "24 days [1] [9]")
        self.assertEqual(trace["model_attempts"][0]["input_tokens"], 5)

    def test_follow_ups_search_with_the_previous_question(self):
        self.upload()
        self.jobs.process_one()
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
        self.jobs.process_one()

        def broken(*_):
            yield "24"
            raise RuntimeError("private")

        with patch("observatory.services.chat.stream_chat", side_effect=broken):
            with self.assertRaisesRegex(RuntimeError, "^The answer could not be completed$"):
                self.client.ask(self.collection, "leave?")
        self.assertEqual(self.store.application_traces()[0]["status"], "ERROR")

    def test_duplicates_failures_and_deletion(self):
        broken = self.upload("broken.pdf", b"not a pdf")
        self.jobs.process_one()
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

    def test_a_full_queue_leaves_no_document_behind(self):
        for _ in range(8):
            self.store.enqueue({})
        with self.assertRaisesRegex(ValueError, "queue is full"):
            self.upload()
        self.assertEqual(self.client.documents(self.collection), [])
        self.assertEqual(list(self.documents.files.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
