import json
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import psycopg
import uvicorn

from observatory.api.app import create_app
from observatory.client import ObservatoryClient
from observatory.storage.database import Database
from observatory.storage.results import Store
from observatory.worker.jobs import Worker

EMAIL, PASSWORD = "member@example.com", "correct horse battery"


class DatabaseCase(unittest.TestCase):
    """Gives each test its own empty PostgreSQL schema."""

    def setUp(self):
        dsn, schema = Database().dsn, f"test_{uuid.uuid4().hex}"
        with psycopg.connect(dsn, autocommit=True) as db:
            db.execute("CREATE EXTENSION IF NOT EXISTS vector")
            db.execute(f"CREATE SCHEMA {schema}")
        self.addCleanup(self._drop_schema, dsn, schema)
        separator = "&" if "?" in dsn else "?"
        self.database = Database(f"{dsn}{separator}options=-csearch_path%3D{schema}%2Cpublic")
        self.store = Store(self.database)

    @staticmethod
    def _drop_schema(dsn, schema):
        with psycopg.connect(dsn, autocommit=True) as db:
            db.execute(f"DROP SCHEMA {schema} CASCADE")


class ServerCase(DatabaseCase):
    """Runs the real application on a free port with an idle worker and one signed-up user."""

    def setUp(self):
        super().setUp()
        self.tmp = tempfile.TemporaryDirectory()
        app = create_app(self.database, Path(self.tmp.name) / "documents")
        self.store, self.documents, self.users = app.state.store, app.state.documents, app.state.users
        self.worker = Worker(self.store, self.documents)
        self.server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        while not self.server.started:
            self.assertTrue(self.thread.is_alive(), "server failed to start")
            time.sleep(0.01)
        self.base = f"http://127.0.0.1:{self.server.servers[0].sockets[0].getsockname()[1]}"
        self.users.set_password(EMAIL, PASSWORD)
        self.user = self.users.authenticate(self.users.sign_in(EMAIL, PASSWORD))
        self.api_key = self.users.create_key(self.user["id"], "tests")["key"]
        self.client = ObservatoryClient(self.base, self.api_key)

    def add_user(self, email):
        """Return a client for another team member."""
        self.users.set_password(email, PASSWORD)
        user = self.users.authenticate(self.users.sign_in(email, PASSWORD))
        return ObservatoryClient(self.base, self.users.create_key(user["id"], "tests")["key"])

    def tearDown(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)
        self.tmp.cleanup()

    def request_error(self, path, body=None, **headers):
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}", **headers}
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.base + path, body, headers), timeout=5)
        with error.exception as response:
            return response.code, json.load(response)
