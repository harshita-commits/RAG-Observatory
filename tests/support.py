import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import uvicorn

from observatory.api.app import create_app
from observatory.client import ObservatoryClient
from observatory.storage.sqlite import Store


class ServerCase(unittest.TestCase):
    """Runs the real application on a free port with an idle worker."""

    documents = None

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "db.sqlite")
        app = create_app(self.store, start_worker=False, documents=self.documents)
        self.jobs = app.state.jobs
        self.server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        while not self.server.started:
            self.assertTrue(self.thread.is_alive(), "server failed to start")
            time.sleep(0.01)
        self.base = f"http://127.0.0.1:{self.server.servers[0].sockets[0].getsockname()[1]}"
        self.client = ObservatoryClient(self.base)

    def tearDown(self):
        self.server.should_exit = True
        self.thread.join(timeout=5)
        self.tmp.cleanup()

    def request_error(self, path, body=None, **headers):
        headers = {"Content-Type": "application/json", "X-Observatory-Token": self.client.token, **headers}
        with self.assertRaises(HTTPError) as error:
            urlopen(Request(self.base + path, body, headers), timeout=5)
        with error.exception as response:
            return response.code, json.load(response)
