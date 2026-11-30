"""Shared test helpers and isolated DB fixtures for Hive tests."""

import os
import tempfile
import unittest

import backend.chat_database as db_mod


class IsolatedDBTestCase(unittest.TestCase):
    """TestCase base providing an isolated per-test SQLite DB path."""

    def setUp(self):
        super().setUp()
        self._db_tmpdir = tempfile.TemporaryDirectory()
        self._orig_db_path = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._db_tmpdir.name, "test_hive.db")

    def tearDown(self):
        db_mod.DB_PATH = self._orig_db_path
        self._db_tmpdir.cleanup()
        super().tearDown()


class IsolatedAsyncDBTestCase(unittest.IsolatedAsyncioTestCase):
    """Async TestCase base providing an initialized, isolated SQLite DB."""

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self._db_tmpdir = tempfile.TemporaryDirectory()
        self._orig_db_path = db_mod.DB_PATH
        db_mod.DB_PATH = os.path.join(self._db_tmpdir.name, "test_hive_async.db")
        await db_mod.close_db()
        await db_mod.init_db()

    async def asyncTearDown(self):
        await db_mod.close_db()
        db_mod.DB_PATH = self._orig_db_path
        self._db_tmpdir.cleanup()
        await super().asyncTearDown()


class FakeChunkResponse:
    """Minimal requests.Response stand-in for streaming download tests."""

    def __init__(self, status_code: int, headers: dict, chunks=None):
        self.status_code = status_code
        self.headers = headers
        self._chunks = chunks or []

    def iter_content(self, chunk_size: int = 8192):
        del chunk_size
        for chunk in self._chunks:
            if isinstance(chunk, Exception):
                raise chunk
            yield chunk

    def close(self):
        pass
