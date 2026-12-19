"""LangGraph checkpoint storage and per-conversation turn admission."""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg import connect
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import ROLE_CUSTOMER, VALID_ROLES


class ConversationBusy(Exception):
    """A turn is already running for this caller and conversation."""


def conversation_key(caller_id: str, role: str, conversation_id: str) -> str:
    role = role if role in VALID_ROLES else ROLE_CUSTOMER
    return json.dumps([caller_id, role, conversation_id], ensure_ascii=False, separators=(",", ":"))


@contextmanager
def checkpoint_store(dsn: str) -> Iterator[MemorySaver | PostgresSaver]:
    if not dsn:
        yield MemorySaver()
        return

    # A dedicated connection serializes schema setup across cold starts and revisions.
    with connect(dsn, autocommit=True, row_factory=dict_row, connect_timeout=5) as conn:
        conn.execute("SELECT pg_advisory_lock(1458326382, 1)")
        PostgresSaver(conn).setup()
    with ConnectionPool(
        dsn, min_size=1, max_size=4, timeout=5,
        kwargs={"autocommit": True, "row_factory": dict_row, "connect_timeout": 5},
        open=False,
    ) as pool:
        pool.wait(timeout=10)
        yield PostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=None))


class TurnAdmission:
    def __init__(self, dsn: str) -> None:
        self.dsn = dsn
        self._active: set[str] = set()
        self._lock = Lock()

    @contextmanager
    def claim(self, thread_id: str) -> Iterator[None]:
        if not self.dsn:
            with self._lock:
                if thread_id in self._active:
                    raise ConversationBusy
                self._active.add(thread_id)
            try:
                yield
            finally:
                with self._lock:
                    self._active.remove(thread_id)
            return

        # Use a session lock spanning the entire graph run. A separate connection keeps
        # the lock independent of the saver's checkpoint writes.
        with connect(self.dsn, autocommit=True, connect_timeout=5) as conn:
            acquired = conn.execute(
                "SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (thread_id,),
            ).fetchone()[0]
            if not acquired:
                raise ConversationBusy
            yield
